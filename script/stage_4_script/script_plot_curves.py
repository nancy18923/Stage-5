"""
Plot the learning curves of the Stage 4 RNN experiments

This script only consumes the result files written by Result_Saver, so the
figures can be regenerated at any time without retraining anything.

Two kinds of experiment share the same dump format:
  * a classifier  -> loss on the left, accuracy on the right
  * a language model -> loss on the left, perplexity on the right (log scale)
the right panel is chosen from the content of the loss_history, so the same
script handles both without a flag.

usage (run from anywhere, the project root is located automatically):
    python script/stage_4_script/script_plot_curves.py                        # classification_*
    python script/stage_4_script/script_plot_curves.py --prefix generation
    python script/stage_4_script/script_plot_curves.py --prefix ABL_cls --no-combined
    python script/stage_4_script/script_plot_curves.py --prefix classification imdb_gru
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import sys
import os

# the project root has to go on sys.path BEFORE local_code is imported, otherwise
# the script only works when it is started from the project root
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
while not os.path.isdir(os.path.join(PROJECT_ROOT, 'local_code')):
    parent = os.path.dirname(PROJECT_ROOT)
    if parent == PROJECT_ROOT:
        raise RuntimeError('cannot locate the project root: no "local_code" folder above this file')
    PROJECT_ROOT = parent
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import glob

# 'Agg' must be selected before pyplot is imported: it renders to file only,
# so the script never tries to open a window (works on a headless machine / over ssh)
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from local_code.stage_4_code.Result_Loader import Result_Loader

RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_4_result') + os.sep

# Result_Saver writes folder + prefix + '_' + tag, so the prefix is the part
# shared by all files of one experiment family:
#   classification_*  main sentiment runs (report 4-3)
#   generation_*      main joke runs (report 4-4)
#   ABL_cls_*         classification ablation sweep
#   ABL_gen_*         generation ablation sweep
DEFAULT_PREFIX = 'classification'
KNOWN_PREFIXES = ('classification', 'generation', 'ABL_cls', 'ABL_gen')

C_TRAIN = '#1f77b4'
C_TEST = '#d62728'


def with_sep(path):
    """Result_Saver / Result_Loader concatenate strings, a trailing separator is required"""
    return path if path.endswith(os.sep) else path + os.sep


def list_result_tags(folder, prefix):
    """recover the tag of every '<prefix>_<tag>' file in the folder"""
    tags = []
    for path in sorted(glob.glob(os.path.join(folder, prefix + '_*'))):
        if os.path.isdir(path) or not os.path.isfile(path):
            continue
        name = os.path.basename(path)
        # the language model weights are model_*.pt, they are not result dumps
        if name.endswith('.pt'):
            continue
        tags.append(name[len(prefix) + 1:])
    return tags


def load_result(folder, tag, prefix):
    loader = Result_Loader('result', '')
    loader.result_destination_folder_path = with_sep(folder)
    loader.result_destination_file_name = prefix
    loader.fold_count = tag
    loader.load()
    return loader.data


def get_history(data):
    """the method returns 'loss_history'; 'history' is kept as a fallback for older dumps"""
    for key in ('loss_history', 'history'):
        history = data.get(key)
        if history and history.get('train_loss'):
            return history
    return None


def metrics_line(data, history):
    """one line summary; every key is looked up defensively because a language
    model dump carries no meaningful precision / recall, only token accuracy"""
    metrics = data.get('metrics') or {}
    parts = []

    ppls = history.get('test_ppl') or []
    if ppls:
        # micro averaged P / R / F1 are all equal to the accuracy here, printing
        # them four times would only hide the number that matters (perplexity)
        value = metrics.get('accuracy')
        try:
            parts.append(f'token acc {float(value):.4f}')
        except (TypeError, ValueError):
            pass
        best = int(np.argmin(ppls))
        parts.append(f'best ppl {ppls[best]:.2f} @ep{best + 1}')
        return ' | '.join(parts)

    for name, label in (('accuracy', 'Acc'), ('precision', 'P'),
                        ('recall', 'R'), ('f1', 'F1')):
        value = metrics.get(name)
        if value is None:
            continue
        try:
            parts.append(f'{label} {float(value):.4f}')
        except (TypeError, ValueError):
            continue

    return ' | '.join(parts)


def format_epoch_axis(ax, num_epochs):
    """integer epoch ticks, and a sane range even when only one epoch was recorded"""
    ax.set_xlabel('epoch')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    # the default autoscale would zoom into 0.945 - 1.05 for a single point
    ax.set_xlim(0.5, max(num_epochs, 1) + 0.5)


def annotate_best(ax, epochs, values, label, use_min=False, log_scale=False):
    """mark the best epoch; `use_min` switches from max() to min() for perplexity"""
    index = int(np.argmin(values) if use_min else np.argmax(values))
    best = values[index]
    ax.scatter([epochs[index]], [best], s=60, facecolor='none',
               edgecolor=C_TEST, linewidth=1.5, zorder=5)
    if log_scale:
        # on a log axis the label has to be offset in axis fraction, not points
        near_top = best < 0.5 * max(values)
        offset = (8, -14) if near_top else (8, 8)
    else:
        # flip the label inward when the best epoch sits near the right/top edge
        near_top = best >= 0.85
        offset = (-10 if epochs[index] > 0.7 * len(epochs) else 10, -16 if near_top else 8)
    ax.annotate(f'best {best:.4g} @ep{epochs[index]}' if log_scale else
                f'best {best:.4f} @ep{epochs[index]}',
                xy=(epochs[index], best), xytext=offset, textcoords='offset points',
                fontsize=9, color=C_TEST,
                ha='right' if (offset[0] < 0) else 'left')


def plot_single(tag, data, history, out_path):
    """one figure per experiment; the right panel depends on the task"""
    epochs = list(range(1, len(history['train_loss']) + 1))
    is_language_model = bool(history.get('test_ppl'))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    ax = axes[0]
    ax.plot(epochs, history['train_loss'], color=C_TRAIN, marker='o', markersize=3,
            label='train loss')
    if history.get('test_loss'):
        # 'held-out' covers both cases: the internal validation split of the
        # classifier, and the val split that plays the test role for a language model
        ax.plot(epochs, history['test_loss'], color=C_TEST, marker='s', markersize=3,
                label='val loss' if is_language_model else 'held-out loss')
    ax.set_ylabel('cross entropy' if is_language_model else 'loss')
    ax.set_title('loss')
    ax.grid(alpha=0.3)
    ax.legend()
    format_epoch_axis(ax, len(epochs))

    ax = axes[1]
    if is_language_model:
        # perplexity is exp(loss), so it carries exactly the same information --
        # but it is the number the report quotes, and a log axis keeps the last
        # few epochs readable when the curve spans two orders of magnitude
        test_ppl = history['test_ppl']
        ax.plot(epochs, np.exp(history['train_loss']), color=C_TRAIN, marker='o',
                markersize=3, label='train ppl')
        ax.plot(epochs, test_ppl, color=C_TEST, marker='s', markersize=3, label='val ppl')
        ax.set_yscale('log')
        ax.set_ylabel('perplexity')
        ax.set_title('perplexity (log scale)')
        annotate_best(ax, epochs, test_ppl, 'val ppl', use_min=True, log_scale=True)
    else:
        ax.plot(epochs, history['train_acc'], color=C_TRAIN, marker='o', markersize=3,
                label='train acc')
        if history.get('test_acc'):
            ax.plot(epochs, history['test_acc'], color=C_TEST, marker='s', markersize=3,
                    label='held-out acc')
            annotate_best(ax, epochs, history['test_acc'], 'held-out acc')
        ax.set_ylabel('accuracy')
        ax.set_title('accuracy')
        ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    format_epoch_axis(ax, len(epochs))

    subtitle = metrics_line(data, history)
    fig.suptitle(f'{tag}' + (f'\n{subtitle}' if subtitle else ''), fontsize=11)
    fig.tight_layout()

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {os.path.basename(out_path)}')


def plot_combined(series, out_path, title='Comparison of all experiments',
                  figsize=(12.5, 5.8)):
    """overlay every experiment: loss on the left, accuracy or perplexity on the right"""
    if len(series) < 2:
        return False

    num_epochs = max(len(history['train_loss']) for _, history in series)
    # one panel cannot carry accuracies and perplexities at the same time, so the
    # majority decides and the other kind is reported as skipped
    language_models = [(tag, h) for tag, h in series if h.get('test_ppl')]
    classifiers = [(tag, h) for tag, h in series if not h.get('test_ppl')]
    use_ppl = len(language_models) >= len(classifiers)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # the marker matters here: a single recorded epoch would otherwise plot as an
    # invisible one-point line
    ax = axes[0]
    for tag, history in series:
        epochs = list(range(1, len(history['train_loss']) + 1))
        ax.plot(epochs, history['train_loss'], linewidth=1.6, marker='o', markersize=3, label=tag)
    ax.set_ylabel('train loss')
    ax.set_title('train loss')
    ax.grid(alpha=0.3)
    format_epoch_axis(ax, num_epochs)

    ax = axes[1]
    if use_ppl:
        for tag, history in language_models:
            ppls = history['test_ppl']
            epochs = list(range(1, len(ppls) + 1))
            ax.plot(epochs, ppls, linewidth=1.6, marker='o', markersize=3, label=tag)
        ax.set_yscale('log')
        ax.set_ylabel('validation perplexity')
        ax.set_title('validation perplexity (log scale)')
    else:
        values = []
        for tag, history in classifiers:
            if not history.get('test_acc'):
                continue
            epochs = list(range(1, len(history['test_acc']) + 1))
            ax.plot(epochs, history['test_acc'], linewidth=1.6, marker='o', markersize=3, label=tag)
            values.extend(history['test_acc'])
        ax.set_ylabel('held-out accuracy')
        ax.set_title('held-out accuracy')
        # a 0-1 axis would hide the 1-point differences this panel exists to show
        low = min(values) if values else 0.0
        high = max(values) if values else 1.0
        pad = max(0.01, (high - low) * 0.25)
        ax.set_ylim(max(0.0, low - pad), min(1.0, high + pad))
    ax.grid(alpha=0.3)
    format_epoch_axis(ax, num_epochs)

    skipped = classifiers if use_ppl else language_models
    if skipped:
        print(f'  note: {len(skipped)} series of the other kind are only drawn in the loss panel')

    # one shared legend below both panels: with a dozen experiments an in-axes
    # legend would cover the curves it is supposed to explain
    handles, labels = axes[1].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.0),
               ncol=min(4, max(len(labels), 1)), fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    # keep a strip at the bottom free for the legend, otherwise it lands on the x label
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {os.path.basename(out_path)}')
    return True


def available_prefixes(folder):
    """used only by the error message, to tell the user what is actually there"""
    found = []
    for prefix in KNOWN_PREFIXES:
        if list_result_tags(folder, prefix):
            found.append(prefix)
    return found


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='plot the training curves stored in the result files')
    parser.add_argument('tags', nargs='*',
                        help='result tags to plot, e.g. imdb_gru; empty means every file of the prefix')
    parser.add_argument('--prefix', default=DEFAULT_PREFIX,
                        help=f'file name prefix written by Result_Saver '
                             f'(default: {DEFAULT_PREFIX}, also known: {KNOWN_PREFIXES})')
    parser.add_argument('--result-folder', default=RESULT_FOLDER,
                        help='folder holding the result files')
    parser.add_argument('--out-folder', default=None,
                        help='folder for the png files, default: <result-folder>/figures/')
    parser.add_argument('--no-combined', action='store_true',
                        help='skip the overlay figure')
    parser.add_argument('--title', default='Comparison of all experiments',
                        help='suptitle of the overlay figure')
    parser.add_argument('--combined-size', default='12.5x5.8',
                        help='width x height (inches) of the overlay figure')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass

    result_folder = with_sep(os.path.abspath(args.result_folder))
    figure_folder = with_sep(os.path.abspath(args.out_folder or os.path.join(result_folder, 'figures')))

    tags = args.tags if args.tags else list_result_tags(result_folder, args.prefix)
    if not tags:
        print(f'no result file found as {result_folder}{args.prefix}_*')
        found = available_prefixes(result_folder)
        if found:
            print(f'prefixes that do have result files: {", ".join(found)}')
            print(f'try: --prefix {found[0]}')
        else:
            print('run script_rnn_classification.py / script_rnn_generation.py first, '
                  'the curves come from the saved results.')
        return 1

    # only create the output folder once there is something to put in it
    os.makedirs(figure_folder, exist_ok=True)

    print(f'result folder: {result_folder}')
    print(f'figure folder: {figure_folder}')
    print(f'{len(tags)} result file(s) to plot: {", ".join(tags)}')
    print()

    series = []
    for tag in tags:
        try:
            data = load_result(result_folder, tag, args.prefix)
        except FileNotFoundError:
            print(f'  skip {tag}: file not found')
            continue

        history = get_history(data)
        if history is None:
            print(f'  skip {tag}: no loss_history in the result file')
            continue

        suffix = ''
        if history.get('test_ppl'):
            suffix = f' | best val ppl {min(history["test_ppl"]):.2f}'
        elif history.get('test_acc'):
            suffix = f' | best test acc {max(history["test_acc"]):.4f}'
        print(f'  {tag}: {len(history["train_loss"])} epochs{suffix}')

        plot_single(tag, data, history, os.path.join(figure_folder, f'curve_{tag}.png'))
        series.append((tag, history))

    if not args.no_combined:
        size = tuple(float(v) for v in args.combined_size.lower().split('x'))
        plot_combined(series, os.path.join(figure_folder, 'curve_comparison.png'),
                      title=args.title, figsize=size)

    print()
    print(f'done, {len(series)} figure(s) written to {figure_folder}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
