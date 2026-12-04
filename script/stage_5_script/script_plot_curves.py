"""
Plot the learning curves of the Stage 5 GCN experiments

The script only consumes the result files written by Result_Saver, so every
figure can be regenerated at any time without retraining anything.

One figure per run: loss on the left (train + validation), accuracy on the right
(train / validation / test). The epoch whose weights were restored for the
prediction is marked with a vertical line, because the GCN predicts with the
best validation epoch and not with the last one -- without that marker the
"final" point of the curve and the reported accuracy would not line up.

  gcn_cora / gcn_citeseer / gcn_pubmed      main runs   (report 3.5)
  ABL_gcn_cora_hidden32 ...                 ablation    (report 3.7)

usage (run from anywhere, the project root is located automatically):
    python script/stage_5_script/script_plot_curves.py
    python script/stage_5_script/script_plot_curves.py cora citeseer --no-combined
    python script/stage_5_script/script_plot_curves.py --prefix ABL_gcn --no-combined
    python script/stage_5_script/script_plot_curves.py --prefix ABL_gcn cora_hidden8 cora_layers1
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import sys
import os
import glob
import argparse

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

# 'Agg' must be selected before pyplot is imported: it renders to file only,
# so the script never tries to open a window (works on a headless machine / over ssh)
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from local_code.stage_5_code.Result_Loader import Result_Loader

RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_5_result') + os.sep

DEFAULT_PREFIX = 'gcn'
KNOWN_PREFIXES = ('gcn', 'ABL_gcn')
# the main runs are plotted in this order, whatever order the folder lists them in
PREFERRED_TAGS = ('cora', 'citeseer', 'pubmed')

C_TRAIN = '#1f77b4'
C_VAL = '#ff7f0e'
C_TEST = '#d62728'
C_BEST = '#555555'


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
        # the csv / txt summaries of script_gcn.py share the folder, keep only dumps
        if name.endswith(('.csv', '.txt', '.json', '.png')):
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
    """the method returns 'loss_history'; 'history' is kept as a fallback"""
    for key in ('loss_history', 'history'):
        history = data.get(key)
        if history and history.get('train_loss'):
            return history
    return None


def metrics_line(data, history):
    """the one line summary that goes under the figure title"""
    metrics = data.get('metrics') or {}
    parts = []
    for name, label in (('accuracy', 'Acc'), ('f1', 'F1'), ('f1_macro', 'F1-macro')):
        value = metrics.get(name)
        if value is None:
            continue
        try:
            parts.append(f'{label} {float(value):.4f}')
        except (TypeError, ValueError):
            continue

    best_epoch = data.get('best_epoch')
    best_val = data.get('best_val_acc')
    if best_epoch and best_val is not None:
        parts.append(f'restored ep{best_epoch} (val {float(best_val):.4f})')

    return ' | '.join(parts)


def format_epoch_axis(ax, num_epochs):
    """integer epoch ticks, and a sane range even when only one epoch was recorded"""
    ax.set_xlabel('epoch')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(0.5, max(num_epochs, 1) + 0.5)


def mark_restored_epoch(ax, epoch, history):
    """the prediction comes from this epoch, not from the last one"""
    if not epoch or not history.get('test_acc'):
        return
    values = history['test_acc']
    if not 0 < epoch <= len(values):
        return
    # the accuracy reached at the restored epoch: the numbers must match the report
    value = values[epoch - 1]
    ax.axvline(epoch, color=C_BEST, linestyle=':', linewidth=1.2, zorder=1)
    ax.scatter([epoch], [value], s=55, facecolor='none', edgecolor=C_BEST,
               linewidth=1.5, zorder=5)
    ax.annotate(f'restored ep{epoch}\ntest {value:.4f}', xy=(epoch, value),
                xytext=(-8 if epoch > 0.7 * len(values) else 8, -26),
                textcoords='offset points', fontsize=8, color=C_BEST,
                ha='right' if epoch > 0.7 * len(values) else 'left')


def plot_single(tag, data, history, out_path):
    epochs = list(range(1, len(history['train_loss']) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    ax = axes[0]
    ax.plot(epochs, history['train_loss'], color=C_TRAIN, linewidth=1.6, label='train loss')
    if history.get('val_loss'):
        ax.plot(epochs, history['val_loss'], color=C_VAL, linewidth=1.4,
                linestyle='--', label='val loss')
    ax.set_ylabel('cross entropy')
    ax.set_title('loss')
    ax.grid(alpha=0.3)
    ax.legend()
    format_epoch_axis(ax, len(epochs))

    ax = axes[1]
    # the train curve is drawn thin: 140 labelled nodes reach 1.0 in a few epochs
    # and would otherwise sit on top of the validation curve
    if history.get('train_acc'):
        ax.plot(epochs, history['train_acc'], color=C_TRAIN, linewidth=1.0,
                alpha=0.45, label='train acc')
    if history.get('val_acc'):
        ax.plot(epochs, history['val_acc'], color=C_VAL, linewidth=1.6, label='val acc')
    if history.get('test_acc'):
        ax.plot(epochs, history['test_acc'], color=C_TEST, linewidth=1.6, label='test acc')
    ax.set_ylabel('accuracy')
    ax.set_title('accuracy')
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc='lower right')
    format_epoch_axis(ax, len(epochs))
    mark_restored_epoch(ax, data.get('best_epoch'), history)

    subtitle = metrics_line(data, history)
    fig.suptitle(f'{tag}' + (f'\n{subtitle}' if subtitle else ''), fontsize=11)
    fig.tight_layout()

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {os.path.basename(out_path)}')


def plot_combined(series, out_path):
    """overlay every run: validation loss on the left, test accuracy on the right"""
    if len(series) < 2:
        return False

    num_epochs = max(len(history['train_loss']) for _, history in series)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))

    # the marker matters here: a run of a single epoch would otherwise plot as an
    # invisible one-point line
    ax = axes[0]
    for tag, history in series:
        if not history.get('val_loss'):
            continue
        epochs = list(range(1, len(history['val_loss']) + 1))
        ax.plot(epochs, history['val_loss'], linewidth=1.6, marker='o', markersize=2.5,
                label=tag)
    ax.set_ylabel('validation loss')
    ax.set_title('validation loss')
    ax.grid(alpha=0.3)
    format_epoch_axis(ax, num_epochs)

    ax = axes[1]
    for tag, history in series:
        if not history.get('test_acc'):
            continue
        epochs = list(range(1, len(history['test_acc']) + 1))
        ax.plot(epochs, history['test_acc'], linewidth=1.6, marker='o', markersize=2.5,
                label=tag)
    ax.set_ylabel('test accuracy')
    ax.set_title('test accuracy')
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    format_epoch_axis(ax, num_epochs)

    # one shared legend below both panels: with a dozen ablation runs an in-axes
    # legend would cover the curves it is supposed to explain
    handles, labels = axes[1].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.0),
               ncol=min(4, max(len(labels), 1)), fontsize=8, frameon=False)
    fig.suptitle('Comparison of all runs', fontsize=11)
    # keep a strip at the bottom free for the legend, otherwise it lands on the x label
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))

    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved {os.path.basename(out_path)}')
    return True


def default_tags(folder, prefix):
    """the three main datasets when they exist, otherwise whatever the prefix has"""
    existing = list_result_tags(folder, prefix)
    preferred = [tag for tag in PREFERRED_TAGS if tag in existing]
    return preferred or existing


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='plot the training curves stored in the result files')
    parser.add_argument('tags', nargs='*',
                        help='result tags to plot, e.g. cora; empty means every file of the prefix')
    parser.add_argument('--prefix', default=DEFAULT_PREFIX,
                        help=f'file name prefix written by Result_Saver '
                             f'(default: {DEFAULT_PREFIX}, also known: {KNOWN_PREFIXES})')
    parser.add_argument('--result-folder', default=RESULT_FOLDER,
                        help='folder holding the result files')
    parser.add_argument('--out-folder', default=None,
                        help='folder for the png files, default: <result-folder>/figures/')
    parser.add_argument('--no-combined', action='store_true', help='skip the overlay figure')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass

    result_folder = with_sep(os.path.abspath(args.result_folder))
    figure_folder = with_sep(os.path.abspath(args.out_folder or os.path.join(result_folder, 'figures')))

    tags = args.tags if args.tags else default_tags(result_folder, args.prefix)
    if not tags:
        print(f'no result file found as {result_folder}{args.prefix}_*')
        found = [prefix for prefix in KNOWN_PREFIXES if list_result_tags(result_folder, prefix)]
        if found:
            print(f'prefixes that do have result files: {", ".join(found)}')
            print(f'try: --prefix {found[0]}')
        else:
            print('run script_gcn.py / script_ablation.py first, '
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

        acc = (data.get('metrics') or {}).get('accuracy')
        suffix = f' | test acc {float(acc):.4f}' if acc is not None else ''
        print(f'  {tag}: {len(history["train_loss"])} epochs{suffix}')

        plot_single(tag, data, history, os.path.join(figure_folder, f'curve_{tag}.png'))
        series.append((tag, history))

    if not args.no_combined:
        name = 'curve_comparison.png' if args.prefix == DEFAULT_PREFIX \
            else f'curve_comparison_{args.prefix}.png'
        plot_combined(series, os.path.join(figure_folder, name))

    print()
    print(f'done, {len(series)} figure(s) written to {figure_folder}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
