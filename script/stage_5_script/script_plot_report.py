"""
Figures for the Stage 5 report

Two figures that the per run plots of script_plot_curves.py do not provide:

  architecture.png   the model of section 2 (drawn, not photographed)
  convergence.png    a 2 x 3 grid, one column per dataset: loss on top, accuracy
                     at the bottom, with the restored epoch marked. The five-page
                     limit of the report template does not survive three 12.5 x 4.6
                     figures, and one grid keeps the three datasets side by side,
                     which is what the reader is supposed to compare.

The convergence grid is built from the result files, so it never disagrees with
script_gcn.py:
    python script/stage_5_script/script_plot_report.py
    python script/stage_5_script/script_plot_report.py --tags cora pubmed
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import sys
import os
import argparse

from PIL import Image

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
while not os.path.isdir(os.path.join(PROJECT_ROOT, 'local_code')):
    parent = os.path.dirname(PROJECT_ROOT)
    if parent == PROJECT_ROOT:
        raise RuntimeError('cannot locate the project root: no "local_code" folder above this file')
    PROJECT_ROOT = parent
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from local_code.stage_5_code.Result_Loader import Result_Loader

RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_5_result') + os.sep
FIGURE_FOLDER = os.path.join(RESULT_FOLDER, 'figures') + os.sep
DEFAULT_TAGS = ('cora', 'citeseer', 'pubmed')
PREFIX = 'gcn'

C_TRAIN = '#1f77b4'
C_VAL = '#ff7f0e'
C_TEST = '#d62728'
C_BEST = '#555555'


def load_history(tag):
    loader = Result_Loader('result', '')
    loader.result_destination_folder_path = RESULT_FOLDER
    loader.result_destination_file_name = PREFIX
    loader.fold_count = tag
    loader.load()
    data = loader.data
    for key in ('loss_history', 'history'):
        history = data.get(key)
        if history and history.get('train_loss'):
            return data, history
    raise RuntimeError(f'no loss history in {tag}')


def trim_white(path, pad=14):
    """crop the uniform border around a figure.

    savefig(bbox_inches='tight') keeps the axes area even when the axes are
    invisible, so the diagram would otherwise carry the empty half of its
    coordinate system into the report.
    """
    image = Image.open(path).convert('RGB')
    grey = image.convert('L')
    box = grey.point(lambda v: 255 if v < 250 else 0).getbbox()
    if box is None:
        return
    left, top, right, bottom = box
    image.crop((max(left - pad, 0), max(top - pad, 0),
                min(right + pad, image.width), min(bottom + pad, image.height))).save(path)


def box(ax, x, y, w, h, title, body, face='#F2F5FA', edge='#4A6FA5', size=8.0):
    """one rounded block of the diagram with a bold title and two body lines"""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                                linewidth=1.1, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x + w / 2, y + h - 0.055, title, ha='center', va='center',
            fontsize=9.5, fontweight='bold', color='#1F2D3D', zorder=3)
    ax.text(x + w / 2, y + h / 2 - 0.045, body, ha='center', va='center',
            fontsize=size, color='#33475C', linespacing=1.45, zorder=3)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>', mutation_scale=9,
                                 linewidth=1.1, color='#4A6FA5', zorder=2))


def plot_architecture(path):
    fig, ax = plt.subplots(figsize=(6.4, 1.95))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # layout is computed rather than typed in: five boxes, four gaps, two margins
    margin, gap = 0.015, 0.055
    count = 5
    w = (1 - 2 * margin - (count - 1) * gap) / count
    xs = [margin + i * (w + gap) for i in range(count)]
    h, y = 0.44, 0.22

    box(ax, xs[0], y, w, h, 'input graph',
        'A  (2708 x 2708)\nX  (2708 x 1433)')
    box(ax, xs[1], y, w, h, 'normalise',
        '$\\tilde{A}=A+I$\n$\\hat{A}=\\tilde{D}^{-1/2}\\tilde{A}\\tilde{D}^{-1/2}$',
        face='#F7F3EC', edge='#A5824A', size=7.4)
    box(ax, xs[2], y, w, h, 'GCN layer 1',
        '$\\hat{A}XW_1$\n1433 -> 16, ReLU')
    box(ax, xs[3], y, w, h, 'GCN layer 2',
        '$\\hat{A}HW_2$\n16 -> 7, softmax')
    box(ax, xs[4], y, w, h, 'loss on labels',
        'cross entropy\n140 of 2708 rows', face='#F7F3EC', edge='#A5824A')

    for i in range(count - 1):
        arrow(ax, xs[i] + w + 0.006, xs[i + 1] - 0.006, y + h / 2)

    # dropout sits between the two layers, which is where the paper puts it
    middle = xs[2] + w + gap / 2
    ax.annotate('', xy=(middle, y + h / 2 + 0.035), xytext=(middle, y + h + 0.02),
                arrowprops=dict(arrowstyle='-', color='#A5824A', linewidth=0.9))
    ax.text(middle, y + h + 0.03, 'dropout 0.5', ha='center', va='bottom',
            fontsize=8.0, color='#A5824A')

    # the sentence that makes the task semi-supervised
    ax.text(0.5, 0.10, 'every node propagates in both layers, only the labelled rows are scored',
            ha='center', fontsize=8.0, style='italic', color='#555555')

    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    trim_white(path)
    print(f'  saved {os.path.basename(path)}')


def plot_convergence(tags, path):
    fig, axes = plt.subplots(2, len(tags), figsize=(7.2, 4.5), sharex=True)
    if len(tags) == 1:
        axes = axes.reshape(2, 1)

    for col, tag in enumerate(tags):
        data, history = load_history(tag)
        epochs = list(range(1, len(history['train_loss']) + 1))
        best = data.get('best_epoch')

        ax = axes[0, col]
        ax.plot(epochs, history['train_loss'], color=C_TRAIN, linewidth=1.4, label='train')
        ax.plot(epochs, history['val_loss'], color=C_VAL, linewidth=1.2, linestyle='--', label='validation')
        if best:
            ax.axvline(best, color=C_BEST, linestyle=':', linewidth=1.0)
        ax.set_title(tag, fontsize=9.5)
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel('cross entropy', fontsize=8)
            ax.legend(fontsize=6.8, frameon=False, loc='upper right')

        ax = axes[1, col]
        ax.plot(epochs, history['test_acc'], color=C_TEST, linewidth=1.5, label='test')
        ax.plot(epochs, history['val_acc'], color=C_VAL, linewidth=1.1, linestyle='--', label='validation')
        if best:
            ax.axvline(best, color=C_BEST, linestyle=':', linewidth=1.0)
            # the accuracy the report quotes comes from this epoch, not the last one
            if 0 < best <= len(history['test_acc']):
                ax.scatter([best], [history['test_acc'][best - 1]], s=26, facecolor='none',
                           edgecolor=C_BEST, linewidth=1.1, zorder=5)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel('epoch', fontsize=8)
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel('accuracy', fontsize=8)
            ax.legend(fontsize=6.8, frameon=False, loc='lower right')

    for ax in axes.ravel():
        ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.6, h_pad=0.4)
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  saved {os.path.basename(path)}')


def main(argv=None):
    parser = argparse.ArgumentParser(description='report figures of stage 5')
    parser.add_argument('--tags', nargs='*', default=list(DEFAULT_TAGS),
                        help=f'datasets to put in the convergence grid (default: {DEFAULT_TAGS})')
    parser.add_argument('--out-folder', default=FIGURE_FOLDER)
    args = parser.parse_args(argv)

    os.makedirs(args.out_folder, exist_ok=True)
    plot_architecture(os.path.join(args.out_folder, 'architecture.png'))
    plot_convergence(args.tags, os.path.join(args.out_folder, 'convergence.png'))
    print(f'done, figures in {args.out_folder}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
