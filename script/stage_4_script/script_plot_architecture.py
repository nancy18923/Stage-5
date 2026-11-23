"""
Draw the two RNN architectures used in the Stage 4 report.

Top row: the sentiment classifier (many-to-one)
Bottom row: the joke language model (many-to-many), which shares the embedding
and recurrent block but replaces pooling + linear by a per-position vocabulary head

The figure is drawn 7 x 2.9 inches so that it stays legible when the report
places it at ~6.2 inches wide.

usage:
    python script/stage_4_script/script_plot_architecture.py
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIGURE_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_4_result', 'figures') + os.sep

C_INPUT = '#8C8C8C'
C_EMB = '#4C78A8'
C_RNN = '#54A24B'
C_POOL = '#B279A2'
C_OUT = '#E45756'

FS = 6.5


def box(ax, x, y, w, h, text, color, fs=FS):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25',
                                facecolor=color, edgecolor='#3a3a3a', linewidth=0.6))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, color='white', linespacing=1.25)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>',
                                 mutation_scale=7, color='#555555', linewidth=0.8,
                                 shrinkA=0, shrinkB=0))


def row(ax, y, h, boxes):
    for x, w, text, color in boxes:
        box(ax, x, y, w, h, text, color)
    for (x, w, _, _), (x2, _, _, _) in zip(boxes, boxes[1:]):
        arrow(ax, x + w + 0.6, x2 - 0.6, y + h / 2)


def main():
    fig, ax = plt.subplots(figsize=(5.4, 2.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis('off')

    # ---------------- classifier (many to one) ----------------
    ax.text(50, 37.0, 'Text classification: many-to-one (IMDb sentiment)',
            ha='center', va='center', fontsize=8, fontweight='bold')
    row(ax, 25.5, 8.0, [
        (1.0, 11.0, 'Token ids\n384', C_INPUT),
        (16.0, 17.0, 'Embedding\n20,002 x 100\nGloVe, tuned', C_EMB),
        (37.0, 17.0, 'Bi-GRU\n128 per direction\n= 256 features', C_RNN),
        (58.0, 14.0, 'Masked\nmax-pool', C_POOL),
        (76.0, 15.0, 'Dropout 0.3\nLinear 256 -> 2', C_OUT),
    ])
    ax.text(50, 22.0, 'pack_padded_sequence before the RNN, pad_packed_sequence after it',
            ha='center', va='center', fontsize=5.8, style='italic', color='#444444')

    # ---------------- language model (many to many) ----------------
    ax.text(50, 17.5, 'Text generation: many-to-many (joke corpus)',
            ha='center', va='center', fontsize=8, fontweight='bold')
    row(ax, 6.0, 8.0, [
        (1.0, 11.0, 'Token ids\n64', C_INPUT),
        (16.0, 17.0, 'Embedding\n1,756 x 100\nGloVe', C_EMB),
        (37.0, 17.0, 'GRU\n100 units\ncausal', C_RNN),
        (58.0, 14.0, 'Dropout 0.3\nper step', C_POOL),
        (76.0, 15.0, 'Linear -> 1,756\nlogits, CE', C_OUT),
    ])
    ax.text(50, 2.2, 'loss counts non-padding positions only; sampling is greedy with a repetition guard',
            ha='center', va='center', fontsize=5.8, style='italic', color='#444444')

    fig.tight_layout(pad=0.2)
    os.makedirs(FIGURE_FOLDER, exist_ok=True)
    out = os.path.join(FIGURE_FOLDER, 'rnn_architecture.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
