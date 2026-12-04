"""
Label budget study: how much of the accuracy gap is caused by the label split?

The stage 5 splits come from the Planetoid setup and are very small: 140 / 120 /
60 labelled nodes for cora / citeseer / pubmed, i.e. 0.3 - 5% of the graph. The
GCN reaches 100% accuracy on those training nodes while the test accuracy stays
around 0.84, which is the signature of a label-limited problem and not of an
under-trained model. This script measures that directly: the same model, the same
hyper-parameters, the same test nodes -- only the number of training labels
changes. If the test accuracy keeps climbing when more labels are added, the
ceiling is the split, not the architecture.

Labels beyond the official training set are drawn from the nodes outside val and
test, stratified by class, so the validation split stays clean and the test
accuracy remains comparable across budgets. The smallest budget is the official
training set itself, so the first point of every curve reproduces
script_gcn.py and the figure is anchored on the number the report quotes.

usage (run from anywhere, the project root is located automatically):
    python script/stage_5_script/script_label_budget.py
    python script/stage_5_script/script_label_budget.py --datasets cora citeseer
    python script/stage_5_script/script_label_budget.py --budgets 140 350 700 --seeds 2 3
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import sys
import os
import csv
import time
import argparse

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

# 'Agg' must be selected before pyplot is imported: it renders to file only, so
# the script never tries to open a window
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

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

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN, resolve_device

DATA_FOLDER = os.path.join(PROJECT_ROOT, 'data', 'stage_5_data')
RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_5_result') + os.sep
DATASETS = ('cora', 'citeseer', 'pubmed')
SEED = 2
# the four points of a curve are 1x / 2x / 4x / 8x the labelled set that the
# dataset ships with (140 for cora, 120 for citeseer, 60 for pubmed). A fixed
# list of budgets cannot be used: 140 labels is already 17% more than what
# citeseer trains on, so "the project split" row would not exist for it.
MULTIPLIERS = (1, 2, 4, 8)


def reset_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_sample(pool, labels, budget, rng):
    """draw `budget` nodes from `pool`, keeping the class proportions of the pool.

    A plain random draw can miss the smallest class completely (cora has 180
    Rule_Learning nodes against 818 Neural_Networks), and a class that never
    appears in the training labels can never be predicted -- that would make the
    small budget rows look worse for the wrong reason.
    """
    classes = np.unique(labels[pool])
    budget = min(budget, len(pool))
    chosen = []
    for label in classes:
        candidates = pool[labels[pool] == label]
        # ceil so that the small classes are not under-represented at small budgets
        take = min(len(candidates), max(1, int(np.ceil(budget / len(classes)))))
        chosen.append(rng.choice(candidates, take, replace=False))
    chosen = np.unique(np.concatenate(chosen))
    if len(chosen) > budget:
        chosen = np.sort(rng.choice(chosen, budget, replace=False))
    return chosen


def run_once(loader, idx_train, seed, epochs, device):
    """train the baseline GCN with a custom training set and score the fixed test split"""
    graph = loader.data['graph']
    splits = loader.data['train_test_val']
    data = {'X': graph['X'], 'y': graph['y'], 'A': graph['utility']['A'],
            'idx_train': torch.as_tensor(idx_train, dtype=torch.long),
            'idx_val': splits['idx_val'], 'idx_test': splits['idx_test']}

    reset_seed(seed)
    method_obj = Method_GCN(f'gcn-budget-{len(idx_train)}', '')
    method_obj.data = data
    method_obj.max_epoch = epochs
    method_obj.log_every = 0
    method_obj.device = device
    # same selection rule as script_gcn.py, which is what makes the smallest
    # budget reproduce the headline number: on this fixed index split the
    # validation block and the test block are not drawn alike, so the validation
    # loss of citeseer is minimal at epoch 1 and stopping on it would report a
    # collapsed model (0.30) instead of the 0.68 the same weights reach.
    method_obj.monitor = 'val_acc'
    method_obj.early_stopping = False

    result = method_obj.run()
    true_y, pred_y = result['true_Y'], result['pred_Y']
    return {
        'accuracy': float(accuracy_score(true_y, pred_y)),
        'f1_macro': float(f1_score(true_y, pred_y, average='macro', zero_division=0)),
        'train_acc': float(method_obj.loss_history['train_acc'][-1]),
        'best_epoch': int(result['best_epoch']),
    }


def study(name, budgets, seeds, epochs, device):
    loader = Dataset_Loader(seed=SEED, dName=name, dDescription='')
    loader.dataset_source_folder_path = os.path.join(DATA_FOLDER, name)
    loader.load()

    labels = loader.data['graph']['y'].numpy()
    splits = loader.data['train_test_val']
    official = splits['idx_train'].numpy().astype(np.int64)
    # the first budget of a curve is the split the dataset actually ships with,
    # so the reference row of every dataset is its own 140 / 120 / 60 labels
    if budgets is None:
        base = len(official)
        budgets = [base * multiplier for multiplier in MULTIPLIERS]
    # val is kept out of the pool: the early stopping split has to stay untouched
    pool = np.setdiff1d(np.arange(len(labels)),
                        np.concatenate([splits['idx_val'].numpy(), splits['idx_test'].numpy()]))

    print()
    print('=' * 78)
    print(f'### {name} | pool of extra labels: {len(pool)} nodes '
          f'(val {len(splits["idx_val"])} and test {len(splits["idx_test"])} excluded)')
    print('=' * 78)

    rows = []
    for budget in budgets:
        if budget > len(pool):
            print(f'  skip budget {budget}: only {len(pool)} labelled nodes available')
            continue
        # the smallest budget is the official training set, not a random draw of
        # the same size: otherwise the leftmost point would be a different
        # experiment from the one reported in the results table (0.79 instead of
        # 0.81 on cora) and the figure would misrepresent "the project split".
        fixed = budget == len(official)
        results = []
        for seed in seeds:
            if fixed:
                idx_train = official
            else:
                rng = np.random.RandomState(seed * 1000 + budget)
                idx_train = stratified_sample(pool, labels, budget, rng)
            outcome = run_once(loader, idx_train, seed, epochs, device)
            results.append(outcome)

        acc = np.array([row['accuracy'] for row in results])
        f1 = np.array([row['f1_macro'] for row in results])
        train_acc = float(np.mean([row['train_acc'] for row in results]))
        rows.append({'dataset': name, 'labels': budget, 'seeds': len(seeds),
                     'accuracy': round(float(acc.mean()), 4),
                     'accuracy_std': round(float(acc.std(ddof=0)), 4),
                     'f1_macro': round(float(f1.mean()), 4),
                     'train_acc': round(train_acc, 4),
                     'label_ratio': round(budget / len(labels), 4)})
        print(f'  {budget:>5} labels ({budget / len(labels):.1%} of the graph): '
              f'test acc {acc.mean():.4f} +-{acc.std(ddof=0):.4f} | '
              f'macro F1 {f1.mean():.4f} | train acc {train_acc:.4f}')
    return rows


def print_table(rows):
    print()
    print('=' * 78)
    print('Label budget - test accuracy of the same model')
    print('=' * 78)
    header = (f'{"dataset":<10}{"labels":>8}{"of graph":>10}{"acc":>9}{"+-":>7}'
              f'{"f1-macro":>10}{"train acc":>11}{"delta":>8}')
    print(header)
    print('-' * len(header))

    baseline = {}
    for row in rows:
        base = baseline.setdefault(row['dataset'], row['accuracy'])
        print(f'{row["dataset"]:<10}{row["labels"]:>8}{row["label_ratio"]:>10.1%}'
              f'{row["accuracy"]:>9.4f}{row["accuracy_std"]:>7.4f}'
              f'{row["f1_macro"]:>10.4f}{row["train_acc"]:>11.4f}'
              f'{(row["accuracy"] - base) * 100:>+7.2f}')

    print()
    print('delta is measured in percentage points against the smallest budget of the dataset.')


def plot_budget(rows, path):
    """one panel per figure: every dataset is a line, the error bar is the seed spread.

    The x axis is the multiplier of the dataset's own labelled set, not the raw
    label count: 140 cora labels and 140 citeseer labels are not the same
    experiment, and putting 60 / 120 / 140 / 240 ... on one shared axis would
    interleave the three curves into noise.
    """
    datasets = []
    for row in rows:
        if row['dataset'] not in datasets:
            datasets.append(row['dataset'])

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for name in datasets:
        series = [row for row in rows if row['dataset'] == name]
        base = series[0]['labels']
        steps = [row['labels'] / base for row in series]
        accuracy = [row['accuracy'] for row in series]
        error = [row['accuracy_std'] for row in series]
        ax.errorbar(steps, accuracy, yerr=error, marker='o', markersize=5,
                    linewidth=1.8, capsize=3,
                    label='{} ({} to {} labels)'.format(name, int(base), int(series[-1]['labels'])))
        # the first point of a curve IS the split the project uses for that
        # dataset, so it carries the message ("this is where the 0.81 / 0.68
        # comes from") and the last one is labelled as the ceiling
        ax.annotate('{:.3f}'.format(accuracy[0]), xy=(steps[0], accuracy[0]),
                    xytext=(-7, 0), textcoords='offset points', ha='right',
                    va='center', fontsize=8)
        ax.annotate('{:.3f}'.format(accuracy[-1]), xy=(steps[-1], accuracy[-1]),
                    xytext=(8, 0), textcoords='offset points', ha='left',
                    va='center', fontsize=8)

    ax.set_xscale('log', base=2)
    ticks = sorted({row['labels'] / [r['labels'] for r in rows if r['dataset'] == row['dataset']][0]
                    for row in rows})
    ax.set_xticks(ticks)
    ax.set_xticklabels(['{}x'.format(int(step)) for step in ticks])
    ax.get_xaxis().set_major_formatter(ScalarFormatter())
    ax.set_xlim(0.8, 10.5)
    ax.set_xlabel('training labels, as a multiple of the labelled set each dataset ships with')
    ax.set_ylabel('test accuracy')
    ax.set_title('Same model, same test split, more labels')
    ax.grid(alpha=0.3, which='both')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('  saved {}'.format(os.path.basename(path)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='how far the label split limits the GCN accuracy')
    parser.add_argument('--datasets', nargs='*', default=['cora'], choices=list(DATASETS),
                        help=f'datasets to study (default: cora)')
    parser.add_argument('--budgets', nargs='*', type=int, default=None,
                        help='explicit label counts; default: 1x / 2x / 4x / 8x the labelled '
                             'set each dataset ships with (140 / 120 / 60)')
    parser.add_argument('--seeds', nargs='*', type=int, default=[SEED, 3],
                        help=f'seeds per budget (default: {SEED} 3)')
    parser.add_argument('--epochs', type=int, default=200, help='epochs per run (default: 200)')
    parser.add_argument('--out-folder', default=RESULT_FOLDER,
                        help='folder for the csv')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass

    if args.budgets is not None and sorted(args.budgets) != list(args.budgets):
        print(f'budgets must be increasing, got {args.budgets}')
        return 1

    device = resolve_device('auto')
    print(f'project root : {PROJECT_ROOT}')
    print(f'device       : {device}')
    print(f'budgets      : {args.budgets or "1x/2x/4x/8x of the shipped split"} | '
          f'seeds {args.seeds} | epochs {args.epochs}')

    start_time = time.time()
    rows = []
    for name in args.datasets:
        rows.extend(study(name, args.budgets, args.seeds, args.epochs, device))

    if not rows:
        print('nothing was run')
        return 1

    print_table(rows)
    print(f'\ntotal wall time: {(time.time() - start_time) / 60:.1f} min')

    folder = os.path.abspath(args.out_folder)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, 'label_budget.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['dataset', 'labels', 'seeds', 'label_ratio',
                                               'accuracy', 'accuracy_std', 'f1_macro', 'train_acc'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'csv written: {os.path.normpath(path)}')

    figure_folder = os.path.join(folder, 'figures')
    os.makedirs(figure_folder, exist_ok=True)
    plot_budget(rows, os.path.join(figure_folder, 'label_budget.png'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
