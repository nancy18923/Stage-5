"""
Stage 5 driver: train and test the two layer GCN on cora, citeseer and pubmed

One run of this script covers 5-3 and 5-4 of the project description: it trains
the model on every dataset listed in --datasets, evaluates on the test split and
writes both the per experiment result files and one summary table, so the
learning curves and the comparison table of the report come from a single
command.

Every run goes through the same Setting / Result / Evaluate objects as the other
stages, so a result file is a normal pickle:
  result/stage_5_result/gcn_cora
  result/stage_5_result/gcn_citeseer
  result/stage_5_result/gcn_pubmed

The test split holds 1000 nodes while only 60-140 are labelled for training, so
a single seed is not a number worth quoting. --seeds runs the same configuration
several times and the summary is then reported as mean +- standard deviation:
  python script/stage_5_script/script_gcn.py --seeds 2 3 4
(the files are then named gcn_cora_s2, gcn_cora_s3, ... so nothing is lost)

usage (run from anywhere, the project root is located automatically):
    python script/stage_5_script/script_gcn.py
    python script/stage_5_script/script_gcn.py --datasets cora
    python script/stage_5_script/script_gcn.py --epochs 300 --hidden 32
    python script/stage_5_script/script_gcn.py --seeds 2 3 4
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
from local_code.stage_5_code.Setting_Train_Test import Setting_Train_Test
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Evaluate_Metrics import Evaluate_Metrics

DATA_FOLDER = os.path.join(PROJECT_ROOT, 'data', 'stage_5_data')
RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_5_result') + os.sep
# every file of this family is <prefix>_<tag>, e.g. gcn_cora
RESULT_PREFIX = 'gcn'
SEED = 2
DATASETS = ('cora', 'citeseer', 'pubmed')

CSV_FIELDS = ['dataset', 'seed', 'result_tag', 'nodes', 'features', 'classes', 'edges',
              'train', 'val', 'test', 'epochs', 'hidden', 'layers', 'dropout', 'bias',
              'normalize_features', 'l2_first_layer_only', 'lr', 'weight_decay', 'optimizer',
              'accuracy', 'precision', 'recall', 'f1', 'f1_macro',
              'best_epoch', 'best_val_acc', 'best_test_acc', 'seconds']


def reset_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Cached_Loader(object):
    """Setting_Train_Test calls dataset.load() once per run, and --seeds runs the
    same dataset several times. Parsing pubmed takes about six seconds and the
    matrices are identical every time, so the loader is built once and handed
    back. Anything not defined here falls through to the real loader, so
    dataset_name / classes / stats keep working unchanged.
    """

    def __init__(self, loader):
        self._loader = loader

    def load(self):
        if self._loader.data is None:
            raise RuntimeError('the dataset has not been loaded yet')
        return self._loader.data

    def __getattr__(self, name):
        return getattr(self._loader, name)


def build_loader(name):
    loader = Dataset_Loader(seed=SEED, dName=name, dDescription='')
    loader.dataset_source_folder_path = os.path.join(DATA_FOLDER, name)
    loader.load()
    return Cached_Loader(loader)


def make_method(name, args, device):
    """a fresh object per run: run() resets the weights anyway, and a new instance
    keeps the hyper-parameters of one run from leaking into the next"""
    method_obj = Method_GCN(f'gcn-{name}', '')
    method_obj.hidden_dim = args.hidden
    method_obj.num_layers = args.layers
    method_obj.dropout = args.dropout
    method_obj.use_bias = not args.no_bias
    method_obj.normalize_features = args.normalize_features
    # the paper regularises the first layer only ("L2 regularization factor for
    # the first GCN layer", sec 5.2); --l2-all-layers is the naive baseline
    method_obj.l2_first_layer_only = not args.l2_all_layers
    method_obj.learning_rate = args.lr
    method_obj.weight_decay = args.weight_decay
    method_obj.optimizer_name = args.optimizer
    method_obj.max_epoch = args.epochs
    method_obj.log_every = args.log_every
    method_obj.device = device
    # the fixed index split of the course loader puts val on idx 1200..1500 while
    # test sits on 200..1200; on citeseer the two blocks do not look alike, the
    # validation loss is lowest at epoch 1 and stopping on it would return a 0.58
    # model instead of a 0.69 one. So this script keeps the original rule --
    # train for the full --epochs and keep the best validation *accuracy* --
    # while script_random_split.py follows the paper (val loss + patience 10).
    method_obj.monitor = args.monitor
    method_obj.early_stopping = args.early_stop
    return method_obj


def run_one(name, seed, args, cached, device):
    """train + test one (dataset, seed) pair and return its row of the summary"""
    reset_seed(seed)

    method_obj = make_method(name, args, device)

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = RESULT_FOLDER
    result_obj.result_destination_file_name = RESULT_PREFIX

    # multiclass and imbalanced, so the averaged numbers are weighted by support;
    # f1_macro is kept next to them for the small classes (report 3.6)
    evaluate_obj = Evaluate_Metrics('metrics', '')

    setting_obj = Setting_Train_Test('train test', '')
    setting_obj.prepare(cached, method_obj, result_obj, evaluate_obj)
    setting_obj.result_tag = result_tag_for(name, seed, args)
    setting_obj.verbose = True

    metrics = setting_obj.load_run_save_evaluate()
    history = method_obj.loss_history or {}
    test_acc = history.get('test_acc') or []

    stats = cached.stats
    splits = {key: len(value) for key, value in cached.data['train_test_val'].items()}
    return {
        'dataset': name,
        'seed': seed,
        'result_tag': setting_obj.result_tag,
        'nodes': stats['num_nodes'],
        'features': stats['num_features'],
        'classes': stats['num_classes'],
        'edges': stats['undirected_edges'],
        'train': splits['idx_train'],
        'val': splits['idx_val'],
        'test': splits['idx_test'],
        'epochs': len(test_acc),
        'hidden': method_obj.hidden_dim,
        'layers': method_obj.num_layers,
        'dropout': method_obj.dropout,
        'bias': int(bool(method_obj.use_bias)),
        'normalize_features': int(bool(method_obj.normalize_features)),
        'l2_first_layer_only': int(bool(method_obj.l2_first_layer_only)),
        'lr': method_obj.learning_rate,
        'weight_decay': method_obj.weight_decay,
        'optimizer': method_obj.optimizer_name,
        'accuracy': round(float(metrics['accuracy']), 4),
        'precision': round(float(metrics['precision']), 4),
        'recall': round(float(metrics['recall']), 4),
        'f1': round(float(metrics['f1']), 4),
        'f1_macro': round(float(metrics['f1_macro']), 4),
        'best_epoch': int(method_obj.best_epoch),
        'best_val_acc': round(float(method_obj.best_val_acc), 4),
        # the best point of the test curve is NOT the number that goes into the
        # report (that would be testing on the test split), it is printed only to
        # show how much the curve moves around its final value
        'best_test_acc': round(float(max(test_acc)), 4) if test_acc else float('nan'),
        'seconds': round(float(getattr(method_obj, 'method_running_time', 0.0)), 1),
    }


def result_tag_for(name, seed, args):
    """the first seed keeps the plain name (gcn_cora), so the curve of that run is
    still called curve_cora.png; the extra seeds get the seed in the tag so that
    the runs do not overwrite each other"""
    if args.seeds and seed == args.seeds[0]:
        return name
    return f'{name}_s{seed}'


def dataset_lines(rows):
    """the table of report section 3.1, taken from the loader statistics"""
    lines = [f'{"dataset":<10}{"nodes":>8}{"features":>10}{"classes":>9}{"edges(u)":>10}'
             f'{"train":>8}{"val":>7}{"test":>7}']
    lines.append('-' * len(lines[0]))
    seen = set()
    for row in rows:
        if row['dataset'] in seen:
            continue
        seen.add(row['dataset'])
        lines.append(f'{row["dataset"]:<10}{row["nodes"]:>8}{row["features"]:>10}'
                     f'{row["classes"]:>9}{row["edges"]:>10}'
                     f'{row["train"]:>8}{row["val"]:>7}{row["test"]:>7}')
    return lines


def run_lines(rows):
    """one line per (dataset, seed)"""
    lines = [f'{"dataset":<10}{"seed":>5}{"acc":>9}{"prec":>9}{"rec":>9}{"f1":>9}'
             f'{"f1-mac":>9}{"ep":>5}{"val acc":>9}{"time":>8}']
    lines.append('-' * len(lines[0]))
    for row in rows:
        lines.append(f'{row["dataset"]:<10}{row["seed"]:>5}{row["accuracy"]:>9.4f}'
                     f'{row["precision"]:>9.4f}{row["recall"]:>9.4f}{row["f1"]:>9.4f}'
                     f'{row["f1_macro"]:>9.4f}{row["best_epoch"]:>5}'
                     f'{row["best_val_acc"]:>9.4f}{row["seconds"]:>7.0f}s')
    return lines


def aggregate_lines(rows):
    """mean +- std over the seeds, which is the number the report should quote"""
    groups = {}
    for row in rows:
        groups.setdefault(row['dataset'], []).append(row)

    lines = [f'{"dataset":<10}{"runs":>5}{"acc (mean+-std)":>20}{"f1 (mean+-std)":>20}'
             f'{"f1-macro":>10}{"ep(avg)":>9}']
    lines.append('-' * len(lines[0]))
    for name, group in groups.items():
        acc = np.array([row['accuracy'] for row in group])
        f1 = np.array([row['f1'] for row in group])
        f1_macro = float(np.mean([row['f1_macro'] for row in group]))
        epoch = float(np.mean([row['best_epoch'] for row in group]))
        lines.append(f'{name:<10}{len(group):>5}'
                     f'{acc.mean():>13.4f} +-{acc.std(ddof=0):.4f}'
                     f'{f1.mean():>13.4f} +-{f1.std(ddof=0):.4f}'
                     f'{f1_macro:>10.4f}{epoch:>9.1f}')
    return lines


def setup_lines(args, device):
    return [
        f'epochs        : {args.epochs}',
        f'architecture  : {args.layers} layer(s), hidden {args.hidden}, '
        f'dropout {args.dropout:g}, bias {"no" if args.no_bias else "yes"}',
        f'optimisation  : {args.optimizer}, lr {args.lr:g}, weight decay {args.weight_decay:g} '
        f'({"all layers" if args.l2_all_layers else "first layer only"})',
        f'normalize X   : {"yes" if args.normalize_features else "no"}',
        f'device        : {device}',
        f'seeds         : {", ".join(str(seed) for seed in args.seeds)}',
    ]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Stage 5 GCN node classification')
    parser.add_argument('--datasets', nargs='*', default=list(DATASETS), choices=list(DATASETS),
                        help=f'datasets to run (default: all of {DATASETS})')
    parser.add_argument('--seeds', nargs='*', type=int, default=[SEED],
                        help=f'random seeds, more than one turns the summary into mean +- std '
                             f'(default: {SEED})')
    parser.add_argument('--epochs', type=int, default=200, help='epochs per run (default: 200)')
    parser.add_argument('--hidden', type=int, default=16, help='hidden units (default: 16)')
    parser.add_argument('--layers', type=int, default=2, help='number of gcn layers (default: 2)')
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout rate (default: 0.5)')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate (default: 0.01)')
    parser.add_argument('--weight-decay', type=float, default=5e-4,
                        help='L2 penalty (default: 5e-4)')
    parser.add_argument('--optimizer', default='adam', choices=['adam', 'sgd'],
                        help='optimizer (default: adam)')
    parser.add_argument('--no-bias', action='store_true', help='drop the bias term of every layer')
    parser.add_argument('--l2-all-layers', action='store_true',
                        help='penalise every weight instead of the first layer only '
                             '(off by default: the paper regularises the first layer only)')
    parser.add_argument('--normalize-features', action='store_true', default=True,
                        help='row normalize the bag-of-words features (paper default: on, '
                             'pass --no-normalize-features for the ablation baseline)')
    parser.add_argument('--no-normalize-features', dest='normalize_features',
                        action='store_false', help='disable feature row normalization')
    parser.add_argument('--monitor', default='val_acc', choices=['val_acc', 'val_loss'],
                        help='which validation quantity selects the returned weights '
                             '(default: val_acc, matches the fixed index split)')
    parser.add_argument('--early-stop', action='store_true',
                        help='stop after 10 epochs without improvement on --monitor '
                             '(off by default here, see make_method)')
    parser.add_argument('--log-every', type=int, default=20,
                        help='print the training progress every N epochs, 0 = silent (default: 20)')
    parser.add_argument('--out-folder', default=RESULT_FOLDER,
                        help='folder for the result files and the summary')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass

    if args.seeds and len(set(args.seeds)) != len(args.seeds):
        print(f'duplicate seeds {args.seeds}, every seed must appear once')
        return 1
    if args.layers < 1:
        print('--layers must be at least 1')
        return 1

    global RESULT_FOLDER
    RESULT_FOLDER = os.path.abspath(args.out_folder)
    RESULT_FOLDER = RESULT_FOLDER if RESULT_FOLDER.endswith(os.sep) else RESULT_FOLDER + os.sep
    os.makedirs(RESULT_FOLDER, exist_ok=True)

    device = resolve_device('auto')
    print(f'project root : {PROJECT_ROOT}')
    for line in setup_lines(args, device):
        print(line)
    print(f'result folder: {os.path.normpath(RESULT_FOLDER)}')

    start_time = time.time()
    rows = []
    for index, name in enumerate(args.datasets, start=1):
        print()
        print('=' * 78)
        print(f'### [{index}/{len(args.datasets)}] {name}')
        print('=' * 78)
        # load once per dataset, reuse it for every seed
        cached = build_loader(name)
        for seed in args.seeds:
            print()
            print(f'--- {name} | seed {seed} ---')
            rows.append(run_one(name, seed, args, cached, device))

    elapsed = time.time() - start_time

    lines = []
    lines += ['', '=' * 78, 'Dataset overview (report 3.1)', '=' * 78]
    lines += dataset_lines(rows)
    lines += ['', '=' * 78, 'GCN on every dataset (test split)', '=' * 78]
    lines += run_lines(rows)
    if len(args.seeds) > 1:
        lines += ['', '=' * 78, f'Aggregated over {len(args.seeds)} seeds', '=' * 78]
        lines += aggregate_lines(rows)
    lines += ['', '=' * 78, 'Configuration', '=' * 78]
    lines += setup_lines(args, device)
    lines += [f'total wall time: {elapsed / 60:.1f} min']

    print()
    for line in lines:
        print(line)

    summary_path = os.path.join(RESULT_FOLDER, 'summary_gcn.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\nsummary written to {os.path.normpath(summary_path)}')

    csv_path = os.path.join(RESULT_FOLDER, 'summary_gcn.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'csv written to {os.path.normpath(csv_path)}')

    print('plot the curves with: python script/stage_5_script/script_plot_curves.py')
    return 0


if __name__ == '__main__':
    sys.exit(main())
