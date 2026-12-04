"""
Single factor ablation of the Stage 5 GCN experiments

Every configuration changes exactly one attribute of the baseline, so the table
answers "which choice actually helps" instead of "which combination happens to
score well": the width and depth of the network, the dropout, the bias term, the
feature normalization, and three optimisation knobs. The result is report
section 3.7.

The method object is configured per run, Method_GCN.py is never edited during the
sweep, and every run goes through the same Setting / Result / Evaluate objects as
script_gcn.py -- so the ablation curves are saved as normal result files:
    result/stage_5_result/ABL_gcn_cora_hidden32
and can be plotted with:
    script_plot_curves.py --prefix ABL_gcn --no-combined

The default is cora only: it is the fastest of the three graphs, and 15
configurations x 200 epochs on pubmed would take the better part of an hour.

usage (run from anywhere, the project root is located automatically):
    python script/stage_5_script/script_ablation.py
    python script/stage_5_script/script_ablation.py --datasets cora citeseer
    python script/stage_5_script/script_ablation.py --configs baseline,hidden8,layers1
    python script/stage_5_script/script_ablation.py --seeds 2 3 4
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

# a separate prefix keeps the sweep apart from the main runs (gcn_*) and lets
# script_plot_curves.py pick it up with --prefix ABL_gcn
RESULT_PREFIX = 'ABL_gcn'
SEED = 2
DATASETS = ('cora', 'citeseer', 'pubmed')

# (name, method overrides). The baseline row is the configuration of
# script_gcn.py, so every other row differs from it by exactly one attribute.
CONFIGS = [
    # the sweep needs a stable reference point: with row-normalized features a
    # single-layer model and the low-lr / high-wd settings collapse to ~0.41,
    # which would swamp every other row of the table. So the baseline here keeps
    # the raw bag-of-words rows; the paper's row-normalization is measured by the
    # 'norm_feat' row below, and script_gcn.py runs the paper setting separately.
    ('baseline', {'normalize_features': False}),

    # ---- capacity ----
    ('hidden8', {'hidden_dim': 8}),
    ('hidden32', {'hidden_dim': 32}),
    ('hidden64', {'hidden_dim': 64}),
    ('layers1', {'num_layers': 1}),
    ('layers3', {'num_layers': 3}),

    # ---- regularisation ----
    ('dropout0', {'dropout': 0.0}),
    ('dropout0.8', {'dropout': 0.8}),
    # the paper has no bias term; on 140 labelled nodes it can only add capacity
    ('no_bias', {'use_bias': False}),
    # the paper penalises the first layer only (sec 5.2); this row penalises the
    # second layer too, which is the layer that memorises the training nodes
    ('l2_all_layers', {'l2_first_layer_only': False}),

    # ---- input representation ----
    # the GCN paper row-normalizes the features (sec 5.2); on these already
    # binary bag-of-words rows it costs a little, and it also destabilises the
    # single-layer / low-lr settings, so it is kept as its own row here
    ('norm_feat', {'normalize_features': True}),

    # ---- optimisation ----
    ('lr0.001', {'learning_rate': 0.001}),
    ('lr0.05', {'learning_rate': 0.05}),
    ('wd0', {'weight_decay': 0.0}),
    ('wd0.005', {'weight_decay': 0.005}),
    ('sgd', {'optimizer_name': 'sgd'}),
]

CSV_FIELDS = ['dataset', 'config', 'overrides', 'seeds', 'epochs',
              'accuracy', 'accuracy_std', 'f1', 'f1_std', 'f1_macro',
              'best_epoch', 'seconds']


def reset_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Cached_Loader(object):
    """the whole sweep runs on the same graph, so it is parsed once"""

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


def run_one(dataset, config_name, overrides, seed, epochs, cached, device, result_folder,
            multi_seed=False):
    """one (dataset, configuration, seed) run, through the normal template chain"""
    reset_seed(seed)

    method_obj = Method_GCN(f'gcn-{dataset}-{config_name}', '')
    # the overrides are applied to the instance, so the class file stays untouched
    for key, value in overrides.items():
        if not hasattr(Method_GCN, key):
            raise AttributeError(f'Method_GCN has no attribute "{key}", '
                                 f'check the CONFIGS table')
        setattr(method_obj, key, value)
    method_obj.max_epoch = epochs
    method_obj.log_every = 0      # 15 configs x 200 epochs of progress lines is noise
    method_obj.device = device
    # same rule as script_gcn.py: on the fixed index split the validation block is
    # not drawn like the test block, so the sweep selects on val accuracy and runs
    # the full schedule instead of stopping on the validation loss
    method_obj.monitor = 'val_acc'
    method_obj.early_stopping = False

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = result_folder
    result_obj.result_destination_file_name = RESULT_PREFIX

    evaluate_obj = Evaluate_Metrics('metrics', '')
    # the per class table is printed by every evaluate() call; 15 configurations
    # would repeat the same header 15 times
    evaluate_obj.verbose = False

    setting_obj = Setting_Train_Test('train test', '')
    setting_obj.prepare(cached, method_obj, result_obj, evaluate_obj)
    # a single seed keeps the readable tag ABL_gcn_cora_hidden8; several seeds get
    # the seed appended so that the runs do not overwrite each other
    tag = f'{dataset}_{config_name}' + (f'_s{seed}' if multi_seed else '')
    setting_obj.result_tag = tag
    setting_obj.verbose = False

    metrics = setting_obj.load_run_save_evaluate()
    return {
        'dataset': dataset,
        'config': config_name,
        'seed': seed,
        'result_tag': tag,
        'accuracy': float(metrics['accuracy']),
        'f1': float(metrics['f1']),
        'f1_macro': float(metrics['f1_macro']),
        'best_epoch': int(method_obj.best_epoch),
        'seconds': float(getattr(method_obj, 'method_running_time', 0.0)),
    }


def aggregate(runs, epochs):
    """collapse the seeds of one configuration into mean +- std"""
    groups = {}
    for row in runs:
        groups.setdefault((row['dataset'], row['config']), []).append(row)

    rows = []
    for (dataset, config_name), group in groups.items():
        acc = np.array([row['accuracy'] for row in group], dtype=float)
        f1 = np.array([row['f1'] for row in group], dtype=float)
        overrides = dict(CONFIGS)[config_name]
        rows.append({
            'dataset': dataset,
            'config': config_name,
            'overrides': ', '.join(f'{k}={v}' for k, v in overrides.items()) or '(baseline)',
            'seeds': len(group),
            'epochs': epochs,
            'accuracy': round(float(acc.mean()), 4),
            'accuracy_std': round(float(acc.std(ddof=0)), 4),
            'f1': round(float(f1.mean()), 4),
            'f1_std': round(float(f1.std(ddof=0)), 4),
            'f1_macro': round(float(np.mean([row['f1_macro'] for row in group])), 4),
            'best_epoch': round(float(np.mean([row['best_epoch'] for row in group])), 1),
            'seconds': round(float(np.mean([row['seconds'] for row in group])), 1),
        })
    return rows


def print_table(rows, dataset, epochs):
    print()
    print('=' * 78)
    print(f'Ablation result - {dataset} | {epochs} epochs | test split')
    print('=' * 78)

    baseline = next((row['accuracy'] for row in rows if row['config'] == 'baseline'), None)
    header = (f'{"config":<14}{"acc":>8}{"+-":>7}{"delta":>8}{"f1":>8}'
              f'{"f1-mac":>8}{"ep":>6}{"time":>8}')
    print(header)
    print('-' * len(header))
    for row in rows:
        delta = '-'
        if baseline is not None:
            # percentage points: "+1.23" reads better than "+0.0123" in a table
            delta = f'{(row["accuracy"] - baseline) * 100:+.2f}'
        print(f'{row["config"]:<14}{row["accuracy"]:>8.4f}{row["accuracy_std"]:>7.4f}'
              f'{delta:>8}{row["f1"]:>8.4f}{row["f1_macro"]:>8.4f}'
              f'{row["best_epoch"]:>6.0f}{row["seconds"]:>7.0f}s')


def write_csv(rows, path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        # extrasaction='ignore': a failed run carries an extra 'note' field that is
        # not part of the table, it only shows up in the console log
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'csv written: {os.path.basename(path)}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='single factor ablation of the Stage 5 GCN')
    parser.add_argument('--datasets', nargs='*', default=['cora'], choices=list(DATASETS),
                        help=f'datasets to sweep (default: cora, choices: {DATASETS})')
    parser.add_argument('--seeds', nargs='*', type=int, default=[SEED],
                        help=f'random seeds per configuration (default: {SEED})')
    parser.add_argument('--epochs', type=int, default=200,
                        help='epochs per configuration, keep it equal to script_gcn.py '
                             'otherwise the baseline row does not match the main table '
                             '(default: 200)')
    parser.add_argument('--configs', default=None,
                        help='comma separated configuration names, empty means all of them')
    parser.add_argument('--out-folder', default=RESULT_FOLDER,
                        help='folder for the result files and the csv')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass

    if len(set(args.seeds)) != len(args.seeds):
        print(f'duplicate seeds {args.seeds}, every seed must appear once')
        return 1

    only = [name.strip() for name in args.configs.split(',')] if args.configs else None
    configs = CONFIGS
    if only:
        known = dict(CONFIGS)
        unknown = [name for name in only if name not in known]
        if unknown:
            print(f'unknown configuration(s) {unknown}, choose from {list(known)}')
            return 1
        configs = [(name, known[name]) for name in only]
        # a delta column without its reference row would be meaningless
        if not any(name == 'baseline' for name, _ in configs):
            print('note: no baseline row selected, the delta column stays empty')

    # every row is applied on top of the baseline, not on top of the class
    # defaults. Without this, a row that only overrides one knob silently runs
    # the rest of its settings at Method_GCN's defaults -- which is how a
    # single-layer run ended up on row-normalized features and collapsed to 0.41
    base = dict(CONFIGS)['baseline']
    configs = [(name, {**base, **overrides}) for name, overrides in configs]

    result_folder = os.path.abspath(args.out_folder)
    result_folder = result_folder if result_folder.endswith(os.sep) else result_folder + os.sep
    os.makedirs(result_folder, exist_ok=True)

    device = resolve_device('auto')
    print(f'project root : {PROJECT_ROOT}')
    print(f'device       : {device}')
    print(f'result folder: {os.path.normpath(result_folder)}')
    print(f'configs      : {len(configs)} | seeds {args.seeds} | epochs {args.epochs}')

    start_time = time.time()
    all_rows = []

    for dataset_index, dataset in enumerate(args.datasets, start=1):
        print()
        print('=' * 78)
        print(f'### [{dataset_index}/{len(args.datasets)}] ablation on {dataset}')
        print('=' * 78)

        cached = build_loader(dataset)
        runs, failures = [], []
        dataset_start = time.time()

        for index, (config_name, overrides) in enumerate(configs, start=1):
            print()
            print(f'--- [{index}/{len(configs)}] {dataset} / {config_name} ---')
            for seed in args.seeds:
                try:
                    row = run_one(dataset, config_name, overrides, seed,
                                  args.epochs, cached, device, result_folder,
                                  multi_seed=len(args.seeds) > 1)
                except Exception as error:   # a broken config must not kill the sweep
                    print(f'  FAILED (seed {seed}): {type(error).__name__}: {error}')
                    failures.append({'dataset': dataset, 'config': config_name,
                                     'overrides': ', '.join(f'{k}={v}' for k, v in overrides.items()),
                                     'note': f'{type(error).__name__}: {error}'})
                    continue
                runs.append(row)
                print(f'  seed {seed}: acc {row["accuracy"]:.4f} | f1 {row["f1"]:.4f} | '
                      f'best ep {row["best_epoch"]} | {row["seconds"]:.0f}s')

        rows = aggregate(runs, args.epochs)
        # keep the CONFIGS order instead of the dict order of the aggregation
        order = {name: position for position, (name, _) in enumerate(configs)}
        rows.sort(key=lambda row: order[row['config']])

        print_table(rows, dataset, args.epochs)
        print(f'{dataset} sweep finished in {(time.time() - dataset_start) / 60:.1f} min')
        all_rows.extend(rows)
        all_rows.extend(failures)

    if not all_rows:
        print('nothing was run')
        return 1

    write_csv(all_rows, os.path.join(result_folder, 'ablation_gcn.csv'))

    print()
    print(f'total wall time: {(time.time() - start_time) / 60:.1f} min')
    print(f'result files and csv are in {result_folder}')
    print('plot the sweep curves with: '
          f'script_plot_curves.py --prefix {RESULT_PREFIX} --no-combined')
    return 0


if __name__ == '__main__':
    sys.exit(main())
