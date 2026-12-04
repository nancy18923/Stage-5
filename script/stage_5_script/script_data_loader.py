"""
dataset inspection for stage 5 (graph embedding + node classification)

Loads each citation network through Dataset_Loader_Node_Classification and prints
what the graph actually contains, so the numbers quoted in the report can be
copied from here instead of being guessed:

  - node / feature / class counts and the class distribution
  - raw link lines, dropped self loops, directed -> undirected edge count
  - isolated nodes and the degree distribution
  - the normalized adjacency (nnz, value range, symmetry, nan)
  - the train / val / test split (size, class coverage, overlap)

A class that is missing from the train split can never be predicted, and a split
range that runs past the last node would silently wrap, so both are reported as
FAIL instead of being printed as a warning nobody reads.

usage (run from anywhere, the project root is located automatically):
    python script/stage_5_script/script_data_loader.py
    python script/stage_5_script/script_data_loader.py --datasets cora
    python script/stage_5_script/script_data_loader.py --json result/stage_5_result/dataset_stats.json
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import sys
import os
import json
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

DATA_FOLDER = os.path.join(PROJECT_ROOT, 'data', 'stage_5_data')
DATASETS = ('cora', 'citeseer', 'pubmed')


def wrapped(label, tokens, width=78, indent=24):
    """print `label` plus as many tokens per line as fit, continuation lines aligned"""
    lines, current = [], ''
    for token in tokens:
        candidate = f'{current}  {token}' if current else token
        if current and len(candidate) + indent > width:
            lines.append(current)
            current = token
        else:
            current = candidate
    lines.append(current)
    print(f'{label:<{indent}}{lines[0]}')
    for extra in lines[1:]:
        print(f'{"":<{indent}}{extra}')


def load_dataset(name):
    # Dataset_Loader.__init__ takes (seed, dName, dDescription): the first
    # positional argument is the seed, so the dataset name has to be a keyword
    loader = Dataset_Loader(seed=0, dName=name, dDescription='')
    loader.dataset_source_folder_path = os.path.join(DATA_FOLDER, name)
    loader.load()
    return loader


def split_report(name, idx, labels, classes, num_nodes):
    """class coverage of one split, plus the two checks that actually matter"""
    idx = idx.numpy()
    counts = np.bincount(labels[idx], minlength=len(classes))
    covered = [c for c, n in zip(classes, counts) if n > 0]
    missing = [c for c, n in zip(classes, counts) if n == 0]
    return {
        'split': name,
        'size': int(len(idx)),
        'index_min': int(idx.min()),
        'index_max': int(idx.max()),
        'in_range': bool(idx.max() < num_nodes),
        'classes_covered': len(covered),
        'classes_missing': missing,
        'per_class_counts': {c: int(n) for c, n in zip(classes, counts)},
    }


def inspect(name):
    print()
    print('=' * 78)
    print(f'### dataset: {name}')
    print('=' * 78)

    loader = load_dataset(name)
    stats = loader.stats
    data = loader.data['graph']
    labels = data['y'].numpy()
    classes = data['classes']
    num_nodes = stats['num_nodes']

    print(f'{"folder":<24}{os.path.join("data", "stage_5_data", name)}')
    print(f'{"nodes":<24}{num_nodes}')
    print(f'{"features":<24}{stats["num_features"]}'
          f'   (non-zero ratio {stats["feature_nonzero_ratio"]:.3f})')
    print(f'{"classes":<24}{stats["num_classes"]}')
    wrapped('class distribution', [f'{c}:{stats["class_counts"][c]}' for c in classes])

    print(f'{"link lines":<24}{stats["raw_edges"]}')
    print(f'{"self loops dropped":<24}{stats["self_loops_dropped"]}')
    print(f'{"duplicate lines":<24}{stats["duplicate_directed_edges"]}')
    print(f'{"edges (undirected)":<24}{stats["undirected_edges"]}'
          f'   ({stats["unique_directed_edges"]} directed lines before symmetrizing)')
    print(f'{"isolated nodes":<24}{stats["isolated_nodes"]}')
    print(f'{"degree":<24}min {stats["degree_min"]}   median {stats["degree_median"]:g}'
          f'   mean {stats["degree_mean"]:.2f}   max {stats["degree_max"]}')

    print(f'{"normalized adjacency":<24}{stats["adj_nnz"]} non-zeros   '
          f'values [{stats["adj_min_value"]:.4f}, {stats["adj_max_value"]:.4f}]   '
          f'symmetric {"yes" if stats["adj_symmetric"] else "NO"}   '
          f'nan {"yes" if stats["adj_has_nan"] else "no"}')

    x, a = data['X'], data['utility']['A']
    print(f'{"tensors":<24}X {tuple(x.shape)} {x.dtype}   '
          f'y {tuple(labels.shape)} {data["y"].dtype}   '
          f'A sparse {tuple(a.shape)} nnz {a._nnz()}')

    splits = []
    for split_name in ('train', 'val', 'test'):
        info = split_report(split_name, data_index(loader, split_name), labels, classes, num_nodes)
        splits.append(info)
        flag = '' if info['classes_covered'] == len(classes) else '   <-- FAIL'
        print(f'{split_name:<9} n={info["size"]:<6} idx {info["index_min"]}..{info["index_max"]}'
              f'   classes {info["classes_covered"]}/{len(classes)}{flag}')
        wrapped('  per class', [f'{c}:{n}' for c, n in info['per_class_counts'].items()])

    train_idx = set(data_index(loader, 'train').numpy().tolist())
    val_idx = set(data_index(loader, 'val').numpy().tolist())
    test_idx = set(data_index(loader, 'test').numpy().tolist())
    overlaps = {
        'train/val': len(train_idx & val_idx),
        'train/test': len(train_idx & test_idx),
        'val/test': len(val_idx & test_idx),
    }
    overlap_text = '  '.join(f'{k}:{v}' for k, v in overlaps.items())
    uncovered = sum(len(s['classes_missing']) for s in splits)
    checks = [
        ('splits inside range', all(s['in_range'] for s in splits)),
        ('train covers all classes', splits[0]['classes_covered'] == len(classes)),
        ('splits disjoint', all(v == 0 for v in overlaps.values())),
        ('adjacency has no nan', not stats['adj_has_nan']),
    ]
    print(f'{"split overlap":<24}{overlap_text}')
    for label, ok in checks:
        print(f'{"check: " + label:<32}{"ok" if ok else "FAIL"}')
    if uncovered:
        print('   missing classes per split: '
              + '; '.join(f'{s["split"]}={s["classes_missing"]}' for s in splits if s['classes_missing']))

    return {'stats': stats, 'splits': splits, 'split_overlap': overlaps,
            'checks': {label: ok for label, ok in checks}}


def data_index(loader, split_name):
    """the split tensors live under train_test_val, keyed idx_train / idx_val / idx_test"""
    return loader.data['train_test_val'][f'idx_{split_name}']


def summary_lines(rows):
    lines = [f'{"dataset":<10}{"nodes":>8}{"feats":>8}{"cls":>5}{"edges(u)":>10}'
             f'{"isol.":>7}{"deg(mean)":>11}{"train/val/test":>18}{"train cov":>11}']
    lines.append('-' * len(lines[0]))
    for name, result in rows:
        stats = result['stats']
        splits = {s['split']: s for s in result['splits']}
        split_text = (f'{splits["train"]["size"]}/'
                      f'{splits["val"]["size"]}/{splits["test"]["size"]}')
        cov = f'{splits["train"]["classes_covered"]}/{stats["num_classes"]}'
        lines.append(f'{name:<10}{stats["num_nodes"]:>8}{stats["num_features"]:>8}'
                     f'{stats["num_classes"]:>5}{stats["undirected_edges"]:>10}'
                     f'{stats["isolated_nodes"]:>7}{stats["degree_mean"]:>11.2f}'
                     f'{split_text:>18}{cov:>11}')
    return lines


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Stage 5 graph dataset inspection')
    parser.add_argument('--datasets', nargs='*', default=list(DATASETS), choices=list(DATASETS),
                        help=f'datasets to inspect (default: all of {DATASETS})')
    parser.add_argument('--json', type=str, default=None,
                        help='also write every number to this json file')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass

    torch.manual_seed(0)
    print(f'project root : {PROJECT_ROOT}')
    print(f'data folder  : {os.path.normpath(DATA_FOLDER)}')
    print(f'datasets     : {", ".join(args.datasets)}')

    rows = [(name, inspect(name)) for name in args.datasets]

    print()
    print('=' * 78)
    print('Summary')
    print('=' * 78)
    lines = summary_lines(rows)
    for line in lines:
        print(line)

    failed = [label for _, result in rows for label, ok in result['checks'].items() if not ok]
    print()
    print('all checks passed' if not failed else f'{len(failed)} check(s) failed: {sorted(set(failed))}')

    if args.json:
        json_path = args.json if os.path.isabs(args.json) else os.path.join(PROJECT_ROOT, args.json)
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({name: result for name, result in rows}, f, indent=2)
        print(f'json written to {os.path.normpath(json_path)}')

    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
