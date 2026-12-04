"""
Print the content of the Stage 5 result files, without retraining anything

Result_Saver writes '<folder><prefix>_<tag>' and Result_Loader reads it back, so
one dump per experiment is enough to rebuild every table the report needs:
the metric dict, the per class table, the confusion matrix, the dataset
statistics and the per epoch learning curve.

usage (run from anywhere, the project root is located automatically):
    python script/stage_5_script/script_load_result.py
    python script/stage_5_script/script_load_result.py --prefix ABL_gcn
    python script/stage_5_script/script_load_result.py cora --every 20
    python script/stage_5_script/script_load_result.py --no-history --no-confusion
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import sys
import os
import math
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

from local_code.stage_5_code.Result_Loader import Result_Loader

RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_5_result') + os.sep

# Result_Saver joins prefix and tag with an underscore and the tags contain
# underscores themselves (cora_hidden8), so the prefix cannot be recovered from a
# file name: it has to be known up front.
KNOWN_PREFIXES = ('gcn', 'ABL_gcn')

# printed in this order, whatever order the method happened to append them in
HISTORY_KEYS = ('train_loss', 'val_loss', 'train_acc', 'val_acc', 'test_acc')
STATS_KEYS = ('num_nodes', 'num_features', 'num_classes', 'undirected_edges',
              'self_loops_dropped', 'isolated_nodes', 'degree_mean', 'degree_max')
WIDTH = 78


def with_sep(path):
    """Result_Saver / Result_Loader concatenate strings, a trailing separator is required"""
    return path if path.endswith(os.sep) else path + os.sep


def list_result_tags(folder, prefix):
    """recover the tag of every '<prefix>_<tag>' file in the folder"""
    if not os.path.isdir(folder):
        return []
    tags = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or not name.startswith(prefix + '_'):
            continue
        if name.endswith(('.csv', '.txt', '.json', '.png', '.pt')):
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


def format_number(value, digits=4):
    """a metric may be a numpy float, an int, or missing"""
    if value is None:
        return '-'
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return '-'
    return f'{number:.{digits}f}'


def print_header(title):
    print()
    print('=' * WIDTH)
    print(title)
    print('=' * WIDTH)


def print_metrics(data):
    metrics = data.get('metrics')
    if not isinstance(metrics, dict) or not metrics:
        print('  metrics   : (not saved)')
        return
    parts = []
    for name in ('accuracy', 'precision', 'recall', 'f1', 'f1_macro', 'average'):
        if name not in metrics:
            continue
        value = metrics[name] if name == 'average' else format_number(metrics[name])
        parts.append(f'{name} {value}')
    print(f'  metrics   : {" | ".join(parts)}')

    best_epoch, best_val = data.get('best_epoch'), data.get('best_val_acc')
    if best_epoch:
        print(f'  prediction: weights of epoch {best_epoch} '
              f'(best val acc {format_number(best_val)})')


def print_per_class(metrics):
    per_class = metrics.get('per_class')
    if not per_class:
        return
    width = max(len(name) for name in per_class)
    print()
    print(f'  {"class":<{width}}  {"P":>7}{"R":>8}{"F1":>8}{"n":>7}')
    for name, row in per_class.items():
        print(f'  {name:<{width}}  {format_number(row["precision"]):>7}'
              f'{format_number(row["recall"]):>8}{format_number(row["f1"]):>8}'
              f'{row["support"]:>7}')


def print_confusion(metrics):
    """the matrix is quoted in the report as "which classes get confused"; a raw
    list of 7x7 numbers is unreadable, so the diagonal rate is printed as well"""
    matrix = metrics.get('confusion_matrix')
    classes = metrics.get('classes') or []
    if not matrix:
        return
    print()
    print('  confusion matrix (rows = true, columns = predicted)')
    header = '  ' + f'{"":<{max(len(c) for c in classes) if classes else 6}}' + \
             ''.join(f'{index:>6}' for index in range(len(matrix)))
    print(header)
    for index, row in enumerate(matrix):
        name = classes[index] if index < len(classes) else str(index)
        print(f'  {name:<{max(len(c) for c in classes) if classes else 6}}'
              + ''.join(f'{value:>6}' for value in row)
              + f'   acc {row[index] / max(sum(row), 1):.3f}')


def print_stats(data):
    stats = data.get('dataset_stats')
    if not isinstance(stats, dict):
        return
    parts = [f'{key} {stats[key]:g}' if isinstance(stats[key], float) else f'{key} {stats[key]}'
             for key in STATS_KEYS if key in stats]
    print(f'  graph     : {" | ".join(parts)}')


def print_history(history, column_width=11, every=1):
    keys = [key for key in HISTORY_KEYS if history.get(key)]
    if not keys:
        print('  (no loss_history in this result file)')
        return

    num_epochs = max(len(history[key]) for key in keys)
    header = f'{"epoch":>6}' + ''.join(f'{key:>{column_width}}' for key in keys)
    print(f'  {header}')
    print('  ' + '-' * (len(header) - 2))

    # the last epoch is always printed: it is where the curves end
    shown = [epoch for epoch in range(num_epochs) if (epoch + 1) % every == 0]
    if num_epochs - 1 not in shown:
        shown.append(num_epochs - 1)
    for epoch in shown:
        cells = []
        for key in keys:
            values = history[key]
            cells.append(f'{format_number(values[epoch]):>{column_width}}' if epoch < len(values)
                         else f'{"-":>{column_width}}')
        print(f'  {epoch + 1:>6}' + ''.join(cells))

    # the one line summary is what actually goes into the report table
    best = ''
    if history.get('test_acc'):
        index = int(max(range(len(history['test_acc'])), key=lambda i: history['test_acc'][i]))
        best = f' | best test acc {format_number(history["test_acc"][index])} @ep{index + 1}'
    print(f'  epochs    : {num_epochs}{best}'
          + (f' | printed every {every}' if every > 1 else ''))


def report(data, tag, path, show_curves=True, show_confusion=True, every=1):
    print_header(f'tag: {tag}')
    print(f'  file      : {os.path.normpath(path)}')
    print(f'  keys      : {", ".join(sorted(data.keys()))}')
    print_metrics(data)
    print_stats(data)

    metrics = data.get('metrics') or {}
    print_per_class(metrics)
    if show_confusion:
        print_confusion(metrics)

    history = data.get('loss_history') or data.get('history')
    if show_curves and isinstance(history, dict):
        print()
        print_history(history, every=every)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='inspect the saved Stage 5 result files')
    parser.add_argument('tags', nargs='*', default=None,
                        help='result tags to load, e.g. cora; empty means every file of the prefix')
    parser.add_argument('--prefix', default=None,
                        help=f'result file prefix, any of {KNOWN_PREFIXES}; '
                             f'empty means all of them')
    parser.add_argument('--folder', default=RESULT_FOLDER,
                        help='folder holding the result files (default: result/stage_5_result)')
    parser.add_argument('--every', type=int, default=1,
                        help='print every Nth epoch of the curve (default: 1, the last epoch is '
                             'always printed)')
    parser.add_argument('--no-history', action='store_true', help='skip the per epoch table')
    parser.add_argument('--no-confusion', action='store_true', help='skip the confusion matrix')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass

    if args.every < 1:
        print('--every must be at least 1')
        return 1

    folder = with_sep(os.path.abspath(args.folder))
    prefixes = [args.prefix] if args.prefix else list(KNOWN_PREFIXES)

    if not os.path.isdir(folder):
        print(f'folder not found: {os.path.normpath(folder)}')
        print('run script_gcn.py first, the dumps are what this script reads.')
        return 1

    loaded = 0
    missing = []
    for prefix in prefixes:
        tags = args.tags if args.tags else list_result_tags(folder, prefix)
        if not tags:
            missing.append(prefix)
            continue

        for tag in tags:
            try:
                data = load_result(folder, tag, prefix)
            except FileNotFoundError:
                print(f'  skip {prefix}_{tag}: file not found')
                continue
            if not isinstance(data, dict):
                print(f'  skip {prefix}_{tag}: the dump is not a dict')
                continue
            report(data, f'{prefix}_{tag}', os.path.join(folder, f'{prefix}_{tag}'),
                   show_curves=not args.no_history,
                   show_confusion=not args.no_confusion, every=args.every)
            loaded += 1

    if not loaded:
        print()
        print(f'no result file found in {os.path.normpath(folder)}')
        files = [name for name in sorted(os.listdir(folder))
                 if os.path.isfile(os.path.join(folder, name))]
        if files:
            print('available files:')
            for name in files[:20]:
                print(f'  {name}')
        if missing:
            print(f'(no file for prefix: {", ".join(missing)})')
        return 1

    print()
    print(f'loaded {loaded} result file(s) from {os.path.normpath(folder)}')
    print('regenerate the figures with:')
    for prefix in prefixes:
        if prefix not in missing:
            print(f'  python script/stage_5_script/script_plot_curves.py --prefix {prefix}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
