"""
Single factor ablation of the Stage 4 RNN experiments

Every configuration changes exactly one knob of the baseline, so the resulting
table answers "which choice actually helps": the recurrent cell, the direction,
the pooling, the width and depth of the network, the dropout, and a few data
level knobs (context length, vocabulary threshold).

The method classes are sub-classed on the fly (type(...)), so the configuration
lives in the dict below and Method_RNN_*.py is never edited during the sweep.
Every run goes through the same Setting / Result / Evaluate objects as
script_rnn_classification.py, so the ablation curves are saved as normal result
files and can be plotted with:
    script_plot_curves.py --prefix ABL_cls
    script_plot_curves.py --prefix ABL_gen

usage (run from anywhere, the project root is located automatically):
    python script/stage_4_script/script_ablation.py                        # both tasks, quick subset
    python script/stage_4_script/script_ablation.py classification         # one task only
    python script/stage_4_script/script_ablation.py generation --epochs 15
    python script/stage_4_script/script_ablation.py classification --subset 0     # full data
    python script/stage_4_script/script_ablation.py classification --configs baseline,cell_gru,pool_last
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import sys
import os
import time
import argparse
import csv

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

from local_code.stage_4_code.Dataset_Loader_Classification import Dataset_Loader_Classification
from local_code.stage_4_code.Dataset_Loader_Generation import Dataset_Loader_Generation
from local_code.stage_4_code.Method_RNN_Classification import Method_RNN_Classification
from local_code.stage_4_code.Method_RNN_Generation import Method_RNN_Generation
from local_code.stage_4_code.Setting_Train_Test import Setting_Train_Test
from local_code.stage_4_code.Result_Saver import Result_Saver
from local_code.stage_4_code.Evaluate_Metrics import Evaluate_Metrics

DATA_FOLDERS = {
    'classification': os.path.join(PROJECT_ROOT, 'data', 'stage_4_data', 'text_classification'),
    'generation': os.path.join(PROJECT_ROOT, 'data', 'stage_4_data', 'text_generation'),
}
RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_4_result') + os.sep

TASKS = ('classification', 'generation')
METHOD_CLASSES = {'classification': Method_RNN_Classification,
                  'generation': Method_RNN_Generation}
LOADER_CLASSES = {'classification': Dataset_Loader_Classification,
                  'generation': Dataset_Loader_Generation}

# a different prefix per task keeps the sweep apart from the main runs
# (classification_* / generation_*) and lets the plot script pick them up
RESULT_PREFIX = {'classification': 'ABL_cls', 'generation': 'ABL_gen'}

# used in the result tag, so a sweep file is named ABL_cls_imdb_baseline and not
# ABL_cls_cla_baseline: the tag otherwise repeats the abbreviation of the prefix
DATASET_NAME = {'classification': 'imdb', 'generation': 'joke'}

SEED = 2

# quick defaults. The numbers only rank the configurations against each other;
# the table that goes into the report should be re-run with --epochs <real>
# --subset 0 on the full data.
DEFAULT_EPOCHS = {'classification': 3, 'generation': 12}
DEFAULT_SUBSET = {'classification': 400,     # reviews per class
                  'generation': None}        # jokes, None = all 1622

# both tasks start to overfit after a handful of epochs, so every sweep run rolls
# back to its best checkpoint; the patience is what keeps the sweep cheap. The
# epoch column of the csv stays comparable because max_epoch is unchanged.
EARLY_STOP = {'classification': 3, 'generation': 4}

# every classification configuration monitors the SAME internal validation split,
# cut out of train by the loader. Keeping it out of loader_overrides is what makes
# the rows comparable: the split is identical for all of them.
VAL_RATIO = 0.1

# the prompt used to show what a generation configuration actually writes
GENERATION_PROMPT = 'what did the'

# (name, method overrides, loader overrides)
# the baseline row is the configuration used by the driver script, so the other
# rows differ from it by exactly one attribute
CONFIGS = {
    'classification': [
        ('baseline', {}, {}),

        # ---- the recurrent cell (report 4-5) ----
        ('cell_lstm', {'cell_type': 'lstm'}, {}),
        ('cell_gru', {'cell_type': 'gru'}, {}),
        ('bidirectional', {'bidirectional': True}, {}),

        # ---- how the sequence is summarised ----
        ('pool_last', {'pooling': 'last'}, {}),
        ('pool_max', {'pooling': 'max'}, {}),

        # ---- capacity ----
        ('embed128', {'embedding_dim': 128}, {}),
        ('hidden128', {'hidden_dim': 128}, {}),
        ('layers2', {'num_layers': 2}, {}),

        # ---- regularisation ----
        ('dropout0', {'dropout': 0.0}, {}),
        ('frozen_emb', {'freeze_embedding': True}, {}),

        # ---- data side: how much of each review the model sees ----
        # 30% of the reviews are longer than 256 tokens, so this is not cosmetic
        ('len128', {}, {'max_len': 128}),
        ('len384', {}, {'max_len': 384}),

        # ---- optimisation ----
        ('sgd', {'optimizer_name': 'sgd'}, {}),
        ('lr_dec', {'learning_rate': 1e-4}, {}),
        # log_softmax + NLLLoss is mathematically the same as CrossEntropyLoss, so
        # this row is expected to match the baseline: it is an implementation check
        ('nll', {'loss_func': 'nll'}, {}),
    ],
    'generation': [
        ('baseline', {}, {}),

        # ---- the recurrent cell (report 4-5) ----
        # no bidirectional row: a language model must not read the future tokens
        ('cell_lstm', {'cell_type': 'lstm'}, {}),
        ('cell_gru', {'cell_type': 'gru'}, {}),

        # ---- capacity ----
        ('embed32', {'embedding_dim': 32}, {}),
        ('embed128', {'embedding_dim': 128}, {}),
        ('hidden256', {'hidden_dim': 256}, {}),
        ('layers2', {'num_layers': 2}, {}),

        # ---- regularisation: 1622 jokes overfit in a handful of epochs ----
        ('dropout0', {'dropout': 0.0}, {}),
        ('dropout05', {'dropout': 0.5}, {}),

        # ---- context length: p90 of the joke length is 23 tokens ----
        ('len12', {}, {'max_len': 12}),
        ('len36', {}, {'max_len': 36}),

        # ---- optimisation ----
        ('sgd', {'optimizer_name': 'sgd'}, {}),
        ('lr_dec', {'learning_rate': 2e-4}, {}),
    ],
}

CSV_FIELDS = {
    'classification': ['config', 'overrides', 'loader_overrides', 'epochs', 'train_samples',
                       'vocab', 'max_len', 'cell', 'embedding', 'hidden', 'layers',
                       'bidirectional', 'pooling', 'dropout', 'freeze_emb', 'lr', 'optimizer',
                       'loss_func', 'accuracy', 'precision', 'recall', 'f1',
                       'best_test_acc', 'final_test_acc', 'seconds'],
    'generation': ['config', 'overrides', 'loader_overrides', 'epochs', 'windows', 'vocab',
                   'max_len', 'cell', 'embedding', 'hidden', 'layers', 'dropout', 'lr',
                   'optimizer', 'token_acc', 'val_ppl', 'best_ppl', 'best_epoch',
                   'seconds', 'sample'],
}


def reset_seed():
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class Cached_Loader(object):
    """Setting_Train_Test calls dataset.load() once per run, and the sweep runs the
    same split many times. Reading 50k text files (and re-tokenising them) for every
    configuration would dominate the runtime, so the matrix is built once and
    handed back. Anything not defined here falls through to the real loader.
    """

    def __init__(self, loader):
        self._loader = loader

    def load(self):
        if self._loader.data is None:
            raise RuntimeError('the dataset has not been loaded yet')
        return self._loader.data

    def __getattr__(self, name):
        return getattr(self._loader, name)


# a loader override changes the matrices themselves, so every distinct set of
# overrides needs its own load. Keeping the objects alive also keeps the
# vocabulary object identical across the configurations that share a group.
DATA_CACHE = {}


def build_data(task, loader_overrides, subset):
    """load the split once per (loader overrides, subset) pair and cache it"""
    key = (task, tuple(sorted(loader_overrides.items())), subset)
    if key in DATA_CACHE:
        return DATA_CACHE[key]

    loader_cls = type(f'Ablation_{task}_Loader', (LOADER_CLASSES[task],), dict(loader_overrides))
    folder = DATA_FOLDERS[task]
    print(f'  loading {task} data (subset={subset if subset else "full"}, '
          f'overrides={loader_overrides or "none"})')

    train_obj = loader_cls(f'{task}-train', '')
    train_obj.dataset_source_folder_path = folder
    train_obj.split = 'train'

    if task == 'classification':
        train_obj.max_samples_per_class = subset
        train_obj.val_ratio = VAL_RATIO
        train_obj.load()

        eval_obj = loader_cls(f'{task}-test', '')
        eval_obj.dataset_source_folder_path = folder
        eval_obj.split = 'test'
        eval_obj.max_samples_per_class = subset
        # the two splits MUST share one vocabulary, otherwise the index spaces differ
        eval_obj.vocab = train_obj.vocab
        eval_obj.load()
    else:
        train_obj.max_jokes = subset
        train_obj.load()

        # the csv has no train/test folders, so the validation part cut by the
        # loader plays the role of the test split
        eval_obj = loader_cls(f'{task}-val', '')
        eval_obj.dataset_source_folder_path = folder
        eval_obj.split = 'val'
        eval_obj.max_jokes = subset
        eval_obj.vocab = train_obj.vocab
        eval_obj.load()

    built = (Cached_Loader(train_obj), Cached_Loader(eval_obj), train_obj.vocab, train_obj)
    DATA_CACHE[key] = built
    return built


def make_method(task, config_name, overrides, epochs):
    """sub-class the method so that the overrides become class attributes"""
    base_cls = METHOD_CLASSES[task]
    attrs = dict(overrides)
    attrs['max_epoch'] = epochs
    # setdefault: a configuration is free to pick its own patience in overrides
    attrs.setdefault('early_stop_patience', EARLY_STOP[task])
    method_cls = type(f'{base_cls.__name__}_{config_name}', (base_cls,), attrs)
    return method_cls(f'{DATASET_NAME[task]}-{config_name}', '')


def run_one_config(task, config_name, overrides, loader_overrides, epochs, subset, result_folder):
    reset_seed()
    train_obj, eval_obj, vocab, raw_train = build_data(task, loader_overrides, subset)

    method_obj = make_method(task, config_name, overrides, epochs)
    # the vocabulary is a first class object built by the loader, so it has to be
    # injected before run(); _build() reads it to size the embedding table
    method_obj.vocab = vocab
    if task == 'generation':
        # the sampling window must be the one the model was trained on, and that
        # window is a loader property (Xs width), not a method property
        method_obj.max_len = raw_train.max_len
    method_obj.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = result_folder
    result_obj.result_destination_file_name = RESULT_PREFIX[task]

    evaluate_obj = Evaluate_Metrics('metrics', '')
    # two classes -> unweighted binary P/R/F1; one token per label -> keep
    # P = R = F1 = accuracy (an 4459 class weighted average is meaningless)
    evaluate_obj.average = 'binary' if task == 'classification' else 'micro'

    setting_obj = Setting_Train_Test('train test', '')
    setting_obj.prepare(train_obj, method_obj, result_obj, evaluate_obj)
    setting_obj.test_dataset = eval_obj
    setting_obj.result_tag = f'{DATASET_NAME[task]}_{config_name}'
    setting_obj.verbose = False

    metrics = setting_obj.load_run_save_evaluate()
    history = method_obj.loss_history or {}

    row = {
        'config': config_name,
        'overrides': ', '.join(f'{k}={v}' for k, v in overrides.items()) or '(baseline)',
        'loader_overrides': ', '.join(f'{k}={v}' for k, v in loader_overrides.items()) or '',
        'epochs': epochs,
        'vocab': len(vocab),
        'max_len': raw_train.max_len,
        'cell': method_obj.cell_type,
        'embedding': method_obj.embedding_dim,
        'hidden': method_obj.hidden_dim,
        'layers': method_obj.num_layers,
        'dropout': method_obj.dropout,
        'lr': method_obj.learning_rate,
        'optimizer': method_obj.optimizer_name,
        'seconds': round(float(getattr(method_obj, 'method_running_time', 0.0)), 1),
    }

    if task == 'classification':
        test_acc = history.get('test_acc') or []
        row.update({
            'train_samples': len(method_obj.data['train']['Y']),
            'bidirectional': int(bool(method_obj.bidirectional)),
            'pooling': method_obj.pooling,
            'freeze_emb': int(bool(method_obj.freeze_embedding)),
            'loss_func': method_obj.loss_func,
            'accuracy': round(float(metrics['accuracy']), 4),
            'precision': round(float(metrics['precision']), 4),
            'recall': round(float(metrics['recall']), 4),
            'f1': round(float(metrics['f1']), 4),
            'best_test_acc': round(float(max(test_acc)), 4) if test_acc else '',
            'final_test_acc': round(float(test_acc[-1]), 4) if test_acc else '',
        })
    else:
        ppls = history.get('test_ppl') or []
        # greedy decoding is deterministic, so the text below is reproducible and
        # can be quoted next to the perplexity in the report
        try:
            sample = method_obj.generate(GENERATION_PROMPT, max_new_tokens=30, greedy=True)
        except Exception as error:
            sample = f'(generation failed: {type(error).__name__})'

        row.update({
            'windows': len(method_obj.data['train']['Y']),
            'token_acc': round(float(metrics['accuracy']), 4),
            'val_ppl': round(float(ppls[-1]), 2) if ppls else '',
            'best_ppl': round(float(min(ppls)), 2) if ppls else '',
            'best_epoch': int(np.argmin(ppls)) + 1 if ppls else '',
            'sample': sample,
        })

    return row


def print_table(rows, task):
    print()
    print('=' * 78)
    print(f'Ablation result - {task}')
    print('=' * 78)

    if task == 'classification':
        header = (f'{"config":<14}{"acc":>8}{"prec":>8}{"rec":>8}{"f1":>8}'
                  f'{"best":>8}{"vocab":>8}{"time":>9}')
        print(header)
        print('-' * len(header))
        for row in rows:
            print(f'{row["config"]:<14}{row["accuracy"]:>8.4f}{row["precision"]:>8.4f}'
                  f'{row["recall"]:>8.4f}{row["f1"]:>8.4f}'
                  f'{float(row["best_test_acc"]):>8.4f}'
                  f'{row["vocab"]:>8,}{row["seconds"]:>8.0f}s')
    else:
        header = (f'{"config":<14}{"tok acc":>9}{"val ppl":>9}{"best ppl":>9}'
                  f'{"ep":>5}{"vocab":>8}{"time":>9}')
        print(header)
        print('-' * len(header))
        for row in rows:
            print(f'{row["config"]:<14}{row["token_acc"]:>9.4f}{row["val_ppl"]:>9.2f}'
                  f'{row["best_ppl"]:>9.2f}{row["best_epoch"]:>5}'
                  f'{row["vocab"]:>8,}{row["seconds"]:>8.0f}s')

        print()
        print(f'generated text for the prompt "{GENERATION_PROMPT}" (greedy):')
        for row in rows:
            print(f'  {row["config"]:<14} {row["sample"]}')


def write_csv(rows, path, task):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        # extrasaction='ignore': a failed run carries an extra 'note' field that
        # is not part of the table, it only shows up in the console log
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS[task], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(f'csv written: {os.path.basename(path)}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='single factor ablation of the Stage 4 RNN models')
    parser.add_argument('tasks', nargs='*', default=None,
                        help=f'tasks to sweep, any of {TASKS}; empty means all of them')
    parser.add_argument('--epochs', type=int, default=None,
                        help='override the epoch count used for every configuration')
    parser.add_argument('--subset', type=int, default=None,
                        help='classification: reviews per class, 0 = full split; '
                             'generation: number of jokes, 0 = all of them')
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

    tasks = [t.lower() for t in args.tasks] if args.tasks else list(TASKS)
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        print(f'unknown task(s) {unknown}, choose from {list(TASKS)}')
        return 1

    # Result_Saver concatenates folder + file name, the trailing separator is required;
    # abspath also normalises the mixed '/' and '\' of a hand written path
    result_folder = os.path.abspath(args.out_folder)
    result_folder = result_folder if result_folder.endswith(os.sep) else result_folder + os.sep
    os.makedirs(result_folder, exist_ok=True)

    only = [c.strip() for c in args.configs.split(',')] if args.configs else None

    all_rows = []
    start_time = time.time()

    for task in tasks:
        configs = CONFIGS[task]
        if only:
            configs = [c for c in configs if c[0] in only]
        if not configs:
            print(f'{task}: no configuration selected, skip')
            continue

        epochs = args.epochs if args.epochs is not None else DEFAULT_EPOCHS[task]
        subset = args.subset if args.subset is not None else DEFAULT_SUBSET[task]
        subset = subset or None      # 0 means "no limit" in the command line

        print()
        print('=' * 78)
        print(f'### ablation on {task} | {len(configs)} configs | {epochs} epochs | '
              f'subset {"full" if subset is None else subset}')
        print('=' * 78)

        rows = []
        task_start = time.time()
        for index, (config_name, overrides, loader_overrides) in enumerate(configs, start=1):
            print()
            print(f'--- [{index}/{len(configs)}] {task} / {config_name} ---')
            try:
                row = run_one_config(task, config_name, overrides, loader_overrides,
                                     epochs, subset, result_folder)
            except Exception as error:  # a broken config must not kill the whole sweep
                print(f'  FAILED: {type(error).__name__}: {error}')
                rows.append({field: '' for field in CSV_FIELDS[task]}
                            | {'config': config_name,
                               'overrides': ', '.join(f'{k}={v}' for k, v in overrides.items()),
                               'note': str(error)})
                continue

            rows.append(row)
            if task == 'classification':
                print(f'  acc {row["accuracy"]:.4f} | f1 {row["f1"]:.4f} | '
                      f'best {row["best_test_acc"]} | {row["seconds"]:.0f}s')
            else:
                print(f'  token acc {row["token_acc"]:.4f} | val ppl {row["val_ppl"]} | '
                      f'best ppl {row["best_ppl"]} | {row["seconds"]:.0f}s')

        valid_rows = [r for r in rows if r.get('config') and r.get('note') is None]
        print_table(valid_rows, task)
        print(f'{task} sweep finished in {(time.time() - task_start) / 60:.1f} min')

        write_csv(rows, os.path.join(result_folder, f'ablation_{task}.csv'), task)
        all_rows.extend(rows)

    if not all_rows:
        print('nothing was run')
        return 1

    print()
    print(f'total wall time: {(time.time() - start_time) / 60:.1f} min')
    print(f'result files and csv are in {result_folder}')
    for task in tasks:
        print(f'plot the {task} sweep curves with: '
              f'script_plot_curves.py --prefix {RESULT_PREFIX[task]} '
              f'--result-folder "{result_folder}" --no-combined')
    return 0


if __name__ == '__main__':
    sys.exit(main())
