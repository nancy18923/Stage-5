"""
sentiment classification of IMDB reviews with RNN / LSTM / GRU models

One run of this script trains and tests every cell type listed in --cells and
writes one result file per cell, so the 4-3 (curves + metrics) and 4-5 (cell
comparison) sections of the report come from a single command.

usage (run from anywhere, the project root is located automatically):
    python script/stage_4_script/script_rnn_classification.py
    python script/stage_4_script/script_rnn_classification.py --cells rnn
    python script/stage_4_script/script_rnn_classification.py --samples-per-class 500 --epochs 1
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import sys
import os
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

from local_code.stage_4_code.Dataset_Loader_Classification import Dataset_Loader_Classification
from local_code.stage_4_code.Method_RNN_Classification import Method_RNN_Classification
from local_code.stage_4_code.Setting_Train_Test import Setting_Train_Test
from local_code.stage_4_code.Result_Saver import Result_Saver
from local_code.stage_4_code.Evaluate_Metrics import Evaluate_Metrics

DATA_FOLDER = os.path.join(PROJECT_ROOT, 'data', 'stage_4_data', 'text_classification')
# Result_Saver concatenates folder + file name, so keep the trailing separator
RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_4_result') + os.sep
# every file of this family is <prefix>_<tag>, e.g. classification_imdb_lstm
RESULT_PREFIX = 'classification'
SEED = 2
CELL_TYPES = ('rnn', 'lstm', 'gru')
# fraction of every class cut out of train and used only for monitoring / early
# stopping; the test split is then touched exactly once, by Setting_Train_Test
VAL_RATIO = 0.1
# 100-d GloVe (wiki + gigaword 2024) is the best size/accuracy trade-off here
GLOVE_PATH = os.path.join(PROJECT_ROOT, 'data', 'glove',
                          'wiki_giga_2024_100_MFT20_vectors_seed_2024_'
                          'alpha_0.75_eta_0.05.050_combined.txt')
GLOVE_CACHE = os.path.join(PROJECT_ROOT, 'data', 'glove', '_cache')
# 384 keeps 85% of the reviews whole; the p90 of the raw length is 453 tokens
MAX_LEN = 384


def reset_seed():
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class Cached_Loader(object):
    """Setting_Train_Test calls dataset.load() once per run, and this script runs
    one experiment per cell type. Reading 50k text files (and re-tokenising them)
    three times would cost minutes, so the matrix is built once and handed back.

    Anything not defined here falls through to the real loader, so
    dataset_name / dataset_source_folder_path keep working unchanged.
    """

    def __init__(self, loader):
        self._loader = loader

    def load(self):
        if self._loader.data is None:
            raise RuntimeError('the dataset has not been loaded yet')
        return self._loader.data

    def __getattr__(self, name):
        return getattr(self._loader, name)


def build_data(samples_per_class=None, val_ratio=VAL_RATIO, max_len=None, truncate=None):
    """read both splits once; the vocabulary is built on train and shared with test"""
    train_obj = Dataset_Loader_Classification('imdb-train', '')
    train_obj.dataset_source_folder_path = DATA_FOLDER
    train_obj.split = 'train'
    train_obj.max_samples_per_class = samples_per_class
    if max_len:
        train_obj.max_len = max_len
    if truncate:
        train_obj.truncate = truncate
    # the loader cuts this share out of each class, builds the vocab on what is
    # left, and exposes the held out part as train_obj.val_data
    train_obj.val_ratio = val_ratio
    train_obj.load()

    test_obj = Dataset_Loader_Classification('imdb-test', '')
    test_obj.dataset_source_folder_path = DATA_FOLDER
    test_obj.split = 'test'
    test_obj.max_samples_per_class = samples_per_class
    if max_len:
        test_obj.max_len = max_len
    if truncate:
        test_obj.truncate = truncate
    # the two splits MUST share one vocabulary, otherwise the index spaces differ
    test_obj.vocab = train_obj.vocab
    test_obj.load()

    return train_obj, test_obj, train_obj.vocab


def run_one(cell_type, train_obj, test_obj, vocab, args):
    """build the four template objects for one cell type and run a full train/test round"""
    reset_seed()
    print()
    print('=' * 78)
    print(f'### IMDB sentiment | Method_RNN_Classification | cell: {cell_type}')
    print('=' * 78)

    method_obj = Method_RNN_Classification(f'rnn-imdb-{cell_type}', '')
    method_obj.cell_type = cell_type
    # the vocabulary is a first class object built by the script, the loader does
    # not carry it, so it has to be injected before run()
    method_obj.vocab = vocab
    method_obj.max_epoch = args.epochs
    method_obj.batch_size = args.batch_size
    method_obj.learning_rate = args.lr
    method_obj.hidden_dim = args.hidden
    method_obj.embedding_dim = args.embedding
    method_obj.pooling = args.pool
    method_obj.dropout = args.dropout
    method_obj.weight_decay = args.weight_decay
    method_obj.bidirectional = args.bidirectional
    method_obj.num_layers = args.layers
    method_obj.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    method_obj.scheduler_name = args.scheduler
    method_obj.early_stop_patience = args.patience
    if args.glove:
        method_obj.pretrained_path = args.glove
        method_obj.pretrained_dim = args.glove_dim
        method_obj.glove_cache_dir = GLOVE_CACHE
        method_obj.freeze_embedding = args.freeze_emb

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = RESULT_FOLDER
    result_obj.result_destination_file_name = RESULT_PREFIX

    evaluate_obj = Evaluate_Metrics('metrics', '')
    # two classes, so unweighted binary P/R/F1 is what the report should quote
    evaluate_obj.average = 'binary'

    setting_obj = Setting_Train_Test('train test', '')
    setting_obj.prepare(train_obj, method_obj, result_obj, evaluate_obj)
    setting_obj.test_dataset = test_obj
    setting_obj.result_tag = f'imdb_{cell_type}'

    setting_obj.print_setup_summary()
    metrics = setting_obj.load_run_save_evaluate()

    history = method_obj.loss_history
    has_curve = bool(history.get('test_acc'))
    best_epoch = int(np.argmax(history['test_acc'])) if has_curve else 0
    return {
        'cell': cell_type,
        'accuracy': metrics['accuracy'],
        'precision': metrics['precision'],
        'recall': metrics['recall'],
        'f1': metrics['f1'],
        'best_accuracy': history['test_acc'][best_epoch] if has_curve else float('nan'),
        'best_epoch': best_epoch + 1,
        'minutes': method_obj.method_running_time / 60.0,
    }


def summary_lines(rows, elapsed):
    # "test acc" is the number to quote in the report; "peak val acc" is the internal
    # held-out curve, which is optimistic because it is a max over epochs
    lines = [f'{"cell":<8}{"test acc":>10}{"peak val":>10}{"ep":>5}'
             f'{"P":>10}{"R":>10}{"F1":>10}{"min":>9}']
    lines.append('-' * len(lines[0]))
    for row in rows:
        lines.append(f'{row["cell"]:<8}{row["accuracy"]:>10.4f}{row["best_accuracy"]:>10.4f}'
                     f'{row["best_epoch"]:>5}{row["precision"]:>10.4f}'
                     f'{row["recall"]:>10.4f}{row["f1"]:>10.4f}{row["minutes"]:>9.1f}')
    lines.append(f'total wall time: {elapsed / 60:.1f} min')
    return lines


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Stage 4 IMDB sentiment classification')
    parser.add_argument('--cells', nargs='*', default=list(CELL_TYPES), choices=list(CELL_TYPES),
                        help=f'cell types to run (default: all of {CELL_TYPES})')
    parser.add_argument('--epochs', type=int, default=15, help='epochs per run (default: 15)')
    parser.add_argument('--batch-size', type=int, default=128, help='default: 128')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate (default: 1e-3)')
    parser.add_argument('--hidden', type=int, default=128, help='hidden size (default: 128)')
    parser.add_argument('--embedding', type=int, default=100,
                        help='embedding size, must match --glove-dim (default: 100)')
    parser.add_argument('--max-len', type=int, default=MAX_LEN,
                        help=f'tokens kept per review (default: {MAX_LEN})')
    parser.add_argument('--truncate', default=None, choices=[None, 'head', 'tail'],
                        help='which end to keep when a review is too long (default: loader value)')
    parser.add_argument('--pool', default='max', choices=['mean', 'max', 'last'],
                        help='pooling over the sequence (default: max)')
    parser.add_argument('--dropout', type=float, default=0.3, help='default: 0.3')
    parser.add_argument('--weight-decay', type=float, default=0.0, help='default: 0')
    parser.add_argument('--layers', type=int, default=1, help='stacked RNN layers (default: 1)')
    parser.add_argument('--bidirectional', action='store_true', default=True,
                        help='bidirectional cell (default: on)')
    parser.add_argument('--no-bidirectional', dest='bidirectional', action='store_false',
                        help='forward-only cell')
    parser.add_argument('--glove', default=GLOVE_PATH, nargs='?', const=GLOVE_PATH,
                        help='GloVe text file used to initialise the embedding '
                             '(default: the bundled 100-d file)')
    parser.add_argument('--no-glove', dest='glove', action='store_const', const=None,
                        help='use a random embedding init instead')
    parser.add_argument('--glove-dim', type=int, default=100, help='vector size (default: 100)')
    parser.add_argument('--freeze-emb', action='store_true',
                        help='keep the GloVe vectors fixed instead of fine-tuning them')
    parser.add_argument('--val-ratio', type=float, default=VAL_RATIO,
                        help=f'share of each class held out from train for monitoring '
                             f'(default: {VAL_RATIO}, 0 disables and falls back on test)')
    parser.add_argument('--scheduler', default='none', choices=['none', 'cosine', 'plateau'],
                        help='learning rate schedule (default: none)')
    parser.add_argument('--patience', type=int, default=4,
                        help='early stopping patience on the held-out loss (default: 4)')
    parser.add_argument('--samples-per-class', type=int, default=None,
                        help='debug switch: use only N reviews per class (default: all 12500)')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass

    os.makedirs(RESULT_FOLDER, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'project root : {PROJECT_ROOT}')
    print(f'device       : {device}')
    print(f'result folder: {os.path.normpath(RESULT_FOLDER)}')
    print(f'cells        : {", ".join(args.cells)}')
    print(f'epochs       : {args.epochs} | batch {args.batch_size} | lr {args.lr:g} | '
          f'hidden {args.hidden} | embedding {args.embedding}')
    print(f'sequence     : max_len {args.max_len} | pool {args.pool} | '
          f'dropout {args.dropout:g} | wd {args.weight_decay:g} | '
          f'layers {args.layers} | bidirectional {args.bidirectional}')
    if args.glove:
        print(f'glove        : {os.path.basename(args.glove)} ({args.glove_dim}-d, '
              f'{"frozen" if args.freeze_emb else "fine-tuned"})')
    else:
        print('glove        : not used (random embedding init)')
    print(f'val split    : {args.val_ratio:.0%} of each class held out from train | '
          f'scheduler {args.scheduler} | patience {args.patience}')
    if args.samples_per_class:
        print(f'!! debug mode: {args.samples_per_class} reviews per class, '
              f'these metrics are NOT reportable')
    else:
        print('   full split, this takes a few minutes per epoch on a CPU')

    start_time = time.time()
    train_obj, test_obj, vocab = build_data(args.samples_per_class, args.val_ratio,
                                            args.max_len, args.truncate)

    # the matrices are already in memory, hand them back to Setting on every run
    train_cached, test_cached = Cached_Loader(train_obj), Cached_Loader(test_obj)

    rows = []
    for cell_type in args.cells:
        rows.append(run_one(cell_type, train_cached, test_cached, vocab, args))

    elapsed = time.time() - start_time
    print()
    print('=' * 78)
    print('Overall performance (test split, binary averaged)')
    print('=' * 78)
    lines = summary_lines(rows, elapsed)
    for line in lines:
        print(line)

    summary_path = os.path.join(RESULT_FOLDER, f'summary_{RESULT_PREFIX}.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\nsummary written to {os.path.normpath(summary_path)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
