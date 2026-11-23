"""
short joke generation with RNN / LSTM / GRU language models

One run of this script trains and tests every cell type listed in --cells, saves
the weights of each model and writes one result file per cell. The 4-4 section of
the report (three word prompt -> whole joke, compared with the training data) and
the 4-5 cell comparison both come from this single command.

usage (run from anywhere, the project root is located automatically):
    python script/stage_4_script/script_rnn_generation.py
    python script/stage_4_script/script_rnn_generation.py --cells gru --epochs 10
    python script/stage_4_script/script_rnn_generation.py --jokes 300 --epochs 2   # smoke test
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

from local_code.stage_4_code.Dataset_Loader_Generation import Dataset_Loader_Generation, tokenize
from local_code.stage_4_code.Method_RNN_Generation import Method_RNN_Generation
from local_code.stage_4_code.Setting_Train_Test import Setting_Train_Test
from local_code.stage_4_code.Result_Saver import Result_Saver
from local_code.stage_4_code.Evaluate_Metrics import Evaluate_Metrics

DATA_FOLDER = os.path.join(PROJECT_ROOT, 'data', 'stage_4_data', 'text_generation')
# Result_Saver concatenates folder + file name, so keep the trailing separator
RESULT_FOLDER = os.path.join(PROJECT_ROOT, 'result', 'stage_4_result') + os.sep
# every file of this family is <prefix>_<tag>, e.g. generation_joke_lstm
RESULT_PREFIX = 'generation'
SEED = 2
CELL_TYPES = ('rnn', 'lstm', 'gru')
GLOVE_PATH = os.path.join(PROJECT_ROOT, 'data', 'glove',
                          'wiki_giga_2024_100_MFT20_vectors_seed_2024_'
                          'alpha_0.75_eta_0.05.050_combined.txt')
GLOVE_CACHE = os.path.join(PROJECT_ROOT, 'data', 'glove', '_cache')
# three word prompts for 4-4; every word should exist in the vocabulary
DEFAULT_PROMPTS = ['what did the', 'two artists had', 'why did the chicken']


def reset_seed():
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class Cached_Loader(object):
    """Setting_Train_Test calls dataset.load() once per run, and this script runs
    one experiment per cell type. The csv is small, but reusing the same matrices
    also keeps the vocabulary object identical across the runs.

    Anything not defined here falls through to the real loader, so
    dataset_name / jokes keep working unchanged.
    """

    def __init__(self, loader):
        self._loader = loader

    def load(self):
        if self._loader.data is None:
            raise RuntimeError('the dataset has not been loaded yet')
        return self._loader.data

    def __getattr__(self, name):
        return getattr(self._loader, name)


def build_data(jokes=None, min_freq=None, stride=None, max_len=None):
    """read the csv once; the vocabulary is built on the train split and shared with val"""
    train_obj = Dataset_Loader_Generation('joke-train', '')
    train_obj.dataset_source_folder_path = DATA_FOLDER
    train_obj.split = 'train'
    train_obj.max_jokes = jokes
    if min_freq:
        train_obj.min_freq = min_freq
    if stride:
        train_obj.stride = stride
    if max_len:
        train_obj.max_len = max_len
    train_obj.load()

    val_obj = Dataset_Loader_Generation('joke-val', '')
    val_obj.dataset_source_folder_path = DATA_FOLDER
    val_obj.split = 'val'
    val_obj.max_jokes = jokes
    if max_len:
        val_obj.max_len = max_len
    # the csv has no test folder, so the validation part cut by the loader plays
    # the role of the test split inside Setting_Train_Test
    val_obj.vocab = train_obj.vocab
    val_obj.load()

    return train_obj, val_obj, train_obj.vocab


def check_prompts(prompts, vocab):
    """every prompt word has to be inside the vocabulary, otherwise it becomes <unk>"""
    print(f'prompts: {prompts}')
    for prompt in prompts:
        unknown = [t for t in tokenize(prompt) if t not in vocab]
        if unknown:
            print(f'  !! "{prompt}" contains unknown word(s) {unknown}, they map to <unk>')
        elif not tokenize(prompt):
            print(f'  !! "{prompt}" contains no usable word')


def run_one(cell_type, train_obj, val_obj, vocab, max_len, prompts, args):
    """build the four template objects for one cell type and run a full train/test round"""
    reset_seed()
    print()
    print('=' * 78)
    print(f'### joke generation | Method_RNN_Generation | cell: {cell_type}')
    print('=' * 78)

    method_obj = Method_RNN_Generation(f'rnn-joke-{cell_type}', '')
    method_obj.cell_type = cell_type
    # the vocabulary is a first class object built by the script, the loader does
    # not carry it, so it has to be injected before run()
    method_obj.vocab = vocab
    # the sampling window must be the one the model was trained on
    method_obj.max_len = max_len
    method_obj.max_epoch = args.epochs
    method_obj.batch_size = args.batch_size
    method_obj.learning_rate = args.lr
    method_obj.hidden_dim = args.hidden
    method_obj.embedding_dim = args.embedding
    method_obj.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    method_obj.scheduler_name = args.scheduler
    method_obj.early_stop_patience = args.patience
    method_obj.dropout = args.dropout
    method_obj.weight_decay = args.weight_decay
    method_obj.tie_weights = args.tie
    if args.glove:
        method_obj.pretrained_path = args.glove
        method_obj.pretrained_dim = args.glove_dim
        method_obj.glove_cache_dir = GLOVE_CACHE
        method_obj.freeze_embedding = args.freeze_emb
    method_obj.sample_prompts = list(prompts)
    method_obj.model_path = os.path.join(RESULT_FOLDER, f'model_joke_{cell_type}.pt')

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = RESULT_FOLDER
    result_obj.result_destination_file_name = RESULT_PREFIX

    evaluate_obj = Evaluate_Metrics('metrics', '')
    # only the positions that carry a real next token reach the evaluator, so this
    # is a plain next token accuracy; micro averaging keeps P = R = F1 = accuracy
    evaluate_obj.average = 'micro'

    setting_obj = Setting_Train_Test('train test', '')
    setting_obj.prepare(train_obj, method_obj, result_obj, evaluate_obj)
    setting_obj.test_dataset = val_obj
    setting_obj.result_tag = f'joke_{cell_type}'

    setting_obj.print_setup_summary()
    metrics = setting_obj.load_run_save_evaluate()

    history = method_obj.loss_history
    ppls = history.get('test_ppl') or []
    best_epoch = int(np.argmin(ppls)) if ppls else 0

    # greedy decoding is deterministic, so the texts below are reproducible and can
    # be compared line by line with the training data in the report
    greedy = {}
    for prompt in prompts:
        greedy[prompt] = method_obj.generate(prompt, max_new_tokens=args.max_new_tokens,
                                             greedy=True)

    return {
        'cell': cell_type,
        'token_accuracy': metrics['accuracy'],
        # train() rolled the weights back to the best epoch, so the checkpoint that
        # produced token_accuracy is the best one -- quoting the last epoch ppl next
        # to it would describe two different models
        'val_ppl': (float(np.exp(method_obj.best_val_loss))
                    if np.isfinite(method_obj.best_val_loss) else float('nan')),
        'last_ppl': ppls[-1] if ppls else float('nan'),
        'best_epoch': best_epoch + 1,
        'epochs_run': len(ppls),
        'seconds': method_obj.method_running_time,
        'greedy': greedy,
    }


def summary_lines(rows, elapsed):
    # the corpus is small, so seconds are more informative than minutes here;
    # 'val ppl' belongs to the restored checkpoint, 'last ppl' shows how far the
    # curve had already climbed past it
    lines = [f'{"cell":<8}{"token acc":>11}{"val ppl":>9}{"last ppl":>10}'
             f'{"best ep":>8}{"runs":>6}{"sec":>7}']
    lines.append('-' * len(lines[0]))
    for row in rows:
        lines.append(f'{row["cell"]:<8}{row["token_accuracy"]:>11.4f}'
                     f'{row["val_ppl"]:>9.2f}{row["last_ppl"]:>10.2f}'
                     f'{row["best_epoch"]:>8}{row["epochs_run"]:>6}{row["seconds"]:>7.1f}')
    lines.append(f'total wall time: {elapsed / 60:.1f} min')
    return lines


def sample_lines(rows, prompts):
    """one block per prompt, one line per cell, for the 4-4 comparison table"""
    lines = []
    for prompt in prompts:
        lines.append(f'[{prompt}]')
        for row in rows:
            lines.append(f'  {row["cell"]:<5}: {row["greedy"][prompt]}')
        lines.append('')
    return lines


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Stage 4 joke generation')
    parser.add_argument('--cells', nargs='*', default=list(CELL_TYPES), choices=list(CELL_TYPES),
                        help=f'cell types to run (default: all of {CELL_TYPES})')
    parser.add_argument('--epochs', type=int, default=200, help='epochs per run (default: 200)')
    parser.add_argument('--batch-size', type=int, default=64, help='default: 64')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate (default: 1e-3)')
    parser.add_argument('--hidden', type=int, default=100, help='hidden size (default: 100)')
    parser.add_argument('--embedding', type=int, default=100,
                        help='embedding size, must equal --hidden when --tie is on '
                             '(default: 100, the glove dimensionality)')
    parser.add_argument('--min-freq', type=int, default=2,
                        help='minimum word count for the vocabulary (default: 2, maps '
                             'the 2700 hapax words to <unk> instead of learning them)')
    parser.add_argument('--stride', type=int, default=2,
                        help='sliding window step on train (default: 2; 1 makes 90%% '
                             'of every window overlap the previous one)')
    parser.add_argument('--max-len', type=int, default=64,
                        help='context length (default: 64, covers 99.9%% of the jokes)')
    parser.add_argument('--dropout', type=float, default=0.3, help='default: 0.3')
    parser.add_argument('--weight-decay', type=float, default=1e-5, help='default: 1e-5')
    parser.add_argument('--tie', action='store_true',
                        help='tie the output layer to the embedding matrix')
    parser.add_argument('--glove', default=GLOVE_PATH, nargs='?', const=GLOVE_PATH,
                        help='GloVe file used to initialise the embedding '
                             '(default: the bundled 100-d file)')
    parser.add_argument('--no-glove', dest='glove', action='store_const', const=None,
                        help='use a random embedding init instead')
    parser.add_argument('--glove-dim', type=int, default=100, help='vector size (default: 100)')
    parser.add_argument('--freeze-emb', action='store_true',
                        help='keep the pretrained vectors fixed')
    parser.add_argument('--jokes', type=int, default=None,
                        help='debug switch: use only the first N jokes (default: all 1622)')
    parser.add_argument('--scheduler', default='none', choices=['none', 'cosine', 'plateau'],
                        help='learning rate schedule (default: none)')
    parser.add_argument('--patience', type=int, default=25,
                        help='early stopping patience on val ppl (default: 25, 0 disables)')
    parser.add_argument('--prompts', nargs='*', default=list(DEFAULT_PROMPTS),
                        help='three word prompts used for the samples')
    parser.add_argument('--max-new-tokens', type=int, default=30,
                        help='tokens generated after the prompt (default: 30)')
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
    print(f'corpus       : min_freq {args.min_freq} | stride {args.stride} | '
          f'max_len {args.max_len} | dropout {args.dropout:g} | wd {args.weight_decay:g}')
    print(f'head         : {"tied to the embedding" if args.tie else "separate linear layer"}'
          f' | glove {os.path.basename(args.glove) if args.glove else "none"}')
    print(f'schedule     : {args.scheduler} | early stop patience {args.patience or "off"} | '
          f'the best checkpoint is restored before testing')
    if args.jokes:
        print(f'!! debug mode: only the first {args.jokes} jokes, '
              f'these samples are NOT reportable')
    else:
        print('   the corpus is tiny, expect a few seconds per epoch')

    start_time = time.time()
    train_obj, val_obj, vocab = build_data(args.jokes, args.min_freq, args.stride,
                                           args.max_len)
    check_prompts(args.prompts, vocab)

    # the matrices are already in memory, hand them back to Setting on every run
    train_cached, val_cached = Cached_Loader(train_obj), Cached_Loader(val_obj)

    rows = []
    for cell_type in args.cells:
        rows.append(run_one(cell_type, train_cached, val_cached, vocab,
                            train_obj.max_len, args.prompts, args))

    elapsed = time.time() - start_time
    print()
    print('=' * 78)
    print('Overall performance (validation split, next token accuracy)')
    print('=' * 78)
    lines = summary_lines(rows, elapsed)
    for line in lines:
        print(line)

    print()
    print('=' * 78)
    print('Generated jokes (greedy decoding, reproducible)')
    print('=' * 78)
    samples = sample_lines(rows, args.prompts)
    for line in samples:
        print(line)

    summary_path = os.path.join(RESULT_FOLDER, f'summary_{RESULT_PREFIX}.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n\n' + '\n'.join(samples) + '\n')
    print(f'summary written to {os.path.normpath(summary_path)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
