"""
Stage 4 data inspection: print the statistics of the two datasets that the
report needs (4-1 "take a look at the two datasets").

Every number is printed with a ``N)`` section header, so it can be copied
straight into the report.

usage (from anywhere, the project root is located automatically):
    python script/stage_4_script/script_data_loader.py                  # both datasets
    python script/stage_4_script/script_data_loader.py --task cls
    python script/stage_4_script/script_data_loader.py --n 500          # quick run
    python script/stage_4_script/script_data_loader.py --task gen --jokes 300
"""

import os
import sys
import argparse
from collections import Counter

import numpy as np

# ---- locate the project root and make local_code importable -------------
# this has to happen BEFORE importing local_code.*, otherwise the script only
# works when it is started from the project root
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
while not os.path.isdir(os.path.join(PROJECT_ROOT, 'local_code')):
    parent = os.path.dirname(PROJECT_ROOT)
    if parent == PROJECT_ROOT:
        raise RuntimeError('cannot locate the project root: no "local_code" folder above this file')
    PROJECT_ROOT = parent
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from local_code.stage_4_code.Dataset_Loader_Classification import (
    Dataset_Loader_Classification, clean_text)
from local_code.stage_4_code.Dataset_Loader_Generation import (
    Dataset_Loader_Generation, tokenize, detokenize)

DATA_FOLDERS = {
    'cls': os.path.join(PROJECT_ROOT, 'data', 'stage_4_data', 'text_classification'),
    'gen': os.path.join(PROJECT_ROOT, 'data', 'stage_4_data', 'text_generation'),
}
WIDTH = 78


# =====================================================================
# printing helpers
# =====================================================================
def _title(text):
    print()
    print('=' * WIDTH)
    print(text)
    print('=' * WIDTH)


def _section(text):
    print()
    print('-' * WIDTH)
    print(text)
    print('-' * WIDTH)


def _kv(label, value, width=36):
    print(f'  {label:<{width}}{value}')


def _oneline(text, limit=280):
    """collapse whitespace and clip, so a raw review stays on one printable line"""
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit] + ' ...'


def _length_stats(values, width=36):
    values = np.asarray(values, dtype=np.float64)
    q = np.percentile(values, [50, 90, 95, 99])
    _kv('mean', f'{values.mean():.1f}', width)
    _kv('median / p90', f'{q[0]:.0f} / {q[1]:.0f}', width)
    _kv('p95 / p99', f'{q[2]:.0f} / {q[3]:.0f}', width)
    _kv('min / max', f'{values.min():.0f} / {values.max():.0f}', width)


# =====================================================================
# 1. text classification
# =====================================================================
class _Capturing_Loader(Dataset_Loader_Classification):
    """the very same loader the training scripts use, it only remembers the raw
    texts of the last load() call so they can be printed without reading the
    whole collection a second time"""

    def _read_split(self, folder):
        texts, labels = super()._read_split(folder)
        self.raw_texts, self.raw_labels = texts, labels
        return texts, labels


def summarize_classification(n_per_class=None, n_preview=2):
    _title('TEXT CLASSIFICATION -- IMDB movie reviews (pos / neg)')
    folder = DATA_FOLDERS['cls']
    print(f'  source: {os.path.normpath(folder)}')

    train_obj = _Capturing_Loader('imdb-train', '')
    train_obj.dataset_source_folder_path = folder
    train_obj.split = 'train'
    train_obj.max_samples_per_class = n_per_class
    train_obj.load()

    # the vocabulary is built on the train split only and then shared, exactly
    # like the training script does it
    test_obj = _Capturing_Loader('imdb-test', '')
    test_obj.dataset_source_folder_path = folder
    test_obj.split = 'test'
    test_obj.max_samples_per_class = n_per_class
    test_obj.vocab = train_obj.vocab
    test_obj.load()

    vocab = train_obj.vocab
    train_texts, test_texts = train_obj.raw_texts, test_obj.raw_texts
    train_tokens = [clean_text(t, lowercase=train_obj.lowercase,
                               remove_stopwords=train_obj.remove_stopwords)
                    for t in train_texts]
    test_tokens = [clean_text(t, lowercase=test_obj.lowercase,
                              remove_stopwords=test_obj.remove_stopwords)
                   for t in test_texts]

    # ---- 1) size and balance ----------------------------------------
    _section('1) size and label balance')
    _kv('train reviews', f'{len(train_texts):,}')
    _kv('test reviews', f'{len(test_texts):,}')
    for name, obj in (('train', train_obj), ('test', test_obj)):
        y = obj.data['Y']
        _kv(f'{name} neg / pos', f'{int((y == 0).sum()):,} / {int((y == 1).sum()):,}'
                                 f'   (pos {y.mean():.1%})')
    _kv('label folders', ', '.join(f'{k}={v}' for k, v in train_obj.label_folders.items()))
    _kv('X shape / dtype', f'{train_obj.data["X"].shape} / {train_obj.data["X"].dtype}')
    _kv('Y shape / dtype', f'{train_obj.data["Y"].shape} / {train_obj.data["Y"].dtype}')

    # ---- 2) review length -------------------------------------------
    _section('2) review length in tokens (after cleaning)')
    full = np.array([len(t) for t in train_tokens])
    kept = np.asarray(train_obj.lengths)
    _length_stats(full)
    _kv('longer than max_len', f'{float((full > train_obj.max_len).mean()):.1%}  '
                               f'(max_len = {train_obj.max_len})')
    _kv('tokens kept after truncation', f'{kept.sum() / max(full.sum(), 1):.1%}')
    _kv('padding inside X', f'{1 - kept.sum() / train_obj.data["X"].size:.1%}')
    _kv('empty reviews after cleaning', f'{int((full == 0).sum())}')
    # the trade off behind max_len: a long window keeps more text but wastes more
    # compute on padding, so print the two numbers for a few candidate lengths
    print('  candidate max_len (whole reviews kept | padding paid):')
    for candidate in (128, 256, 384, 512):
        whole = float((full <= candidate).mean())
        padding = 1 - np.minimum(full, candidate).sum() / (candidate * len(full))
        _kv(f'    max_len={candidate}', f'{whole:6.1%} kept whole | padding {padding:6.1%}')

    # ---- 3) vocabulary sweep ----------------------------------------
    _section('3) vocabulary size vs min_freq (built on train only)')
    counter = Counter(word for tokens in train_tokens for word in tokens)
    total_tokens = max(sum(counter.values()), 1)
    _kv('distinct words', f'{len(counter):,}')
    _kv('total tokens', f'{total_tokens:,}')
    cap = train_obj.max_vocab_size
    for min_freq in (1, 2, 3, 5, 10):
        # most_common() is frequency desc, so the cap keeps the most frequent words
        words = [w for w, c in counter.most_common() if c >= min_freq]
        capped = words[:cap]
        covered = sum(counter[w] for w in capped) / total_tokens
        _kv(f'  min_freq={min_freq}',
            f'{len(words):>7,} words -> keep {len(capped):>6,} | covers {covered:6.1%}')
    _kv('vocabulary in use', f'{len(vocab):,}  '
                             f'(min_freq={train_obj.min_freq}, cap={cap})')
    # the cap decides how much of the long tail survives, so print the coverage it buys
    print(f'  vocabulary cap at min_freq={train_obj.min_freq}:')
    freq_words = [w for w, c in counter.most_common() if c >= train_obj.min_freq]
    for size in (5000, 10000, 20000, 50000):
        chosen = freq_words[:size]
        covered = sum(counter[w] for w in chosen) / total_tokens
        _kv(f'    top {size:,}', f'covers {covered:6.1%} of train tokens')

    # ---- 4) test coverage -------------------------------------------
    _section('4) test coverage with the train vocabulary (OOV rate)')
    test_total = max(sum(len(t) for t in test_tokens), 1)
    unk = 0
    per_review_unk = np.zeros(len(test_tokens), dtype=np.float64)
    for i, tokens in enumerate(test_tokens):
        ids = vocab.encode(tokens)
        n_unk = sum(1 for j in ids if j == vocab.unk_index)
        unk += n_unk
        per_review_unk[i] = n_unk / max(len(ids), 1)
    _kv('OOV tokens in test', f'{unk:,} / {test_total:,} = {unk / test_total:.2%}')
    _kv('mean per-review OOV rate', f'{per_review_unk.mean():.2%}')
    _kv('reviews with > 10% OOV', f'{float((per_review_unk > 0.10).mean()):.1%}')
    print('  (a couple of percent is normal; a large value means the vocabulary is too small)')

    # ---- 5) raw -> cleaned preview ----------------------------------
    _section(f'5) preview: raw text -> tokens ({n_preview} per class)')
    labels = np.asarray(train_obj.data['Y'])
    for class_name, class_label in (('neg', 0), ('pos', 1)):
        picked = np.where(labels == class_label)[0][:n_preview]
        for rank, index in enumerate(picked, start=1):
            raw = train_texts[index]
            tokens = train_tokens[index]
            print(f'  [{class_name} {rank}] #{index} | {len(tokens)} tokens | '
                  f'raw chars {len(raw)}')
            print(f'       raw     : {_oneline(raw)}')
            print(f'       cleaned : {_oneline(" ".join(tokens[:40]))}'
                  f'{" ..." if len(tokens) > 40 else ""}')
            print()

    # a review that really contains html, to show what stripping does
    previewed = {int(i) for i in np.where(labels == 0)[0][:n_preview]} | \
                {int(i) for i in np.where(labels == 1)[0][:n_preview]}
    html_index = next((i for i, t in enumerate(train_texts)
                       if '<br' in t.lower() and i not in previewed), None)
    if html_index is not None:
        raw = train_texts[html_index]
        tokens = train_tokens[html_index]
        print('  html / digit case (why the cleaning step exists):')
        print(f'       raw contains <br /> tags : {"<br" in raw.lower()}'
              f'  | raw length {len(raw)} chars')
        print(f'       tags left in the tokens : {any("<br" in t for t in tokens)}'
              f'  | digit tokens left {any(t.isdigit() for t in tokens)}')
        print(f'       digits replaced by <num> : {tokens.count("<num>")} token(s)')


# =====================================================================
# 2. text generation
# =====================================================================
def summarize_generation(n_jokes=None, n_preview=3):
    _title('TEXT GENERATION -- short jokes (one csv file: ID, Joke)')
    folder = DATA_FOLDERS['gen']
    print(f'  source: {os.path.normpath(folder)}')

    train_obj = Dataset_Loader_Generation('joke-train', '')
    train_obj.dataset_source_folder_path = folder
    train_obj.split = 'train'
    train_obj.max_jokes = n_jokes
    train_obj.load()

    val_obj = Dataset_Loader_Generation('joke-val', '')
    val_obj.dataset_source_folder_path = folder
    val_obj.split = 'val'
    val_obj.max_jokes = n_jokes
    val_obj.vocab = train_obj.vocab
    val_obj.load()

    vocab = train_obj.vocab
    train_jokes, val_jokes = train_obj.jokes, val_obj.jokes
    train_tokens = [tokenize(j, lowercase=train_obj.lowercase) for j in train_jokes]
    val_tokens = [tokenize(j, lowercase=val_obj.lowercase) for j in val_jokes]

    X_train, Y_train = train_obj.data['X'], train_obj.data['Y']
    X_val = val_obj.data['X']

    # ---- 1) size and split ------------------------------------------
    _section('1) size and split')
    _kv('jokes in the csv', f'{len(train_jokes) + len(val_jokes):,}')
    _kv('train / val', f'{len(train_jokes):,} / {len(val_jokes):,}  '
                       f'(val_ratio={train_obj.val_ratio}, seed={train_obj.seed})')
    _kv('train windows', f'{len(X_train):,}  '
                         f'({len(X_train) / max(len(train_jokes), 1):.2f} per joke)')
    _kv('val windows', f'{len(X_val):,}  '
                       f'({len(X_val) / max(len(val_jokes), 1):.2f} per joke)')
    _kv('X / Y shape', f'{X_train.shape} / {Y_train.shape}  ({X_train.dtype})')
    _kv('context length (max_len)', train_obj.max_len)

    # ---- 2) joke length ---------------------------------------------
    _section('2) joke length in tokens (words + punctuation)')
    full = np.array([len(t) for t in train_tokens])
    _length_stats(full)
    _kv('shorter than max_len', f'{float((full <= train_obj.max_len).mean()):.1%}')
    _kv('jokes split into > 1 window', f'{float((full > train_obj.max_len).mean()):.1%}')
    only_words = np.array([sum(1 for t in tokens if any(ch.isalpha() for ch in t))
                           for tokens in train_tokens])
    _kv('words only (mean / median)', f'{only_words.mean():.1f} / {np.median(only_words):.0f}')
    _kv('characters (mean / max)', f'{np.mean([len(j) for j in train_jokes]):.0f} / '
                                   f'{max(len(j) for j in train_jokes)}')

    # ---- 3) window sanity -------------------------------------------
    _section('3) window sanity')
    aligned = bool((Y_train[:, :-1] == X_train[:, 1:]).all())
    _kv('Y is X shifted by one', 'OK' if aligned else 'BROKEN -- check _build_windows')
    ignored = float((Y_train == vocab.pad_index).mean())
    _kv('labels ignored by the loss', f'{ignored:.1%}  (ignore_index=pad_index)')
    _kv('windows containing <eos>', f'{int((Y_train == vocab.eos_index).any(axis=1).sum()):,}'
                                    f' / {len(train_jokes):,} jokes')
    _kv('windows with padding in X', f'{int((X_train == vocab.pad_index).any(axis=1).sum()):,}'
                                     f' / {len(X_train):,}')
    print('  (every joke needs at least one window whose label is <eos>, otherwise the')
    print('   model can never learn to stop and generation runs to max_new_tokens)')

    # ---- 4) vocabulary ----------------------------------------------
    _section('4) vocabulary')
    counter = Counter(word for tokens in train_tokens for word in tokens)
    total_tokens = max(sum(counter.values()), 1)
    _kv('vocabulary size', f'{len(vocab):,}  '
                           f'(min_freq={train_obj.min_freq}, cap={train_obj.max_vocab_size})')
    _kv('special symbols', f'{vocab.itos[0]} {vocab.itos[1]} {vocab.itos[2]} {vocab.itos[3]}'
                           f'  -> idx 0 1 2 3')
    _kv('distinct words in train', f'{len(counter):,}')
    hapax = sum(1 for c in counter.values() if c == 1)
    _kv('hapax words (freq == 1)', f'{hapax:,}  '
                                   f'({hapax / max(len(counter), 1):.1%} of the vocabulary)')
    val_total = max(sum(len(t) for t in val_tokens), 1)
    val_unk = sum(1 for tokens in val_tokens for i in vocab.encode(tokens)
                  if i == vocab.unk_index)
    _kv('OOV tokens in val', f'{val_unk:,} / {val_total:,} = {val_unk / val_total:.2%}')
    print('  (every word seen in train is in the vocabulary, so this is only made of')
    print('   words that occur in a val joke but never in train; the corpus is small,')
    print('   so that share is not negligible)')

    # ---- 5) surface fidelity ----------------------------------------
    # what actually matters is that the pipeline is self consistent: the string the
    # model writes must map back to the same ids, otherwise training and sampling
    # see two different token sequences
    _section('5) tokenizer round trip')
    all_jokes = train_jokes + val_jokes
    stable = sum(1 for j in all_jokes
                 if tokenize(detokenize(tokenize(j))) == tokenize(j))
    _kv('ids stable (tok -> detok -> tok)',
        f'{stable:,} / {len(all_jokes):,} = {stable / max(len(all_jokes), 1):.1%}')

    # exact string match with the source text is not expected: digits become <num>
    # and the spacing around quotes / brackets is rebuilt, not copied
    with_digits = [j for j in all_jokes if any(ch.isdigit() for ch in j)]
    without_digits = [j for j in all_jokes if not any(ch.isdigit() for ch in j)]
    exact = sum(1 for j in without_digits if detokenize(tokenize(j)) == j.lower())
    _kv('source text has digits', f'{len(with_digits):,} '
                                  f'({len(with_digits) / max(len(all_jokes), 1):.1%})'
                                  f' -> <num>, cannot match')
    _kv('identical string (no digits)', f'{exact:,} / {len(without_digits):,} '
                                        f'= {exact / max(len(without_digits), 1):.1%}')

    shown = 0
    for joke in without_digits:
        rebuilt = detokenize(tokenize(joke))
        if rebuilt != joke.lower() and shown < 3:
            print(f'       source  : {_oneline(joke.lower(), 120)}')
            print(f'       rebuilt : {_oneline(rebuilt, 120)}')
            shown += 1
    print('  (remaining differences are spacing around quotes, brackets and runs of')
    print('   dots; the token ids are unaffected, but the generated text will show the')
    print('   same spacing, which is worth one sentence in the report)')

    # ---- 6) sample windows ------------------------------------------
    _section('6) sample windows (model input -> the labels it predicts)')
    picks = list(range(min(n_preview, len(X_train))))
    if len(X_train) > n_preview:
        picks.append(len(X_train) // 2)
    for index in picks:
        print(f'  [window {index}]')
        print(f'       X        : {_oneline(detokenize(vocab.decode(X_train[index].tolist())), 150)}')
        print(f'       Y        : {_oneline(detokenize(vocab.decode(Y_train[index].tolist())), 150)}')
        print(f'       padded   : {int((Y_train[index] == vocab.pad_index).sum())} label(s)')
    print()
    print(f'  [reference joke 0] {_oneline(train_jokes[0], 200)}')
    print(f'  [re-tokenised]     {_oneline(detokenize(train_tokens[0]), 200)}')
    print(f'  [longest train joke, {int(full.max())} tokens] '
          f'{_oneline(train_jokes[int(full.argmax())], 200)}')
    print(f'  [shortest train joke, {int(full.min())} tokens] '
          f'{_oneline(train_jokes[int(full.argmin())], 200)}')

    # ---- 7) ready made prompts --------------------------------------
    _section('7) candidate prompts for 4-4 (first three words of real jokes)')
    seen = set()
    candidates = []
    for joke in train_jokes:
        words = joke.split()
        if len(words) < 4:
            continue
        prompt = ' '.join(words[:3]).lower()
        if prompt in seen or any(t not in vocab for t in tokenize(prompt)):
            continue
        seen.add(prompt)
        candidates.append(prompt)
        if len(candidates) >= 5:
            break
    for prompt in candidates:
        print(f'       method_obj.sample_prompts.append({prompt!r})')
    print('  (all three words exist in the vocabulary, so nothing is mapped to <unk>)')


# =====================================================================
# entry point
# =====================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Stage 4 data inspection')
    parser.add_argument('--task', choices=['cls', 'gen', 'all'], default='all',
                        help='which dataset to summarise (default: all)')
    parser.add_argument('--n', type=int, default=None,
                        help='classification: reviews per class, for a quick run '
                             '(default: all of them)')
    parser.add_argument('--jokes', type=int, default=None,
                        help='generation: jokes to read, for a quick run (default: all)')
    parser.add_argument('--preview', type=int, default=2,
                        help='how many samples to print (default: 2)')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # the datasets contain unicode quotes, do not crash on a cp936 console
    try:
        sys.stdout.reconfigure(errors='replace')
    except (AttributeError, ValueError):
        pass

    print(f'project root: {PROJECT_ROOT}')
    if args.task in ('cls', 'all'):
        summarize_classification(n_per_class=args.n, n_preview=args.preview)
    if args.task in ('gen', 'all'):
        summarize_generation(n_jokes=args.jokes, n_preview=args.preview)
    print()
    print('done.')


if __name__ == '__main__':
    main()
