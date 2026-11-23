"""
Concrete IO class for the Stage 4 text generation dataset (1622 short jokes)
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.dataset import dataset

import os
import re
import csv
import pickle
import collections

import numpy as np


# =====================================================================
# vocabulary
# =====================================================================
class Vocab:
    """word <-> index mapping, plus the two sentence symbols a language model needs"""

    PAD = '<pad>'
    UNK = '<unk>'
    BOS = '<bos>'
    EOS = '<eos>'
    pad_index = 0
    unk_index = 1
    bos_index = 2
    eos_index = 3

    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def __contains__(self, word):
        return word in self.stoi

    @classmethod
    def build(cls, token_lists, min_freq=1, max_size=None):
        """the joke corpus is tiny, min_freq=1 keeps every word that ever occurs"""
        counter = collections.Counter()
        for tokens in token_lists:
            counter.update(tokens)

        words = [w for w, c in counter.most_common() if c >= min_freq]
        if max_size is not None:
            words = words[:max_size]
        return cls([cls.PAD, cls.UNK, cls.BOS, cls.EOS] + words)

    def encode(self, tokens):
        return [self.stoi.get(t, self.unk_index) for t in tokens]

    def decode(self, ids):
        return [self.itos[i] for i in ids]

    def save(self, path):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return cls(pickle.load(f))


# =====================================================================
# tokenisation
# =====================================================================
_DIGITS = re.compile(r'\d+')
# <num> first, then words (apostrophes kept so "don't" stays one token),
# then every remaining non blank character as its own token (punctuation)
_TOKEN = re.compile(r"<num>|[a-z']+|[^\sa-z0-9']")

_PUNCT_NO_SPACE_BEFORE = re.compile(r"\s+([,.;:!?%)\]])")
_PUNCT_NO_SPACE_AFTER = re.compile(r"([(\[])\s+")
_APOSTROPHE = re.compile(r"\s+(['\u2019])")


def tokenize(text, lowercase=True, normalize_digits=True):
    """a joke -> list of tokens, punctuation included so the text can be rebuilt"""
    if lowercase:
        text = text.lower()
    if normalize_digits:
        text = _DIGITS.sub(' <num> ', text)
    return _TOKEN.findall(text)


def detokenize(tokens):
    """token list -> readable sentence, mostly the inverse of tokenize()"""
    tokens = [t for t in tokens if t not in (Vocab.PAD, Vocab.BOS, Vocab.EOS)]
    text = ' '.join(tokens)
    text = _PUNCT_NO_SPACE_BEFORE.sub(r'\1', text)
    text = _PUNCT_NO_SPACE_AFTER.sub(r'\1', text)
    text = _APOSTROPHE.sub(r'\1', text)
    return text.strip()


# =====================================================================
# dataset loader
# =====================================================================
class Dataset_Loader_Generation(dataset):
    data = None
    jokes = None

    # the csv file name under dataset_source_folder_path
    dataset_source_file_name = 'data'

    # ---- split settings ----------------------------------------------
    # the csv has no train/test folders, a validation part is cut out here.
    # both loader objects use the same seed, so they always agree on the split.
    val_ratio = 0.1
    seed = 2
    # 'train' / 'val' / 'all'
    split = 'train'

    # ---- tokenizer settings ------------------------------------------
    lowercase = True
    min_freq = 1
    max_vocab_size = None      # None keeps the whole (very small) vocabulary
    max_len = 24               # context length; p90 of the joke length is ~23 words
    stride = 1                 # window step on the training split, 1 = max augmentation

    # ---- shared vocabulary -------------------------------------------
    # built on the train split, then assigned to the val loader by the script
    vocab = None
    vocab_path = None

    # ---- debugging ---------------------------------------------------
    max_jokes = None           # set e.g. 200 for a quick round trip

    def __init__(self, dName=None, dDescription=None):
        super().__init__(dName, dDescription)

    def load(self):
        jokes = self._read_csv()
        if self.max_jokes:
            jokes = jokes[:self.max_jokes]

        train_idx, val_idx = self._split_indices(len(jokes))
        if self.split == 'train':
            chosen = train_idx
        elif self.split == 'val':
            chosen = val_idx
        elif self.split == 'all':
            chosen = np.arange(len(jokes))
        else:
            raise KeyError(f"split must be 'train' / 'val' / 'all', got '{self.split}'")

        self.jokes = [jokes[i] for i in chosen]
        token_lists = [tokenize(j, lowercase=self.lowercase) for j in self.jokes]

        self._prepare_vocab(token_lists)
        id_lists = [self.vocab.encode(t) for t in token_lists]
        X, Y = self._build_windows(id_lists)

        pad_ratio = (Y == self.vocab.pad_index).mean() if Y.size else 0.0
        print(f'[{self.dataset_name}] split={self.split} | jokes={len(self.jokes)} | '
              f'windows={len(X)} | X={X.shape} ({X.dtype}) | vocab={len(self.vocab)} | '
              f'tokens mean {np.mean([len(t) for t in token_lists]):.1f} | '
              f'ignored labels {pad_ratio:.1%}')

        self.data = {'X': X, 'Y': Y}
        return self.data

    # ---- internals ---------------------------------------------------
    def _read_csv(self):
        """the 'data' file is a real csv: quoted fields, doubled quotes and commas"""
        path = os.path.join(self.dataset_source_folder_path, self.dataset_source_file_name)
        jokes = []
        with open(path, encoding='utf-8', errors='ignore', newline='') as f:
            for row in csv.reader(f):
                if len(row) < 2:
                    continue
                if row[0].strip().lower() == 'id':      # header line
                    continue
                text = row[1].strip()
                if text:
                    jokes.append(text)

        print(f'  read {len(jokes)} jokes from {os.path.normpath(path)}')
        return jokes

    def _split_indices(self, n):
        """deterministic joke level split, no joke appears in both parts"""
        order = np.random.default_rng(self.seed).permutation(n)
        n_val = int(round(n * self.val_ratio))
        return np.sort(order[n_val:]), np.sort(order[:n_val])

    def _prepare_vocab(self, token_lists):
        if self.vocab is not None:
            return
        if self.split != 'train':
            raise ValueError('the vocabulary has to be built on the training split and then '
                             'shared: assign train_obj.vocab to this object before load()')

        if self.vocab_path and os.path.isfile(self.vocab_path):
            self.vocab = Vocab.load(self.vocab_path)
            print(f'  vocab restored from {self.vocab_path} ({len(self.vocab)} words)')
            return

        self.vocab = Vocab.build(token_lists, self.min_freq, self.max_vocab_size)
        print(f'  vocab built: {len(self.vocab)} words (min_freq={self.min_freq})')
        if self.vocab_path:
            self.vocab.save(self.vocab_path)
            print(f'  vocab cached to {self.vocab_path}')

    def _build_windows(self, id_lists):
        """every joke -> sliding (context, next token) pairs of length max_len

        `id_lists` holds token ids (not words). X[i] keeps ids t..t+L-1 and Y[i]
        keeps t+1..t+L, so position j of Y is simply the token that follows
        position j of X. Positions past <eos> are padded and must be ignored by
        the loss (ignore_index=pad_index).
        """
        L, pad = self.max_len, self.vocab.pad_index
        X, Y = [], []

        for ids in id_lists:
            sequence = ids + [self.vocab.eos_index]
            # the last useful window starts at len(sequence) - L - 1, so that <eos>
            # is the final label of at least one window
            n_starts = max(1, len(sequence) - L)
            starts = list(range(0, n_starts, self.stride))
            if starts[-1] != n_starts - 1:
                starts.append(n_starts - 1)

            for start in starts:
                x = sequence[start:start + L]
                y = sequence[start + 1:start + 1 + L]
                X.append(x + [pad] * (L - len(x)))
                Y.append(y + [pad] * (L - len(y)))

        return np.asarray(X, dtype=np.int64), np.asarray(Y, dtype=np.int64)


# ---- self test -------------------------------------------------------
# run from the project root:  python -m local_code.stage_4_code.Dataset_Loader_Generation
if __name__ == '__main__':
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_folder = os.path.join(project_root, 'data', 'stage_4_data', 'text_generation')

    train_obj = Dataset_Loader_Generation('joke', '')
    train_obj.dataset_source_folder_path = data_folder
    train_obj.split = 'train'
    train_obj.load()

    val_obj = Dataset_Loader_Generation('joke', '')
    val_obj.dataset_source_folder_path = data_folder
    val_obj.split = 'val'
    val_obj.vocab = train_obj.vocab
    val_obj.load()

    vocab = train_obj.vocab
    X = train_obj.data['X'][0]
    Y = train_obj.data['Y'][0]
    print()
    print('context :', detokenize(vocab.decode(X)))
    print('target  :', detokenize(vocab.decode(Y)))
    print()
    print('reference joke 0 :', train_obj.jokes[0])
    print('re-tokenised     :', detokenize(tokenize(train_obj.jokes[0])))
