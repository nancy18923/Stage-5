"""
Concrete IO class for the Stage 4 text classification dataset (IMDB movie reviews)
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.dataset import dataset

import os
import re
import pickle
import collections

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# =====================================================================
# vocabulary
# =====================================================================
class Vocab:
    """word <-> index mapping; <pad> and <unk> always occupy index 0 and 1"""

    PAD = '<pad>'
    UNK = '<unk>'
    pad_index = 0
    unk_index = 1

    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def __contains__(self, word):
        return word in self.stoi

    @classmethod
    def build(cls, token_lists, min_freq=2, max_size=20000):
        """count over `token_lists` only, so pass the TRAIN split alone (no leakage)"""
        counter = collections.Counter()
        for tokens in token_lists:
            counter.update(tokens)

        # most_common() is already sorted by descending frequency
        words = [w for w, c in counter.most_common() if c >= min_freq]
        if max_size is not None:
            words = words[:max_size]
        return cls([cls.PAD, cls.UNK] + words)

    def encode(self, tokens):
        return [self.stoi.get(t, self.unk_index) for t in tokens]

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
# text cleaning
# =====================================================================
_HTML_TAG = re.compile(r'<[^>]+>')          # the IMDB files are full of <br />
_DIGITS = re.compile(r'\d+')
# <num> has to be listed first, otherwise the '<' is eaten by the last branch
_TOKEN = re.compile(r'<num>|[a-z]+')

# applied right after lower-casing, before tokenisation: this turns the negation
# hidden inside a contraction into a standalone token, so "don't" and "do not"
# end up in the same form
_CONTRACTION_RULES = [
    ("won't", 'will not'),
    ("can't", 'can not'),
    ("shan't", 'shall not'),
    ("n't", ' not'),
    ("'re", ' are'),
    ("'ve", ' have'),
    ("'ll", ' will'),
    ("'m", ' am'),
    ("'s", ' is'),
    ("'d", ' would'),
]

# "not" / "never" ... are the single most informative words for sentiment, so they
# are removed from sklearn's list before it is used as a stop word set
NEGATIONS = {'not', 'no', 'never', 'none', 'nobody', 'nothing',
             'neither', 'nor', 'nowhere', 'cannot', 'without'}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS


def clean_text(text, lowercase=True, strip_html=True,
               normalize_digits=True, remove_stopwords=False):
    """raw review -> list of tokens"""
    if strip_html:
        text = _HTML_TAG.sub(' ', text)
    if lowercase:
        text = text.lower()

    for pattern, replacement in _CONTRACTION_RULES:
        text = text.replace(pattern, replacement)

    # digits carry almost no sentiment but create a huge, sparse vocabulary
    if normalize_digits:
        text = _DIGITS.sub(' <num> ', text)

    tokens = _TOKEN.findall(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


def read_text_file(path):
    """the collection is mostly utf-8, a few files are latin-1"""
    for encoding in ('utf-8', 'latin-1'):
        try:
            with open(path, encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    return ''


# =====================================================================
# dataset loader
# =====================================================================
class Dataset_Loader_Classification(dataset):
    data = None

    # which sub folder holds which split, under dataset_source_folder_path
    split_folders = {'train': 'train', 'test': 'test'}
    # every sub folder of a split is one class, the folder name maps to the label
    label_folders = {'neg': 0, 'pos': 1}
    split = None

    # ---- tokenizer settings ------------------------------------------
    lowercase = True
    remove_stopwords = False   # keep the negations, see STOP_WORDS above
    min_freq = 2               # a word must appear at least this often to enter the vocab
    max_vocab_size = 20000
    max_len = 256              # tokens kept per review
    truncate = 'head'          # 'head' keeps the beginning, 'tail' keeps the end
    # ---- internal validation split, train split only -------------------
    val_ratio = 0.0        # 0.1 -> 每类留出 10%（1250 条/类）
    split_seed = 2
    val_data = None        # load() 填充，Setting 读取

    # ---- shared vocabulary -------------------------------------------
    # train and test MUST share one vocab, otherwise the two index spaces differ
    # and the accuracy collapses to chance level. Leave it None on the train
    # loader (it builds the vocab), then assign the same object to the test loader.
    vocab = None
    vocab_path = None          # optional: cache the vocab on disk and reuse it

    # ---- debugging ---------------------------------------------------
    max_samples_per_class = None   # set e.g. 200 for a quick round trip

    def __init__(self, dName=None, dDescription=None):
        super().__init__(dName, dDescription)

    def load(self):
        if self.split not in self.split_folders:
            raise KeyError(f"split must be one of {list(self.split_folders)}, got '{self.split}'")

        folder = os.path.join(self.dataset_source_folder_path, self.split_folders[self.split])
        texts, labels = self._read_split(folder)

        token_lists = [clean_text(t, lowercase=self.lowercase, remove_stopwords=self.remove_stopwords)
                       for t in texts]

        train_idx, val_idx = self._split_train_val(labels)
        train_tokens = [token_lists[i] for i in train_idx]

        self._prepare_vocab(train_tokens)        # 词表只看训练部分，避免 val 词进表
        X, lengths = self._encode(train_tokens)
        Y = np.asarray([labels[i] for i in train_idx], dtype=np.int64)

        pad_ratio = 1.0 - lengths.sum() / float(X.size) if X.size else 0.0
        print(f'[{self.dataset_name}] split={self.split} | X={X.shape} ({X.dtype}) | Y={Y.shape} | '
              f'classes={len(self.label_folders)} | pos={Y.mean():.3f} | vocab={len(self.vocab)} | '
              f'tokens mean {lengths.mean():.1f} p95 {np.percentile(lengths, 95):.0f} '
              f'max {lengths.max()} | padding {pad_ratio:.1%}')

        self.data = {'X': X, 'Y': Y}
        self.lengths = lengths

        self.val_data = None
        if val_idx.size:
            X_val, _ = self._encode([token_lists[i] for i in val_idx])
            self.val_data = {'X': X_val,
                             'Y': np.asarray([labels[i] for i in val_idx], dtype=np.int64)}
            print(f'  internal val: {len(train_idx)} train / {len(val_idx)} val')
        return self.data

    # ---- internals ---------------------------------------------------
    def _read_split(self, folder):
        texts, labels = [], []
        for class_name, label in self.label_folders.items():
            class_folder = os.path.join(folder, class_name)
            if not os.path.isdir(class_folder):
                raise FileNotFoundError(f'missing class folder: {class_folder}')

            # sorted() keeps the sample order reproducible across runs
            files = sorted(f for f in os.listdir(class_folder) if f.endswith('.txt'))
            if self.max_samples_per_class:
                files = files[:self.max_samples_per_class]

            for file_name in files:
                texts.append(read_text_file(os.path.join(class_folder, file_name)))
                labels.append(label)

        print(f'  read {len(texts)} files from {os.path.normpath(folder)}')
        return texts, labels

    def _split_train_val(self, labels):
        labels = np.asarray(labels)
        if self.split != 'train' or not self.val_ratio:
            return np.arange(len(labels)), np.empty(0, dtype=np.int64)
        rng = np.random.default_rng(self.split_seed)
        tr, va = [], []
        for label in np.unique(labels):          # 按类分层，避免类别比例漂移
            idx = rng.permutation(np.flatnonzero(labels == label))
            n_val = int(round(len(idx) * self.val_ratio))
            va.append(idx[:n_val])
            tr.append(idx[n_val:])
        return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va))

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
        print(f'  vocab built on train: {len(self.vocab)} words '
              f'(min_freq={self.min_freq}, max_size={self.max_vocab_size})')
        if self.vocab_path:
            self.vocab.save(self.vocab_path)
            print(f'  vocab cached to {self.vocab_path}')

    def _encode(self, token_lists):
        """token ids -> right padded (N, max_len) int64 matrix"""
        n = len(token_lists)
        X = np.full((n, self.max_len), self.vocab.pad_index, dtype=np.int64)
        lengths = np.zeros(n, dtype=np.int64)

        for i, tokens in enumerate(token_lists):
            ids = self.vocab.encode(tokens)
            ids = ids[:self.max_len] if self.truncate == 'head' else ids[-self.max_len:]
            if not ids:                       # an empty review would break the pooling
                ids = [self.vocab.unk_index]
            X[i, :len(ids)] = ids
            lengths[i] = len(ids)

        return X, lengths


# ---- self test -------------------------------------------------------
# run from the project root:  python -m local_code.stage_4_code.Dataset_Loader_Classification
if __name__ == '__main__':
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_folder = os.path.join(project_root, 'data', 'stage_4_data', 'text_classification')
    print('data folder:', data_folder)

    train_obj = Dataset_Loader_Classification('imdb', '')
    train_obj.dataset_source_folder_path = data_folder
    train_obj.split = 'train'
    train_obj.max_samples_per_class = 200
    train_obj.load()

    test_obj = Dataset_Loader_Classification('imdb', '')
    test_obj.dataset_source_folder_path = data_folder
    test_obj.split = 'test'
    test_obj.vocab = train_obj.vocab      # <- the line that matters
    test_obj.load()

    ids = train_obj.data['X'][0][:20]
    print('first 20 ids :', ids.tolist())
    print('decoded      :', ' '.join(train_obj.vocab.itos[i] for i in ids))
    print('label        :', train_obj.data['Y'][0])
