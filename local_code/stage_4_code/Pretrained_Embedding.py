"""
Streaming loader that turns a GloVe text file into an embedding matrix aligned to
a given vocabulary.

The 2024 GloVe files are 0.8-5 GB text, so the whole file is never held in memory:
every line is parsed and only the rows that the vocabulary actually needs are kept.
The resulting matrix (|vocab| x dim, a few MB) is cached as .npy, so the second run
of a script is instant.
"""

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import os
import hashlib

import numpy as np


def _cache_path(cache_dir, path, itos, dim):
    """one cache file per (glove file, dim, vocabulary); the hash covers the words"""
    digest = hashlib.md5('|'.join(itos).encode('utf-8')).hexdigest()[:12]
    base = os.path.splitext(os.path.basename(path))[0][:40]
    return os.path.join(cache_dir, f'{base}_{dim}d_{len(itos)}_{digest}.npy')


def load_pretrained_matrix(path, itos, dim=None, cache_dir=None, verbose=True):
    """read `path` and return (matrix, hits)

    matrix : float32 array of shape (len(itos), dim), row i matches itos[i]
             (rows for <pad>/<unk> and for unseen words stay all-zero)
    hits   : number of vocabulary words that were found in the file
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f'glove file not found: {path}')

    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache = _cache_path(cache_dir, path, itos, dim or 0)
        if os.path.isfile(cache):
            matrix = np.load(cache)
            if verbose:
                filled = int((np.abs(matrix).sum(axis=1) > 0).sum())
                print(f'  glove cache hit: {cache} | {filled}/{len(itos)} rows filled, '
                      f'{matrix.shape[1]}d')
            return matrix, int((np.abs(matrix).sum(axis=1) > 0).sum())

    # a word may be stored with a different case than the lowercased vocab
    wanted = {}
    for i, w in enumerate(itos):
        if w in ('<pad>', '<unk>'):
            continue
        wanted[w] = i
        if w.lower() != w:
            wanted.setdefault(w.lower(), i)

    first = None
    found = {}
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.rstrip().split(' ')
            if len(parts) < 3:
                continue
            idx = wanted.get(parts[0])
            if idx is None:
                continue
            try:
                vec = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                # phrase entries ("new york 0.1 ...") do not parse; skip them
                continue
            if dim is None:
                dim = len(vec)
            if len(vec) != dim:
                continue
            if first is None:
                first = len(vec)
            found[idx] = vec

    if dim is None:
        raise ValueError('cannot infer the vector size: no vocabulary word was found')

    matrix = np.zeros((len(itos), dim), dtype=np.float32)
    for idx, vec in found.items():
        matrix[idx] = vec

    if verbose:
        seen = len(itos) - 2
        print(f'  glove loaded: {len(found)}/{seen} vocab words covered '
              f'({len(found) / max(seen, 1):.1%}), dim={dim}')

    if cache_dir is not None:
        np.save(_cache_path(cache_dir, path, itos, dim), matrix)
    return matrix, len(found)
