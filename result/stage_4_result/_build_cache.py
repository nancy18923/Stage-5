"""build one encoded cache for the IMDB classification experiments.

reading 50k review files takes minutes on this machine, so the matrices are stored
once and every experiment below starts from the .npz instead.
"""
import os
import sys
import pickle
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from local_code.stage_4_code.Dataset_Loader_Classification import Dataset_Loader_Classification

DATA = os.path.join(ROOT, 'data', 'stage_4_data', 'text_classification')
OUT = os.path.join(ROOT, 'result', 'stage_4_result')


def build(max_len, tag):
    tr = Dataset_Loader_Classification('tr', '')
    tr.dataset_source_folder_path = DATA
    tr.split = 'train'
    tr.max_len = max_len
    tr.val_ratio = 0.1
    tr.load()

    te = Dataset_Loader_Classification('te', '')
    te.dataset_source_folder_path = DATA
    te.split = 'test'
    te.max_len = max_len
    te.vocab = tr.vocab
    te.load()

    np.savez_compressed(os.path.join(OUT, f'_cache_{tag}.npz'),
                        Xtr=tr.data['X'], Ytr=tr.data['Y'],
                        Xval=tr.val_data['X'], Yval=tr.val_data['Y'],
                        Xte=te.data['X'], Yte=te.data['Y'])
    with open(os.path.join(OUT, f'_cache_{tag}_vocab.pkl'), 'wb') as f:
        pickle.dump(tr.vocab.itos, f)
    print(f'cache written: {tag} | vocab={len(tr.vocab)} | '
          f'train={len(tr.data["X"])} val={len(tr.val_data["X"])} test={len(te.data["X"])}')


if __name__ == '__main__':
    build(384, 'cls384')
