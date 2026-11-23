"""fast classification experiments on top of the cached matrices (no file IO).

python _exp_cls2.py --tag g1 --glove tuned --epochs 12
"""
import os
import sys
import time
import pickle
import argparse
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from local_code.stage_4_code.Dataset_Loader_Classification import Vocab
from local_code.stage_4_code.Method_RNN_Classification import Method_RNN_Classification

OUT = os.path.join(ROOT, 'result', 'stage_4_result')
GLOVE = os.path.join(ROOT, 'data', 'glove',
                     'wiki_giga_2024_100_MFT20_vectors_seed_2024_'
                     'alpha_0.75_eta_0.05.050_combined.txt')
CACHE = os.path.join(ROOT, 'data', 'glove', '_cache')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='exp')
    p.add_argument('--cell', default='gru')
    p.add_argument('--glove', default='tuned', choices=['none', 'tuned', 'frozen'])
    p.add_argument('--pool', default='mean')
    p.add_argument('--dropout', type=float, default=0.3)
    p.add_argument('--wd', type=float, default=0.0)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--embedding', type=int, default=100)
    p.add_argument('--layers', type=int, default=1)
    p.add_argument('--bidir', action='store_true')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--patience', type=int, default=None)
    p.add_argument('--scheduler', default='none')
    p.add_argument('--seed', type=int, default=2)
    a = p.parse_args()

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    z = np.load(os.path.join(OUT, '_cache_cls384.npz'))
    data = {'train': {'X': z['Xtr'], 'Y': z['Ytr']},
            'val': {'X': z['Xval'], 'Y': z['Yval']},
            'test': {'X': z['Xte'], 'Y': z['Yte']}}
    with open(os.path.join(OUT, '_cache_cls384_vocab.pkl'), 'rb') as f:
        vocab = Vocab(pickle.load(f))

    m = Method_RNN_Classification(f'exp-{a.tag}', '')
    m.vocab = vocab
    m.cell_type = a.cell
    m.max_len = data['train']['X'].shape[1]
    m.max_epoch = a.epochs
    m.learning_rate = a.lr
    m.batch_size = a.batch
    m.hidden_dim = a.hidden
    m.embedding_dim = a.embedding
    m.num_layers = a.layers
    m.bidirectional = a.bidir
    m.pooling = a.pool
    m.dropout = a.dropout
    m.weight_decay = a.wd
    m.scheduler_name = None if a.scheduler == 'none' else a.scheduler
    m.early_stop_patience = a.patience
    m.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.glove != 'none':
        m.pretrained_path = GLOVE
        m.pretrained_dim = a.embedding
        m.glove_cache_dir = CACHE
        m.freeze_embedding = (a.glove == 'frozen')
    m.data = data

    t0 = time.time()
    m.run()
    hist = m.loss_history
    out = m.test(data['test']['X'])
    pred = out['pred_Y'] if isinstance(out, dict) else out
    acc = float((np.asarray(pred) == data['test']['Y']).mean())
    print(f'>>> {a.tag:30s} cell={a.cell} glove={a.glove:6s} pool={a.pool:4s} '
          f'do={a.dropout:g} wd={a.wd:g} hid={a.hidden} bidir={a.bidir} '
          f'| val ' + ' '.join(f'{v:.4f}' for v in hist['test_acc']) +
          f' | best val {max(hist["test_acc"]):.4f}@ep{int(np.argmax(hist["test_acc"]))+1} '
          f'| TEST {acc:.4f} | {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
