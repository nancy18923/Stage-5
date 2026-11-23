"""uniform generation ablation for the report: same corpus knobs, same schedule.

Every row changes exactly one factor of the official configuration:
gru / emb 100 / hid 100 / dropout 0.3 / wd 1e-5 / min_freq 2 / stride 2 / max_len 64
"""
import os
import sys
import time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from local_code.stage_4_code.Dataset_Loader_Generation import Dataset_Loader_Generation
from local_code.stage_4_code.Method_RNN_Generation import Method_RNN_Generation

DATA = os.path.join(ROOT, 'data', 'stage_4_data', 'text_generation')
GLOVE100 = os.path.join(ROOT, 'data', 'glove', 'wiki_giga_2024_100_MFT20_vectors_seed_2024_'
                                             'alpha_0.75_eta_0.05.050_combined.txt')
CACHE = os.path.join(ROOT, 'data', 'glove', '_cache')

BASE = dict(cell='gru', emb=100, hid=100, do=0.3, wd=1e-5, mf=2, stride=2,
            max_len=64, lr=1e-3, epochs=120, patience=25, tie=False, glove=True, seed=2)

_cache = {}


def build(mf, stride, max_len):
    key = (mf, stride, max_len)
    if key in _cache:
        return _cache[key]
    tr = Dataset_Loader_Generation('tr', '')
    tr.dataset_source_folder_path = DATA
    tr.split = 'train'
    tr.min_freq, tr.stride, tr.max_len = mf, stride, max_len
    tr.load()
    va = Dataset_Loader_Generation('va', '')
    va.dataset_source_folder_path = DATA
    va.split = 'val'
    va.max_len = max_len
    va.vocab = tr.vocab
    va.load()
    _cache[key] = (tr, va)
    return tr, va


def run(name, **kw):
    cfg = dict(BASE)
    cfg.update(kw)
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    tr, va = build(cfg['mf'], cfg['stride'], cfg['max_len'])

    m = Method_RNN_Generation(f'ab-{name}', '')
    m.cell_type = cfg['cell']
    m.vocab = tr.vocab
    m.max_len = cfg['max_len']
    m.max_epoch = cfg['epochs']
    m.learning_rate = cfg['lr']
    m.dropout = cfg['do']
    m.weight_decay = cfg['wd']
    m.embedding_dim = cfg['emb']
    m.hidden_dim = cfg['hid']
    m.tie_weights = cfg['tie']
    m.early_stop_patience = cfg['patience']
    m.scheduler_name = 'none'
    m.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    m.model_path = None
    m.sample_prompts = []
    if cfg['glove']:
        m.pretrained_path = GLOVE100
        m.pretrained_dim = 100
        m.glove_cache_dir = CACHE
    m.data = {'train': tr.data, 'val': va.data, 'test': va.data}

    t0 = time.time()
    m.run()
    ppl = float(np.exp(m.best_val_loss))
    acc = float(m.loss_history['test_acc'][m.best_epoch - 1])
    print(f'>>> {name:26s} vocab={len(tr.vocab):5d} win={len(tr.data["X"]):5d} '
          f'params={sum(p.numel() for p in m.parameters())/1e3:5.0f}k '
          f'ep={m.best_epoch:3d}/{m.stop_epoch:3d} val_ppl={ppl:7.2f} '
          f'val_acc={acc:.4f} {time.time()-t0:.0f}s', flush=True)
    return ppl


if __name__ == '__main__':
    rows = [
        ('A baseline (GRU)', {}),
        ('B cell=rnn', dict(cell='rnn')),
        ('C cell=lstm', dict(cell='lstm')),
        ('D no glove', dict(glove=False)),
        ('E stride 1', dict(stride=1)),
        ('F hidden 64', dict(hid=64)),
        ('G tied head', dict(tie=True)),
    ]
    for name, kw in rows:
        run(name, **kw)
