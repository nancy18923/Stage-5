"""joke-LM sweep with the new knobs (vocab / tying / glove). Writes nothing official."""
import os
import sys
import argparse
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from local_code.stage_4_code.Dataset_Loader_Generation import Dataset_Loader_Generation
from local_code.stage_4_code.Method_RNN_Generation import Method_RNN_Generation

DATA = os.path.join(ROOT, 'data', 'stage_4_data', 'text_generation')
GLOVE50 = os.path.join(ROOT, 'data', 'glove', 'wiki_giga_2024_50_MFT20_vectors_seed_123_'
                                       'alpha_0.75_eta_0.075_combined.txt')
GLOVE100 = os.path.join(ROOT, 'data', 'glove', 'wiki_giga_2024_100_MFT20_vectors_seed_2024_'
                                        'alpha_0.75_eta_0.05.050_combined.txt')
CACHE = os.path.join(ROOT, 'data', 'glove', '_cache')


def build(mf, stride, max_len):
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
    return tr, va


def run(name, cell='lstm', mf=2, stride=2, max_len=32, lr=1e-3, epochs=60, patience=8,
        emb=64, hid=64, do=0.3, wd=0.0, tie=True, glove=None, glove_dim=None, seed=2):
    np.random.seed(seed)
    torch.manual_seed(seed)
    tr, va = build(mf, stride, max_len)

    m = Method_RNN_Generation(f'exp-{name}', '')
    m.cell_type = cell
    m.vocab = tr.vocab
    m.max_len = max_len
    m.max_epoch = epochs
    m.learning_rate = lr
    m.dropout = do
    m.weight_decay = wd
    m.embedding_dim = emb
    m.hidden_dim = hid
    m.tie_weights = tie
    m.early_stop_patience = patience
    m.scheduler_name = 'plateau'
    m.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    m.model_path = None
    m.sample_prompts = []
    if glove:
        m.pretrained_path = glove
        m.pretrained_dim = glove_dim
        m.glove_cache_dir = CACHE
    m.data = {'train': tr.data, 'val': va.data, 'test': va.data}
    m.run()
    ppl = float(np.exp(m.best_val_loss))
    print(f'>>> {name:34s} vocab={len(tr.vocab):5d} win={len(tr.data["X"]):5d} '
          f'params={sum(p.numel() for p in m.parameters())/1e3:6.0f}k '
          f'ep={m.best_epoch:2d}/{m.stop_epoch:2d} ppl={ppl:7.2f}', flush=True)
    return ppl


if __name__ == '__main__':
    print(f'cuda={torch.cuda.is_available()}')
    run('A tie lstm', cell='lstm')
    run('B tie gru', cell='gru')
    run('C tie rnn', cell='rnn')
    run('D no-tie lstm', cell='lstm', tie=False, emb=64, hid=128)
    run('E tie lstm do0.4', cell='lstm', do=0.4)
    run('F tie lstm glove50', cell='lstm', emb=50, hid=50, glove=GLOVE50,
        glove_dim=50)
    run('G tie lstm ep120', cell='lstm', epochs=120, patience=15)
