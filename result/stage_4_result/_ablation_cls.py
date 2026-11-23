"""uniform ablation for the report: 4 epochs, seed 2, same split, one factor at a time"""
import subprocess, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
base = ['--cell', 'gru', '--glove', 'tuned', '--pool', 'max', '--bidir',
        '--epochs', '4', '--dropout', '0.3', '--hidden', '128', '--embedding', '100',
        '--batch', '128', '--lr', '1e-3']
runs = [
    ('A baseline (BiGRU+max+Glove)', []),
    ('B cell=rnn',  ['--cell', 'rnn']),
    ('C cell=lstm', ['--cell', 'lstm']),
    ('D pool=mean', ['--pool', 'mean']),
    ('E unidirectional', ['--pool', 'max']),
    ('F glove=none', ['--glove', 'none']),
    ('G glove=frozen', ['--glove', 'frozen']),
]
out = []
for name, extra in runs:
    args = list(base) + extra
    if name.startswith('E'):
        args = [a for a in args if a != '--bidir']
    cmd = [PY, '-u', os.path.join(ROOT, 'result', 'stage_4_result', '_exp_cls2.py'),
           '--tag', name.split()[0]] + args
    r = subprocess.run(cmd, capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith('>>>')]
    print(name, '=>', line[0] if line else ('FAILED: ' + r.stderr[-300:]), flush=True)
    out.append(f'{name}\t{line[0] if line else "FAILED"}')
open(os.path.join(ROOT, 'result', 'stage_4_result', '_ablation_cls.txt'), 'w').write('\n'.join(out))
