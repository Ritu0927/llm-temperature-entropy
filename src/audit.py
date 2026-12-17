"""Verify a private export locally. Only aggregate statistics leave memory."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def evaluate(sequence):
    s = ''.join(filter(str.isalpha, sequence))
    p = [n / len(s) for n in Counter(s).values()]
    bits = -sum(x * math.log2(x) for x in p)
    for k in range(1, min(12, len(s) // 4) + 1):
        if s.endswith(s[-k:] * 4):
            return bits, 'fixed' if k == 1 else 'periodic'
    return bits, 'disordered'


def audit(root):
    cfg = json.loads(Path('config/sweep.json').read_text())
    d = pd.read_csv(root / 'unique_model_runs.csv', keep_default_na=False)
    keys = ['model', 'prompt_id', 'temperature']
    grid = pd.MultiIndex.from_product([cfg['models'], range(1, cfg['prompt_count']+1),
                                       cfg['temperatures']], names=keys)
    pd.testing.assert_index_equal(d.set_index(keys).index.sort_values(), grid.sort_values())
    assert set(d.source) == {'fresh_symbolic_sweep'}
    assert d.groupby('prompt_id').prompt.nunique().eq(1).all() and d.prompt.nunique() == 10
    raw = pd.concat(pd.read_csv(f, keep_default_na=False) for f in root.glob('*_temperature_sweep.csv'))
    raw.model = raw.model.map({v:k for k,v in cfg['models'].items()})
    cols = ['model','prompt','temperature','symbol_sequence','text_response']
    def ordered(frame):
        return frame[cols].sort_values(cols[:3]).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(raw), ordered(d.rename(columns={'Text_Response':'text_response'})))
    bits, regimes = zip(*map(evaluate, d.symbol_sequence))
    np.testing.assert_allclose(bits, d.symbol_entropy, atol=1e-12, rtol=0)
    assert list(regimes) == list(d.regime)
    d['disorder'] = d.regime.eq('disordered')
    first = d[d.disorder].groupby(['model','prompt_id']).temperature.min()
    assert len(first) == 80
    ref = pd.read_csv(root / 'unique_model_phase_transition_summary.csv', index_col=0)
    summary = pd.read_csv(root / 'unique_model_summary.csv', index_col=0)
    means = first.groupby(level=0).mean()
    np.testing.assert_allclose(means, ref.loc[means.index,'mutation_temperature_T_star_mean'])
    for col, metric in [('symbol_entropy','mean_symbol_entropy'),('disorder','disordered_share')]:
        values = d.groupby('model')[col].mean().round(3)
        np.testing.assert_allclose(values, summary.loc[values.index,metric])
    cells = d.groupby(['model','temperature']).agg(n=('prompt_id','size'),
        bits=('symbol_entropy','mean'), disorder=('disorder','mean')).reset_index()
    cells.to_csv('results/curves.csv', index=False)
    means.round(3).to_csv('results/onset.csv',header=['mean_first_disorder'])
    print('Verified', len(d), 'runs and', len(first), 'first crossings.')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
