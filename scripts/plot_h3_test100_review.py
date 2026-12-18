#!/usr/bin/env python3
"""Plot saved Test100 summaries only; run with the H1 metrics interpreter."""
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.h3.common import checked, digest, publish
os.environ.setdefault('MPLCONFIGDIR', '/tmp/h3_test100_review_matplotlib')
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt'] = 'h3_test100_review_20261215'
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def main():
    out = ROOT/'outputs/evaluation/h3_stability_20261214_02/test100_review_20261215'
    s = checked(out/'summary.json'); methods = list(s['methods'])
    colors = ['#CC6677']*3 + ['#4477AA']*2 + ['#228833']*2
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), layout='constrained')
    for ax, field, title in zip(axes, ['embedding_jitter','rvq_flip_rate'],
                              ['Embedding jitter (1 - cosine similarity)', 'RVQ6: fraction of levels changed']):
        means = np.array([s['methods'][m]['primary'][field] for m in methods])
        ci = np.array([s['methods'][m]['overall_ci95'][field]['ci95'] for m in methods])
        ax.barh(range(7), means, color=colors, alpha=.9)
        ax.errorbar(means, range(7), xerr=np.stack([means-ci[:,0], ci[:,1]-means]),
                    fmt='none', ecolor='#222222', capsize=3)
        ax.set_yticks(range(7), [m+' '+s['labels'][m] for m in methods]); ax.invert_yaxis()
        ax.set_title(title); ax.set_xlabel('Lower means more stable on this fixed perturbation set')
        ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True)
        if field == 'rvq_flip_rate':
            ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(PercentFormatter(1))
        else:
            ax.set_xlim(0, .19)
    fig.suptitle('H3 Test100: primary 7 perturbations x 3 severities\n100 images / 93 annotation groups; group-bootstrap 95% CIs (unadjusted)', fontsize=12)
    for suffix in ['png', 'svg']:
        kwargs = {'metadata': {'Date': None}} if suffix == 'svg' else {}
        fig.savefig(out/('primary_summary.'+suffix), dpi=160, **kwargs)
    plt.close(fig)
    publish(out/'figures.json', {'summary_sha256': digest(out/'summary.json'),
        'script_sha256': digest(__file__), 'matplotlib_version': matplotlib.__version__,
        'files': {name: digest(out/name) for name in ['primary_summary.png','primary_summary.svg']}})
    print('Saved primary_summary.png/svg; no inference.')


if __name__ == '__main__': main()
