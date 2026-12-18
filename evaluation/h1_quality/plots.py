"""Matplotlib figures from saved score tables; no model imports or inference."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .common import METHODS
from .report import LABELS


def make(root):
    root=Path(root)
    result=json.loads((root/'summary.json').read_text())
    with (root/'per_sample.csv').open() as f:
        samples=list(csv.DictReader(f))
    mock=result['measurement_scope'].startswith('MOCK')
    title='MOCK / no H1 measurements' if mock else 'H1 quality / common624'
    colors=plt.get_cmap('tab10')(np.arange(7))

    def intervals(metrics, name):
        measured=[m for m in metrics if m in result['methods']]
        if not measured:
            return
        fig,axes=plt.subplots(1,len(measured),figsize=(6*len(measured),4.8),squeeze=False)
        for ax,metric in zip(axes.flat,measured):
            for index,method in enumerate(METHODS):
                value=result['methods'][metric][method]
                lo,hi=value['mean_ci95']
                ax.vlines(index,lo,hi,color=colors[index],lw=2)
                ax.scatter(index,value['mean'],color=colors[index],s=45,zorder=3)
            ax.set_xticks(range(7),[LABELS[m] for m in METHODS],rotation=40,ha='right')
            ax.set_title(metric+' mean / group-bootstrap 95% CI')
            ax.set_ylabel('Raw predicted score')
            ax.grid(axis='y',alpha=.25)
        fig.suptitle(title)
        fig.tight_layout()
        for ext in ('png','svg'):
            fig.savefig(root/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)

    intervals(('MI','PQ'),'primary_ci')
    intervals(('CE','PC','CU'),'supplementary_ci')
    measured=[m for m in ('MI','PQ') if m in result['methods']]
    if measured:
        fig,axes=plt.subplots(1,len(measured),figsize=(6*len(measured),4.8),squeeze=False)
        for ax,metric in zip(axes.flat,measured):
            values=[[float(row[metric]) for row in samples if row['method']==m] for m in METHODS]
            boxes=ax.boxplot(values,tick_labels=[LABELS[m] for m in METHODS],patch_artist=True)
            for patch,color in zip(boxes['boxes'],colors):
                patch.set_facecolor(color)
                patch.set_alpha(.55)
            ax.tick_params(axis='x',rotation=40)
            ax.set_title(metric+' distribution (outliers retained)')
            ax.set_ylabel('Raw predicted score')
        fig.suptitle(title)
        fig.tight_layout()
        for ext in ('png','svg'):
            fig.savefig(root/('score_distributions.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)


if __name__=='__main__':
    make(sys.argv[1])
