"""Regenerate the revised paper's figures from committed benchmark logs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main(out=ROOT/'reports/figures'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_json(ROOT/'data/raw/test_run.jsonl',lines=True)
    d=d[d.phase=='benchmark'];m=d[(d.record_type=='metrics')&(d.model=='tfidf_logreg')]
    fig,ax=plt.subplots(figsize=(6.7,2.2))
    names=['ISOT raw','ISOT clean','LIAR raw','LIAR clean','LIAR majority'];val=[m[(m.test_set==t)&(m.text_version==v)].f1.mean() for t,v in [('isot_test','raw'),('isot_test','clean'),('liar','raw'),('liar','clean')]]+[d[d.model=='majority_class'].f1.iloc[0]]
    colors=['#335c81','#ed8b49','#335c81','#ed8b49','#808080']
    bars=ax.bar(names,val,color=colors,width=.65)
    ax.bar_label(bars,labels=[f'{v:.4f}' for v in val],padding=3,fontsize=8)
    ax.set_ylim(0,1.13);ax.set_ylabel('Macro-F1 (0–1)');ax.spines[['right','top']].set_visible(False);ax.tick_params(axis='x',labelsize=8)
    fig.tight_layout(pad=.5)
    for ext in ('pdf','png'):fig.savefig(out/f'revised_transfer.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    sh=d[d.record_type=='shares'];fig,ax=plt.subplots(figsize=(3.4,2.25));x=np.arange(4);w=.36
    for i,(v,c) in enumerate([('raw','#335c81'),('clean','#ed8b49')]):
        mean=sh[sh.text_version==v][['top100_source_share','top500_source_share','top1000_source_share','vocab_source_share']].mean()*100
        bars=ax.bar(x+(i-.5)*w,mean,w,label=v.capitalize(),color=c)
        ax.bar_label(bars,labels=[f'{n:.2f}' for n in mean],padding=2,fontsize=6.6)
    ax.set_xticks(x,['Top 100','Top 500','Top 1k','All'],fontsize=8);ax.set_ylabel('Cue share (%)',fontsize=8);ax.set_ylim(0,18);ax.legend(frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False);fig.tight_layout(pad=.4)
    for ext in ('pdf','png'):fig.savefig(out/f'revised_cues.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fig-dir',type=Path,default=ROOT/'reports/figures');main(p.parse_args().fig_dir)
