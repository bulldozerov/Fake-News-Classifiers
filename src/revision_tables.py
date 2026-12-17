"""Generate LaTeX values from published supplementary outputs."""
import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main(out=ROOT/'paper/revision_values.tex'):
    d=ROOT/'data/revision';b=json.loads((d/'additional_benchmarks.json').read_text())
    df=pd.read_csv(d/'feature_sensitivity.csv')
    valid=df.groupby('seed').branch.nunique();df=df[df.seed.isin(valid[valid==2].index)]
    k=df.seed.nunique();means=df.groupby('branch').mean(numeric_only=True)
    defs={
        'LiarTrainN':str(b['liar_train_n']),'LiarTestN':str(b['liar_test_n']),
        'LiarInF':f"{b['liar_in_domain']['f1']:.4f}",'LiarInA':f"{b['liar_in_domain']['accuracy']:.4f}",
        'LiarMajF':f"{b['liar_test_majority']['f1']:.4f}",'ReverseF':f"{b['reverse_liar_to_isot']['f1']:.4f}",
        'ItemCI':f"$[{b['seed42_paired_item_ci'][0]:.5f}, {b['seed42_paired_item_ci'][1]:.5f}]$",
        'NearCount':str(b['near_duplicate_prefix50_test_count']),'AuditSeeds':str(k),
        'FamilyRaw':f"{means.loc['raw','families_top100']:.1f}",'FamilyClean':f"{means.loc['clean','families_top100']:.1f}",
    }
    coverage=json.loads((d/'data_audit.json').read_text());pooled=b['seed42_pooled']
    defs['MappingRows']=' & '.join(['Original',str(coverage['liar']['real']),str(coverage['liar']['fake']),f"{pooled['raw']['f1']:.4f}",f"{pooled['clean']['f1']:.4f}"])+r'\\'
    for label,key in [('Drop half-true','drop_half_true'),('Strict ends','strict_two')]:
        v=b[key];defs['MappingRows']+=' & '.join([label,str(v['real']),str(v['fake']),f"{v['raw']['f1']:.4f}",f"{v['clean']['f1']:.4f}"])+r'\\'
    defs['SensitivityRows']=''
    for label,key in [('Original','base'),('Narrow','narrow'),('Expanded','expanded'),('Unigram ranking','unigram')]:
        defs['SensitivityRows']+=' & '.join([label]+[f"{100*means.loc[v,key+'_top100_share']:.1f} ({100*means.loc[v,key+'_vocab_share']:.2f})" for v in ('raw','clean')])+r'\\'
    j=b.get('top100_mean_pairwise_jaccard')
    defs['StabilityText']=(f"Mean pairwise top-100 Jaccard overlap is {j['raw']:.3f} raw and {j['clean']:.3f} cleaned." if j and j.get('raw') is not None else "Multi-seed ranking stability is not yet quantified.")
    ranks=pd.read_csv(d/'seed42_raw_ranked.csv').head(10)
    defs['TopFeatures']='; '.join(f"{x.feature} ({x.coefficient:+.2f})" for x in ranks.itertuples())
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(''.join('\\newcommand{\\'+name+'}{'+value+'}\n' for name,value in defs.items()))
    print(f"Revised values generated from {k} matched fits: {out}")
if __name__=='__main__': main()
