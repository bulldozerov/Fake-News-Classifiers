"""Supplementary peer-review checks; original benchmark is preserved.
Run from repo root after downloading datasets as documented in README.
"""
import argparse, json, re, sys, itertools
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split
from main import load_isot, clean_text, build_model, scores, is_source_specific

ROOT=Path(__file__).resolve().parents[1]
def norm(s): return ' '.join(s.lower().split())
def save(obj,path): path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def rank(model):
    names=model.named_steps['tfidfvectorizer'].get_feature_names_out()
    coefs=model.named_steps['logisticregression'].coef_[0]
    ids=np.argsort(-abs(coefs),kind='stable')
    return pd.DataFrame({'feature':names[ids],'coefficient':coefs[ids]})
def share(names,cues): return float(np.mean([is_source_specific(f,cues) for f in names]))
def bootstrap_statements(y,a,b,seed=42):
    # paired item resampling via multinomial counts of paired outcomes
    counts=np.bincount(4*y+2*a+b,minlength=8)
    draws=np.random.default_rng(seed).multinomial(len(y),counts/len(y),size=10000)
    def f1(d,which):
        lab=(np.arange(8)//4); pred=(np.arange(8)//(2 if which=='raw' else 1))%2
        both=[]
        for c in (0,1):
            tp=d[:,(lab==c)&(pred==c)].sum(1)
            den=d[:,lab==c].sum(1)+d[:,pred==c].sum(1)
            both.append(np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den!=0))
        return (both[0]+both[1])/2
    diff=f1(draws,'clean')-f1(draws,'raw')
    return [float(x) for x in np.quantile(diff,[.025,.975])]
def holm(p):
    p=np.asarray(p); order=np.argsort(p); out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out
def archive_checks(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Archived per-class metrics and Holm correction across all 60 seed-level tests.
    archive=pd.read_json(ROOT/'data/raw/test_run.jsonl',lines=True);bench=archive[archive.phase=='benchmark']
    m=bench[(bench.record_type=='metrics')&(bench.test_set=='liar')&(bench.model=='tfidf_logreg')]
    m.groupby('text_version')[['precision_real','recall_real','precision_fake','recall_fake']].mean().to_csv(out/'liar_class_metrics.csv')
    tests=[]
    for _,r in bench[bench.record_type=='shares'].iterrows():
        for n in (100,500,1000):
            tests.append({'seed':int(r.seed),'branch':r.text_version,'top_n':n,'p':binomtest(round(r[f'top{n}_source_share']*n),n,r.vocab_source_share,alternative='greater').pvalue})
    df=pd.DataFrame(tests);df['p_holm']=holm(df.p);df.to_csv(out/'holm_seed_tests.csv',index=False)
    df.groupby(['branch','top_n'])[['p','p_holm']].max().to_csv(out/'holm_summary.csv')
def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=ROOT/'results/revision');p.add_argument('--seeds',type=int,nargs='+',default=[42,13,21,87,123,7,99,256,314,777]);a=p.parse_args()
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((ROOT/'configs/config.yaml').read_text());d=cfg['data'];cl=cfg['cleaning'];patterns=cl['patterns'];cues=set(cl['source_words'])
    expanded=cues|{'said','according','reported','reporter','news','agency'}
    narrow={'reuters','getty','twitter','http','www','wire','21st'}
    families=[{'reuters','wire','21st'},{'getty','featured','image','screenshot','via','video'},{'twitter','http','www'}]
    isot=load_isot(ROOT/d['isot_true'],ROOT/d['isot_fake'])
    parts=[]
    for path in d['liar']:
        z=pd.read_csv(ROOT/path,sep='\t',header=None,quoting=3,dtype=str).rename(columns={1:'label6',2:'text'})[['label6','text']]
        z['split']=Path(path).stem;parts.append(z)
    liar=pd.concat(parts,ignore_index=True);liar['label']=liar.label6.map(d['liar_label_map']).astype(int)
    for corpus in (isot,liar):
        corpus['clean']=corpus.text.map(lambda t:clean_text(t,patterns))
    def coverage(df):
        before=df.text.map(norm);after=df.clean.map(norm)
        token_re=re.compile(r'(?u)\b\w\w+\b')
        has=before.map(lambda t:bool(set(token_re.findall(t))&cues))
        return {'n':len(df),'real':int((df.label==0).sum()),'fake':int((df.label==1).sum()),
                'regex_changed':int((before!=after).sum()),'has_cue':int(has.sum()),
                'exact_duplicate_rows':int(df.text.duplicated().sum())}
    orig_n=sum(len(pd.read_csv(ROOT/d[key])) for key in ('isot_true','isot_fake'))
    report={'versions':{x:version(x) for x in ['numpy','pandas','scipy','scikit-learn']},'isot':coverage(isot),'liar':coverage(liar),'isot_input_n':orig_n,'isot_removed':orig_n-len(isot),'liar_six_counts':liar.label6.value_counts().to_dict(),'cross_exact_overlap':len(set(isot.text.map(norm))&set(liar.text.map(norm)))}
    print('coverage',report,flush=True);save(report,out/'data_audit.json')
    archive_checks(out)
    # LIAR in-domain reference: official train+validation / test, same binary mapping.
    lt=liar[liar.split!='test'];lv=liar[liar.split=='test']
    base=build_model(cfg['model'],42);base.fit(lt.text,lt.label)
    report2={'liar_in_domain':scores(lv.label,base.predict(lv.text)),'liar_train_n':len(lt),'liar_test_n':len(lv),
             'liar_test_majority':scores(lv.label,np.full(len(lv),lt.label.mode()[0]))}
    rows=[];top_sets={'raw':[],'clean':[]}
    for seed in a.seeds:
        train,test=train_test_split(isot,test_size=cfg['experiment']['test_size'],stratify=isot.label,random_state=seed)
        if seed==42:
            # Long shared prefix is a lightweight near-duplicate screen, not exhaustive.
            prefix=lambda s:' '.join(re.findall(r'\w+',s.lower())[:50])
            prefixes={prefix(t) for t in train.text if len(re.findall(r'\w+',t))>=50}
            shared=sum(prefix(t) in prefixes for t in test.text if len(re.findall(r'\w+',t))>=50)
            report2.update(isot_train_n=len(train),isot_test_n=len(test),near_duplicate_prefix50_test_count=int(shared),
                           reverse_liar_to_isot=scores(test.label,base.predict(test.text)))
        pred={}
        for branch,col in [('raw','text'),('clean','clean')]:
            model=build_model(cfg['model'],seed);model.fit(train[col],train.label)
            pr=model.predict(liar[col]);pred[branch]=pr
            ranked=rank(model);names=ranked.feature.to_numpy();top=names[:100]
            top_sets[branch].append(set(top));uni=[v for v in names if ' ' not in v]
            row={'seed':seed,'branch':branch,'isot_f1':scores(test.label,model.predict(test[col]))['f1'],'liar_f1':scores(liar.label,pr)['f1'],
                 'base_top100_share':share(top,cues),'base_vocab_share':share(names,cues),
                 'narrow_top100_share':share(top,narrow),'narrow_vocab_share':share(names,narrow),
                 'expanded_top100_share':share(top,expanded),'expanded_vocab_share':share(names,expanded),
                 'unigram_top100_share':share(uni[:100],cues),'unigram_vocab_share':share(uni,cues),
                 'families_top100':sum(any(bool(set(f.split())&fam) for f in top) for fam in families)}
            rows.append(row);print('seed',seed,branch,row,flush=True)
            if seed==42:
                ranked.assign(source_cue=ranked.feature.map(lambda f:is_source_specific(f,cues))).to_csv(out/f'seed42_{branch}_ranked.csv',index=False)
        if seed==42:
            y=liar.label.to_numpy();report2['seed42_paired_item_ci']=bootstrap_statements(y,pred['raw'],pred['clean'])
            report2['seed42_pooled']={k:scores(y,v) for k,v in pred.items()}
            for label,mask in [('drop_half_true',liar.label6!='half-true'),('strict_two',liar.label6.isin(['true','false','pants-fire']))]:
                report2[label]={'n':int(mask.sum()),'real':int((liar.loc[mask,'label']==0).sum()),'fake':int((liar.loc[mask,'label']==1).sum()),**{k:scores(y[mask],v[mask]) for k,v in pred.items()}}
            save(report2,out/'additional_benchmarks.json')
        pd.DataFrame(rows).to_csv(out/'feature_sensitivity.csv',index=False)
    report2['top100_mean_pairwise_jaccard']={k:float(np.mean([len(x&y)/len(x|y) for x,y in itertools.combinations(v,2)])) if len(v)>1 else None for k,v in top_sets.items()}
    report2['feature_seeds']=a.seeds
    save(report2,out/'additional_benchmarks.json')
    print('Revision analysis completed',flush=True)
if __name__=='__main__': main()
