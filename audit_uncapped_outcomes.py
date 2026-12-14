"""Post-process the six previously reported uncapped sensitivity policies."""
import argparse, io, zipfile
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

def run(archive,out):
    out.mkdir(parents=True,exist_ok=False)
    p='sensors_beam_calibration_revised/supplement/uncapped64/'
    context=nullcontext(None) if archive.is_dir() else zipfile.ZipFile(archive)
    with context as z:
        m=pd.read_csv(archive/'uncapped64_metrics.csv' if z is None else io.BytesIO(z.read(p+'uncapped64_metrics.csv')))
        zz=np.load(archive/'outcomes_and_orders.npz' if z is None else io.BytesIO(z.read(p+'outcomes_and_orders.npz')),allow_pickle=False)
        seq=zz['test_sequence_id']; groups,gi=np.unique(seq,return_inverse=True); G=len(groups); ng=np.bincount(gi)
        W=np.random.default_rng(20261127).multinomial(G,np.ones(G)/G,2000)
        denom=W@ng; results=[]; group_rows=[]
        for row in m.to_dict('records'):
            name=row['model_id']+'_'+row['calibration']; c=zz[name+'_cost']; r=zz[name+'_regret_db']; f=r>row['delta']+1e-7
            assert abs(c.mean()-row['mean_queries'])<1e-10 and abs(r.mean()-row['mean_regret_db'])<1e-10 and f.sum()==row['violation_count']
            c_s=np.bincount(gi,weights=c);r_s=np.bincount(gi,weights=r);f_s=np.bincount(gi,weights=f); maxima=np.zeros(G);np.maximum.at(maxima,gi,r); n_fail=int((f_s>0).sum());assert n_fail==row['sequence_failure_count']
            row.update(policy_key=name,min_queries=int(c.min()),max_queries=int(c.max()),n_groups=G,group_unit='sequence')
            for k,vals in [('query',c),('regret_db',r)]:
                for q,v in zip([25,50,75,90,95,99],np.percentile(vals,[25,50,75,90,95,99])):row[f'{k}_p{q}']=v
            for k,ss in [('mean_queries',c_s),('mean_regret_db',r_s),('row_violation_rate',f_s)]:
                lo,hi=np.percentile(W@ss/denom,[2.5,97.5]);row[k+'_cluster_bootstrap95_lo']=lo;row[k+'_cluster_bootstrap95_hi']=hi
            row.update(sequence_failure_iid_cp95_lo=0 if n_fail==0 else beta.ppf(.025,n_fail,G-n_fail+1),sequence_failure_iid_cp95_hi=1 if n_fail==G else beta.ppf(.975,n_fail+1,G-n_fail))
            for g,n,cs,rs,fs,mx in zip(groups,ng,c_s,r_s,f_s,maxima):group_rows.append(dict(policy_key=name,sequence_id=g,n_rows=n,mean_queries=cs/n,mean_regret_db=rs/n,violating_rows=int(fs),any_violation=int(fs>0),max_regret_db=mx))
            results.append(row)
    pd.DataFrame(results).to_csv(out/'uncapped_descriptive_metrics.csv',index=False);pd.DataFrame(group_rows).to_csv(out/'uncapped_per_sequence.csv',index=False)
    print(pd.DataFrame(results)[['policy_key','mean_queries','query_p50','query_p95','max_queries','mean_regret_db','sequence_failure_count']].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.archive,a.out)
