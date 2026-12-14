"""Revision-stage descriptive analysis of saved outcomes; no model selection or refitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta
from threadpoolctl import threadpool_limits

def cp(x,n):
    return (0. if x==0 else beta.ppf(.025,x,n-x+1),1. if x==n else beta.ppf(.975,x+1,n-x))

def run(root,out):
    out.mkdir(parents=True,exist_ok=False)
    results=[]; group_rows=[]; date_rows=[]; checks=[]
    for ds,cohort in [('vienna',x) for x in 'ABC']+[('deepsense',x) for x in [1,8]]:
        metrics=pd.read_csv(root/ds/'results/all_metrics.csv')
        if ds=='vienna':
            md=metrics[metrics.operator==cohort].copy(); input_file=root/ds/'data'/('ready' if cohort=='A' else 'locked')/f'{cohort}_test.npz'
            with np.load(input_file) as zz:
                group=zz['cell_id']; dates=zz['date']; powers=zz['power']; rowids=zz['row_id']; B=powers.shape[1]
            z=np.load(root/ds/'results'/cohort/'policy_outcomes.npz')
        else:
            md=metrics[metrics.scenario==cohort].copy(); z=np.load(root/ds/'results'/f'scenario{cohort}_outcomes.npz'); group=z['sequence_id']; rowids=z['row_id']; B=64
        assert md.policy_id.is_unique
        groups,gi=np.unique(group,return_inverse=True); G=len(groups); N=len(group)
        n_by=np.bincount(gi); rng=np.random.default_rng(20261127)
        W=rng.multinomial(G,np.ones(G)/G,size=2000).astype(float)
        denominators=W@n_by
        c_sums=[]; r_sums=[]; f_sums=[]; seq_fails=[]; recs=[]
        for rec in md.to_dict('records'):
            pid=rec['policy_id']; cost=z[pid+'_cost']; regret=z[pid+'_regret']; chosen=z[pid+'_chosen']; fail=regret>rec['delta']+1e-7
            assert cost.shape==regret.shape==chosen.shape==(N,)
            assert np.isfinite(regret).all() and (regret>=-1e-8).all() and (cost>=1).all() and (cost<=B).all() and (chosen>=0).all() and (chosen<B).all()
            assert abs(cost.mean()-rec['mean_queries'])<1e-10
            assert abs(regret.mean()-rec['mean_regret_db'])<1e-10
            assert fail.sum()==rec['violation_count']
            if ds=='vienna':
                mask=z[pid+'_mask'].astype(np.uint64); bits=((mask[:,None]>>np.arange(B,dtype=np.uint64))&1).astype(bool)
                assert np.all(bits.sum(axis=1)==cost)
                assert bits[np.arange(N),chosen].all()
                assert np.allclose(powers[np.arange(N),chosen],np.where(bits,powers,-np.inf).max(axis=1),rtol=0,atol=1e-9)
                assert np.allclose(powers.max(axis=1)-powers[np.arange(N),chosen],regret,rtol=0,atol=1e-9)
            gc=np.bincount(gi,weights=cost); gr=np.bincount(gi,weights=regret); gf=np.bincount(gi,weights=fail); gm=np.zeros(G); np.maximum.at(gm,gi,regret)
            gfail=(gf>0)
            if ds=='deepsense':
                assert gfail.sum()==rec['sequence_failure_count']
            c_sums.append(gc); r_sums.append(gr); f_sums.append(gf); seq_fails.append(gfail)
            row=dict(dataset=ds,cohort=cohort,**rec)
            row.update(n_groups=G,group_unit='cell' if ds=='vienna' else 'sequence',min_queries=int(cost.min()),max_queries=int(cost.max()),full_scan_fraction=float((cost==B).mean()),equal_group_mean_queries=float(np.mean(gc/n_by)),equal_group_mean_regret_db=float(np.mean(gr/n_by)),equal_group_row_violation_rate=float(np.mean(gf/n_by)))
            for k,vals in [('query',cost),('regret_db',regret)]:
                for p,v in zip([25,50,75,90,95,99],np.percentile(vals,[25,50,75,90,95,99])): row[f'{k}_p{p}']=v
            if ds=='deepsense':
                lo,hi=cp(int(gfail.sum()),G); row.update(sequence_failure_iid_cp95_lo=lo,sequence_failure_iid_cp95_hi=hi)
                for g,s,c,r,f,m in zip(groups,n_by,gc,gr,gf,gm):
                    ii=group==g
                    gr_entry=dict(scenario=cohort,policy_id=pid,sequence_id=int(g),n_rows=int(s),mean_queries=c/s,mean_regret_db=r/s,violating_rows=int(f),any_violation=int(f>0),max_regret_db=m,full_scan_fraction=float((cost[ii]==B).mean()))
                    for key,vals in [('query',cost[ii]),('regret_db',regret[ii])]:
                        for quantile,value in zip([25,50,75,90,95,99],np.percentile(vals,[25,50,75,90,95,99])):gr_entry[f'{key}_p{quantile}']=value
                    group_rows.append(gr_entry)
            else:
                for d in np.unique(dates):
                    ii=dates==d
                    date_rows.append(dict(operator=cohort,policy_id=pid,date=d,n_rows=int(ii.sum()),mean_queries=cost[ii].mean(),mean_regret_db=regret[ii].mean(),violation_count=int(fail[ii].sum()),violation_rate=fail[ii].mean(),max_regret_db=regret[ii].max()))
            recs.append(row)
        with threadpool_limits(limits=2):
            for field,sums in [('mean_queries',c_sums),('mean_regret_db',r_sums),('row_violation_rate',f_sums)]:
                boot=W@np.array(sums).T/denominators[:,None]
                lim=np.quantile(boot,[.025,.975],axis=0)
                for j,row in enumerate(recs):row.update({f'{field}_cluster_bootstrap95_lo':lim[0,j],f'{field}_cluster_bootstrap95_hi':lim[1,j]})
            if ds=='deepsense':
                lim=np.quantile(W@np.array(seq_fails).T/G,[.025,.975],axis=0)
                for j,row in enumerate(recs):row.update(sequence_failure_cluster_bootstrap95_lo=lim[0,j],sequence_failure_cluster_bootstrap95_hi=lim[1,j])
        results.extend(recs);checks.append((ds,cohort,len(recs),N,G));z.close()
    df=pd.DataFrame(results)
    e=df['dataset'].eq('deepsense') & df.calibration_unit.eq('sequence')
    df['rank_forces_full_scan']=False
    df.loc[e,'rank_forces_full_scan']=((df.loc[e,'alpha']*(df.loc[e,'calibration_units']+1))<1)
    df['row_bootstrap_is_degenerate']=df.violation_count.eq(0)|df.violation_count.eq(df.n)
    df.to_csv(out/'all_policy_descriptive_metrics.csv',index=False);pd.DataFrame(group_rows).to_csv(out/'deepsense_per_sequence.csv',index=False);pd.DataFrame(date_rows).to_csv(out/'vienna_per_date.csv',index=False)
    print('Checks',checks,'TOTAL',len(df),'all passed')
    pids=['p0526','p0705','p0706','e0217','e0218','e0220','e0289','e0290','e0292','e0301','e0229','e0355']
    cols=['cohort','policy_id','mean_queries','query_p50','query_p95','max_queries','violation_rate','mean_regret_db','regret_db_p95','regret_db_p99','max_regret_db','sequence_failure_count','sequence_failure_iid_cp95_lo','sequence_failure_iid_cp95_hi','mean_queries_cluster_bootstrap95_lo','mean_queries_cluster_bootstrap95_hi','row_violation_rate_cluster_bootstrap95_lo','row_violation_rate_cluster_bootstrap95_hi']
    print(df[df.policy_id.isin(pids)][cols].to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    x=pd.DataFrame(group_rows); print('Failure rows per sequence: GMM row-calibrated / seq-calibrated')
    y=x[x.policy_id.isin(['e0289','e0301'])].pivot(index='sequence_id',columns='policy_id',values='violating_rows');print(y.to_string())
    z=np.load(root/'deepsense/results/scenario8_outcomes.npz');
    bad=np.flatnonzero(z['e0289_regret']>3+1e-7)
    for i in bad:
        print('Failure',int(i),z['row_id'][i],int(z['sequence_id'][i]),[(pid,int(z[pid+'_cost'][i]),float(z[pid+'_regret'][i])) for pid in ['e0289','e0290','e0292','e0217']])
    m=x[(x.scenario==8)&(x.policy_id=='e0289')];print('Test sequence length range',m.n_rows.min(),m.n_rows.max())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.root,a.out)
