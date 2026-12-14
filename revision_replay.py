"""Post-test revision audit. Frozen model/threshold/path decisions are never changed."""
import argparse, sys, json, time, platform, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits, threadpool_info


def main(root, out):
    out.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(root),str(root/'vienna'),str(root/'deepsense')]
    from reproduce import load, read
    import generalized_replay as g
    import external_comparators as e
    from benchmark import primitives as v
    import calibration as vc
    import general_mixture, mixture_model, learned_baseline
    policies=read(root/'deepsense/frozen/POLICIES.json')
    n_p=0; n_r=0; trace_rows=[]; fail_summary=[]; group_rows=[]; scores_rows=[]
    for unit in (1,8):
        data=load(root,'deepsense',unit,'test'); cal=load(root,'deepsense',unit,'validation'); P=data['powers']; ids=data['sequence_id']; N,B=P.shape
        frozen=np.load(root/f'deepsense/results/scenario{unit}_outcomes.npz',allow_pickle=False)
        models={}; paths={}; batches={}; ranks={}; calpaths={}
        own=[p for p in policies if p['scenario']==unit]
        for p in own:
            mid=p.get('model_id'); kind=p['kind']; delta=p['delta']; pid=p['policy_id']
            if kind not in ('static','full') and mid not in models:
                models[mid]=joblib.load(root/f'deepsense/models/{unit}/{mid}.joblib')
            if kind in ('sequential','fixed_budget'):
                if mid not in paths:
                    paths[mid]=g.generate_paths(data,models[mid],'ucb',1.,max_adaptive_queries=16)
                path=paths[mid]
                result=e.fixed_budget_result(path,p['budget'],delta) if kind=='fixed_budget' else g.evaluate_paths(path,delta,float(p['q_stop']))
            elif kind=='batch':
                key=(mid,p['initial_count'])
                if key not in batches: batches[key]=e.batch_predictions(data,models[mid],p['initial_count'])
                result=e.evaluate_batch(batches[key],delta,float(p['q_stop']))
            else:
                key=tuple(p['rank'])
                if key not in ranks: ranks[key]=e.rank_trace(data,key)
                result=e.fixed_budget_result(ranks[key],p['budget'],delta)
            cost=result['cost']; choice=result['chosen']; regret=result['regret_db']; mask=result['queried_mask']; order=result['query_order']
            bits=np.array([[(int(m)>>b)&1 for b in range(B)] for m in mask],dtype=bool)
            assert (bits.sum(1)==cost).all() and bits[np.arange(N),choice].all()
            assert np.allclose(P[np.arange(N),choice],np.where(bits,P,-np.inf).max(1),rtol=0,atol=1e-10)
            assert np.allclose(P.max(1)-P[np.arange(N),choice],regret,rtol=0,atol=1e-10)
            for i,(row,m,c) in enumerate(zip(order,mask,cost)):
                paid=row[:c]; assert len(set(paid))==c and sum(1<<int(b) for b in paid)==int(m) and (row[c:]==-1).all()
            for field,suffix in [('cost','cost'),('chosen','chosen'),('regret_db','regret')]:
                assert np.allclose(result[field],frozen[pid+'_'+suffix],rtol=0,atol=1e-9)
            n_p+=1;n_r+=N
            for seq in np.unique(ids):
                ix=ids==seq; r=regret[ix]; c=cost[ix]; bad=r>delta+1e-7
                rec=dict(scenario=unit,policy_id=pid,sequence_id=int(seq),n_rows=int(ix.sum()),mean_queries=c.mean(),mean_regret_db=r.mean(),violating_rows=int(bad.sum()),any_violation=int(bad.any()),max_regret_db=r.max(),full_scan_fraction=float((c==B).mean()))
                for name,x in [('query',c),('regret_db',r)]:
                    for q in (25,50,75,90,95,99):rec[f'{name}_p{q}']=np.percentile(x,q)
                group_rows.append(rec)
            if unit==8 and pid in ('e0289','e0217'):
                cp=g.generate_paths(cal,models[mid],'ucb',1.,max_adaptive_queries=16);calpaths[mid]=cp
                cs=g.critical_scores(cp,delta); gs=e.group_max_scores(cs,cal['sequence_id']); assert np.isclose(g.rank_threshold(gs,.05),float(p['q_stop']),rtol=0,atol=1e-12)
                for s in np.unique(cal['sequence_id']):scores_rows.append(dict(model=mid,split='calibration',sequence_id=int(s),n_rows=int((cal['sequence_id']==s).sum()),score=float(cs[cal['sequence_id']==s].max())))
                ts=g.critical_scores(path,delta); T=g.prefix_thresholds(path,delta)
                for s in np.unique(ids):scores_rows.append(dict(model=mid,split='test',sequence_id=int(s),n_rows=int((ids==s).sum()),score=float(ts[ids==s].max())))
                if pid=='e0289':
                    failures=np.flatnonzero(regret>delta+1e-7)
                    q=float(p['q_stop'])
                    for i in failures:
                        first=int(np.flatnonzero(path.prefix_regret[i]<=delta+1e-7)[0]); stop=int(result['prefix_index'][i]); glob=int(np.argmax(P[i])); seq=int(ids[i]); rowid=str(data['row_id'][i]);
                        fail_summary.append(dict(sequence_id=seq,row_id=rowid,sequence_length=int((ids==seq).sum()),stopped_cost=int(cost[i]),regret_db=regret[i],first_sufficient_cost=int(path.prefix_cost[first]),q=q,critical_score=float(ts[i]),calibration_max_score=float(gs.max()),global_best_beam=glob,returned_beam=int(choice[i]),stopped_max_upper=float((path.prefix_excess_mean[i,stop]+q*path.prefix_excess_sd[i,stop]).max()),best_hidden_mean=float(path.prefix_excess_mean[i,stop,glob]),best_hidden_sd=float(path.prefix_excess_sd[i,stop,glob]),best_hidden_upper=float(path.prefix_excess_mean[i,stop,glob]+q*path.prefix_excess_sd[i,stop,glob]),best_hidden_actual=float(P[i,glob]-P[i,choice[i]])))
                        for k in range(min(first+1,path.n_prefixes)):
                            hidden=np.isfinite(path.prefix_excess_mean[i,k]); upper=path.prefix_excess_mean[i,k]+q*path.prefix_excess_sd[i,k];
                            trace_rows.append(dict(sequence_id=seq,row_id=rowid,depth=k+1,cost=int(path.prefix_cost[k]),new_beam=int(path.query_order[i,path.prefix_cost[k]-1]) if path.prefix_cost[k]<=16 else -1,selected_beam=int(path.prefix_choice[i,k]),regret_db=float(path.prefix_regret[i,k]),threshold=float(T[i,k]),q=q,max_upper=float(upper.max()),best_hidden_actual_gain=float(P[i,glob]-P[i,path.prefix_choice[i,k]]) if hidden[glob] else 0.,best_hidden_upper=float(upper[glob]) if hidden[glob] else np.nan,original_stop=bool(k==stop),sufficient=bool(path.prefix_regret[i,k]<=delta+1e-7)))
        print('External',unit,'checked',len(own),'policies',flush=True)
    pd.DataFrame(group_rows).to_csv(out/'deepsense_per_sequence_full.csv',index=False)
    pd.DataFrame(trace_rows).to_csv(out/'gmm_failure_prefix_trace.csv',index=False)
    pd.DataFrame(fail_summary).to_csv(out/'gmm_failure_summary.csv',index=False)
    pd.DataFrame(scores_rows).to_csv(out/'deepsense_sequence_scores.csv',index=False)
    print(pd.DataFrame(fail_summary).to_string(index=False),flush=True)
    def online(model,query,helper,limit,delta,q):
        B=int(model.n_beams); observed=np.full((1,B),np.nan); mask=0; order=[]; j=int(model.anchor)
        if np.isposinf(q):
            for j in model.rank: observed[0,j]=query(int(j));order.append(int(j))
        else:
            for k in range(1,limit+1):
                assert not (mask>>j)&1
                observed[0,j]=query(j); order.append(j);mask|=1<<j
                if k==B: break
                best,hidden,mean,sd=helper(model,mask,observed)
                if np.max(mean+q*np.maximum(sd,1e-6))<=delta: break
                if k==limit:
                    for j in model.rank:
                        if not ((mask>>int(j))&1):observed[0,j]=query(int(j));order.append(int(j))
                    break
                j=int(hidden[np.argmax((mean+sd)[0])])
        chosen=int(np.nanargmax(observed[0]));return chosen,np.asarray(order)
    timings=[]; raw_timings=[]; checks=0
    for ds,unit in [('vienna',x) for x in 'ABC']+[('deepsense',1),('deepsense',8)]:
        D=load(root,ds,unit,'validation'); x=D['powers']; idx=np.linspace(0,len(x)-1,200,dtype=int); data={'powers':x[idx]}; B=x.shape[1]; limit=B if ds=='vienna' else 16
        for label,mid in [('Gaussian','gaussian_relative_s0.1' if ds=='vienna' else 'gaussian_relative'),('GMM4','mixture_relative_k4_r0.25' if ds=='vienna' else 'gmm4_relative')]:
            model=joblib.load(root/f'{ds}/models/{unit}/{mid}.joblib'); helper=v._conditional_excess if ds=='vienna' else g._conditional_excess
            path=vc.normalize_scales(v.generate_paths(data,model,'ucb',1.,0.)) if ds=='vienna' else g.generate_paths(data,model,'ucb',1.,max_adaptive_queries=limit)
            settings=[('common',1.5)]
            if ds=='deepsense' and unit==8:
                pid='e0217' if label=='Gaussian' else 'e0289'; settings.append(('frozen_sequence',float(next(p['q_stop'] for p in policies if p['policy_id']==pid))))
            for setting,q in settings:
                ref=(v if ds=='vienna' else g).evaluate_paths(path,3.,q)
                model.cache.clear()
                for i,row in enumerate(data['powers']):
                    b,order=online(model,lambda j:row[j],helper,limit,3.,q); c=len(order)
                    assert b==ref['chosen'][i] and c==ref['cost'][i]
                    assert np.array_equal(order,ref['query_order'][i,:c])
                    checks+=1
                for cachemode in ('continuous','clear_each_decision'):
                    model.cache.clear()
                    for row in data['powers'][:20]:online(model,lambda j:row[j],helper,limit,3.,q)
                    vals=[];costs=[]
                    for sample_index,row in enumerate(data['powers']):
                        if cachemode=='clear_each_decision':model.cache.clear()
                        t=time.perf_counter_ns(); b,order=online(model,lambda j:row[j],helper,limit,3.,q); vals.append((time.perf_counter_ns()-t)/1e6);costs.append(len(order))
                        raw_timings.append(dict(dataset=ds,unit=str(unit),model=label,setting=setting,q=q,cache=cachemode,partition='validation' if ds=='vienna' else 'calibration',partition_index=int(idx[sample_index]),row_id=str(D['row_id'][idx[sample_index]]),elapsed_ms=vals[-1],paid_queries=costs[-1],chosen=int(b)))
                    timings.append(dict(dataset=ds,unit=str(unit),B=B,model=label,setting=setting,q=q,cache=cachemode,n=len(vals),median_ms=np.median(vals),p95_ms=np.percentile(vals,95),p99_ms=np.percentile(vals,99),mean_queries=np.mean(costs),max_cache_entries=getattr(model,'max_cache_entries','unbounded')))
            print('Timing',ds,unit,label,flush=True)
    df=pd.DataFrame(timings);df.to_csv(out/'revision_timing.csv',index=False)
    pd.DataFrame(raw_timings).to_csv(out/'revision_timing_samples.csv',index=False)
    print(df.to_string(index=False),flush=True)
    result=dict(external_policies=n_p,external_policy_rows=n_r,callback_decisions_checked=checks,source_hashes_verified=4,refit=False,test_selection=False,new_independent_test=False,software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,joblib=joblib.__version__),cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),threadpools=threadpool_info(),threads=2)
    (out/'revision_checks.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args()
    with threadpool_limits(limits=2):main(a.root,a.out)
