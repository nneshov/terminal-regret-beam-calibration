"""N1 cross-run check of the actual A-development evaluation decisions.

The original direct CRC solver is unchanged and checks its two solutions on
validation and development-evaluation records. Its CSV does not store individual
outcomes. The 18 matching fixed-reference policies in the archived Vienna A
outcomes do store those arrays. Reconstruct the stopped decisions using the
newly computed multipliers and the original functions, and compare both solvers
against these frozen arrays. Nothing is written into the historical tree.
"""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from verify_direct_crc_equivalence import stopped_outcome


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage2',type=Path,required=True)
    p.add_argument('--crc-current',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();stage=a.stage2.resolve();out=a.out.resolve()
    if out==stage or stage in out.parents:raise ValueError('Output inside historical stage')
    sys.path.insert(0,str(stage))
    from data.dataset_io import load_split
    from benchmark.primitives import generate_paths
    from calibration import normalize_scales
    frame=pd.read_csv(a.crc_current,float_precision='round_trip')
    policies=json.loads((stage/'frozen/POLICIES.json').read_text())
    raw=load_split('A','test')
    data={'powers':raw['power'],'date':raw['date'],'cell':raw['cell_id'],'row_id':raw['row_id']}
    tol_q,tol_regret=1e-12,1e-9
    failures=[];checks=[];seen=set()
    with np.load(stage/'results/A/policy_outcomes.npz',allow_pickle=False) as frozen:
        for model_id,group in frame.groupby('model_id',sort=False):
            model=joblib.load(stage/'models/A'/f'{model_id}.joblib')
            trace=normalize_scales(generate_paths(data,model,'ucb',1.0,0.0))
            for row in group.to_dict('records'):
                delta,alpha=float(row['delta_db']),float(row['alpha'])
                matched=[x for x in policies if x.get('operator')=='A' and x.get('analysis')=='fixed_reference' and x.get('kind')=='threshold' and x.get('model_id')==model_id and x.get('acquisition')=='ucb' and x.get('beta')==1.0 and x.get('acquisition_delta')==0.0 and x.get('calibration')=='critical' and x.get('delta')==delta and x.get('alpha')==alpha]
                if len(matched)!=1:raise AssertionError(('unique fixed reference',model_id,delta,alpha,len(matched)))
                policy=matched[0];pid=policy['policy_id'];seen.add(pid)
                for name in ('q_rank','q_direct'):
                    q=float(row[name]);depth,chosen,regret=stopped_outcome(trace,delta,q)
                    mask=trace.prefix_masks[np.arange(len(depth)),depth]
                    actual={'cost':depth+1,'chosen':chosen,'mask':mask,'regret':regret}
                    diffs={}
                    for key,x in actual.items():
                        y=frozen[pid+'_'+key]
                        if x.shape!=y.shape:raise AssertionError(('shape',pid,key))
                        diffs[key]=int(np.count_nonzero(~np.isclose(x,y,rtol=0,atol=tol_regret))) if key=='regret' else int(np.count_nonzero(x!=y))
                    qmatch=bool(np.isclose(q,policy['q_stop'],rtol=0,atol=tol_q))
                    check={'policy_id':pid,'solver':name,'rows':len(depth),'threshold_matches':qmatch,'different_elements':diffs,'max_absolute_regret_difference_db':float(np.max(np.abs(regret-frozen[pid+'_regret'])))}
                    checks.append(check)
                    if not qmatch or any(diffs.values()):failures.append(check)
    if len(seen)!=18 or len(checks)!=36:raise AssertionError('Expected 18 distinct fixed policies and two solutions each')
    report={'scope':'previously examined Vienna A development-evaluation records only; not a new independent test','configurations':len(seen),'solutions':len(checks),'record_decisions_compared':sum(x['rows'] for x in checks),'discrete_fields':['cost','chosen','mask'],'threshold_absolute_tolerance':tol_q,'regret_absolute_tolerance_db':tol_regret,'checks':checks,'failures':failures,'passed':not failures}
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))
    if failures:raise SystemExit('Archived CRC decision comparison failed')


if __name__=='__main__':main()
