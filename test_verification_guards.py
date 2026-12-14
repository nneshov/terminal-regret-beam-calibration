"""Targeted CLI regression tests for v3.1 N1/N2.

Uses the actual comparison and reporting functions. Expensive child fitting and
solver calls alone are replaced in these small, controlled fixtures. The real
CRC solver and the historical data/models/policies are not edited. Run the
real CRC command separately and pass its generated CSV to --crc-current.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import workflow as w


def crc_fixture(case, out, source):
    frame = pd.read_csv(source, float_precision='round_trip')
    if case == 'crc_diagnostics':
        frame.loc[0, 'affine_event_candidates'] += 7
        frame.loc[0, 'direct_loss_evaluations'] += 1
        frame.loc[0, 'multiplier_bitwise_equal'] = not bool(frame.loc[0, 'multiplier_bitwise_equal'])
    elif case == 'crc_threshold':
        frame.loc[0, ['q_rank', 'q_direct']] += 1e-5
    elif case == 'crc_failure_count':
        frame.loc[0, 'calibration_failures'] -= 1
        frame.loc[0, 'corrected_empirical_risk'] = (frame.loc[0, 'calibration_failures']+1)/(frame.loc[0, 'validation_rows']+1)
    elif case == 'crc_outcome_flag':
        frame.loc[0, 'test_outcomes_identical'] = False
    elif case == 'crc_configuration':
        frame.loc[0, 'delta_db'] = 2.0
    elif case == 'crc_rank':
        frame.loc[0, 'validation_rows'] += 1
        frame.loc[0, 'corrected_empirical_risk'] = (frame.loc[0, 'calibration_failures']+1)/(frame.loc[0, 'validation_rows']+1)
    else:
        raise ValueError(case)

    real_cmd = w.cmd

    def child_solver(output, name, script, *args, **kwargs):
        if name == 'crc_archived_decisions':
            return real_cmd(output, name, script, *args, **kwargs)
        assert name == 'direct_crc'
        d = output/'diagnostic'
        d.mkdir()
        frame.to_csv(d/'direct_crc_equivalence.csv', index=False)

    with patch.object(w, 'cmd', child_solver), patch.object(sys, 'argv', [str(w.ROOT/'workflow.py'), 'crc', '--out', str(out)]):
        w.main()


def train_fixture(case, out):
    ds = 'vienna' if case.startswith('vienna_') else 'deepsense'
    fixture = out.parent/(out.name+'_inputs')
    fixture.mkdir()
    stage = fixture/('encore6g_sensors_stage2' if ds=='vienna' else 'encore6g_sensors_stage3')
    stage.mkdir()
    for directory in ['frozen', 'models', 'results']:
        (stage/directory).mkdir()
    if ds == 'vienna':
        for directory in ['development','development_mixture_exact','development_boosting','development_batch','data/locked','data/ready']:
            (stage/directory).mkdir(parents=True)
    else:
        (stage/'data').mkdir()
        (stage/'data/TEST_UNLOCK.json').write_text('{}\n')
    policies = [{'policy_id':'fixture-0','kind':'threshold','q_stop':1.25,'budget':2},
                {'policy_id':'fixture-1','kind':'threshold','q_stop':1.50,'budget':3}]
    w.write(stage/'frozen/POLICIES.json', policies)
    original = {'chosen':np.array([[0,1],[1,0]],dtype=np.int64),
                'costs':np.array([[1,2],[2,1]],dtype=np.int64),
                'regrets':np.array([[.25,.5],[1.,0.]],dtype=np.float64)}

    def outcome_paths(root):
        if ds=='vienna':return [root/f'results/{op}/policy_outcomes.npz' for op in 'ABC']
        return [root/f'results/scenario{sc}_outcomes.npz' for sc in (1,8)]

    def make_outcomes(root, changed):
        for idx,path in enumerate(outcome_paths(root)):
            path.parent.mkdir(parents=True,exist_ok=True)
            arrays={key:value.copy() for key,value in original.items()}
            if changed and idx==0:
                if case.endswith('_outcome_discrete'):arrays['chosen'][0,0]=1
                elif case.endswith('_outcome_shape'):arrays['regrets']=arrays['regrets'][:1]
                else:arrays['regrets'][0,0]+=1e-4
            np.savez(path,**arrays)
    make_outcomes(stage,False)

    def child_copy(source, output, inputs=None):
        assert source==stage
        target=output/stage.name
        shutil.copytree(source,target)
        return target

    def child_training(output,name,script,*args,**kwargs):
        target=output/stage.name
        if name in ('freeze_vienna','train_deepsense'):
            target.joinpath('frozen').mkdir(exist_ok=True)
            new=[dict(p) for p in policies]
            if case.endswith('_policy_config'):new[0]['q_stop']+=.01
            elif case.endswith('_policy_id'):new[0]['policy_id']='changed-id'
            elif case.endswith('_policy_count'):new.pop()
            elif case.endswith('_policy_order'):new.reverse()
            w.write(target/'frozen/POLICIES.json',new)
        elif name.startswith('evaluate_refitted_'):
            make_outcomes(target,'_outcome' in case)

    def child_seal(stage,ds):
        pass

    w.release_verify()
    argv=[str(w.ROOT/'workflow.py'),'train','--out',str(out),'--datasets',ds,'--evaluate-refits']
    with patch.object(w, 'V' if ds=='vienna' else 'D', stage), \
         patch.object(w,'copy_stage',child_copy), patch.object(w,'cmd',child_training), \
         patch.object(w,'retrospective_seal',child_seal), patch.object(w,'release_verify',lambda:None), \
         patch.object(sys,'argv',argv):
        w.main()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--crc-current',type=Path,required=True)
    p.add_argument('--child')
    a=p.parse_args();out=a.out.resolve();source=a.crc_current.resolve()
    if a.child:
        if a.child.startswith('crc_'):crc_fixture(a.child,out,source)
        else:train_fixture(a.child,out)
        return
    w.fresh(out)
    cases={
        'crc_diagnostics':True,'crc_threshold':False,'crc_failure_count':False,
        'crc_outcome_flag':False,'crc_configuration':False,'crc_rank':False,
        'vienna_positive':True,'deepsense_positive':True,
        'vienna_policy_config':False,'deepsense_policy_id':False,
        'vienna_policy_count':False,'deepsense_policy_order':False,
        'vienna_outcome_regret':False,'deepsense_outcome_discrete':False,
        'deepsense_outcome_shape':False,
    }
    results=[]
    for name,expected in cases.items():
        dest=out/name
        command=[sys.executable,'-B',str(Path(__file__).resolve()),'--out',str(dest),'--crc-current',str(source),'--child',name]
        cp=subprocess.run(command,cwd=w.ROOT,env=w.ENV,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/(name+'.log')).write_text(cp.stdout)
        report_path=dest/'RESULT.json'
        report=w.read(report_path) if report_path.exists() else None
        passed=report is not None and report.get('passed') is expected and ((cp.returncode==0)==expected)
        if report is not None and not expected:
            if name.startswith('crc_'):
                passed=passed and bool(report['errors']) and 'CRC scientific comparison failed' in cp.stdout
            else:
                passed=passed and bool(report['verification_failures']) and 'Refit reproduction failed' in cp.stdout
        if name=='crc_diagnostics' and report is not None:
            passed=passed and any(d['reference']!=d['current'] for d in report['diagnostics'])
        results.append({'case':name,'expected_success':expected,'exit_status':cp.returncode,'result_written':report is not None,'passed':bool(passed),'command':command,'result':report})
        print(f'{name}: exit {cp.returncode}, expected {"success" if expected else "failure"}, {"PASS" if passed else "FAIL"}',flush=True)
    report={'scope':'controlled comparison/control-flow regression fixtures; not full training or a new scientific experiment','cases':results,'passed':all(r['passed'] for r in results)}
    w.write(out/'RESULT.json',report)
    if not report['passed']:raise SystemExit('A targeted guard test failed')


if __name__=='__main__':main()
