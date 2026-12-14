import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parent
CORE=ROOT/'core'
HIST=ROOT/'historical'
V=HIST/'encore6g_sensors_stage2'
D=HIST/'encore6g_sensors_stage3'
ARTICLE=HIST/'encore6g_sensors_article'
REF=ROOT/'reference'
S=REF/'Supplementary_Tables'
ENV={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','MPLBACKEND':'Agg'}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def fresh(path):
    path=Path(path).resolve()
    if path==ROOT or ROOT in path.parents and path.relative_to(ROOT).parts[0] not in ('runs','inputs'):
        raise ValueError('Output must be outside the released source tree or under runs/ or inputs/')
    path.mkdir(parents=True,exist_ok=False)
    return path


def cmd(out,name,script,*args,cwd=None,threads=1,check=True):
    command=[sys.executable,'-B',str(script),*map(str,args)] if str(script).endswith('.py') else [str(script),*map(str,args)]
    start=time.monotonic()
    print(name,':',' '.join(command),flush=True)
    env={**ENV,'OPENBLAS_NUM_THREADS':str(threads),'OMP_NUM_THREADS':str(threads),'MKL_NUM_THREADS':str(threads)}
    with (out/(name+'.log')).open('x') as log:
        proc=subprocess.run(command,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
    with (out/'commands.jsonl').open('a') as f:
        f.write(json.dumps(dict(name=name,command=command,cwd=str(cwd or Path.cwd()),returncode=proc.returncode,elapsed_s=time.monotonic()-start,threads=threads))+'\n')
    if check:proc.check_returncode()
    return proc.returncode


def release_verify():
    manifest=read(ROOT/'RELEASE_SHA256.json')
    for name,digest in manifest.items():
        target=(ROOT/name).resolve()
        assert target.is_relative_to(ROOT) and target.is_file() and sha(target)==digest,name
    for stage in (V,D):
        for name,digest in read(stage/'frozen/SOURCE_SEAL.json')['hashes'].items():
            assert sha(stage/name)==digest,name
    historic=read(ROOT/'verification/v3_1/V3_RELEASE_SHA256.json')
    original='historical/encore6g_sensors_stage2/results/paired_comparisons.json'
    h=hashlib.sha256()
    with gzip.open(V/'results/paired_comparisons.json.gz','rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    assert h.hexdigest()==historic[original],original
    p=V/'frozen'
    sel=read(p/'SELECTION_INPUT_HASHES.json')
    for name,digest in sel.items():assert sha(V/name)==digest,name
    print(json.dumps({'release_files':len(manifest),'historical_sealed_files':118,'selection_files':len(sel),'passed':True}),flush=True)


def specs():
    return read(D/'data/FILE_VERIFICATION.json')['files']


def validate_raw(path,item):
    path=Path(path)
    if path.stat().st_size!=item['size'] or sha(path)!=item['sha256']:
        raise ValueError('Size or SHA-256 mismatch: '+str(path))
    git=hashlib.sha1(b'blob '+str(item['size']).encode()+b'\0'+path.read_bytes()).hexdigest()
    if git!=item['git_blob_sha1']:raise ValueError('Git blob mismatch: '+str(path))


def fetch(out,source=None):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    commit=read(D/'data/SOURCE_FILES.json')['commit_sha']
    report={}
    for name,item in specs().items():
        url=item['url']; filename=url.rsplit('/',1)[1]; target=out/filename
        if not url.startswith('https://raw.githubusercontent.com/jmoraispk/Position-Beam-Prediction/'+commit+'/'):
            raise ValueError('Unexpected source URL')
        if target.exists():status='cached'
        else:
            temp=target.with_suffix('.download-part')
            if temp.exists():raise FileExistsError('Review incomplete transfer: '+str(temp))
            if source is not None:
                origin=Path(source)/filename
                validate_raw(origin,item)
                shutil.copyfile(origin,temp)
                status='local_verified_copy'
            else:
                with urlopen(Request(url,headers={'User-Agent':'beam-calibration-reproduction'}),timeout=30) as r,temp.open('xb') as f:
                    shutil.copyfileobj(r,f)
                status='downloaded'
            validate_raw(temp,item);temp.rename(target)
        validate_raw(target,item)
        report[name]=dict(filename=filename,status=status,sha256=sha(target),bytes=target.stat().st_size,git_blob_sha1=item['git_blob_sha1'])
    print(json.dumps(report,indent=2),flush=True)
    return report


def install_raw(stage,inputs):
    for item in specs().values():
        src=Path(inputs)/item['url'].rsplit('/',1)[1];validate_raw(src,item)
        dest=stage/item['local_path'];dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():validate_raw(dest,item)
        else:shutil.copy2(src,dest)


def copy_stage(stage,out,inputs=None):
    dest=out/stage.name;shutil.copytree(stage,dest)
    if stage==D and inputs is not None:install_raw(dest,inputs)
    return dest


def same_frame(a,b,tol=1e-10):
    import numpy as np
    import pandas as pd
    a=pd.read_csv(a); b=pd.read_csv(b)
    assert list(a.columns)==list(b.columns) and a.shape==b.shape,(a.shape,b.shape)
    numeric=0;other=0
    for col in a:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            assert np.allclose(a[col],b[col],rtol=tol,atol=tol,equal_nan=True),col
            numeric+=len(a)
        else:
            assert a[col].fillna('').astype(str).equals(b[col].fillna('').astype(str)),col
            other+=len(a)
    return {'rows':len(a),'numeric_values':numeric,'other_values':other,'tolerance':tol}


def same_arrays(a,b,tol=1e-9):
    import numpy as np
    count=0
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        assert set(x.files)==set(y.files),(a,b)
        for k in x.files:
            u,v=x[k],y[k]
            assert u.shape==v.shape,k
            if np.issubdtype(u.dtype,np.floating):assert np.allclose(u,v,rtol=0,atol=tol,equal_nan=True),k
            else:assert np.array_equal(u,v),k
            count+=u.size
    return {'arrays':len(x.files),'elements':count,'absolute_tolerance':tol}


def frozen(out,inputs,datasets):
    core=out/'core';shutil.copytree(CORE,core)
    if 'deepsense' in datasets:install_raw(core/'deepsense',inputs)
    for ds in datasets:cmd(out,'replay_'+ds,core/'reproduce.py','replay','--dataset',ds,'--all','--output',out/ds)
    for ds in datasets:
        check=read(out/ds/'CHECK.json');assert check['passed'] and check['policies']==({'vienna':1134,'deepsense':378}[ds])
    write(out/'RESULT.json',{ds:read(out/ds/'CHECK.json') for ds in datasets})


def legacy_replay(out,inputs,datasets):
    report={}
    if 'vienna' in datasets:
        cmd(out,'original_vienna',V/'run_evaluation.py','--operators','B','C','A','--output',out/'vienna',threads=2)
        cmd(out,'compare_vienna',ARTICLE/'reproduce.py','compare','--stage','2','--candidate',out/'vienna','--out',out/'vienna_comparison.json')
        for op in 'ABC':report['vienna_'+op]=same_arrays(V/f'results/{op}/policy_outcomes.npz',out/f'vienna/{op}/policy_outcomes.npz')
    if 'deepsense' in datasets:
        stage=copy_stage(D,out,inputs);shutil.rmtree(stage/'results')
        cmd(out,'original_deepsense',stage/'run_external.py','evaluate','--scenarios','8','1',threads=2)
        cmd(out,'compare_deepsense',ARTICLE/'reproduce.py','compare','--stage','3','--candidate',stage/'results','--out',out/'deepsense_comparison.json')
        for scenario in (1,8):report['deepsense_'+str(scenario)]=same_arrays(D/f'results/scenario{scenario}_outcomes.npz',stage/f'results/scenario{scenario}_outcomes.npz')
    write(out/'RESULT.json',report)


def summaries(out):
    cmd(out,'marginal_summaries',ROOT/'audit_frozen_outcomes.py',CORE,out/'marginal',threads=2)
    cmd(out,'uncapped_summaries',ROOT/'audit_uncapped_outcomes.py',ROOT/'uncapped64',out/'uncapped')
    files={'marginal/all_policy_descriptive_metrics.csv':'S1_all_policy_metrics.csv','marginal/deepsense_per_sequence.csv':'S2_deepsense_per_sequence.csv','marginal/vienna_per_date.csv':'S3_vienna_per_date.csv','uncapped/uncapped_descriptive_metrics.csv':'S4_full_path_metrics.csv','uncapped/uncapped_per_sequence.csv':'S4_full_path_per_sequence.csv'}
    write(out/'RESULT.json',{target:same_frame(out/source,S/target) for source,target in files.items()})


def export_s7(out):
    manifest=read(ROOT/'verification/v3_1/V3_RELEASE_SHA256.json')
    prefix='reference/Supplementary_Tables/S7_configuration_and_selection/'
    items={name[len(prefix):]:digest for name,digest in manifest.items() if name.startswith(prefix)}
    assert len(items)==54
    dest=out/'S7_configuration_and_selection'
    for name,digest in items.items():
        parts=Path(name).parts
        if parts[0]=='vienna':
            if parts[1] in ('POLICIES.json','SELECTION_INPUT_HASHES.json'):src=V/'frozen'/parts[1]
            elif parts[1]=='splits':src=V/'data/manifests'/parts[2]
            else:src=V.joinpath(*parts[1:])
        elif parts[0]=='deepsense':
            if parts[1]=='POLICIES.json':src=D/'frozen'/parts[1]
            elif parts[1]=='splits':src=D/'data/manifests'/parts[2]
            else:src=D/parts[1]
        else:raise ValueError(name)
        assert sha(src)==digest,name
        target=dest/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,target)
        assert sha(target)==digest,name
    write(out/'RESULT.json',{'files':len(items),'source_manifest':'verification/v3_1/V3_RELEASE_SHA256.json','passed':True})


def revision(out,inputs):
    core=out/'core';shutil.copytree(CORE,core);install_raw(core/'deepsense',inputs)
    cmd(out,'revision_replay',ROOT/'revision_replay.py',core,out/'replay',threads=2)
    files={'gmm_failure_prefix_trace.csv':'S5_gmm_failure_prefix_trace.csv','gmm_failure_summary.csv':'S5_gmm_failure_summary.csv','deepsense_sequence_scores.csv':'S7_deepsense_sequence_scores.csv'}
    report={target:same_frame(out/'replay'/source,S/target) for source,target in files.items()}
    import pandas as pd
    import numpy as np
    original=pd.read_csv(S/'S6_local_computation_times.csv'); new=pd.read_csv(out/'replay/revision_timing.csv'); raw=pd.read_csv(out/'replay/revision_timing_samples.csv'); key=['dataset','unit','model','setting','cache']
    assert len(raw)==4800 and len(new)==len(original)==24
    old=original.sort_values(key).reset_index(drop=True);new=new.sort_values(key).reset_index(drop=True)
    for col in ['q','mean_queries','n','B']:assert np.allclose(old[col],new[col],rtol=0,atol=1e-10),col
    for _,r in new.iterrows():
        d=raw
        for k in key:d=d[d[k]==r[k]]
        assert len(d)==200 and np.allclose(np.percentile(d.elapsed_ms,[50,95,99]),[r.median_ms,r.p95_ms,r.p99_ms],rtol=1e-10,atol=1e-10)
    report.update(callback_checks=read(out/'replay/revision_checks.json'),timing_cases=24,timing_samples=4800,historical_wall_clock_reproduced=False,raw_samples_regenerated_as_new_run=True)
    write(out/'RESULT.json',report)


def uncapped(out,inputs):
    stage=copy_stage(D,out,inputs); target=out/'run';target.mkdir(); script=target/'run_uncapped64.py';shutil.copy2(ROOT/'uncapped64/run_uncapped64.py',script)
    cmd(out,'uncapped_prepare',script,'--stage3',stage,'--prepare',threads=2)
    cmd(out,'uncapped_run',script,'--stage3',stage,'--run',threads=2)
    report={name:same_frame(ROOT/'uncapped64'/name,target/name) for name in ['uncapped64_metrics.csv','cap_comparison.csv','cap_differences.csv','per_sequence_metrics.csv','calibration_metrics.csv']}
    for name in ['outcomes_and_orders.npz','calibration_scores.npz']:report[name]=same_arrays(ROOT/'uncapped64'/name,target/name)
    write(out/'RESULT.json',report)


def paired(out):
    stage=copy_stage(D,out)
    cmd(out,'original_paired_bootstrap',stage/'post_test/analyze_frozen_results.py')
    report=same_frame(D/'post_test/paired_comparisons.csv',stage/'post_test/paired_comparisons.csv')
    write(out/'RESULT.json',report)


def synthetic(out):
    stage=copy_stage(V,out);shutil.rmtree(stage/'simulation/results')
    cmd(out,'original_synthetic',stage/'simulation/run_iid_study.py',threads=2)
    cmd(out,'synthetic_displays',stage/'simulation/make_report.py')
    report=same_frame(V/'simulation/results/replicates.csv',stage/'simulation/results/replicates.csv')
    for n in (50,200):report['arrays_'+str(n)]=same_arrays(V/f'simulation/results/replicate_arrays_ncal{n}.npz',stage/f'simulation/results/replicate_arrays_ncal{n}.npz',1e-10)
    write(out/'RESULT.json',report)


CRC_MULTIPLIER_ATOL = 1e-12
CRC_RISK_ATOL = 1e-14
CRC_KEYS = ['model_id', 'delta_db', 'alpha']
CRC_EXACT = ['multiplier_matches_tolerance', 'previous_event_infeasible',
             'calibration_failures', 'validation_rows', 'validation_outcomes_identical',
             'test_rows', 'test_outcomes_identical']
CRC_DIAGNOSTICS = ['affine_event_candidates', 'direct_loss_evaluations',
                   'multiplier_bitwise_equal', 'multiplier_absolute_difference']


def compare_crc_results(reference, current):
    """Check scientific agreement, not identical floating-point execution traces.

    The unchanged solver checks exact equality of stopped depths, beam choices
    and regrets between direct and rank solutions on both partitions before
    writing its outcome flags. The historical CSV contains these flags/counts,
    not the individual stopped arrays. This wrapper checks the recorded
    scientific fields and the flags, and records the new diagnostic counters.
    """
    import math
    import numpy as np
    import pandas as pd
    a, b = (pd.read_csv(x, float_precision='round_trip') for x in (reference, current))
    expected = set(CRC_KEYS + CRC_EXACT + CRC_DIAGNOSTICS + ['q_rank','q_direct','corrected_empirical_risk'])
    errors = []
    report = {'reference_rows':len(a), 'current_rows':len(b),
              'multiplier_absolute_tolerance':CRC_MULTIPLIER_ATOL,
              'risk_absolute_tolerance':CRC_RISK_ATOL,
              'exact_columns':CRC_KEYS+CRC_EXACT, 'diagnostic_columns':CRC_DIAGNOSTICS,
              'rank_check':'ceil((validation_rows + 1) * (1 - alpha))',
              'diagnostics':[], 'errors':errors}
    if set(a.columns)!=expected or set(b.columns)!=expected:
        errors.append({'check':'schema','reference_columns':list(a),'current_columns':list(b)})
    elif len(a)!=18 or len(b)!=18 or a.duplicated(CRC_KEYS).any() or b.duplicated(CRC_KEYS).any():
        errors.append({'check':'18 unique configurations'})
    else:
        a,b = (x.sort_values(CRC_KEYS).reset_index(drop=True) for x in (a,b))
        for col in CRC_KEYS+CRC_EXACT:
            if not a[col].equals(b[col]):
                errors.append({'check':'exact agreement','column':col})
        for col,tol in [('q_rank',CRC_MULTIPLIER_ATOL),('q_direct',CRC_MULTIPLIER_ATOL),
                        ('corrected_empirical_risk',CRC_RISK_ATOL)]:
            x,y = a[col].to_numpy(dtype=float),b[col].to_numpy(dtype=float)
            if not (np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(x,y,rtol=0,atol=tol)):
                errors.append({'check':'absolute tolerance','column':col,'tolerance':tol})
        for idx,(old,new) in enumerate(zip(a.to_dict('records'),b.to_dict('records'))):
            key={k:new[k] for k in CRC_KEYS}
            n=int(new['validation_rows']); alpha=float(new['alpha'])
            rank=math.ceil((n+1)*(1-alpha))
            old_rank=math.ceil((int(old['validation_rows'])+1)*(1-float(old['alpha'])))
            count=new['calibration_failures']; risk=(count+1)/(n+1)
            if rank!=old_rank or not (1<=rank<=n) or not (0<=count<=n-rank) or int(count)!=count:
                errors.append({'check':'corrected rank / feasible count',**key,'rank':rank})
            if not np.isclose(new['corrected_empirical_risk'],risk,rtol=0,atol=CRC_RISK_ATOL):
                errors.append({'check':'corrected risk from exact count',**key})
            for col in ('multiplier_matches_tolerance','previous_event_infeasible','validation_outcomes_identical','test_outcomes_identical'):
                if new[col] is not True:
                    errors.append({'check':'required true solver flag','column':col,**key})
            difference=abs(new['q_rank']-new['q_direct'])
            if not np.isfinite(difference) or difference>CRC_MULTIPLIER_ATOL:
                errors.append({'check':'direct/rank agreement',**key})
            report['diagnostics'].append({**key,'corrected_rank':rank,
                'reference':{k:old[k] for k in CRC_DIAGNOSTICS},
                'current':{k:new[k] for k in CRC_DIAGNOSTICS}})
    report['passed']=not errors
    return report


def crc(out):
    cmd(out,'direct_crc',ROOT/'verify_direct_crc_equivalence.py','--stage2',V,'--out',out/'diagnostic',threads=2)
    report=compare_crc_results(ROOT/'direct_crc_equivalence.csv',out/'diagnostic/direct_crc_equivalence.csv')
    write(out/'RESULT.json',report)
    if not report['passed']:
        raise SystemExit('CRC scientific comparison failed; see '+str(out/'RESULT.json'))
    status=cmd(out,'crc_archived_decisions',ROOT/'verify_crc_archived_decisions.py',
        '--stage2',V,'--crc-current',out/'diagnostic/direct_crc_equivalence.csv',
        '--out',out/'ARCHIVED_DECISIONS.json',threads=2,check=False)
    if status:
        report['passed']=False
        report['errors'].append({'check':'archived A decisions','report':'ARCHIVED_DECISIONS.json','exit_status':status})
        write(out/'RESULT.json',report)
        raise SystemExit('CRC archived decision comparison failed')
    archived=read(out/'ARCHIVED_DECISIONS.json')
    report['archived_decisions']={k:v for k,v in archived.items() if k!='checks'}
    report['passed']=bool(report['passed'] and archived['passed'])
    write(out/'RESULT.json',report)
    if not report['passed']:raise SystemExit('CRC archived decision comparison failed')


def original_runtime(out):
    cmd(out,'original_runtime',V/'runtime_development.py','--out',out/'timing',threads=2)
    write(out/'RESULT.json',{'new_run':True,'historical_times_not_replaced':True,'runtime_report':'timing/runtime_report.json'})


def metadata(out,inputs):
    stage=copy_stage(D,out,inputs);shutil.rmtree(stage/'data/manifests')
    cmd(out,'prepare_deepsense_metadata',stage/'prepare_metadata.py')
    for scenario in (1,8):
        old=read(D/f'data/manifests/scenario{scenario}_split.json');new=read(stage/f'data/manifests/scenario{scenario}_split.json')
        for key in ['sequence_ids','row_indices','sequence_counts','row_counts','sequences']:assert old[key]==new[key],key
    write(out/'RESULT.json',{'partition_metadata_exact':True,'power_values_used_for_partitioning':False})


def prepare_vienna(out,source):
    p=read(V/'data/preparation_metadata.json');source=Path(source).resolve()
    if source.suffix.lower()=='.zip':
        raw=out/'scanner_data_5g.csv'
        with zipfile.ZipFile(source) as z,z.open(p['source_member']) as f,raw.open('xb') as g:shutil.copyfileobj(f,g)
    else:raw=source
    assert raw.stat().st_size==p['source_bytes'] and sha(raw)==p['source_sha256'],'Raw Vienna member mismatch'
    cmd(out,'prepare_vienna',V/'prepare_data.py','--source',raw,'--out',out/'prepared')
    old=read(V/'data/file_catalog.json');new=read(out/'prepared/file_catalog.json')
    assert set(old)==set(new)
    report={key:same_arrays(V/'data'/item['npz'],out/'prepared'/new[key]['npz'],1e-10) for key,item in old.items()}
    write(out/'RESULT.json',report)


def policies_comparison(old,new):
    import numpy as np
    a=read(old);b=read(new)
    a_ids=[x['policy_id'] for x in a];b_ids=[x['policy_id'] for x in b]
    aa={x['policy_id']:x for x in a};bb={x['policy_id']:x for x in b}
    missing=sorted(set(aa)-set(bb));extra=sorted(set(bb)-set(aa))
    def equal(x,y):
        if isinstance(x,dict) and isinstance(y,dict):return set(x)==set(y) and all(equal(x[k],y[k]) for k in x)
        if isinstance(x,list) and isinstance(y,list):return len(x)==len(y) and all(equal(u,v) for u,v in zip(x,y))
        if isinstance(x,bool) or isinstance(y,bool):return type(x)==type(y) and x==y
        if isinstance(x,int) and isinstance(y,int):return x==y
        if isinstance(x,(int,float)) and isinstance(y,(int,float)):return bool(np.isclose(x,y,rtol=1e-10,atol=1e-10,equal_nan=True))
        return x==y
    changed=sorted(k for k in set(aa)&set(bb) if not equal(aa[k],bb[k]))
    duplicate_ids=len(a_ids)!=len(aa) or len(b_ids)!=len(bb)
    return {'policies':len(a),'new_policies':len(b),'changed_policy_ids':changed,
            'missing_policy_ids':missing,'extra_policy_ids':extra,'duplicate_ids':duplicate_ids,
            'policy_order_matches':a_ids==b_ids,'comparison_tolerance':1e-10,
            'matches':not (changed or missing or extra or duplicate_ids or a_ids!=b_ids)}


def retrospective_seal(stage,ds):
    from datetime import datetime,timezone
    stamp=datetime.now(timezone.utc).isoformat(); frozen=stage/'frozen';data=stage/'data'
    files=set(stage.rglob('*.py'));files.update(stage.glob('models/*/*.joblib'));files.update(frozen.glob('*'));files={p for p in files if p.is_file()}
    if ds=='vienna':
        selection=read(frozen/'SELECTION_INPUT_HASHES.json')
        for name,digest in selection.items():
            target=stage/name;assert sha(target)==digest;files.add(target)
        files.update([data/'file_catalog.json',data/'preparation_metadata.json',stage/'RESEARCH_PROTOCOL.json'])
        status=read(frozen/'VALIDATION_REPLAY_CHECK.json');assert status['passed'] and status['policies_sha256']==sha(frozen/'POLICIES.json')
    else:
        files.update([stage/'PROTOCOL.json',data/'SOURCE_FILES.json',data/'FILE_VERIFICATION.json',data/'manifests/scenario1_split.json',data/'manifests/scenario8_split.json'])
        for m in read(frozen/'MODEL_METADATA.json'):assert sha(stage/'models'/str(m['scenario'])/(m['model_id']+'.joblib'))==m['model_sha256']
    seal=frozen/'SOURCE_SEAL.json';assert not seal.exists()
    write(seal,{'recorded_utc':stamp,'kind':'retrospective reproduction of fixed training/validation protocol; not original chronological seal or independent validation','hashes':{str(x.relative_to(stage)):sha(x) for x in sorted(files)}})
    if ds=='vienna':
        target=data/'locked/UNLOCK_MANIFEST.json';assert not target.exists()
        write(target,{'operators':['B','C'],'frozen_protocol_sha256':sha(frozen/'TEST_PLAN.json'),'frozen_hyperparameters_sha256':sha(frozen/'POLICIES.json'),'source_model_seal_sha256':sha(seal),'unlocked_by':'workflow.py retrospective reproduction','unlocked_at':stamp,'scope':'Evaluation of refitted models after selection using training/validation only; previously examined test; no new independent confirmation'})
    else:
        target=data/'TEST_UNLOCK.json';assert not target.exists()
        write(target,{'scenarios':[8],'protocol_sha256':sha(stage/'PROTOCOL.json'),'split_manifest_sha256':{'8':sha(data/'manifests/scenario8_split.json')},'model_policy_seal_sha256':sha(seal),'unlocked_by':'workflow.py retrospective reproduction','unlocked_at':stamp,'scope':'Previously examined test; no new independent confirmation'})


def outcome_comparison(old,new):
    import numpy as np
    mismatches=[];count=0
    with np.load(old,allow_pickle=False) as a,np.load(new,allow_pickle=False) as b:
        for k in sorted(set(a.files)-set(b.files)):mismatches.append({'array':k,'reason':'missing'})
        for k in sorted(set(b.files)-set(a.files)):mismatches.append({'array':k,'reason':'unexpected'})
        for k in a.files:
            if k not in b.files:continue
            x,y=a[k],b[k]
            if x.shape!=y.shape:
                mismatches.append({'array':k,'reason':'shape','reference_shape':list(x.shape),'current_shape':list(y.shape)});continue
            if x.dtype.kind!=y.dtype.kind:
                mismatches.append({'array':k,'reason':'dtype kind','reference_dtype':str(x.dtype),'current_dtype':str(y.dtype)});continue
            if np.issubdtype(x.dtype,np.floating):n=int((~np.isclose(x,y,rtol=0,atol=1e-9,equal_nan=True)).sum())
            else:n=int((x!=y).sum())
            if n:mismatches.append({'array':k,'different_elements':n})
            count+=x.size
    return {'elements_compared':count,'absolute_tolerance':1e-9,'different_arrays':mismatches,'matches':not mismatches}


def finish_train_report(out,report):
    """Persist comparison details before signalling any reproduction failure."""
    failures=[]
    for ds in ('vienna','deepsense'):
        if ds in report and not report[ds]['matches']:failures.append(ds+' policy comparison')
        for key,comparison in report.get(ds+'_refit_outcomes',{}).items():
            if not comparison['matches']:failures.append(ds+' outcome '+key)
    report['verification_failures']=failures
    report['passed']=not failures
    write(out/'RESULT.json',report)
    if failures:raise SystemExit('Refit reproduction failed: '+', '.join(failures)+'; see '+str(out/'RESULT.json'))


def train(out,inputs,datasets,evaluate_refits=False):
    report={'test_accessed_during_training':False,'new_model_selection':'training and validation only','historical_artifacts_unchanged':True,'refit_test_evaluation':evaluate_refits,'new_independent_test':False}
    if 'vienna' in datasets:
        stage=copy_stage(V,out)
        for name in ['frozen','models','results','development','development_mixture_exact','development_boosting','development_batch']:shutil.rmtree(stage/name)
        for f in (stage/'data/locked').glob('*'):f.unlink()
        for f in (stage/'data/ready').glob('A_test.*'):f.unlink()
        for families,dest in [(['gaussian','mixture'],'development'),(['mixture_exact'],'development_mixture_exact'),(['boosting'],'development_boosting')]:cmd(out,'train_'+dest,stage/'run_development.py','--families',*families,'--output',stage/dest,threads=2)
        cmd(out,'train_batch',stage/'run_batch_development.py','--output',stage/'development_batch',threads=2)
        cmd(out,'freeze_vienna',stage/'freeze_evaluation.py',threads=2)
        cmd(out,'validation_refit_check',stage/'verify_frozen_validation.py',threads=2)
        report['vienna']=policies_comparison(V/'frozen/POLICIES.json',stage/'frozen/POLICIES.json')
        if not report['vienna']['matches']:
            report['vienna_refit_evaluation_skipped']='policy mismatch'
            finish_train_report(out,report)
        if evaluate_refits:
            retrospective_seal(stage,'vienna')
            for f in (V/'data/locked').glob('*_test.*'):shutil.copy2(f,stage/'data/locked'/f.name)
            for f in (V/'data/ready').glob('A_test.*'):shutil.copy2(f,stage/'data/ready'/f.name)
            cmd(out,'evaluate_refitted_vienna',stage/'run_evaluation.py','--operators','B','C','A','--output',stage/'results',threads=2)
            report['vienna_refit_outcomes']={op:outcome_comparison(V/f'results/{op}/policy_outcomes.npz',stage/f'results/{op}/policy_outcomes.npz') for op in 'ABC'}
    if 'deepsense' in datasets:
        stage=copy_stage(D,out,inputs)
        for name in ['frozen','models','results']:shutil.rmtree(stage/name)
        (stage/'data/TEST_UNLOCK.json').unlink()
        cmd(out,'train_deepsense',stage/'run_external.py','prepare','--scenarios','1','8',threads=2)
        report['deepsense']=policies_comparison(D/'frozen/POLICIES.json',stage/'frozen/POLICIES.json')
        if not report['deepsense']['matches']:
            report['deepsense_refit_evaluation_skipped']='policy mismatch'
            finish_train_report(out,report)
        if evaluate_refits:
            retrospective_seal(stage,'deepsense')
            cmd(out,'evaluate_refitted_deepsense',stage/'run_external.py','evaluate','--scenarios','8','1',threads=2)
            report['deepsense_refit_outcomes']={str(sc):outcome_comparison(D/f'results/scenario{sc}_outcomes.npz',stage/f'results/scenario{sc}_outcomes.npz') for sc in (1,8)}
    finish_train_report(out,report)


def independent(out,inputs,manuscript=None):
    review=out/'audit';shutil.copytree(ROOT/'audit',review);package=review/'extracted/MDPI_Paper_v2';rep=package/'Reproducibility';rep.mkdir(parents=True)
    shutil.copytree(CORE,rep/'beam-calibration');shutil.copytree(ROOT/'uncapped64',rep/'uncapped64');shutil.copy2(ROOT/'revision_replay.py',rep/'revision_replay.py');shutil.copytree(S,package/'Supplementary_Tables')
    if manuscript is not None:shutil.copy2(manuscript,package/'beam_calibration.tex')
    raw=Path(inputs)/specs()['scenario8_power_linear']['url'].rsplit('/',1)[1];validate_raw(raw,specs()['scenario8_power_linear'])
    cmd(out,'independent_data',review/'independent_data_audit.py','--package',package,'--output',out/'data_audit.json',threads=2)
    cmd(out,'independent_failure',review/'independent_failure_audit.py','--package',package,'--raw',raw,'--output',out/'failure_audit.json',threads=2)
    if manuscript is not None:cmd(out,'independent_tables',review/'verify_reporting_tables.py','--package',package,'--output',out/'table_audit.json')
    cmd(out,'independent_callback',review/'check_runtime_callback.py',threads=2)
    names=('data','failure','table') if manuscript is not None else ('data','failure')
    reports={n:read(out/(n+'_audit.json')) for n in names}
    for r in reports.values():assert r['mismatch_count']==0
    callback=read(review/'runtime_callback_independent_check.json');assert callback['passed']
    write(out/'RESULT.json',{n:{k:v for k,v in r.items() if k not in ('input_sha256','mismatches')} for n,r in reports.items()}|{'callback':{k:v for k,v in callback.items() if k!='records'}})


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','fetch','frozen','legacy-replay','summaries','export-s7','revision','uncapped','paired','synthetic','crc','original-runtime','metadata','prepare-vienna','train','displays','theory','independent'])
    p.add_argument('--evaluate-refits',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--inputs',type=Path,default=ROOT/'inputs/deepsense');p.add_argument('--from-directory',type=Path);p.add_argument('--source',type=Path);p.add_argument('--manuscript',type=Path);p.add_argument('--datasets',nargs='+',choices=['vienna','deepsense'],default=['vienna','deepsense']);args=p.parse_args()
    release_verify()
    if args.action=='verify':
        subprocess.run([sys.executable,'-B',str(CORE/'reproduce.py'),'verify'],env=ENV,check=True)
        subprocess.run([sys.executable,'-B',str(ARTICLE/'reproduce.py'),'verify','--allow-missing-external'],env=ENV,check=True)
        subprocess.run([sys.executable,'-B',str(CORE/'checks.py')],env=ENV,check=True)
        return
    if args.action=='fetch':fetch(args.out or args.inputs,args.from_directory);return
    if args.out is None:p.error('--out is required')
    out=fresh(args.out);args.inputs=args.inputs.resolve()
    write(out/'environment.json',{'python':sys.version,'platform':platform.platform(),'packages':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','joblib','matplotlib','threadpoolctl','PyMuPDF']}})
    action=args.action
    if action=='frozen':frozen(out,args.inputs,args.datasets)
    elif action=='legacy-replay':legacy_replay(out,args.inputs,args.datasets)
    elif action=='summaries':summaries(out)
    elif action=='export-s7':export_s7(out)
    elif action=='revision':revision(out,args.inputs)
    elif action=='uncapped':uncapped(out,args.inputs)
    elif action=='paired':paired(out)
    elif action=='synthetic':synthetic(out)
    elif action=='crc':crc(out)
    elif action=='original-runtime':original_runtime(out)
    elif action=='metadata':metadata(out,args.inputs)
    elif action=='prepare-vienna':
        if args.source is None:p.error('--source is required')
        prepare_vienna(out,args.source)
    elif action=='train':train(out,args.inputs,args.datasets,args.evaluate_refits)
    elif action=='displays':cmd(out,'generate_displays',ROOT/'generate_displays.py',out/'displays')
    elif action=='independent':independent(out,args.inputs,args.manuscript)
    elif action=='theory':
        v=copy_stage(V,out);d=copy_stage(D,out,args.inputs)
        for path in [v/'benchmark/selfcheck.py',v/'theory/check_math.py',v/'theory/audit_conditionals.py',v/'theory/audit_validation_replay.py',d/'verify_generalized_replay.py',d/'verify_general_mixture.py',d/'verify_external_comparators.py']:
            cmd(out,path.stem,path,threads=2)
    release_verify()


if __name__=='__main__':main()
