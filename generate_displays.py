import json
import re
import shutil
import subprocess
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import fitz
from workflow import ROOT, CORE, V, D, REF, S, sha, read, write


def one(df,**criteria):
    for key,val in criteria.items(): df=df[df[key]==val]
    assert len(df)==1,(criteria,len(df))
    return df.iloc[0]


def fmt(value,precision):return f'{value:.{precision}f}'
def pct(value,precision=2):return fmt(100*value,precision)
def interval(row,key,mult=1):return '['+', '.join(fmt(mult*row[f'{key}_cluster_bootstrap95_{suffix}'],2) for suffix in ('lo','hi'))+']'
def qs(row,key,percentiles,precision):return '/'.join(fmt(row[f'{key}_p{p}'],precision) for p in percentiles)
def count(n):return str(int(n))
def ratio(n,d):return count(n)+'/'+count(d)


def values():
    out={}; meta=read(V/'data/preparation_metadata.json')['operators']; v=pd.read_csv(S/'S1_all_policy_metrics.csv');e=v[v.dataset=='deepsense'];v=v[v.dataset=='vienna']; vv=v[(v.delta==3)&(v.alpha==.05)];ee=e[(e.scenario==8)&(e.delta==3)&(e.alpha==.05)]
    freqs={k:int(f)/1e6 for k,f in re.findall(r"'([ABC])': \{'channel': \d+, 'frequency_khz': (\d+)", (V/'prepare_data.py').read_text())}
    out['vienna-eligibility']=[[fmt(freqs[k],5),count(m['candidate_count']),f"{m['observed_snapshot_cell_groups']:,}",f"{m['complete_vectors']:,}",pct(m['complete_fraction'],3)+r'\%'] for k,m in meta.items()]
    out['vienna-splits']=[[f"{m['split_counts'][split]['vectors']:,} ({m['split_counts'][split]['calendar_days']})" for split in ('train','validation','test')] for m in meta.values()]
    out['external-splits']=[]
    for sc in (1,8):
        x=read(D/f'data/manifests/scenario{sc}_split.json');out['external-splits'].append([f"{x['sequence_counts'][p]} / {x['row_counts'][p]:,}" for p in ('train','calibration','test')])
    sel=[('family_selected','mixture_relative','critical'),('family_selected','mixture_relative','worst_day_critical'),('fixed_reference','mixture_relative_k4_r0.25','worst_day_critical'),('family_selected','gaussian_relative','critical'),('family_selected','masked_boosting','worst_day_critical'),('batch','mixture_relative','worst_day_critical'),('fixed_budget','mixture_relative','validation_budget'),('static','optimal_training_static','validation_size'),('full','full_scan','none')]
    vp={op:[one(vv,operator=op,analysis=a,family=f,calibration=c) for a,f,c in sel] for op in 'BC'}
    out['vienna-primary']=[[value for op in 'BC' for value in (fmt(vp[op][i].mean_queries,3),ratio(vp[op][i].violation_count,vp[op][i].n)+' ('+pct(vp[op][i].violation_rate)+r'\%)')] for i in range(len(sel))]
    out['vienna-distribution']=[[fmt(r.mean_queries,3),qs(r,'query',(25,50,75,95),1),interval(r,'mean_queries'),pct(r.violation_rate),interval(r,'row_violation_rate',100),fmt(r.mean_regret_db,3),qs(r,'regret_db',(50,95,99),2),fmt(r.max_regret_db,2)] for op in 'BC' for r in vp[op]]
    ids=['e0289','e0290','e0292','e0291','e0217','e0218','e0220','e0219','e0355','e0349','e0361'];rows=[one(ee,policy_id=i) for i in ids]
    out['external-primary']=[[fmt(r.mean_queries,3),ratio(r.row_violation_count,r.n_rows),ratio(r.sequence_failure_count,r.n_sequences),pct(r.sequence_failure_rate)+r'\%'] for r in rows]
    out['external-distribution']=[[fmt(r.mean_queries,3),qs(r,'query',(25,50,75,95),1),interval(r,'mean_queries'),fmt(r.mean_regret_db,3),qs(r,'regret_db',(50,95,99),2),fmt(r.max_regret_db,2),ratio(r.sequence_failure_count,r.n_sequences),'Structural zero' if r.kind=='full' else '['+pct(r.sequence_failure_iid_cp95_lo)+', '+pct(r.sequence_failure_iid_cp95_hi)+']'] for r in rows]
    f=pd.read_csv(S/'S5_gmm_failure_summary.csv');out['gmm-failure-trace']=[[count(r.sequence_length),count(r.stopped_cost),count(r.first_sufficient_cost)]+[fmt(r[k],3) for k in ('regret_db','best_hidden_mean','best_hidden_sd','best_hidden_upper','critical_score')] for _,r in f.iterrows()]
    g=pd.read_csv(S/'S2_deepsense_per_sequence.csv');g=g[g.scenario==8];out['sequence-failures']=[]
    for sid in sorted(g.sequence_id.unique()):
        a,b,c,d=[one(g,sequence_id=sid,policy_id=i) for i in ['e0301','e0289','e0229','e0217']]
        out['sequence-failures'].append([count(a.n_rows),count(a.violating_rows),count(b.violating_rows),fmt(b.mean_queries,2),count(c.violating_rows),count(d.violating_rows),fmt(d.mean_queries,2)])
    t=pd.read_csv(S/'S6_local_computation_times.csv');out['runtime-revision']=[]
    for ds,u,model,setting in [(ds,u,model,'common') for ds,u in [('vienna',x) for x in 'ABC'] for model in ('Gaussian','GMM4')]+[('deepsense','8',model,setting) for model in ('Gaussian','GMM4') for setting in ('common','frozen_sequence')]:
        a=one(t,dataset=ds,unit=u,model=model,setting=setting,cache='continuous');b=one(t,dataset=ds,unit=u,model=model,setting=setting,cache='clear_each_decision');out['runtime-revision'].append([count(a.B),'Common' if setting=='common' else 'Calibrated',fmt(a.q,3),fmt(a.mean_queries,2)]+[fmt(row[k],3) for row in (a,b) for k in ('median_ms','p95_ms','p99_ms')])
    out['external-sensitivity']=[]
    for delta in (1,3,6):
        for alpha in (.01,.05,.1):
            rr=[one(e,scenario=8,model_id=m,kind='sequential',calibration='critical',calibration_unit='sequence',delta=delta,alpha=alpha) for m in ('gaussian_relative','gmm4_relative')]
            out['external-sensitivity'].append([x for r in rr for x in (fmt(r.mean_queries,3),ratio(r.sequence_failure_count,r.n_sequences))])
    u=pd.read_csv(S/'S4_full_path_metrics.csv');out['uncapped-sensitivity']=[]
    for i,ident in enumerate(['e0217','e0218','e0220','e0289','e0290','e0292']):
        a=one(ee,policy_id=ident);b=one(u,model_id=a.model_id,kind=a.kind,calibration=a.calibration);assert a.sequence_failure_count==b.sequence_failure_count
        out['uncapped-sensitivity'].append([fmt(a.mean_queries,3),fmt(b.mean_queries,3),ratio(b.sequence_failure_count,b.n_sequences)])
    return out


def normalize(x):return re.sub(r'\s+','',x)


def generate_tables(out):
    out.mkdir(); report={}
    for name,rows in values().items():
        source=REF/'table_templates'/('tab_'+name+'.tex'); t=source.read_text();head,body=t.split('\\midrule',1);body,tail=body.split('\\bottomrule',1)
        n=0;cells=0; generated=[]
        for line in body.splitlines(keepends=True):
            if '&' not in line or not line.rstrip().endswith('\\\\'):
                generated.append(line);continue
            row=rows[n];n+=1;raw=line.rstrip();parts=raw[:-2].split('&');assert len(parts)>len(row),(name,raw,row)
            before=parts[:-len(row)];after=parts[-len(row):];actual=[]
            for old,new in zip(after,row):
                clean=old.strip();bold=clean.startswith('\\textbf{') and clean.endswith('}');new=r'\textbf{'+new+'}' if bold else new
                assert normalize(clean)==normalize(new),(name,n,clean,new)
                actual.append(' '+new+' ');cells+=1
            generated.append('&'.join(before+actual)+'\\\\\n')
        assert n==len(rows),(name,n,len(rows));(out/source.name).write_text(head+'\\midrule'+''.join(generated)+'\\bottomrule'+tail)
        report[name]={'rows':n,'regenerated_cells':cells,'matches_printed_values':True}
    return report


def execute(command,cwd,log):
    with log.open('x') as f:subprocess.run(command,cwd=cwd,check=True,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'MPLBACKEND':'Agg','PYTHONDONTWRITEBYTECODE':'1'})


def figure_check(path,reference):
    with fitz.open(path) as a,fitz.open(reference) as b:
        assert len(a)==len(b)==1
        p,q=a[0],b[0];r1,r2=p.rect,q.rect
        assert abs(r1.width-r2.width)<.2 and abs(r1.height-r2.height)<.2,(path.name,r1,r2)
        pix_p=p.get_pixmap(matrix=fitz.Matrix(1,1),alpha=False);pix_q=q.get_pixmap(matrix=fitz.Matrix(1,1),alpha=False)
        x=np.frombuffer(pix_p.samples,dtype=np.uint8);y=np.frombuffer(pix_q.samples,dtype=np.uint8)
        if x.shape==y.shape:
            mad=float(np.abs(x.astype(float)-y.astype(float)).mean())
        else:mad=None
        return {'size_points':[r1.width,r1.height],'mean_absolute_pixel_difference_0_to_255':mad,'pdf_sha256':sha(path),'reference_sha256':sha(reference)}


def main(out):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);fig=out/'figures';fig.mkdir();report={'tables':generate_tables(out/'tables'),'figures':{}}
    c=out/'core_display_source';c.mkdir();shutil.copy2(CORE/'displays.py',c/'displays.py')
    for ds in ('vienna','deepsense'):
        p=c/ds/'results';p.mkdir(parents=True);shutil.copy2(CORE/ds/'results/all_metrics.csv',p/'all_metrics.csv')
    execute([sys.executable,'-B',str(c/'displays.py')],c,out/'core_displays.log')
    for n in ('same_path_calibration','calibration_unit','external_cost_reliability'):shutil.copy2(c/'figures'/f'{n}.pdf',fig/f'{n}.pdf')
    v=out/'vienna_display_source';v.mkdir();shutil.copy2(V/'make_figures.py',v/'make_figures.py');(v/'results').mkdir()
    for n in ('all_metrics.csv','primary_per_day.csv'):shutil.copy2(V/'results'/n,v/'results'/n)
    execute([sys.executable,'-B',str(v/'make_figures.py')],v,out/'vienna_figures.log')
    for n in ('heldout_primary_comparison','heldout_day_risk','fixed_model_objective_sensitivity'):shutil.copy2(v/'figures'/f'{n}.pdf',fig/f'{n}.pdf')
    sy=out/'synthetic_display_source';sy.mkdir();shutil.copy2(V/'simulation/make_report.py',sy/'make_report.py');shutil.copytree(V/'simulation/results',sy/'results')
    execute([sys.executable,'-B',str(sy/'make_report.py')],sy,out/'synthetic_figure.log');shutil.copy2(sy/'synthetic_iid.pdf',fig/'synthetic_iid.pdf')
    tikz=out/'tikz';tikz.mkdir()
    for n in ('calibration_workflow','measurement_policy'):
        source=tikz/f'{n}_source.tex';shutil.copy2(REF/'figures'/source.name,source)
        execute(['pdflatex','-interaction=nonstopmode','-halt-on-error','-jobname='+n,source.name],tikz,out/(n+'.log'));shutil.copy2(tikz/f'{n}.pdf',fig/f'{n}.pdf')
    for p in sorted(fig.glob('*.pdf')):report['figures'][p.name]=figure_check(p,REF/'figures'/p.name)
    write(out/'RESULT.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main(sys.argv[1])
