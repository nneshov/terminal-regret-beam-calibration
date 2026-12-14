"""Derive paper displays from immutable stored evaluations; never fit or tune."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
                    "axes.spines.top":False, "axes.spines.right":False,
                    "pdf.fonttype":42, "ps.fonttype":42})


def exactly(frame, **conditions):
    selected = frame
    for key, value in conditions.items():
        selected = selected[selected[key] == value]
    if len(selected) != 1:
        raise ValueError((conditions, len(selected)))
    return selected.iloc[0]


def table(path, caption, label, header, spec, rows, footnote=""):
    body = [r"\begin{table}[tb]", r"\centering\small", r"\caption{"+caption+"}",
            r"\label{"+label+"}", r"\begin{tabular}{"+spec+"}", r"\toprule",
            header + " " + chr(92) * 2, r"\midrule"]
    body += [" & ".join(row)+r" \\" for row in rows]
    body += [r"\bottomrule", r"\end{tabular}"]
    if footnote:
        body += [r"\par\smallskip\begin{minipage}{0.98\linewidth}\footnotesize "+footnote+r"\end{minipage}"]
    body += [r"\end{table}", ""]
    path.write_text("\n".join(body))


def main():
    vienna = pd.read_csv(BASE / "encore6g_sensors_stage2/results/all_metrics.csv")
    v = vienna[(vienna.delta == 3) & (vienna.alpha == .05)]
    selections = [
        ("Selected GMM, critical (primary)", "family_selected", "mixture_relative", "critical"),
        ("Selected GMM, maximum day", "family_selected", "mixture_relative", "worst_day_critical"),
        ("Fixed GMM4, maximum day", "fixed_reference", "mixture_relative_k4_r0.25", "worst_day_critical"),
        ("Selected Gaussian, critical", "family_selected", "gaussian_relative", "critical"),
        ("Masked boosting, maximum day", "family_selected", "masked_boosting", "worst_day_critical"),
        ("Batch GMM, maximum day", "batch", "mixture_relative", "worst_day_critical"),
        ("Fixed-budget GMM", "fixed_budget", "mixture_relative", "validation_budget"),
        ("Optimal training static subset", "static", "optimal_training_static", "validation_size"),
        ("Full scan", "full", "full_scan", "none"),
    ]
    rows, records = [], []
    for label, analysis, family, calibration in selections:
        row = [label]
        for op in ("B","C"):
            z = exactly(v, operator=op, analysis=analysis, family=family, calibration=calibration)
            row += [f"{z.mean_queries:.3f}", f"{int(z.violation_count)}/{int(z.n)} ({100*z.violation_rate:.2f}\\%)"]
            records.append({"display_label":label, **z.to_dict()})
        rows.append(row)
    table(TABLES/"vienna_primary.tex", "Vienna frozen comparisons at 3 dB and nominal 5\\%. Query counts are means out of eight. Fractions and percentages report observed snapshot violations.",
          "tab:vienna-primary", "Policy & B queries & B violations & C queries & C violations", "lrrrr", rows,
          "The fixed GMM4 result is a prespecified secondary analysis. Maximum-day calibration is a development heuristic, not a day-conditional guarantee.")
    pd.DataFrame(records).to_csv(TABLES/"vienna_primary.csv",index=False)

    # Use marker shapes instead of overlapping text at nearly identical points.
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.55), sharey=True)
    model_specs = [("gaussian_relative_s0.1", "Gaussian", "#226a88"),
                   ("mixture_relative_k4_r0.25", "GMM4", "#b07940")]
    calibration_specs = [("critical", "Critical", "o"),
                         ("worst_day_critical", "Maximum day", "^"),
                         ("path_residual", "Path residual", "s")]
    for axis, op in zip(axes, ("A", "B", "C")):
        for model_id, label, color in model_specs:
            values = [exactly(v, operator=op, analysis="fixed_reference", model_id=model_id,
                              calibration=cal) for cal, _, _ in calibration_specs]
            axis.plot([z.mean_queries for z in values], [100*z.violation_rate for z in values],
                      color=color, linewidth=1.2, alpha=.8, zorder=2)
            for z, (_, _, marker) in zip(values, calibration_specs):
                axis.scatter(z.mean_queries, 100*z.violation_rate, marker=marker,
                             s=42, color=color, edgecolor="white", linewidth=.45, zorder=3)
        axis.axhline(5, color="#9e3b35", linestyle="--", linewidth=.9)
        axis.set(title=f"{op}: {'development' if op=='A' else 'heldout test'}",
                 xlabel="Mean paid powers", ylim=(-.25, 7.05))
        axis.grid(alpha=.18)
    axes[0].set_ylabel("Rows with >3 dB loss (%)")
    handles = [Line2D([0],[0],color=c,label=label,lw=1.5) for _,label,c in model_specs]
    handles += [Line2D([0],[0],color="#333333",marker=m,linestyle="none",label=label,markersize=6)
                for _,label,m in calibration_specs]
    fig.legend(handles=handles,loc="upper center",ncol=5,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.075,right=.985,bottom=.19,top=.78,wspace=.2)
    for suffix in ("pdf","png"):
        fig.savefig(FIGURES/f"same_path_calibration.{suffix}",dpi=180,bbox_inches="tight")
    plt.close(fig)

    e = pd.read_csv(BASE/"encore6g_sensors_stage3/results/all_metrics.csv")
    primary = e[(e.scenario==8)&(e.delta==3)&(e.alpha==.05)]
    controls = [
        ("GMM4 critical (primary)","sequential","gmm4_relative","critical","sequence"),
        ("GMM4 path residual","sequential","gmm4_relative","path_residual","sequence"),
        ("GMM4 fixed budget","fixed_budget","gmm4_relative","sufficient_cost_rank","sequence"),
        ("GMM4 batch","batch","gmm4_relative","critical","sequence"),
        ("Gaussian critical (ablation)","sequential","gaussian_relative","critical","sequence"),
        ("Gaussian path residual","sequential","gaussian_relative","path_residual","sequence"),
        ("Gaussian fixed budget","fixed_budget","gaussian_relative","sufficient_cost_rank","sequence"),
        ("Gaussian batch","batch","gaussian_relative","critical","sequence"),
        ("Static greedy rank","static","training_greedy_rank","sufficient_cost_rank","sequence"),
        ("Static mean-power rank","static","training_mean_rank","sufficient_cost_rank","sequence"),
        ("Full scan","full","full_scan","none","none"),
    ]
    rows, records = [], []
    for label,kind,model,calibration,unit in controls:
        z=exactly(primary,kind=kind,model_id=model,calibration=calibration,calibration_unit=unit)
        records.append({"display_label":label,**z.to_dict()})
        rows.append([label,f"{z.mean_queries:.3f}",f"{int(z.row_violation_count)}/907",
                     f"{int(z.sequence_failure_count)}/21",f"{100*z.sequence_failure_rate:.2f}\\%"])
    table(TABLES/"external_primary.tex", "DeepSense scenario 8: frozen 3 dB, nominal 5\\% sequence objective. Each sequence contains a whole vehicle passage. All query costs include initialization; the adaptive fallback costs 64.",
          "tab:external-primary", "Policy & Queries & Bad rows & Bad sequences & Sequence rate", "lrrrr", rows,
          "There are 907 test rows in 21 sequences. The Gaussian is a prespecified ablation. No observed failures in 21 sequences is not a 95\\% confidence certification of risk below 5\\%.")
    frame=pd.DataFrame(records)
    frame.to_csv(TABLES/"external_primary.csv",index=False)
    y=np.arange(len(frame)); colors=["#9e3b35" if i==0 else "#226a88" if i==4 else "#8997a5" for i in y]
    fig,ax=plt.subplots(1,2,figsize=(10.4,6.3),sharey=True,gridspec_kw={"width_ratios":[1.55,1]})
    ax[0].barh(y,frame.mean_queries,color=colors,height=.61)
    ax[0].set(yticks=y,yticklabels=frame.display_label, xlim=(0,71),xlabel="Mean paid powers out of 64",title="Scalar acquisition cost")
    ax[0].invert_yaxis()
    for i,val in enumerate(frame.mean_queries): ax[0].text(val+.7,i,f"{val:.2f}",va="center",fontsize=9)
    ax[1].scatter(100*frame.sequence_failure_rate,y,c=colors,s=45,zorder=3)
    ax[1].axvline(5,color="#a04734",linestyle="--",linewidth=1,label="Nominal 5%")
    ax[1].set(xlim=(-1,21),xlabel="Sequences with any >3 dB loss (%)",title="Observed sequence failure")
    for i,row in frame.iterrows():
        ax[1].text(100*row.sequence_failure_rate+.6,i,f"{int(row.sequence_failure_count)}/21",va="center",fontsize=9)
    ax[1].legend(loc="lower right",fontsize=8,frameon=False)
    for a in ax: a.grid(axis="x",alpha=.18);a.set_axisbelow(True)
    fig.subplots_adjust(left=.31,right=.98,bottom=.13,top=.92,wspace=.13)
    for suffix in ("pdf","png"): fig.savefig(FIGURES/f"external_cost_reliability.{suffix}",dpi=180,bbox_inches="tight")
    plt.close(fig)

    ablations=[]
    for label,model in [("Gaussian","gaussian_relative"),("GMM4","gmm4_relative")]:
        for unit in ("row","sequence"):
            z=exactly(primary,kind="sequential",model_id=model,calibration="critical",calibration_unit=unit)
            ablations.append({"label":f"{label}, {unit} calibration",**z.to_dict()})
    f=pd.DataFrame(ablations);f.to_csv(TABLES/"calibration_unit.csv",index=False)
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
    y=np.arange(4);colors=["#b07940","#226a88"]*2
    ax[0].barh(y,100*f.row_violation_rate,color=colors,height=.58)
    ax[1].barh(y,100*f.sequence_failure_rate,color=colors,height=.58)
    ax[0].set(yticks=y,yticklabels=f.label,xlim=(0,6.2),xlabel="Rows with >3 dB loss (%)",title="Row-level outcome")
    ax[1].set(xlim=(0,110),xlabel="Sequences with any >3 dB loss (%)",title="Whole-sequence outcome")
    ax[0].invert_yaxis()
    for a in ax: a.axvline(5,color="#9e3b35",linestyle="--",linewidth=1);a.grid(axis="x",alpha=.18);a.set_axisbelow(True)
    for i,row in f.iterrows():
        ax[0].text(100*row.row_violation_rate+.1,i,f"{int(row.row_violation_count)}/907",va="center",fontsize=9,bbox={"facecolor":"white","edgecolor":"none","pad":.4})
        ax[1].text(100*row.sequence_failure_rate+1,i,f"{int(row.sequence_failure_count)}/21",va="center",fontsize=9,bbox={"facecolor":"white","edgecolor":"none","pad":.4})
    fig.subplots_adjust(left=.28,right=.98,bottom=.19,top=.88,wspace=.17)
    for suffix in ("pdf","png"):fig.savefig(FIGURES/f"calibration_unit.{suffix}",dpi=180,bbox_inches="tight")
    plt.close(fig)

    rows=[]; selected=[]
    for delta in (1,3,6):
        for alpha in (.01,.05,.1):
            row=[str(delta),f"{100*alpha:g}\\%"]
            for model in ("gaussian_relative","gmm4_relative"):
                z=exactly(e,scenario=8,delta=delta,alpha=alpha,kind="sequential",model_id=model,calibration="critical",calibration_unit="sequence")
                row += [f"{z.mean_queries:.3f}",f"{int(z.sequence_failure_count)}/21"]
                selected.append(z.to_dict())
            rows.append(row)
    table(TABLES/"external_sensitivity.tex", "Every declared external critical-calibration objective. The 1\\% target forces a 64-query fallback because there are only 21 calibration sequences.",
          "tab:external-sensitivity", "$\\delta$ (dB) & $\\alpha$ & Gaussian queries & Gaussian failures & GMM4 queries & GMM4 failures", "rrrrrr",rows,
          "Failure counts concern sequences. The primary is GMM4 at 3 dB and 5\\%; the other objectives remain secondary.")
    pd.DataFrame(selected).to_csv(TABLES/"external_sensitivity.csv",index=False)
    print(json.dumps({"vienna_rows":len(selections),"external_rows":len(controls),"external_objectives":len(rows),"fits_or_policy_selections":False}))


if __name__ == "__main__":
    main()
