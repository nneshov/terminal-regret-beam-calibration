"""Publication figures from immutable evaluated policies; no fitting/selection."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                    "axes.spines.right": False, "savefig.dpi": 220, "pdf.fonttype": 42,
                    "axes.titlesize": 11, "axes.labelsize": 10})
d = pd.read_csv(ROOT / "results/all_metrics.csv")
primary = d[(d.delta == 3) & (d.alpha == .05)]
styles = [
    ("Full scan", "full", "full_scan", "none"),
    ("Static training-optimal subset", "static", "optimal_training_static", "validation_size"),
    ("Gaussian relative / direct", "family_selected", "gaussian_relative", "critical"),
    ("Boosting / worst validation day", "family_selected", "masked_boosting", "worst_day_critical"),
    ("Batch GMM / worst validation day", "batch", "mixture_relative", "worst_day_critical"),
    ("Adaptive GMM / fixed budget", "fixed_budget", "mixture_relative", "validation_budget"),
    ("Selected GMM / direct (primary)", "family_selected", "mixture_relative", "critical"),
    ("Selected GMM / worst validation day", "family_selected", "mixture_relative", "worst_day_critical"),
    ("Fixed GMM4 / worst validation day", "fixed_reference", "mixture_relative_k4_r0.25", "worst_day_critical"),
    ("Fixed GMM4 / path residual", "fixed_reference", "mixture_relative_k4_r0.25", "path_residual"),
]
def row(op, analysis, family, calibration):
    match = primary[(primary.operator == op) & (primary.analysis == analysis)
                    & (primary.family == family) & (primary.calibration == calibration)]
    assert len(match) == 1
    return match.iloc[0]

def save(fig, stem):
    fig.savefig(FIG / (stem + ".pdf"), bbox_inches="tight")
    fig.savefig(FIG / (stem + ".png"), bbox_inches="tight")
    plt.close(fig)

table = []
for op in "ABC":
    for label, analysis, family, calibration in styles:
        r = row(op, analysis, family, calibration)
        table.append({"operator": op, "method": label, **r.to_dict()})
pd.DataFrame(table).to_csv(TAB / "primary_comparison.csv", index=False)

fig, axes_grid = plt.subplots(2, 2, figsize=(9.2, 9.2), sharey="row",
                             gridspec_kw={"width_ratios": [1.05, 1.]})
axes = axes_grid.ravel()
y = np.arange(len(styles))
for j, op in enumerate("BC"):
    values = [row(op, *s[1:]) for s in styles]
    costs = np.array([r.mean_queries for r in values])
    risks = np.array([r.violation_rate * 100 for r in values])
    colors = ["#708090"] * len(styles)
    colors[6] = "#b84b37"; colors[8] = "#206b89"
    ax, risk_ax = axes[j*2:j*2+2]
    ax.barh(y, costs, color=colors, height=.65)
    risk_ax.barh(y, risks, color=colors, height=.65)
    ax.set_title(f"Operator {op}: queries")
    risk_ax.set_title(f"Operator {op}: loss > 3 dB")
    ax.set_xlabel("Mean paid scalar queries"); ax.set_xlim(0, 8.9)
    risk_ax.set_xlabel("Observed failure (%)"); risk_ax.set_xlim(0, 8.9)
    risk_ax.axvline(5, color="#9d2c25", linestyle="--", linewidth=1)
    for yy, cost, risk in zip(y, costs, risks):
        ax.text(cost + .08, yy, f"{cost:.2f}", va="center", fontsize=8)
        risk_ax.text(risk + .08, yy, f"{risk:.2f}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=.15); risk_ax.grid(axis="x", alpha=.15)
    ax.set_yticks(y, [s[0] for s in styles]); ax.invert_yaxis()
fig.suptitle("Frozen policies on later dates: cost and failure must be read together", fontsize=12, y=1.01)
fig.tight_layout(w_pad=1.6, h_pad=2.2)
save(fig, "heldout_primary_comparison")

fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), sharey=True)
for ax, op in zip(axes, "ABC"):
    for family, color, marker, name in [("gaussian_relative_s0.1", "#8f6338", "s", "Fixed Gaussian"),
                                       ("mixture_relative_k4_r0.25", "#206b89", "o", "Fixed GMM4")]:
        sub = primary[(primary.operator == op) & (primary.analysis == "fixed_reference") & (primary.family == family)]
        modes = ["critical", "worst_day_critical", "path_residual"]
        points = [sub[sub.calibration == mode].iloc[0] for mode in modes]
        ax.plot([r.mean_queries for r in points], [100*r.violation_rate for r in points],
                marker=marker, color=color, linewidth=1.2, label=name)
        for short, r in zip(("direct", "day max", "path"), points):
            offset = (3, 5) if family.startswith("mixture") else (3, -11)
            ax.annotate(short, (r.mean_queries, 100*r.violation_rate), xytext=offset,
                        textcoords="offset points", fontsize=7, color=color)
    ax.axhline(5, color="#9d2c25", linestyle="--", linewidth=1)
    ax.set_title(f"{op}: {'development' if op == 'A' else 'held out'}")
    ax.set_xlabel("Mean paid scalar queries"); ax.grid(alpha=.15)
axes[0].set_ylabel("Observed loss > 3 dB (%)")
axes[-1].legend(loc="upper right", frameon=False, fontsize=8)
axes[0].set_ylim(-.4, 7.4)
fig.tight_layout(w_pad=1.5)
save(fig, "same_path_calibration")

fixed = d[(d.analysis == "fixed_reference") & (d.family == "mixture_relative_k4_r0.25")
          & (d.calibration == "worst_day_critical")].copy()
fixed.to_csv(TAB / "fixed_model_sensitivity.csv", index=False)
objectives = [(delta, alpha) for delta in (1., 3., 6.) for alpha in (.01, .05, .1)]
ratios = np.array([[fixed[(fixed.operator == op)&(fixed.delta == delta)&(fixed.alpha == alpha)].iloc[0].violation_rate/alpha
                    for delta, alpha in objectives] for op in "ABC"])
fig, ax = plt.subplots(figsize=(11, 3.1))
im = ax.imshow(ratios, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=0, vcenter=1, vmax=2), aspect="auto")
for i, op in enumerate("ABC"):
    for j, (delta, alpha) in enumerate(objectives):
        r = fixed[(fixed.operator == op)&(fixed.delta == delta)&(fixed.alpha == alpha)].iloc[0]
        ax.text(j, i, f"{100*r.violation_rate:.2f}%\n{100*r.measurement_saving_fraction:.1f}% saved",
                ha="center", va="center", fontsize=8, color="white" if ratios[i,j]<.3 else "black")
ax.set_xticks(range(9), [f"{delta:g} dB / {100*alpha:g}%" for delta, alpha in objectives])
ax.set_yticks(range(3), ["A (development)", "B (held out)", "C (held out)"])
ax.set_xlabel("Loss tolerance / nominal failure target")
ax.set_title("Prespecified fixed GMM4 with worst-validation-day calibration")
cbar = fig.colorbar(im, ax=ax, fraction=.035, pad=.025)
cbar.set_label("Observed risk / target")
fig.tight_layout()
save(fig, "fixed_model_objective_sensitivity")

days = pd.read_csv(ROOT / "results/primary_per_day.csv")
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
day_specs = [("family_selected", "mixture_relative", "critical", "Selected GMM / direct", "#b84b37", -.12),
             ("family_selected", "mixture_relative", "worst_day_critical", "Selected GMM / day max", "#a48652", 0),
             ("fixed_reference", "mixture_relative_k4_r0.25", "worst_day_critical", "Fixed GMM4 / day max", "#206b89", .12)]
for ax, op in zip(axes, "BC"):
    dates = sorted(days[days.operator == op].test_date.unique())
    for analysis, family, calibration, label, color, offset in day_specs:
        sub = days[(days.operator == op)&(days.analysis == analysis)&(days.family == family)&(days.calibration == calibration)].sort_values("test_date")
        ax.plot(np.arange(len(dates))+offset, 100*sub.violation_rate, "o-", color=color, linewidth=1, label=label)
    ax.axhline(5, color="#9d2c25", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(dates)), dates); ax.set_title(f"Operator {op}")
    ax.set_xlim(-.35, 1.35); ax.set_ylim(0, 7.5); ax.grid(axis="y", alpha=.15)
axes[0].set_ylabel("Observed loss > 3 dB (%)")
axes[1].legend(loc="lower left", frameon=False, fontsize=8)
fig.tight_layout()
save(fig, "heldout_day_risk")
print("Wrote four vector figures, PNG previews and two result tables.")
