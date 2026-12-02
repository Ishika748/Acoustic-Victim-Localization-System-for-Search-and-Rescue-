"""
STEP6_SRP_VS_GCC_PANEL_PLOTS.py - four panel-ready plots that compare SRP-PHAT and GCC-PHAT (+multilateration). No simulation: it only reads result files.

Needs in the same folder:
  step4_<array>_per_layout.csv      (SRP-PHAT,  STEP4_ARRAY_MONTE_CARLO.py)   for tetra, octa, hexa
  step5_gcc_<array>_per_layout.csv  (GCC-PHAT,  STEP5_GCC_MONTE_CARLO.py)     for tetra, octa, hexa
  step4_3d_array_summary.csv        (STEP4_3D_ARRAY_COMPARISON.py)   and   step5_3d_gcc_summary.csv (STEP5_3D_GCC_ARRAY_COMPARISON.py)   -> plot 4 only
Both algorithms ran on the SAME 30 random layouts, SIR levels, front end and 10-degree detection rule, so all comparisons are paired.
Plots:  1  detection vs SIR (tetra, octa)         2  detection averaged over SIR for the three arrays (+ paired difference)
        3  precision when the target is found     4  why GCC misses: what each estimate points at (SIR 10 dB)
Output: panel_1_detection_vs_sir.png, panel_2_detection_by_array.png, panel_3_precision_when_found.png, panel_4_why_gcc_misses.png, panel_srp_vs_gcc_all4.png
"""
import os, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ARRAYS = ["tetra", "octa", "hexa"]
BLUE, RED = "#1f77b4", "#d62728"; SIRS = [15, 10, 5, 0, -5]
f_ = lambda v: float(v) if v not in ("", None) else np.nan


def load(path, e3key):
    if not os.path.isfile(path): raise SystemExit(f"missing file: {path}")
    with open(path) as fh: rows = list(csv.DictReader(fh))
    return {(int(r["layout"]), int(r["SIR_dB"])): dict(b=100 * f_(r["window_blind_rate"]), ad=f_(r.get("dir_err_median_deg")), e3=f_(r.get(e3key))) for r in rows}


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


S = {a: load(os.path.join(HERE, f"step4_{a}_per_layout.csv"), "err3d_median_m") for a in ARRAYS}
G = {a: load(os.path.join(HERE, f"step5_gcc_{a}_per_layout.csv"), "err3d_median_detected_m") for a in ARRAYS}
LAY = sorted({k[0] for k in S["tetra"]}); N = len(LAY)
vec = lambda D, a, s, key="b": np.array([D[a][(L, s)][key] for L in LAY])
avg = lambda D, a: np.array([np.nanmean([D[a][(L, s)]["b"] for s in SIRS]) for L in LAY])


def p1(ax):
    for a, mk, ls in [("tetra", "o", "-"), ("octa", "s", "--")]:
        for D, c, nm in [(S, BLUE, "SRP-PHAT"), (G, RED, "GCC-PHAT")]:
            m = np.array([vec(D, a, s).mean() for s in SIRS]); e = np.array([ci95(vec(D, a, s)) for s in SIRS])
            ax.plot(SIRS, m, mk + ls, c=c, lw=2, ms=7, label=f"{nm} - {a}"); ax.fill_between(SIRS, m - e, m + e, color=c, alpha=.12)
    ax.set_xlabel("SIR (dB)   [target level vs. noise: right = noisier]"); ax.set_ylabel("target found (% of windows)"); ax.invert_xaxis(); ax.set_ylim(0, 100); ax.grid(alpha=.3); ax.legend(fontsize=9)
    d10 = vec(S, "tetra", 10).mean() - vec(G, "tetra", 10).mean(); ax.annotate(f"+{d10:.0f} points\nat +10 dB", xy=(10, (vec(S, 'tetra', 10).mean() + vec(G, 'tetra', 10).mean()) / 2), xytext=(6.5, 78), fontsize=10, arrowprops=dict(arrowstyle="->"))
    ax.set_title("1. SRP-PHAT finds the target more often at every noise level\n(mean +/- 95% CI over 30 layouts)", fontsize=11)


def p2(ax):
    x = np.arange(len(ARRAYS)); w = .38
    for k, (D, c, nm) in enumerate([(S, BLUE, "SRP-PHAT"), (G, RED, "GCC-PHAT")]):
        v = [avg(D, a) for a in ARRAYS]; ax.bar(x + (k - .5) * w, [t.mean() for t in v], w, yerr=[ci95(t) for t in v], capsize=4, color=c, label=nm)
    for i, a in enumerate(ARRAYS):
        d = avg(G, a) - avg(S, a); ax.text(i, max(avg(S, a).mean(), avg(G, a).mean()) + 9, f"GCC - SRP\n{d.mean():+.1f} +/- {ci95(d):.1f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{a}\n({'3-D' if a in ('tetra', 'octa') else 'flat'}, {4 if a in ('tetra', 'square') else 6} mics)" for a in ARRAYS]); ax.set_ylim(0, 62); ax.grid(alpha=.3, axis="y")
    ax.set_ylabel("target found, averaged over all SIR (% of windows)"); ax.legend(loc="upper right")
    ax.set_title("2. SRP-PHAT wins on every array; 3-D arrays beat flat ones\n(paired difference in points, +/- 95% CI)", fontsize=11)


def p3(ax):
    x = np.arange(len(ARRAYS)); w = .38; pool = lambda D, a, key: np.array([D[a][(L, s)][key] for L in LAY for s in SIRS], float)
    for k, (D, c, nm) in enumerate([(S, BLUE, "SRP-PHAT"), (G, RED, "GCC-PHAT")]):
        med = []; lo = []; hi = []; ang = []
        for a in ARRAYS:
            v = pool(D, a, "e3"); v = v[~np.isnan(v)]; med.append(np.median(v)); lo.append(np.median(v) - np.percentile(v, 25)); hi.append(np.percentile(v, 75) - np.median(v))
            t = pool(D, a, "ad"); ang.append(np.nanmedian(t))
        ax.bar(x + (k - .5) * w, med, w, yerr=[lo, hi], capsize=4, color=c, label=nm)
        for xi, (m, an) in enumerate(zip(med, ang)): ax.text(xi + (k - .5) * w, m + hi[xi] + .08, f"{an:.2f} deg", ha="center", fontsize=8, rotation=0)
    ax.set_xticks(x); ax.set_xticklabels(ARRAYS); ax.set_ylabel("3-D position error when found (m)"); ax.set_ylim(0, 4.5); ax.grid(alpha=.3, axis="y"); ax.legend(loc="upper center", ncol=2)
    ax.set_title("3. When GCC-PHAT does find the target it is more precise\n(median, bars = quartiles; label = direction error; found layouts only)", fontsize=11)


def p4(ax):
    sp, gp = os.path.join(HERE, "step4_3d_array_summary.csv"), os.path.join(HERE, "step5_3d_gcc_summary.csv")
    if not (os.path.isfile(sp) and os.path.isfile(gp)): ax.text(.5, .5, "plot 4 needs step4_3d_array_summary.csv and step5_3d_gcc_summary.csv", ha="center"); return
    rd = lambda p: {r["array"]: r for r in csv.DictReader(open(p))}; Sd, Gd = rd(sp), rd(gp); cls = ["target", "mirror", "noise", "other"]; col = dict(target="tab:green", mirror="tab:orange", noise="tab:red", other="gray")
    xs = []; labels = []
    for i, a in enumerate(ARRAYS):
        for k, (D, nm) in enumerate([(Sd, "SRP"), (Gd, "GCC")]):
            x = i * 3 + k; xs.append(x); labels.append(nm); b = 0
            for c in cls:
                v = float(D[a][f"window_pct_{c}"]); ax.bar(x, v, bottom=b, color=col[c], edgecolor="k", linewidth=.4, label=c if (i == 0 and k == 0) else None)
                if v > 6: ax.text(x, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if c != "other" else "black")
                b += v
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9)
    for i, a in enumerate(ARRAYS): ax.text(i * 3 + .5, -13, a, ha="center", fontsize=10, weight="bold")
    ax.set_ylabel("% of windows (SIR +10 dB)"); ax.set_ylim(0, 100); ax.legend(title="strongest estimate points at", ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.14), frameon=True)
    ax.set_title("4. Why GCC misses: with 5 sources its estimate often lands on no real source\n(green = target, orange = mirror image, red = noise source, gray = other)", fontsize=11)


def main():
    for name, fn, size in [("panel_1_detection_vs_sir", p1, (8, 5.2)), ("panel_2_detection_by_array", p2, (8, 5.2)), ("panel_3_precision_when_found", p3, (8, 5.2)), ("panel_4_why_gcc_misses", p4, (9.5, 5.6))]:
        fig, ax = plt.subplots(figsize=size); fn(ax); plt.tight_layout(); plt.savefig(os.path.join(HERE, name + ".png"), dpi=140); plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(17, 11.5))
    for ax, fn in zip(axs.ravel(), [p1, p2, p3, p4]): fn(ax)
    fig.suptitle("SRP-PHAT vs GCC-PHAT on real audio: 5 simultaneous sources, reverberant room (RT60 0.6 s), 30 random layouts, detection = within 10 deg", fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, .96)); plt.savefig(os.path.join(HERE, "panel_srp_vs_gcc_all4.png"), dpi=120); plt.close(fig)
    t = lambda a, s: (vec(S, a, s).mean(), vec(G, a, s).mean())
    print("Headline numbers (blind detection, % of windows):\n" + "\n".join(f"  {a:7s} SIR +10 dB: SRP {t(a, 10)[0]:.0f}% vs GCC {t(a, 10)[1]:.0f}%   | avg over SIR: SRP {avg(S, a).mean():.1f}% vs GCC {avg(G, a).mean():.1f}%" for a in ARRAYS))
    print("\nsaved 4 single plots + panel_srp_vs_gcc_all4.png in", HERE)


if __name__ == "__main__":
    main()
