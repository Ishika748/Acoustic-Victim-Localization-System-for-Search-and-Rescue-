"""
STEP5_COMPARE_SRP_GCC.py - SRP-PHAT vs GCC-PHAT (+multilateration) on the SAME random layouts, same SIR levels, same front end.

Needs, in the same folder:  step4_<array>_per_layout.csv  (SRP-PHAT, from STEP4_ARRAY_MONTE_CARLO.py)
                            step5_gcc_<array>_per_layout.csv (GCC-PHAT, from STEP5_GCC_MONTE_CARLO.py)
Paired comparison: for each layout and SIR we take (GCC rate - SRP rate); the mean difference is reported with a 95 % confidence interval.
If the interval excludes 0 the algorithms really differ. Output: step5_srp_vs_gcc.png, step5_srp_vs_gcc_summary.png, printed tables.
Detection = strongest SRP peak / the single GCC multilateration estimate points within 10 deg of the true target direction.
"""
import os, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ARRAYS = ["tetra", "hexa", "octa", "square"]


def load(path, rate_key, e3_key):
    if not os.path.isfile(path): return None
    f = lambda v: float(v) if v not in ("", None) else np.nan
    with open(path) as fh: rows = list(csv.DictReader(fh))
    return {(int(r["layout"]), int(r["SIR_dB"])): dict(b=100 * f(r[rate_key]), ad=f(r.get("dir_err_median_deg")), e3=f(r.get(e3_key)), ms=f(r.get("ms_per_hop"))) for r in rows}


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    D = {}
    for a in ARRAYS:
        s, g = load(os.path.join(HERE, f"step4_{a}_per_layout.csv"), "window_blind_rate", "err3d_median_m"), load(os.path.join(HERE, f"step5_gcc_{a}_per_layout.csv"), "window_blind_rate", "err3d_median_detected_m")
        if s and g: D[a] = (s, g)
        else: print(f"[skip] {a}: need both step4_{a}_per_layout.csv and step5_gcc_{a}_per_layout.csv")
    if not D: raise SystemExit("no complete pairs of CSV files found")
    arrs = list(D); k0 = D[arrs[0]][0]; sirs = sorted({k[1] for k in k0}, reverse=True); layouts = sorted({k[0] for k in k0})
    get = lambda a, alg, s, key: np.array([D[a][alg][(L, s)][key] for L in layouts])
    print(f"{len(layouts)} identical layouts per SIR. Blind detection (%), mean +/- 95% CI. Paired difference = GCC - SRP.\n")
    print(f"{'array':7s}{'SIR':>5s} | {'SRP-PHAT':>15s} | {'GCC-PHAT':>15s} | {'GCC - SRP (paired)':>20s} | verdict")
    for a in arrs:
        for s in sirs:
            sr, gc = get(a, 0, s, "b"), get(a, 1, s, "b"); d = gc - sr; m, c = d.mean(), ci95(d)
            print(f"{a:7s}{s:5d} | {sr.mean():8.1f} +/-{ci95(sr):4.1f} | {gc.mean():8.1f} +/-{ci95(gc):4.1f} | {m:+9.1f} +/-{c:5.1f} pts | " + ("SRP better" if m + c < 0 else ("GCC better" if m - c > 0 else "no clear difference")))
    print("\nSUMMARY averaged over all SIR levels (errors: median over layouts, only layouts where the target was detected)")
    print(f"{'array':7s}{'mics':>5s} | {'SRP blind %':>12s}{'GCC blind %':>13s}{'GCC-SRP (paired)':>20s} | {'dir err (deg) SRP/GCC':>22s} | {'3-D err (m) SRP/GCC':>21s} | {'ms/hop SRP/GCC':>16s}")
    S = {}
    for a in arrs:
        av = lambda alg, key: np.array([np.nanmean([D[a][alg][(L, s)][key] for s in sirs]) for L in layouts]); pool = lambda alg, key: np.nanmedian([D[a][alg][(L, s)][key] for L in layouts for s in sirs])
        sb, gb = av(0, "b"), av(1, "b"); d = gb - sb; mics = {"tetra": 4, "hexa": 6, "octa": 6, "square": 4}[a]
        S[a] = dict(sb=sb.mean(), gb=gb.mean(), se=pool(0, "e3"), ge=pool(1, "e3"), sm=np.nanmean(av(0, "ms")), gm=np.nanmean(av(1, "ms")))
        print(f"{a:7s}{mics:5d} | {sb.mean():12.1f}{gb.mean():13.1f}{d.mean():+12.1f} +/-{ci95(d):4.1f} | {pool(0, 'ad'):9.2f} / {pool(1, 'ad'):5.2f}     | {S[a]['se']:9.2f} / {S[a]['ge']:5.2f}     | {S[a]['sm']:7.1f} / {S[a]['gm']:4.1f}")
    n = len(arrs); fig, ax = plt.subplots(1, n, figsize=(4.6 * n, 4.4), squeeze=False); x = np.array(sirs)
    for i, a in enumerate(arrs):
        for alg, lab, col in [(0, "SRP-PHAT", "tab:blue"), (1, "GCC-PHAT", "tab:red")]:
            ax[0, i].errorbar(x + (0.25 if alg else -0.25), [get(a, alg, s, "b").mean() for s in sirs], yerr=[ci95(get(a, alg, s, "b")) for s in sirs], marker="o", capsize=3, label=lab, c=col)
        ax[0, i].set_title(a.upper()); ax[0, i].set_xlabel("SIR (dB)"); ax[0, i].invert_xaxis(); ax[0, i].set_ylim(-3, 103); ax[0, i].grid(alpha=.3)
        if i == 0: ax[0, i].set_ylabel("blind detection (% of windows)"); ax[0, i].legend()
    fig.suptitle("SRP-PHAT vs GCC-PHAT + multilateration: target detection on identical layouts (mean +/- 95% CI)"); plt.tight_layout(); plt.savefig(os.path.join(HERE, "step5_srp_vs_gcc.png"), dpi=110); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4)); xs = np.arange(n); w = .38
    for k, (key, ttl, unit) in enumerate([(("sb", "gb"), "Detection averaged over SIR", "%"), (("se", "ge"), "3-D error when detected (median)", "m"), (("sm", "gm"), "Compute per 32 ms hop", "ms")]):
        ax[k].bar(xs - w / 2, [S[a][key[0]] for a in arrs], w, label="SRP-PHAT", color="tab:blue"); ax[k].bar(xs + w / 2, [S[a][key[1]] for a in arrs], w, label="GCC-PHAT", color="tab:red")
        ax[k].set_xticks(xs); ax[k].set_xticklabels(arrs); ax[k].set_title(ttl); ax[k].set_ylabel(unit); ax[k].grid(alpha=.3, axis="y")
    ax[0].legend(); plt.tight_layout(); plt.savefig(os.path.join(HERE, "step5_srp_vs_gcc_summary.png"), dpi=110); plt.close(fig)
    print("\nsaved step5_srp_vs_gcc.png and step5_srp_vs_gcc_summary.png in", HERE)


if __name__ == "__main__":
    main()