"""
STEP4_COMPARE.py - compare arrays from the Step 4 Monte-Carlo runs (PAIRED, layout by layout).

Needs step4_<array>_per_layout.csv files (made by STEP4_ARRAY_MONTE_CARLO.py with the SAME settings/seed for every array).
Because every array saw exactly the same random layouts and SIR levels, the arrays are compared on the SAME scenes:
for each layout we take (rate_B - rate_A) and report its mean with a 95 % confidence interval. If that interval does not
include 0, the difference between the arrays is real (not just luck of the layouts).
Output: step4_array_comparison.png and a printed table.   Needs: numpy, matplotlib
"""
import os, csv
import warnings
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)       # all-NaN slices when a column is blank
HERE   = os.path.dirname(os.path.abspath(__file__))
ARRAYS = ["tetra", "hexa", "octa", "square"]   # first one = reference
COL    = {"tetra": "tab:blue", "hexa": "tab:orange", "octa": "tab:green", "square": "tab:purple"}


def load(arr):
    p = os.path.join(HERE, f"step4_{arr}_per_layout.csv")
    if not os.path.isfile(p): print(f"[skip] {p} not found - run STEP4_ARRAY_MONTE_CARLO.py with ARRAY = '{arr}'"); return None
    with open(p) as f: rows = list(csv.DictReader(f))
    need = ["layout", "SIR_dB", "window_blind_rate", "window_topk_rate", "whole_blind"]
    if not rows or any(c not in rows[0] for c in need):
        raise SystemExit(f"{p} is not a Step-4 results file (missing columns). Rerun STEP4_ARRAY_MONTE_CARLO.py for '{arr}'.")
    newcols = ["dir_err_median_deg", "err3d_median_m", "z_err_median_m", "xy_err_median_m", "ms_per_hop"]
    old = [c for c in newcols if c not in rows[0]]
    if old: print(f"[warning] step4_{arr}_per_layout.csv comes from an OLD version of the Step 4 script (missing: {', '.join(old)}).\n"
                  f"          Detection results are still fine, but error / compute columns will be blank. Rerun STEP4_ARRAY_MONTE_CARLO.py with ARRAY = '{arr}' to fill them.\n")
    f_ = lambda v: float(v) if v not in ("", None) else np.nan
    return {(int(r["layout"]), int(r["SIR_dB"])): dict(wb=100 * f_(r["window_blind_rate"]), wk=100 * f_(r["window_topk_rate"]), hb=100 * f_(r["whole_blind"]),
                                                      ad=f_(r.get("dir_err_median_deg")), ed=f_(r.get("err3d_median_m")),
                                                      ez=f_(r.get("z_err_median_m")), exy=f_(r.get("xy_err_median_m")), ms=f_(r.get("ms_per_hop")))
            for r in rows}


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    D = {a: load(a) for a in ARRAYS}; arrs = [a for a in ARRAYS if D[a]]
    if len(arrs) < 2: raise SystemExit("Need at least two arrays' CSV files to compare.")
    sirs = sorted({k[1] for k in D[arrs[0]]}, reverse=True); layouts = sorted({k[0] for k in D[arrs[0]]})
    get = lambda a, s, key: np.array([D[a][(L, s)][key] for L in layouts])
    ref = arrs[0]
    print(f"{len(layouts)} identical random layouts per SIR. Reference array = {ref}. +/- = 95 % CI over layouts.\n")
    print(f"{'SIR':>5s} | " + " | ".join(f"{a + ' blind %':>18s}" for a in arrs) + " | " + " | ".join(f"{a + ' - ' + ref + ' (paired)':>26s}" for a in arrs[1:]) + " | verdict")
    for s in sirs:
        cells = [f"{np.mean(get(a, s, 'wb')):7.1f} +/- {ci95(get(a, s, 'wb')):4.1f}" for a in arrs]; diffs = []; verd = []
        for a in arrs[1:]:
            d = get(a, s, "wb") - get(ref, s, "wb"); m, c = d.mean(), ci95(d); diffs.append(f"{m:+8.1f} +/- {c:4.1f} pts".rjust(26))
            verd.append(f"{a} better" if m - c > 0 else (f"{ref} better" if m + c < 0 else "no clear difference"))
        print(f"{s:5d} | " + " | ".join(c.rjust(18) for c in cells) + " | " + " | ".join(diffs) + " | " + "; ".join(verd))
    print("\nMedian errors (median over layouts of each layout's median error, only layouts where the target was detected):")
    for a in arrs: print(f"  {a:7s} direction (deg): " + "  ".join(f"{s:+d}dB {np.nanmedian(get(a, s, 'ad')):.2f}" for s in sirs) + "   |   3-D (m): " + "  ".join(f"{s:+d}dB {np.nanmedian(get(a, s, 'ed')):.2f}" for s in sirs))

    # ---------------- benefit / cost summary
    MICS = {"tetra": 4, "hexa": 6, "octa": 6, "square": 4}; SHAPE = {"tetra": "3-D (pyramid)", "hexa": "flat (planar)", "octa": "3-D (octahedron)", "square": "flat (planar)"}
    avg = lambda a, key: np.array([np.nanmean([D[a][(L, s)][key] for s in sirs]) for L in layouts])        # per-layout average over all SIR levels
    easy = [s for s in sirs if s >= 5]
    pool = lambda a, key: np.array([D[a][(L, s)][key] for L in layouts for s in easy])
    print("\nSUMMARY (detection averaged over all five SIR levels; position errors pooled over SIR >= +5 dB, layouts where the target was detected)")
    print(f"{'array':8s}{'mics':>5s}  {'shape':16s}{'blind % (avg)':>15s}{'vs ' + ref + ' (paired)':>24s}{'top-3 % (avg)':>15s}{'vs ' + ref + ' (paired)':>24s}{'z err (m)':>11s}{'xy err (m)':>12s}{'ms/hop':>8s}")
    S = {}
    for a in arrs:
        b, k = avg(a, "wb"), avg(a, "wk"); S[a] = dict(b=b.mean(), k=k.mean(), z=np.nanmedian(pool(a, "ez")), xy=np.nanmedian(pool(a, "exy")), ms=np.nanmean(pool(a, "ms")))
        if a == ref: db = dk = "(reference)".rjust(24)
        else:
            d1, d2 = b - avg(ref, "wb"), k - avg(ref, "wk"); db = f"{d1.mean():+6.1f} +/- {ci95(d1):4.1f} pts".rjust(24); dk = f"{d2.mean():+6.1f} +/- {ci95(d2):4.1f} pts".rjust(24)
        print(f"{a:8s}{MICS.get(a, 0):5d}  {SHAPE.get(a, ''):16s}{S[a]['b']:15.1f}{db}{S[a]['k']:15.1f}{dk}{S[a]['z']:11.2f}{S[a]['xy']:12.2f}{S[a]['ms']:8.1f}")
    fig2, ax2 = plt.subplots(1, 5, figsize=(20, 4.2)); names = arrs; cols = [COL[a] for a in names]
    for a_, key, ttl, unit in zip(ax2, ["b", "k", "z", "xy", "ms"], ["Blind detection (avg over SIR)", "Top-3 detection (avg over SIR)", "Vertical (z) error, median", "Horizontal (x-y) error, median", "Compute per 32 ms hop"], ["%", "%", "m", "m", "ms"]):
        a_.bar(names, [S[a][key] for a in names], color=cols); a_.set_title(ttl, fontsize=11); a_.set_ylabel(unit); a_.grid(alpha=.3, axis="y")
        for i, a in enumerate(names): a_.text(i, S[a][key], f"{S[a][key]:.1f}" if key in ("b", "k", "ms") else f"{S[a][key]:.2f}", ha="center", va="bottom", fontsize=9)
    fig2.suptitle("Array trade-offs (same 30 layouts, detection within 10 deg)", fontsize=13); plt.tight_layout(); plt.savefig(os.path.join(HERE, "step4_array_tradeoffs.png"), dpi=110); plt.close(fig2)

    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5)); x = np.array(sirs)
    for k, (key, ttl) in enumerate([("wb", "Detection: strongest peak = target (window rate)"), ("wk", "Detection: target within top-3 peaks (window rate)"), ("hb", "Whole-recording: strongest peak = target")]):
        a_ = ax[0, k]
        for i, a in enumerate(arrs):
            off = (i - (len(arrs) - 1) / 2) * 0.5
            a_.errorbar(x + off, [np.mean(get(a, s, key)) for s in sirs], yerr=[ci95(get(a, s, key)) for s in sirs], marker="o", capsize=4, label=a, c=COL[a])
        a_.set_xlabel("SIR (dB)"); a_.set_ylabel("%"); a_.set_ylim(-3, 103); a_.invert_xaxis(); a_.grid(alpha=.3); a_.legend(); a_.set_title(ttl, fontsize=11)
    a_ = ax[1, 0]
    for a in arrs[1:]:
        m = [np.mean(get(a, s, "wb") - get(ref, s, "wb")) for s in sirs]; c = [ci95(get(a, s, "wb") - get(ref, s, "wb")) for s in sirs]
        a_.errorbar(x, m, yerr=c, marker="s", capsize=4, c=COL[a], label=f"{a} minus {ref}")
    a_.axhline(0, c="k", lw=1); a_.invert_xaxis(); a_.set_xlabel("SIR (dB)"); a_.set_ylabel("difference in blind detection rate (percentage points)"); a_.grid(alpha=.3); a_.legend()
    a_.set_title("PAIRED difference on the same layouts\n(error bar crossing 0 = no clear difference)", fontsize=11)
    for k, (key, unit, ttl) in enumerate([("ad", "deg", "Direction error when detected (median)"), ("ed", "m", "3-D position error when detected (median)")]):
        a_ = ax[1, 1 + k]
        for a in arrs: a_.plot(x, [np.nanmedian(get(a, s, key)) for s in sirs], "o-", c=COL[a], label=a)
        a_.invert_xaxis(); a_.set_xlabel("SIR (dB)"); a_.set_ylabel(unit); a_.grid(alpha=.3); a_.legend(); a_.set_title(ttl, fontsize=11)
    fig.suptitle(f"STEP 4 - array comparison on identical random layouts ({len(layouts)} layouts x {len(sirs)} SIR levels, detection = within 10 deg)", fontsize=13)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "step4_array_comparison.png"), dpi=110); plt.close(fig)
    print("\nsaved step4_array_comparison.png in", HERE)


if __name__ == "__main__":
    main()