"""
PLOT_TETRA_PERFORMANCE.py  -  how well does the tetra array localise? TRUE vs ESTIMATED sources.

Self-contained (does not import your other scripts). Needs scene_tetra.npz from ROOM_SETUP_AUDIO.py in the same folder.
Produces: tetra_performance.png  and a printed table.

Evaluation method
  * the SRP-PHAT localiser runs frame by frame (same algorithm/settings as SRP_LOCALIZE.py)
  * the ~0.8 s accumulated SRP map gives the 5 strongest peaks (separated by >= 20 deg in direction)
  * every TRUE source is matched to the peak closest to it in DIRECTION; detected if within DET_DEG degrees
    (the true positions are used only to score the result, never by the localiser)
"""
import os, time
from itertools import combinations
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================================================================ USER SETTINGS
HERE       = os.path.dirname(os.path.abspath(__file__))
ARRAY      = "tetra"              # which scene to localise: reads scene_<ARRAY>.npz written by ROOM_SETUP_AUDIO.py
SCENE_FILE = os.path.join(HERE, f"scene_{ARRAY}.npz")   # or a full path, e.g. r"C:\\Users\\user\\...\\scene_tetra.npz"
NFFT       = 1024                 # 64 ms window at 16 kHz
HOP        = 512                  # 32 ms hop  -> one location update every 32 ms
UPSAMPLE   = 4                    # GCC interpolation (sub-sample delay resolution)
BAND       = (300, 5000)          # Hz used for localisation
FORGET     = 0.85                 # recursive averaging of the cross-spectra (0 = single frame)
SNR_WEIGHT = True                 # True: favour bins above the noise floor (good for transient sources like speech,
                                  # NOT for a steady source such as a drone -> set False for that)
COARSE     = 0.5                  # coarse grid step (m)
FINE       = 0.125                # fine grid step (m)
WARMUP_S   = 1.0                  # ignore the first second in the statistics (averages still filling up)
MAP_WINDOW = 25                   # frames (~0.8 s) averaged for the multi-source map / peaks
# =============================================================================
C = 343.0


class RealTimeSRP:
    def __init__(self, mics, room, fs):
        self.mics, self.fs, self.room = mics, fs, np.array(room, float)
        self.M = mics.shape[1]
        self.pairs = list(combinations(range(self.M), 2))
        f = np.fft.rfftfreq(NFFT, 1 / fs)
        self.band = ((f >= BAND[0]) & (f <= BAND[1])).astype(float)
        self.win = np.hanning(NFFT); self.nlag = NFFT * UPSAMPLE
        ax = [np.arange(0.25, L, COARSE) for L in room]
        g = np.meshgrid(*ax, indexing="ij"); self.grid = np.vstack([a.ravel() for a in g])
        self.tab = self._lag_index(self.grid)
        self.buf = np.zeros((self.M, NFFT)); self.G = np.zeros((len(self.pairs), len(f)), complex)
        self.Pn = None; self.Phist = []; self.hist = []

    def _lag_index(self, pts):
        d = np.linalg.norm(pts[:, None, :] - self.mics[:, :, None], axis=0)           # (M, N) distances
        t = np.empty((len(self.pairs), pts.shape[1]), np.int32)
        for p, (i, j) in enumerate(self.pairs):                                       # expected TDOA of every grid point
            t[p] = np.round((d[i] - d[j]) / C * self.fs * UPSAMPLE).astype(np.int64) % self.nlag
        return t

    def _gain(self, P):                                                               # noise-floor tracking (min. statistics)
        self.Pn = P.copy() if self.Pn is None else 0.9 * self.Pn + 0.1 * P
        self.Phist.append(self.Pn.copy()); self.Phist = self.Phist[-100:]             # ~3 s memory
        noise = 2.0 * np.min(self.Phist, axis=0)
        return np.clip(1 - noise / (self.Pn + 1e-12), 0, 1) ** 2

    def push(self, block):
        t0 = time.perf_counter()
        self.buf = np.concatenate([self.buf[:, HOP:], block], axis=1)
        X = np.fft.rfft(self.buf * self.win, axis=1)
        w = self.band.copy()
        if SNR_WEIGHT: w = w * self._gain(np.mean(np.abs(X) ** 2, axis=0))
        if (not SNR_WEIGHT) or w.sum() / self.band.sum() >= 0.03:                     # skip frames with nothing above noise
            for p, (i, j) in enumerate(self.pairs):
                G = X[i] * np.conj(X[j]); G = G / (np.abs(G) + 1e-12) * w             # PHAT
                self.G[p] = FORGET * self.G[p] + (1 - FORGET) * G
        gcc = np.fft.irfft(self.G, n=self.nlag, axis=1)
        srp = sum(gcc[p][self.tab[p]] for p in range(len(self.pairs)))                # SRP on the coarse grid
        c0 = self.grid[:, int(np.argmax(srp))]
        r = np.arange(-COARSE, COARSE + 1e-9, FINE)                                   # fine refinement
        g = np.meshgrid(c0[0] + r, c0[1] + r, c0[2] + r, indexing="ij"); fine = np.vstack([a.ravel() for a in g])
        fine = fine[:, np.all((fine > 0) & (fine < self.room[:, None]), axis=0)]
        tab = self._lag_index(fine); sf = sum(gcc[p][tab[p]] for p in range(len(self.pairs)))
        est = fine[:, int(np.argmax(sf))]
        self.hist.append(est)
        return dict(est=est, track=np.median(self.hist[-15:], axis=0), srp=srp, ms=(time.perf_counter() - t0) * 1e3)

    def peaks(self, srp, k=3, excl_deg=20.0):
        """k strongest peaks separated in DIRECTION (range is weakly observable for a small array)."""
        c = self.mics.mean(axis=1, keepdims=True)
        u = self.grid - c; u /= np.linalg.norm(u, axis=0, keepdims=True)
        s = srp.copy(); out = []
        for _ in range(k):
            i = int(np.argmax(s)); out.append(self.grid[:, i].copy()); s[(u.T @ u[:, i]) > np.cos(np.radians(excl_deg))] = -np.inf
        return out


def doa_deg(p, src, c):
    u, v = np.asarray(src) - c, np.asarray(p) - c
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / (np.linalg.norm(v) + 1e-12), -1, 1))))



DET_DEG = 60.0        # a source counts as "detected" if a peak lies within this many degrees of its true direction
TOPK    = 5           # number of peaks extracted from each accumulated map


def match(peaks, p_true, c):
    """peak closest in direction to a true source -> (peak, direction error deg, 3-D error m)."""
    a = [doa_deg(p, p_true, c) for p in peaks]; j = int(np.argmin(a))
    return peaks[j], a[j], float(np.linalg.norm(peaks[j] - p_true))


def main():
    path = os.path.join(HERE, "scene_tetra.npz")
    if not os.path.isfile(path): raise FileNotFoundError(f"{path} not found - run ROOM_SETUP_AUDIO.py with ARRAY = 'tetra' first")
    d = np.load(path, allow_pickle=True)
    mix, mics, fs, room = d["mix"], d["mics"], int(d["fs"]), d["room"]
    names, roles, pos = [str(n) for n in d["names"]], [str(r) for r in d["roles"]], d["positions"]
    c = mics.mean(axis=1); short = [n.replace("data_", "").replace("ambient_", "") for n in names]
    loc = RealTimeSRP(mics, room, fs)
    res = []
    for s_ in range(0, mix.shape[1] - HOP + 1, HOP):
        r = loc.push(mix[:, s_:s_ + HOP]); r["t"] = (s_ + HOP) / fs; res.append(r)
    k0 = int(WARMUP_S * fs / HOP)

    # ---- (1) whole-recording estimate for every true source
    smap = np.mean([r["srp"] for r in res[k0:]], axis=0); pk = loc.peaks(smap, k=TOPK)
    rows = []
    for n, r_, p in zip(short, roles, pos):
        pe, a, e3 = match(pk, p, c); rows.append((n, r_, p, pe, a, e3, a < DET_DEG))
    print(f"TETRA ({mix.shape[0]} mics) - true vs estimated, whole recording (accumulated map after {WARMUP_S:.0f} s warm-up)")
    print(f"{'source':14s}{'role':8s}{'true (x,y,z) m':22s}{'estimated (x,y,z) m':24s}{'dir err':>9s}{'3-D err':>9s}  detected")
    for n, r_, p, pe, a, e3, ok in rows:
        tru = "(%.1f, %.1f, %.1f)" % tuple(p)
        if ok: print(f"{n:14s}{r_:8s}{tru:22s}{'(%.1f, %.1f, %.1f)' % tuple(pe):24s}{a:8.1f}d{e3:8.2f}m  YES")
        else:  print(f"{n:14s}{r_:8s}{tru:22s}{'-- missed (no peak within %.0f deg)' % DET_DEG:24s}{'':>9s}{'':>9s}  no  (nearest peak {a:.0f} deg away)")

    # ---- (2) time-resolved: sliding 0.8 s map, peak associated to the target
    tj = [i for i, r_ in enumerate(roles) if r_ == "target"][0]; tp = pos[tj]
    T, EST, ANG, TOP1, INTOP = [], [], [], [], []
    for k in range(max(k0, MAP_WINDOW), len(res), 3):
        m = np.mean([r["srp"] for r in res[k - MAP_WINDOW + 1:k + 1]], axis=0); pks = loc.peaks(m, k=TOPK)
        pe, a, _ = match(pks, tp, c)
        T.append(res[k]["t"]); EST.append(pe); ANG.append(a); TOP1.append(doa_deg(pks[0], tp, c) < DET_DEG); INTOP.append(a < DET_DEG)
    T, EST, ANG = np.array(T), np.array(EST), np.array(ANG)
    good = ANG < DET_DEG
    print(f"\nTarget '{short[tj]}' over time (sliding 0.8 s windows, {len(T)} windows):")
    print(f"  target is the STRONGEST peak in {100*np.mean(TOP1):.0f}% of windows, within the top-{TOPK} in {100*np.mean(INTOP):.0f}%")
    if good.any():
        e3 = np.linalg.norm(EST[good] - tp, axis=1)
        print(f"  when detected: median direction error {np.median(ANG[good]):.1f} deg, median 3-D error {np.median(e3):.2f} m")

    # ---- plots
    col = {"target": "tab:green", "noise": "tab:red"}
    fig = plt.figure(figsize=(18, 10))
    ax = fig.add_subplot(2, 3, 1, projection="3d")
    X, Y, Z = room
    for z in (0, Z): ax.plot([0, X, X, 0, 0], [0, 0, Y, Y, 0], [z] * 5, "k-", alpha=.25)
    for cx, cy in [(0, 0), (X, 0), (X, Y), (0, Y)]: ax.plot([cx, cx], [cy, cy], [0, Z], "k-", alpha=.25)
    ax.scatter(*mics, c="b", s=30)
    for n, r_, p, pe, a, e3, ok in rows:
        ax.scatter(*p, c=col[r_], marker="*", s=200, edgecolor="k"); ax.text(*p, " " + n + ("" if ok else " (missed)"), fontsize=8)
        if ok: ax.scatter(*pe, c=col[r_], marker="x", s=90, linewidths=3); ax.plot(*zip(p, pe), c=col[r_], ls="--")
    ax.set_title("3-D: star = TRUE source, x = ESTIMATED"); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")

    a2 = fig.add_subplot(2, 3, 2)
    a2.plot([0, X, X, 0, 0], [0, 0, Y, Y, 0], "k-"); a2.plot(mics[0], mics[1], "bo", label="tetra mics")
    for n, r_, p, pe, a, e3, ok in rows:
        a2.plot(p[0], p[1], "*", c=col[r_], ms=18, mec="k")
        if ok:
            a2.plot(pe[0], pe[1], "x", c=col[r_], ms=11, mew=3)
            a2.annotate("", xy=pe[:2], xytext=p[:2], arrowprops=dict(arrowstyle="->", color=col[r_], ls="--"))
            a2.annotate(f"{n}\n{a:.1f} deg / {e3:.1f} m", p[:2], fontsize=8, xytext=(6, 6), textcoords="offset points")
        else:
            a2.annotate(f"{n}\nMISSED", p[:2], fontsize=8, color="gray", xytext=(6, 6), textcoords="offset points")
    a2.set_aspect("equal"); a2.grid(alpha=.3); a2.set_xlabel("x (m)"); a2.set_ylabel("y (m)")
    a2.set_title("Top view: TRUE (star) vs ESTIMATED (x); green = target, red = noise"); a2.legend(loc="lower left", fontsize=8)

    a3 = fig.add_subplot(2, 3, 3); xs = np.arange(len(rows)); w = .38
    bars = a3.bar(xs - w/2, [r[4] for r in rows], w, color=[col[r[1]] for r in rows], label="direction error (deg)")
    for bar, r in zip(bars, rows):
        if not r[6]: bar.set_alpha(.3); bar.set_hatch("//")
    a3.axhline(DET_DEG, c="k", ls=":"); a3.text(len(rows) - .5, DET_DEG + 1, f"detection limit {DET_DEG:.0f} deg", ha="right", fontsize=8)
    a3.set_xticks(xs); a3.set_xticklabels([r[0] for r in rows], fontsize=8); a3.set_ylabel("direction error (deg)")
    b = a3.twinx(); b.bar(xs + w/2, [r[5] if r[6] else 0 for r in rows], w, color="gray", alpha=.6); b.set_ylabel("3-D error (m, gray)")
    a3.set_title("Error per source (hatched = not detected)")

    for i, (lab, comp) in enumerate(zip("xyz", range(3))):
        a_ = fig.add_subplot(2, 3, 4 + i)
        a_.plot(T[good], EST[good, comp], "o", ms=3, c="tab:blue", label="estimated (target-associated peak)")
        a_.plot(T[~good], EST[~good, comp], ".", ms=3, c="lightgray", label="target not detected in window")
        a_.axhline(tp[comp], c="tab:green", lw=2, label="TRUE target position")
        a_.set_ylim(0, room[comp]); a_.set_xlabel("time (s)"); a_.set_ylabel(f"{lab} (m)"); a_.grid(alpha=.3)
        a_.set_title(f"Target {lab}: estimated vs true"); 
        if i == 0: a_.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"TETRA array ({mix.shape[0]} mics) localisation performance: target detected in {100*np.mean(INTOP):.0f}% of 0.8 s windows "
                 f"(strongest peak in {100*np.mean(TOP1):.0f}%)", fontsize=13)
    plt.tight_layout(); out = os.path.join(HERE, "tetra_performance.png"); plt.savefig(out, dpi=120); plt.close(fig)
    print("\nsaved", out)


if __name__ == "__main__":
    main()