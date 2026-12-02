"""
SRP_LOCALIZE.py  -  STEP 3: real-time (frame-by-frame) SRP-PHAT source localisation.

Input : scene_<array>.npz written by ROOM_SETUP_AUDIO.py (mic signals + ground truth)
Output: printed summary, step3_result_<array>.png, step3_result_<array>.npz
Needs : numpy, scipy (not even), matplotlib      ->  pip install numpy matplotlib

How it works (per 32 ms hop, i.e. like a live system):
  1. STFT of the last NFFT samples of every microphone
  2. GCC-PHAT for every mic pair: X_i * conj(X_j) / |X_i * conj(X_j)|, band-limited and weighted by
     how far each frequency bin stands above the tracked noise floor (suppresses steady noise)
  3. recursive averaging over ~0.2-0.3 s -> more robust against noise and reverberation
  4. inverse FFT (x4 interpolation) -> GCC-PHAT curve per pair
  5. for each candidate point of a 3-D room grid: look up the GCC value at the delay that point would
     produce for each pair and sum -> SRP map.   Peak of the map = source position
  6. coarse grid (0.5 m) + fine refinement (0.125 m), median-smoothed track over the last 15 frames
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


def find_scene():
    if os.path.isfile(SCENE_FILE): return SCENE_FILE
    import glob
    others = sorted(os.path.basename(p) for p in glob.glob(os.path.join(HERE, "scene_*.npz")))
    raise FileNotFoundError(
        f"{SCENE_FILE} not found.\n"
        f"  Run ROOM_SETUP_AUDIO.py with ARRAY = \"{ARRAY}\" first and wait for 'saved scene_{ARRAY}.npz'.\n"
        f"  Scene files currently in the folder: {others if others else 'none'}")


def main():
    path = find_scene(); print("Using scene file:", path)
    d = np.load(path, allow_pickle=True)
    mix, mics, fs, room = d["mix"], d["mics"], int(d["fs"]), d["room"]
    names, roles, pos = [str(n) for n in d["names"]], [str(r) for r in d["roles"]], d["positions"]
    center = mics.mean(axis=1)
    loc = RealTimeSRP(mics, room, fs)
    print(f"Scene: {mix.shape[0]} mics, {mix.shape[1]/fs:.1f} s, grid {loc.grid.shape[1]} points, {len(loc.pairs)} mic pairs")

    res = []
    for s in range(0, mix.shape[1] - HOP + 1, HOP):
        r = loc.push(mix[:, s:s + HOP]); r["t"] = (s + HOP) / fs; res.append(r)
    ms = np.mean([r["ms"] for r in res])
    print(f"Real-time check: {ms:.1f} ms compute per {HOP/fs*1e3:.0f} ms hop  ->  {HOP/fs*1e3/ms:.1f}x faster than real time\n")

    k0 = int(WARMUP_S * fs / HOP)
    smap = np.mean([r["srp"] for r in res[k0:]], axis=0)                              # long-term map after warm-up
    pk = loc.peaks(smap, k=3)
    print("Peaks of the accumulated SRP map (strongest first), matched to the nearest true source by direction:")
    for n, p in enumerate(pk, 1):
        errs = [doa_deg(p, q, center) for q in pos]; j = int(np.argmin(errs))
        print(f"  #{n} at ({p[0]:5.2f}, {p[1]:5.2f}, {p[2]:5.2f}) m  ->  closest to {names[j]} [{roles[j]}]: "
              f"direction error {errs[j]:5.1f} deg, 3-D distance {np.linalg.norm(p - pos[j]):5.2f} m")
    tj = [i for i, r in enumerate(roles) if r == "target"]
    if tj:
        t0_ = pos[tj[0]]
        angs = [doa_deg(p, t0_, center) for p in pk]; best = int(np.argmin(angs))
        if angs[best] < 10.0:
            print(f"\nTARGET ({names[tj[0]]}) true position {np.round(t0_, 2)}: FOUND as peak #{best+1} "
                  f"(direction error {angs[best]:.1f} deg, 3-D error {np.linalg.norm(pk[best]-t0_):.2f} m)" + ("  <-- strongest peak" if best == 0 else ""))
        else:
            print(f"\nTARGET ({names[tj[0]]}) true position {np.round(t0_, 2)}: NOT FOUND among the top-3 peaks "
                  f"(closest peak is {angs[best]:.1f} deg away). It is probably masked by louder sources: try a higher SIR_DB or fewer noise sources.")
        e3 = [np.linalg.norm(r["track"] - t0_) for r in res]; ang = [doa_deg(r["track"], t0_, center) for r in res]
        print(f"Strongest-peak track (follows the loudest source, not necessarily the target) vs target: median direction error {np.median(ang[k0:]):.1f} deg, "
              f"median 3-D error {np.median(e3[k0:]):.2f} m")

    # ---------------------------------------------------------------- plots
    nx, ny, nz = [len(np.arange(0.25, L, COARSE)) for L in room]
    top = smap.reshape(nx, ny, nz).max(2); side = smap.reshape(nx, ny, nz).max(1)
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    col = {"target": "c", "noise": "w"}
    ax[0].imshow(top.T, origin="lower", extent=[0, room[0], 0, room[1]], cmap="magma", aspect="equal")
    ax[1].imshow(side.T, origin="lower", extent=[0, room[0], 0, room[2]], cmap="magma", aspect="auto")
    for k, (n, r, p) in enumerate(zip(names, roles, pos)):
        ax[0].plot(p[0], p[1], col[r] + "*", ms=15, mec="k"); ax[0].annotate(n.replace("data_", ""), p[:2], color="w", fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax[1].plot(p[0], p[2], col[r] + "*", ms=15, mec="k")
    for n, p in enumerate(pk, 1):
        ax[0].plot(p[0], p[1], "gx", ms=11, mew=2.5); ax[0].annotate(f"#{n}", p[:2], color="lime", fontsize=10, xytext=(-14, -12), textcoords="offset points")
        ax[1].plot(p[0], p[2], "gx", ms=11, mew=2.5)
    ax[0].plot(*center[:2], "bo"); ax[1].plot(center[0], center[2], "bo")
    ax[0].set_title(f"[{ARRAY}, {mix.shape[0]} mics] Accumulated SRP map, top view (max over z)\n cyan star = target, white star = noise, green x = detected peaks")
    ax[1].set_title("side view (max over y)"); [a.set_xlabel("x (m)") for a in ax[:2]]; ax[0].set_ylabel("y (m)"); ax[1].set_ylabel("z (m)")
    t = [r["t"] for r in res]
    if tj:
        ax[2].plot(t, [doa_deg(r["est"], t0_, center) for r in res], alpha=.35, label="per-frame")
        ax[2].plot(t, [doa_deg(r["track"], t0_, center) for r in res], lw=2, label="tracked (median of 15)")
        ax[2].set_ylabel("direction error to target (deg)"); ax[2].set_xlabel("time (s)"); ax[2].grid(alpha=.3); ax[2].legend()
        ax[2].set_title("Target direction error vs time")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, f"step3_result_{ARRAY}.png"), dpi=130); plt.close(fig)
    np.savez(os.path.join(HERE, f"step3_result_{ARRAY}.npz"), t=t, est=[r["est"] for r in res], track=[r["track"] for r in res], peaks=pk)
    print(f"\nsaved step3_result_{ARRAY}.png, step3_result_{ARRAY}.npz in", HERE)


if __name__ == "__main__":
    main()