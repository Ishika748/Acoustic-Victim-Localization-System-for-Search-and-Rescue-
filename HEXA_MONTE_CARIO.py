"""
STEP4_ARRAY_MONTE_CARLO.py  -  Step 4: how reliably does the chosen array (tetra / hexa / octa / square) find the target? Many random scenes, SIR sweep.

Self-contained: needs only numpy, scipy, matplotlib and your AUDIO_FILES folder next to this script.

What it does
  For each of N_LAYOUTS random rooms layouts (random positions for the target AND all noise sources, each at least
  MIN_DIST_M from the array and at least MIN_SEP_DEG away from the target as seen from the array) and for each
  SIR in SIR_LIST, it simulates the reverberant 4-microphone recording (image-source method, RT60 = 0.6 s), runs
  the real-time SRP-PHAT localiser frame by frame, and scores ONLY THE TARGET:
     * window score  : sliding 0.8 s windows (every ~0.1 s, after a 1 s warm-up)
         - BLIND  = the STRONGEST peak is within DET_DEG of the true target direction (needs no knowledge of which source is the target)
         - TOP-K  = any of the TOPK strongest peaks is within DET_DEG of the true target direction
     * whole-recording score: same test on the map averaged over the whole recording (after warm-up)
     * errors (direction, 3-D) are measured on the best-matching peak, in windows where the target was detected
  The true target position is used ONLY for scoring.
Set ARRAY below. Every array uses the SAME random layouts and seeds, so results are directly comparable (STEP4_COMPARE.py does the paired comparison).
Output: step4_<ARRAY>_results.png, step4_<ARRAY>_3d_overview.png, step4_<ARRAY>_3d_one_layout.png, step4_<ARRAY>_per_layout.csv, printed table with 95 % confidence intervals.
"""
INTERACTIVE = False   # True: also open the 3-D figures in a window so you can ROTATE / zoom them with the mouse

import os, re, warnings
from math import gcd
import numpy as np
import matplotlib
if not INTERACTIVE: matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import resample_poly, fftconvolve

# ======================= STEP 1: audio loading =======================
MAX_SECONDS = 30.0   # keep at most this much of each file (None = whole file)

def read_wav_mono(path):
    """Read a wav file -> (mono float64 signal in [-1,1], original fs)."""
    fs, x = wavfile.read(path)
    if x.dtype == np.int16:   x = x.astype(np.float64) / 32768.0
    elif x.dtype == np.int32: x = x.astype(np.float64) / 2147483648.0
    elif x.dtype == np.uint8: x = (x.astype(np.float64) - 128.0) / 128.0
    else:                     x = x.astype(np.float64)          # float wavs are already in [-1, 1]
    if x.ndim > 1:            # stereo / multichannel -> mono
        x = x.mean(axis=1)
    return x, fs


def load_audio_folder(folder, fs_out, max_seconds=MAX_SECONDS, start_s=0.0):
    """Return {name: signal} with every .wav in `folder`, mono, resampled to fs_out."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder '{folder}' not found. Current dir: {os.getcwd()}")
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".wav"))
    if not files:
        raise FileNotFoundError(f"No .wav files in '{folder}'")
    audio = {}
    for f in files:
        x, fs = read_wav_mono(os.path.join(folder, f))
        if fs != fs_out:
            g = gcd(fs, fs_out)
            x = resample_poly(x, fs_out // g, fs // g)
        a = int(start_s * fs_out)
        b = None if max_seconds is None else a + int(max_seconds * fs_out)
        x = x[a:b]
        x = x - np.mean(x)                      # remove DC offset
        audio[os.path.splitext(f)[0]] = x
    return audio



# ======================= Reverberation (image-source method) =======================
C = 343.0

def inverse_sabine(rt60, room_dim, c=C):
    V = np.prod(room_dim); L = room_dim
    S = 2 * (L[0]*L[1] + L[0]*L[2] + L[1]*L[2])
    e_abs = 1.0 - np.exp(-0.1611 * V / (S * rt60))      # energy absorption
    max_order = int(np.ceil(c * rt60 / min(room_dim)))  # as in pra
    return e_abs, max_order

def rir(src, mic, room_dim, e_abs, max_order, fs, max_len_s=None, frac_taps=41):
    """Room impulse response src->mic. Reflection amplitude = sqrt(1-e_abs)."""
    src = np.asarray(src, float); mic = np.asarray(mic, float)
    r = np.sqrt(1.0 - e_abs)
    n = np.arange(-max_order, max_order + 1)
    q = np.array([0, 1])
    # per-dimension image coordinates & wall-hit counts
    per_dim = []
    for d in range(3):
        nn, qq = np.meshgrid(n, q, indexing="ij")
        pos = (1 - 2*qq) * src[d] + 2 * nn * room_dim[d]
        hits = np.abs(nn - qq) + np.abs(nn)
        per_dim.append((pos.ravel(), hits.ravel()))
    (px, hx), (py, hy), (pz, hz) = per_dim
    dx = px[:, None, None] - mic[0]; dy = py[None, :, None] - mic[1]; dz = pz[None, None, :] - mic[2]
    dist = np.sqrt(dx**2 + dy**2 + dz**2)
    order = hx[:, None, None] + hy[None, :, None] + hz[None, None, :]
    keep = order <= max_order
    if max_len_s is not None:
        keep &= dist < max_len_s * C
    dist = dist[keep]; amp = r ** order[keep] / (4 * np.pi * np.maximum(dist, 0.1))
    delay = dist / C * fs
    L = int(np.ceil(delay.max())) + frac_taps + 2
    h = np.zeros(L)
    half = frac_taps // 2
    i0 = np.floor(delay).astype(int)
    win = np.hanning(frac_taps + 2)[1:-1]
    for k in range(-half, half + 1):          # windowed-sinc fractional delay
        idx = i0 + k
        w = np.sinc(idx - delay) * win[k + half]
        np.add.at(h, idx, amp * w)
    return h

def simulate(sources, mics, room_dim, rt60, fs, max_len_s=None):
    """sources: list of (pos, signal). mics: (3, M). Returns (M, N) mic signals
    and the per-source/per-mic RIRs."""
    e_abs, order = inverse_sabine(rt60, room_dim)
    M = mics.shape[1]
    N = max(len(s) for _, s in sources)
    rirs = []
    out = None
    for pos, sig in sources:
        hs = [rir(pos, mics[:, m], room_dim, e_abs, order, fs, max_len_s) for m in range(M)]
        rirs.append(hs)
        ys = [fftconvolve(sig, h)[:N + len(h) - 1] for h in hs]
        Ly = max(len(y) for y in ys)
        if out is None: out = np.zeros((M, Ly))
        if Ly > out.shape[1]: out = np.pad(out, ((0, 0), (0, Ly - out.shape[1])))
        for m, y in enumerate(ys): out[m, :len(y)] += y
    return out[:, :N], rirs, (e_abs, order)

def measure_rt60(h, fs):
    """Schroeder backward integration, T20 extrapolated to 60 dB."""
    e = np.cumsum(h[::-1]**2)[::-1]; edc = 10*np.log10(e/e[0] + 1e-30)
    i5 = np.argmax(edc < -5); i25 = np.argmax(edc < -25)
    return 3.0 * (i25 - i5) / fs



# ------------------------------------------------------------------ arrays
def build_tetra(c, edge):
    s = edge * np.sqrt(6) / 4 / np.sqrt(3)
    v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]).T * s
    return v + np.array(c).reshape(3, 1)

def build_octa(c, edge):
    r = edge / np.sqrt(2)
    v = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]).T * r
    return v + np.array(c).reshape(3, 1)

def build_ring(c, edge, M):                      # planar: hexagon radius = edge, square radius = edge/sqrt2
    R = edge if M == 6 else edge / np.sqrt(2)
    a = 2 * np.pi * np.arange(M) / M
    return np.vstack([R*np.cos(a), R*np.sin(a), np.zeros(M)]) + np.array(c).reshape(3, 1)

def make_array(name, c=None, edge=None):
    c = CENTER if c is None else c; edge = EDGE if edge is None else edge
    return {"tetra": lambda: build_tetra(c, edge), "octa": lambda: build_octa(c, edge),
            "hexa": lambda: build_ring(c, edge, 6), "square": lambda: build_ring(c, edge, 4)}[name]()



import os, time
from itertools import combinations
import numpy as np
import matplotlib
if not INTERACTIVE: matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================================================================ USER SETTINGS
HERE       = os.path.dirname(os.path.abspath(__file__))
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




warnings.filterwarnings("ignore", category=RuntimeWarning)      # all-NaN slices when nothing is detected at a given SIR
warnings.filterwarnings("ignore", module="scipy")                # harmless wav-chunk warnings

# ============================================================ STEP 4 SETTINGS
FS         = 16000
DUR_S      = 5.0
ROOM       = [20.0, 10.0, 20.0]
RT60       = 0.6
ARRAY      = "hexa"                                             # "tetra" | "hexa" | "octa" | "square"
EDGE       = 1.0
CENTER     = [5.0, 4.0, ROOM[2] / 2 + 3]
AUDIO_DIR  = os.path.join(HERE, "AUDIO_FILES")
TARGET     = "data_voice"                                   # file name without .wav (spaces/brackets/underscores are ignored)
NOISE      = ["data_ambient_engine_0", "data_ambient_radio_0", "data_drone_00", "police_radio"]
SIR_LIST   = [15, 10, 5, 0, -5]                                 # target active level vs total noise level (dB)
SENSOR_SNR = 25.0                                               # white sensor noise (dB below total signal)
N_LAYOUTS  = 30                                                 # random layouts per SIR (more = tighter confidence intervals)
SEED       = 1
MARGIN_M   = 2.0                                                # sources stay this far from the walls
MIN_DIST_M = 3.0                                                # ... and this far from the array centre
MIN_SEP_DEG = 20.0                                              # noise sources are >= this many degrees from the target (as seen from the array)
DET_DEG    = 10.0                                               # detection = a peak within this many degrees of the true target direction
TOPK       = 3
STEP       = 3                                                  # frames between evaluated windows
SIR_PLOT   = 5                                                  # SIR used for the "where does it work" panels
# =============================================================================


def _norm(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


TARGET = _norm(TARGET)


def tile_to(x, n):
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


def angle_deg(a, b, c):
    u, v = np.asarray(a) - c, np.asarray(b) - c
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def random_layout(rng, names, centre):
    """target + noise sources at random positions obeying the distance / angular-separation rules."""
    def rp(): return np.array([rng.uniform(MARGIN_M, ROOM[i] - MARGIN_M) for i in range(3)])
    while True:
        t = rp()
        if np.linalg.norm(t - centre) >= MIN_DIST_M: break
    pos = {TARGET: t}
    for n in names:
        while True:
            p = rp()
            if np.linalg.norm(p - centre) >= MIN_DIST_M and angle_deg(p, t, centre) >= MIN_SEP_DEG: break
        pos[n] = p
    return pos


def source_signals(audio, pos, mics, n):
    """reverberant signal of every source at every mic (convolved once per layout)."""
    e_abs, order = inverse_sabine(RT60, ROOM); out = {}
    for name, p in pos.items():
        sig = tile_to(audio[name], n)
        out[name] = np.stack([fftconvolve(sig, rir(p, mics[:, m], ROOM, e_abs, order, FS, 0.9))[:n] for m in range(mics.shape[1])])
    return out


def mix_at_sir(sig, sir_db, rng):
    M, n = sig[TARGET].shape
    bp = np.mean(sig[TARGET][:, :n // 512 * 512].reshape(M, -1, 512) ** 2, axis=(0, 2))
    pt = np.mean(np.sort(bp)[len(bp) // 2:])                                   # target ACTIVE level (loudest half of the blocks)
    pn = sum(np.mean(sig[k] ** 2) for k in sig if k != TARGET)
    g = np.sqrt(pt / pn / 10 ** (sir_db / 10))
    mix = sig[TARGET] + g * sum(sig[k] for k in sig if k != TARGET)
    return mix + rng.standard_normal(mix.shape) * np.sqrt(np.mean(mix ** 2) / 10 ** (SENSOR_SNR / 10))


def reset(loc):
    loc.buf[:] = 0; loc.G[:] = 0; loc.Pn = None; loc.Phist = []; loc.hist = []


def score(loc, mix, tp):
    reset(loc); c = loc.mics.mean(axis=1); res = []
    for s in range(0, mix.shape[1] - HOP + 1, HOP): res.append(loc.push(mix[:, s:s + HOP])["srp"])
    k0 = int(WARMUP_S * FS / HOP); wb, wk, a_best, e3 = [], [], [], []; ws, wbp, wt = [], [], []
    for k in range(max(k0, MAP_WINDOW), len(res), STEP):
        pks = loc.peaks(np.mean(res[k - MAP_WINDOW + 1:k + 1], axis=0), k=TOPK)
        a = np.array([doa_deg(p, tp, c) for p in pks]); j = int(np.argmin(a))
        wb.append(a[0] < DET_DEG); wk.append(a[j] < DET_DEG)
        ws.append(pks[0]); wbp.append(pks[j]); wt.append((k + 1) * HOP / FS)
        if a[j] < DET_DEG: a_best.append(a[j]); e3.append(np.linalg.norm(pks[j] - tp))
    pks = loc.peaks(np.mean(res[k0:], axis=0), k=TOPK); a = np.array([doa_deg(p, tp, c) for p in pks]); j = int(np.argmin(a))
    return dict(win_blind=np.mean(wb), win_topk=np.mean(wk), whole_blind=float(a[0] < DET_DEG), whole_topk=float(a[j] < DET_DEG),
                a_best=a_best, e3=e3, win_strong=np.array(ws), win_best=np.array(wbp), win_t=np.array(wt),
                whole_strong=pks[0], whole_best=pks[j], whole_err=(a[j], float(np.linalg.norm(pks[j] - tp))) if a[j] < DET_DEG else None)


def ci95(x):
    x = np.asarray(x, float); return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def room_box(ax):
    X, Y, Z = ROOM
    for z in (0, Z): ax.plot([0, X, X, 0, 0], [0, 0, Y, Y, 0], [z] * 5, "k-", alpha=.3, lw=.8)
    for cx, cy in [(0, 0), (X, 0), (X, Y), (0, Y)]: ax.plot([cx, cx], [cy, cy], [0, Z], "k-", alpha=.3, lw=.8)
    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.set_zlim(0, Z); ax.set_box_aspect((X, Y, Z))
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)"); ax.view_init(elev=20, azim=-62)


def plot_3d_overview(R, mics, centre):
    """every random layout: TRUE target (star) vs the SRP strongest peak of the whole recording (x), joined by a line."""
    from matplotlib.lines import Line2D
    n = len(SIR_LIST); cols = 3; rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(7.2 * cols, 6.6 * rows))
    for i, sir in enumerate(SIR_LIST):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d"); room_box(ax); ax.scatter(*mics, c="b", marker="^", s=60)
        ok = 0; errs = []
        for r in R[sir]:
            tp, e = r["tp"], r["whole_strong"]; hit = angle_deg(e, tp, centre) < DET_DEG; ok += hit; c = "tab:green" if hit else "tab:red"
            ax.plot(*zip(tp, e), c=c, lw=1.0, alpha=.7, ls="-" if hit else ":")
            ax.scatter(*tp, c=c, marker="*", s=150, edgecolor="k", linewidth=.5, depthshade=False); ax.scatter(*e, c=c, marker="x", s=50, linewidths=2, depthshade=False)
            if hit: errs.append(np.linalg.norm(e - tp))
        ax.set_title(f"SIR {sir} dB: found {ok}/{len(R[sir])} layouts" + (f", median 3-D error {np.median(errs):.1f} m" if errs else ""), fontsize=11)
    leg = [Line2D([], [], marker="*", ls="", c="gray", mec="k", ms=13, label="TRUE target position"),
           Line2D([], [], marker="x", ls="", c="gray", ms=9, mew=2, label="SRP strongest peak (estimate)"),
           Line2D([], [], c="tab:green", lw=2, label=f"found (within {DET_DEG:.0f} deg)"), Line2D([], [], c="tab:red", lw=2, ls=":", label="missed (peak points elsewhere)"),
           Line2D([], [], marker="^", ls="", c="b", ms=9, label=f"{ARRAY} array")]
    fig.legend(handles=leg, loc="lower right", bbox_to_anchor=(.98, .04), fontsize=10)
    fig.suptitle(f"STEP 4 in 3-D - {ARRAY.upper()}: TRUE vs ESTIMATED target position, {len(R[SIR_LIST[0]])} random layouts per SIR", fontsize=14)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, f"step4_{ARRAY}_3d_overview.png"), dpi=110)
    if not INTERACTIVE: plt.close(fig)


def plot_3d_demo(R, mics, centre, noise_names):
    """ONE representative layout over time: where does the strongest SRP peak point, window by window?
    marker size = number of windows whose strongest peak fell on that grid point (estimates land on a 0.5 m grid, so they stack);
    colour = what the peak points at: the TARGET (green), a NOISE source (red), or neither (gray)."""
    from matplotlib.lines import Line2D
    sirs = list(dict.fromkeys([s_ for s_ in (SIR_PLOT, 0) if s_ in SIR_LIST]))
    rates = np.array([r["win_blind"] for r in R[SIR_PLOT]]); L = int(np.argmin(np.abs(rates - np.median(rates))))   # layout with median performance
    fig = plt.figure(figsize=(9 * len(sirs), 8.5))
    for i, sir in enumerate(sirs):
        r = R[sir][L]; tp = r["tp"]; ax = fig.add_subplot(1, len(sirs), i + 1, projection="3d"); room_box(ax); ax.scatter(*mics, c="b", marker="^", s=70)
        ax.plot(*zip(centre, tp), c="gray", ls="--", lw=1)                                       # bearing line array -> target
        noise_pos = {nm: p for nm, p in r["pos"].items() if nm != TARGET}
        for nm, p in noise_pos.items():
            ax.scatter(*p, c="tab:red", marker="*", s=130, edgecolor="k", depthshade=False)
            ax.text(*p, " " + nm.replace("data_", "").replace("ambient_", ""), fontsize=8, color="tab:red")
        groups = {}
        for p in r["win_strong"]:
            if angle_deg(p, tp, centre) < DET_DEG: cls = "tab:green"
            elif any(angle_deg(p, q, centre) < DET_DEG for q in noise_pos.values()): cls = "tab:red"
            else: cls = "gray"
            g = groups.setdefault((tuple(np.round(p, 2)), cls), [p, 0]); g[1] += 1
        for (key, cls), (p, cnt) in groups.items():
            ax.scatter(*p, c=cls, s=40 + 28 * cnt, alpha=.75, edgecolor="k", linewidth=.6, depthshade=False)
            ax.text(p[0], p[1], p[2], f"  x{cnt}", fontsize=8)
        ax.scatter(*tp, c="gold", marker="*", s=450, edgecolor="k", linewidth=1.2, depthshade=False); ax.text(*tp, "  TARGET", fontsize=10, weight="bold")
        hit = np.array([angle_deg(p, tp, centre) < DET_DEG for p in r["win_strong"]])
        ax.set_title(f"SIR {sir} dB, layout #{L + 1}: strongest SRP peak in each of {len(hit)} windows\n"
                     f"target is the strongest peak in {100 * hit.mean():.0f}% of windows", fontsize=11)
    leg = [Line2D([], [], marker="*", ls="", c="gold", mec="k", ms=16, label="TRUE target"), Line2D([], [], marker="*", ls="", c="tab:red", mec="k", ms=12, label="noise source (true position)"),
           Line2D([], [], marker="o", ls="", c="tab:green", mec="k", ms=10, label="SRP peak points at the TARGET"), Line2D([], [], marker="o", ls="", c="tab:red", mec="k", ms=10, label="SRP peak points at a NOISE source"),
           Line2D([], [], marker="o", ls="", c="gray", mec="k", ms=10, label="points at neither"), Line2D([], [], c="gray", ls="--", label="bearing array -> target"),
           Line2D([], [], marker="^", ls="", c="b", ms=9, label=f"{ARRAY} array")]
    fig.legend(handles=leg, loc="lower center", ncol=4, fontsize=9)
    fig.suptitle("One layout in 3-D: where the strongest SRP peak points over time (bigger dot = more windows; 'xN' = N windows)", fontsize=12)
    plt.tight_layout(rect=(0, .07, 1, .97)); plt.savefig(os.path.join(HERE, f"step4_{ARRAY}_3d_one_layout.png"), dpi=110)
    if not INTERACTIVE: plt.close(fig)


def main():
    t_start = time.time()
    audio = {_norm(k): v for k, v in load_audio_folder(AUDIO_DIR, FS).items()}
    tgt = TARGET; noise = [_norm(n) for n in NOISE]
    miss = [n for n in [tgt] + noise if n not in audio]
    if miss: raise KeyError(f"Not found in AUDIO_FILES: {miss}. Available: {list(audio)}")
    mics = make_array(ARRAY); centre = mics.mean(axis=1); n = int(DUR_S * FS); loc = RealTimeSRP(mics, ROOM, FS)
    print(f"Step 4: {ARRAY} ({mics.shape[1]} mics), {N_LAYOUTS} random layouts x SIR {SIR_LIST} dB, "
          f"detection = within {DET_DEG:.0f} deg, top-{TOPK}, {len(noise)} noise sources\n")
    rows = []; R = {s: [] for s in SIR_LIST}
    for L in range(N_LAYOUTS):
        rng = np.random.default_rng(SEED * 1000 + L); pos = random_layout(rng, noise, centre)
        sig = source_signals(audio, pos, mics, n); tp = pos[tgt]; dist = float(np.linalg.norm(tp - centre))
        for sir in SIR_LIST:
            r = score(loc, mix_at_sir(sig, sir, np.random.default_rng(SEED * 7919 + L * 31 + sir + 50)), tp)
            r.update(layout=L, sir=sir, dist=dist, tp=tp, pos=pos); R[sir].append(r)
            rows.append([L, sir, *np.round(tp, 2), round(dist, 2), round(r["win_blind"], 3), round(r["win_topk"], 3), int(r["whole_blind"]), int(r["whole_topk"]),
                         round(float(np.median(r["a_best"])), 3) if len(r["a_best"]) else "", round(float(np.median(r["e3"])), 3) if len(r["e3"]) else ""])
        print(f"  layout {L + 1:2d}/{N_LAYOUTS} done  (target at {np.round(tp, 1)}, {dist:.1f} m away)   elapsed {time.time() - t_start:.0f} s", flush=True)

    # ---------------------------------------------------------------- table
    print(f"\n{'SIR (dB)':>8s} | {'BLIND win %':>14s} | {'TOP-'+str(TOPK)+' win %':>14s} | {'whole-rec blind %':>18s} | {'whole-rec top-'+str(TOPK)+' %':>20s} | "
          f"{'dir err med/p90 (deg)':>22s} | {'3-D err med/p90 (m)':>20s}")
    S = {}
    for sir in SIR_LIST:
        rs_ = R[sir]; wb = [100 * r["win_blind"] for r in rs_]; wk = [100 * r["win_topk"] for r in rs_]
        hb = [100 * r["whole_blind"] for r in rs_]; hk = [100 * r["whole_topk"] for r in rs_]
        ad = np.concatenate([r["a_best"] for r in rs_]) if any(len(r["a_best"]) for r in rs_) else np.array([np.nan])
        ed = np.concatenate([r["e3"] for r in rs_]) if any(len(r["e3"]) for r in rs_) else np.array([np.nan])
        S[sir] = dict(wb=(np.mean(wb), ci95(wb)), wk=(np.mean(wk), ci95(wk)), hb=(np.mean(hb), ci95(hb)), hk=(np.mean(hk), ci95(hk)),
                      ad=ad, ed=ed)
        print(f"{sir:8d} | {np.mean(wb):6.1f} +/- {ci95(wb):4.1f} | {np.mean(wk):6.1f} +/- {ci95(wk):4.1f} | {np.mean(hb):9.0f} +/- {ci95(hb):4.0f} | "
              f"{np.mean(hk):11.0f} +/- {ci95(hk):4.0f} | {np.nanmedian(ad):8.2f} / {np.nanpercentile(ad, 90):6.2f}     | {np.nanmedian(ed):7.2f} / {np.nanpercentile(ed, 90):6.2f}")
    print("(+/- = 95 % confidence interval over layouts. Errors are for windows where the target was detected.)")

    import csv
    with open(os.path.join(HERE, f"step4_{ARRAY}_per_layout.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["layout", "SIR_dB", "tx", "ty", "tz", "dist_to_array_m", "window_blind_rate", "window_topk_rate", "whole_blind", "whole_topk", "dir_err_median_deg", "err3d_median_m"]); w.writerows(rows)

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(2, 3, figsize=(18, 10)); sirs = np.array(SIR_LIST)
    for key, lab, col in [("wb", "window BLIND (strongest peak)", "tab:blue"), ("wk", f"window top-{TOPK}", "tab:orange"), ("hb", "whole-recording BLIND", "tab:green")]:
        ax[0, 0].errorbar(sirs, [S[s][key][0] for s in SIR_LIST], yerr=[S[s][key][1] for s in SIR_LIST], marker="o", capsize=4, label=lab, c=col)
    ax[0, 0].set_xlabel("SIR (dB)  [target vs total noise]"); ax[0, 0].set_ylabel("detection rate (%)"); ax[0, 0].set_ylim(-3, 103); ax[0, 0].invert_xaxis()
    ax[0, 0].grid(alpha=.3); ax[0, 0].legend(fontsize=8); ax[0, 0].set_title(f"{ARRAY}: target detection vs SIR (mean +/- 95% CI, {N_LAYOUTS} layouts, {DET_DEG:.0f} deg)")
    for a_, key, unit, ttl in [(ax[0, 1], "ad", "deg", "Direction error (detected windows)"), (ax[0, 2], "ed", "m", "3-D position error (detected windows)")]:
        a_.plot(sirs, [np.nanmedian(S[s][key]) for s in SIR_LIST], "o-", label="median"); a_.plot(sirs, [np.nanpercentile(S[s][key], 90) for s in SIR_LIST], "s--", label="90th percentile")
        a_.set_xlabel("SIR (dB)"); a_.set_ylabel(unit); a_.invert_xaxis(); a_.grid(alpha=.3); a_.legend(); a_.set_title(ttl)
    rs_ = R[SIR_PLOT]; tpos = np.array([r["tp"] for r in rs_]); rate = np.array([r["win_blind"] for r in rs_]) * 100; dist = np.array([r["dist"] for r in rs_])
    a = ax[1, 0]; a.plot([0, ROOM[0], ROOM[0], 0, 0], [0, 0, ROOM[1], ROOM[1], 0], "k-"); a.plot(mics[0], mics[1], "b^", ms=10, label=f"{ARRAY} array")
    sc = a.scatter(tpos[:, 0], tpos[:, 1], c=rate, cmap="RdYlGn", vmin=0, vmax=100, s=110, edgecolor="k"); plt.colorbar(sc, ax=a, label="blind detection rate (%)")
    a.set_aspect("equal"); a.set_xlabel("x (m)"); a.set_ylabel("y (m)"); a.legend(loc="upper left", fontsize=8); a.set_title(f"Where it works (top view, SIR {SIR_PLOT} dB)")
    a = ax[1, 1]; a.scatter(dist, rate, s=60, c="tab:blue", edgecolor="k"); a.set_xlabel("target distance from array (m)"); a.set_ylabel("blind detection rate (%)")
    a.set_ylim(-3, 103); a.grid(alpha=.3); a.set_title(f"Detection vs distance (SIR {SIR_PLOT} dB)")
    a = ax[1, 2]; data = [[100 * r["win_blind"] for r in R[s]] for s in SIR_LIST]; a.boxplot(data, showmeans=True); a.set_xticklabels([str(s) for s in SIR_LIST])
    a.set_xlabel("SIR (dB)"); a.set_ylabel("blind detection rate per layout (%)"); a.grid(alpha=.3); a.set_title("Spread across layouts (box = quartiles, triangle = mean)")
    fig.suptitle(f"STEP 4 - {ARRAY.upper()} ({mics.shape[1]} mics), RT60 {RT60} s, {len(noise)} noise sources, detection = within {DET_DEG:.0f} deg", fontsize=14)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, f"step4_{ARRAY}_results.png"), dpi=110); plt.close(fig)
    plot_3d_overview(R, mics, centre); plot_3d_demo(R, mics, centre, noise)
    print(f"\nsaved step4_{ARRAY}_results.png, step4_{ARRAY}_3d_overview.png, step4_{ARRAY}_3d_one_layout.png and step4_{ARRAY}_per_layout.csv in {HERE}   (total {time.time() - t_start:.0f} s)")
    if INTERACTIVE: plt.show()


if __name__ == "__main__":
    main()