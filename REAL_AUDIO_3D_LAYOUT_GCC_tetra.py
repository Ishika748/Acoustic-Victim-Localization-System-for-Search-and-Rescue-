"""
STEP5_3D_GCC_ARRAY_COMPARISON.py - the four array configurations compared IN THE 3-D ROOM for GCC-PHAT + multilateration, on identical layouts.

GCC-PHAT counterpart of STEP4_3D_ARRAY_COMPARISON.py (same layouts, seeds, SIR, noise sources, front end, colours), so the two figures can be put side by side.
For every array it simulates the SAME N_LAYOUTS random layouts at SIR_3D dB and records the GCC-PHAT multilateration estimate of the whole recording
(strongest GCC peak per microphone pair -> bounded least-squares position) and, window by window, what that estimate points at:
    TARGET : within DET_DEG of the true target direction -> success (blind detection, GCC gives ONE estimate)
    MIRROR : within DET_DEG of the target's mirror image through the horizontal plane of the array (up/down ambiguity of flat arrays)
    NOISE  : within DET_DEG of a noise source        OTHER : none of these (e.g. a mix of sources that fits no real source)
Output: step5_3d_gcc_array_comparison.png (TRUE vs ESTIMATED in 3-D, every layout), step5_3d_gcc_windowrate.png (where in the room each array finds the target),
        step5_3d_gcc_breakdown.png, step5_3d_gcc_summary.csv, printed table. Results are cached per array (step5_3d_cache_<array>.npz);
        `python STEP5_3D_GCC_ARRAY_COMPARISON.py tetra` computes just one array. Needs numpy, scipy, matplotlib and AUDIO_FILES next to this script.
"""
INTERACTIVE = False   # True: also open the 3-D figures in a window so you can ROTATE / zoom them with the mouse

import os, re, sys, warnings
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
ARRAY      = "tetra"                                             # "tetra" | "hexa" | "octa" | "square"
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



from scipy.optimize import least_squares
from collections import deque
GCC_STARTS = [(0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.75, 0.75, 0.75)]     # multilateration starting points (fractions of the room)
CLS = ["target", "mirror", "noise", "other"]


def classify(p, tp, mir, npos, centre):
    if angle_deg(p, tp, centre) < DET_DEG: return "target"
    if angle_deg(p, mir, centre) < DET_DEG: return "mirror"
    if any(angle_deg(p, q, centre) < DET_DEG for q in npos): return "noise"
    return "other"


class GCCFront(RealTimeSRP):
    """same STFT / PHAT / band / averaging front end as the SRP localiser, but returns GCC curves instead of searching a grid"""
    def __init__(self, mics, room, fs):
        super().__init__(mics, room, fs)
        self.I = np.array([p[0] for p in self.pairs]); self.J = np.array([p[1] for p in self.pairs])
        self.lu = [int(np.ceil(np.linalg.norm(mics[:, i] - mics[:, j]) / C * fs * UPSAMPLE)) + 2 for i, j in self.pairs]
        self.starts = [np.array(f) * np.array(room) for f in GCC_STARTS]

    def gcc(self, block):
        self.buf = np.concatenate([self.buf[:, HOP:], block], axis=1)
        X = np.fft.rfft(self.buf * self.win, axis=1); w = self.band.copy()
        if SNR_WEIGHT: w = w * self._gain(np.mean(np.abs(X) ** 2, axis=0))
        if (not SNR_WEIGHT) or w.sum() / self.band.sum() >= 0.03:
            for p, (i, j) in enumerate(self.pairs):
                G = X[i] * np.conj(X[j]); G = G / (np.abs(G) + 1e-12) * w; self.G[p] = FORGET * self.G[p] + (1 - FORGET) * G
        return np.fft.irfft(self.G, n=self.nlag, axis=1).astype(np.float32)

    def localise(self, g):
        """strongest GCC peak per pair -> range differences -> multilateration (bounded non-linear least squares)"""
        delta = np.empty(len(self.pairs))
        for p in range(len(self.pairs)):
            idx = np.arange(-self.lu[p], self.lu[p] + 1); delta[p] = idx[np.argmax(g[p][idx % self.nlag])] / (self.fs * UPSAMPLE) * C
        lo, hi = np.full(3, 0.25), self.room - 0.25
        def res(x): d = np.linalg.norm(self.mics - x[:, None], axis=0); return d[self.I] - d[self.J] - delta
        best = None
        for s0 in self.starts:
            r = least_squares(res, s0, bounds=(lo, hi), max_nfev=40)
            if best is None or r.cost < best.cost: best = r
        return best.x


def run_one(front, mix, tp, mir, npos, centre):
    front.buf[:] = 0; front.G[:] = 0; front.Pn = None; front.Phist = []; front.hist = []
    t0 = time.perf_counter(); k0 = int(WARMUP_S * FS / HOP); win = deque(maxlen=MAP_WINDOW); tot = None; ntot = 0; ests = []; nfr = 0
    for s in range(0, mix.shape[1] - HOP + 1, HOP):
        g = front.gcc(mix[:, s:s + HOP]); win.append(g); k = nfr; nfr += 1
        if k >= k0: tot = g.astype(np.float64) if tot is None else tot + g; ntot += 1
        if k >= max(k0, MAP_WINDOW) and (k - max(k0, MAP_WINDOW)) % STEP == 0: ests.append(front.localise(np.mean(win, axis=0)))
    whole = front.localise(tot / ntot); ms = (time.perf_counter() - t0) * 1e3 / nfr
    cls = [classify(e, tp, mir, npos, centre) for e in ests]; det = [e for e, c in zip(ests, cls) if c == "target"]
    return dict(rate={c: cls.count(c) / len(cls) for c in CLS}, whole=classify(whole, tp, mir, npos, centre),
                a_det=[angle_deg(e, tp, centre) for e in det], e3_det=[float(np.linalg.norm(e - tp)) for e in det],
                e3_all=[float(np.linalg.norm(e - tp)) for e in ests], ms=ms, whole_est=whole)



SIR_3D = 10                                      # SIR (dB) at which the arrays are compared in 3-D
ARRAYS = ["tetra", "hexa", "octa", "square"]
FLAT = {"hexa", "square"}
CLS_COL = {"target": "tab:green", "mirror": "tab:orange", "noise": "tab:red", "other": "gray"}


def room_box(ax):
    X, Y, Z = ROOM
    for z in (0, Z): ax.plot([0, X, X, 0, 0], [0, 0, Y, Y, 0], [z] * 5, "k-", alpha=.3, lw=.8)
    for cx, cy in [(0, 0), (X, 0), (X, Y), (0, Y)]: ax.plot([cx, cx], [cy, cy], [0, Z], "k-", alpha=.3, lw=.8)
    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.set_zlim(0, Z); ax.set_box_aspect((X, Y, Z))
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)"); ax.view_init(elev=20, azim=-62)


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def sig_string():
    return f"gcc|{SIR_3D}|{N_LAYOUTS}|{SEED}|{DET_DEG}|{STEP}|{DUR_S}|{RT60}|{SENSOR_SNR}|{EDGE}|{MIN_DIST_M}|{MIN_SEP_DEG}|{len(NOISE)}|{GCC_STARTS}"


def run_array(arr, audio, noise):
    mics = make_array(arr); centre = mics.mean(axis=1); n = int(DUR_S * FS); front = GCCFront(mics, ROOM, FS); out = []; t0 = time.time()
    for L in range(N_LAYOUTS):
        rng = np.random.default_rng(SEED * 1000 + L); pos = random_layout(rng, noise, centre); sig = source_signals(audio, pos, mics, n)
        tp = pos[TARGET]; mir = tp.copy(); mir[2] = 2 * centre[2] - tp[2]; npos = [p for k, p in pos.items() if k != TARGET]
        r = run_one(front, mix_at_sir(sig, SIR_3D, np.random.default_rng(SEED * 7919 + L * 31 + SIR_3D + 50)), tp, mir, npos, centre)
        out.append(dict(tp=tp, est=r["whole_est"], cls=r["whole"], win=r["rate"], ms=r["ms"], e3_all=float(np.median(r["e3_all"]))))
        print(f"  {arr}: layout {L + 1:2d}/{N_LAYOUTS}  ({time.time() - t0:.0f} s)", flush=True)
    return dict(mics=mics, centre=centre, layouts=out)


def get_array(arr, audio, noise):
    f = os.path.join(HERE, f"step5_3d_cache_{arr}.npz")
    if os.path.isfile(f):
        d = np.load(f, allow_pickle=True)
        if str(d["sig"]) == sig_string(): print(f"{arr}: using cached results"); return d["data"].item()
    print(f"{arr}: simulating {N_LAYOUTS} layouts at SIR {SIR_3D} dB ..."); data = run_array(arr, audio, noise)
    np.savez(f, sig=sig_string(), data=np.array(data, dtype=object)); return data


def main():
    from matplotlib.lines import Line2D
    audio = {_norm(k): v for k, v in load_audio_folder(AUDIO_DIR, FS).items()}; noise = [_norm(x) for x in NOISE]
    miss = [x for x in [TARGET] + noise if x not in audio]
    if miss: raise KeyError(f"Not found in AUDIO_FILES: {miss}. Available: {list(audio)}")
    todo = [a for a in sys.argv[1:] if a in ARRAYS] or ARRAYS; R = {}
    for a in ARRAYS:
        if a in todo or os.path.isfile(os.path.join(HERE, f"step5_3d_cache_{a}.npz")): R[a] = get_array(a, audio, noise)
    if len(R) < len(ARRAYS): print(f"\nDone for {list(R)}. Run the remaining arrays ({[a for a in ARRAYS if a not in R]}) to get the comparison figures."); return

    rows = []; print(f"\nGCC-PHAT, SIR {SIR_3D} dB, {N_LAYOUTS} identical layouts per array, detection = estimate within {DET_DEG:.0f} deg of the target. +/- = 95 % CI over layouts.")
    print(f"{'array':8s}{'mics':>5s}{'shape':>7s} | {'whole-rec: target':>18s}{'mirror':>8s}{'noise':>7s}{'other':>7s} | {'window blind %':>16s}{'mirror':>8s}{'noise':>7s}{'other':>7s} | {'3-D err (m) found / all layouts':>33s} | {'ms/hop':>7s}")
    for a in ARRAYS:
        Ls = R[a]["layouts"]; n = len(Ls); wc = {c: sum(l["cls"] == c for l in Ls) for c in CLS}; wr = {c: 100 * np.array([l["win"][c] for l in Ls]) for c in CLS}
        e3 = [np.linalg.norm(l["est"] - l["tp"]) for l in Ls if l["cls"] == "target"]; e3a = [np.linalg.norm(l["est"] - l["tp"]) for l in Ls]; ms = np.mean([l["ms"] for l in Ls])
        print(f"{a:8s}{R[a]['mics'].shape[1]:5d}{'flat' if a in FLAT else '3-D':>7s} | {wc['target']:>14d}/{n}{wc['mirror']:8d}{wc['noise']:7d}{wc['other']:7d} | {wr['target'].mean():>10.1f} +/-{ci95(wr['target']):4.1f}{wr['mirror'].mean():8.1f}{wr['noise'].mean():7.1f}{wr['other'].mean():7.1f} | "
              f"{np.median(e3) if e3 else float('nan'):12.2f} ({len(e3)}) / {np.median(e3a):6.2f}      | {ms:7.1f}")
        rows.append([a, R[a]["mics"].shape[1], "flat" if a in FLAT else "3D", wc["target"], wc["mirror"], wc["noise"], wc["other"], n] + [round(wr[c].mean(), 1) for c in CLS] + [round(float(np.median(e3)), 2) if e3 else "", round(float(np.median(e3a)), 2), round(ms, 2)])
    print("\nSplit by target height relative to the array's horizontal plane:")
    for a in ARRAYS:
        Ls = R[a]["layouts"]; zc = R[a]["centre"][2]; up = [l for l in Ls if l["tp"][2] > zc]; dn = [l for l in Ls if l["tp"][2] <= zc]
        f_ = lambda ls, k: 100 * np.mean([l["win"][k] for l in ls]) if ls else float("nan")
        print(f"  {a:7s} ABOVE plane (n={len(up):2d}): estimate = target {f_(up, 'target'):5.1f}%, mirror {f_(up, 'mirror'):5.1f}%  |  BELOW plane (n={len(dn):2d}): target {f_(dn, 'target'):5.1f}%, mirror {f_(dn, 'mirror'):5.1f}%")
    import csv
    with open(os.path.join(HERE, "step5_3d_gcc_summary.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["array", "mics", "shape", "found", "mirror", "noise", "other", "layouts"] + [f"window_pct_{c}" for c in CLS] + ["median_3d_err_found_m", "median_3d_err_all_m", "ms_per_hop"]); w.writerows(rows)

    fig = plt.figure(figsize=(16, 14))                                   # figure 1: TRUE vs ESTIMATED in the 3-D room
    for i, a in enumerate(ARRAYS):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d"); room_box(ax); ax.scatter(*R[a]["mics"], c="b", marker="^", s=70, depthshade=False); Ls = R[a]["layouts"]
        for l in Ls:
            c = "tab:red" if l["cls"] in ("noise", "other") else CLS_COL[l["cls"]]
            ax.plot(*zip(l["tp"], l["est"]), c=c, lw=1, alpha=.7, ls="-" if l["cls"] == "target" else ":")
            ax.scatter(*l["tp"], c=c, marker="*", s=130, edgecolor="k", linewidth=.5, depthshade=False); ax.scatter(*l["est"], c=c, marker="x", s=45, linewidths=2, depthshade=False)
        wc = {c_: sum(l["cls"] == c_ for l in Ls) for c_ in CLS}; e3 = [np.linalg.norm(l["est"] - l["tp"]) for l in Ls if l["cls"] == "target"]
        ax.set_title(f"{a.upper()} ({R[a]['mics'].shape[1]} mics, {'flat' if a in FLAT else '3-D'}): target found {wc['target']}/{len(Ls)}" + (f", median 3-D error {np.median(e3):.1f} m" if e3 else "")
                     + f"\nestimate at mirror image: {wc['mirror']}, at noise/other: {wc['noise'] + wc['other']}", fontsize=11)
    leg = [Line2D([], [], marker="*", ls="", c="gray", mec="k", ms=13, label="TRUE target position"), Line2D([], [], marker="x", ls="", c="gray", ms=9, mew=2, label="GCC-PHAT multilateration estimate"),
           Line2D([], [], c="tab:green", lw=2, label=f"found (within {DET_DEG:.0f} deg of target)"), Line2D([], [], c="tab:orange", lw=2, ls=":", label="MIRROR image of target (up/down ambiguity)"),
           Line2D([], [], c="tab:red", lw=2, ls=":", label="points at a noise source / elsewhere"), Line2D([], [], marker="^", ls="", c="b", ms=9, label="microphone array")]
    fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=10)
    fig.suptitle(f"GCC-PHAT in the 3-D room: TRUE vs ESTIMATED target position - same {N_LAYOUTS} random layouts, SIR {SIR_3D} dB, {len(NOISE)} noise sources, RT60 {RT60} s", fontsize=13)
    plt.tight_layout(rect=(0, .05, 1, .96)); plt.savefig(os.path.join(HERE, "step5_3d_gcc_array_comparison.png"), dpi=105)
    if not INTERACTIVE: plt.close(fig)

    fig = plt.figure(figsize=(16, 14)); cmap = plt.get_cmap("RdYlGn")      # figure 2: where does each array find the target?
    for i, a in enumerate(ARRAYS):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d"); room_box(ax); ax.scatter(*R[a]["mics"], c="b", marker="^", s=70, depthshade=False); Ls = R[a]["layouts"]
        tps = np.array([l["tp"] for l in Ls]); rate = 100 * np.array([l["win"]["target"] for l in Ls])
        sc = ax.scatter(tps[:, 0], tps[:, 1], tps[:, 2], c=rate, cmap=cmap, vmin=0, vmax=100, s=150, edgecolor="k", linewidth=.6, depthshade=False)
        ax.set_title(f"{a.upper()}: mean {rate.mean():.0f}% +/- {ci95(rate):.0f} of windows find the target (GCC-PHAT)", fontsize=11)
    cax = fig.add_axes([0.93, 0.25, 0.015, 0.5]); fig.colorbar(sc, cax=cax, label="% of 0.8 s windows where the GCC estimate = target")
    fig.suptitle(f"Where in the room does each array find the target with GCC-PHAT? (same target positions for all arrays, SIR {SIR_3D} dB)", fontsize=13)
    plt.subplots_adjust(left=.02, right=.91, top=.93, bottom=.03, wspace=.05, hspace=.12); plt.savefig(os.path.join(HERE, "step5_3d_gcc_windowrate.png"), dpi=105)
    if not INTERACTIVE: plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5)); x = np.arange(len(ARRAYS)); bottom = np.zeros(len(ARRAYS))   # figure 3: what the estimate points at
    for c in CLS:
        v = np.array([100 * np.mean([l["win"][c] for l in R[a]["layouts"]]) for a in ARRAYS]); ax[0].bar(x, v, bottom=bottom, color=CLS_COL[c], label=c, edgecolor="k", linewidth=.5)
        for xi, (b, vv) in enumerate(zip(bottom, v)):
            if vv > 4: ax[0].text(xi, b + vv / 2, f"{vv:.0f}%", ha="center", va="center", fontsize=9)
        bottom += v
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{a}\n({R[a]['mics'].shape[1]} mics, {'flat' if a in FLAT else '3-D'})" for a in ARRAYS]); ax[0].set_ylabel("% of windows")
    ax[0].legend(title="GCC estimate points at", fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=4); ax[0].set_title(f"What the GCC-PHAT estimate points at (windows, SIR {SIR_3D} dB)")
    wt = [100 * np.array([l["win"]["target"] for l in R[a]["layouts"]]) for a in ARRAYS]
    ax[1].bar(x, [v.mean() for v in wt], .5, yerr=[ci95(v) for v in wt], capsize=4, color="tab:red"); ax[1].set_xticks(x); ax[1].set_xticklabels(ARRAYS)
    ax[1].set_ylabel("% of windows (mean +/- 95% CI over layouts)"); ax[1].set_ylim(0, 105); ax[1].grid(alpha=.3, axis="y"); ax[1].set_title("GCC-PHAT blind detection")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "step5_3d_gcc_breakdown.png"), dpi=110)
    if not INTERACTIVE: plt.close(fig)
    print(f"\nsaved step5_3d_gcc_array_comparison.png, step5_3d_gcc_windowrate.png, step5_3d_gcc_breakdown.png, step5_3d_gcc_summary.csv in {HERE}")
    if INTERACTIVE: plt.show()


if __name__ == "__main__":
    main()