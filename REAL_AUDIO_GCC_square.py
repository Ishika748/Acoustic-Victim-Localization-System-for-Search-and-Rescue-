"""
STEP5_GCC_MONTE_CARLO.py - Real-audio multi-source test for GCC-PHAT + TDOA multilateration (counterpart of the SRP-PHAT Step 4 test).

Identical to Step 4 in everything except the localisation back-end:
  same room / RT60 / audio files / 30 random layouts / SIR levels / seeds / noise sources / STFT front-end (window, hop, band,
  recursive averaging, noise weighting) / 25-frame (0.83 s) evaluation windows.
GCC-PHAT back-end (classical):
  1. PHAT cross-spectrum of every microphone pair, averaged over the same 25 frames as the SRP map
  2. for every pair take the STRONGEST peak of the GCC curve inside the physically possible delay range -> one TDOA per pair
     (d_i - d_j = c * tau_ij)
  3. TDOA multilateration: non-linear least squares for the position that best explains all pair delays (bounded to the room,
     GCC_STARTS different starting points, best fit kept)
  GCC-PHAT produces ONE estimate per window (there is no peak list), so the score is the BLIND detection:
  the estimate points within DET_DEG of the true target direction. In a multi-source scene different pairs may lock onto different
  sources (the known weakness of GCC-PHAT); the test measures how much that matters.
Set ARRAY below (tetra / hexa / octa / square). Output: step5_gcc_<ARRAY>_results.png, step5_gcc_<ARRAY>_per_layout.csv, printed table.
Run `python STEP5_GCC_MONTE_CARLO.py 2` for a quick 2-layout test. Needs numpy, scipy, matplotlib and AUDIO_FILES next to this script.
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
ARRAY      = "square"                                             # "tetra" | "hexa" | "octa" | "square"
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
                e3_all=[float(np.linalg.norm(e - tp)) for e in ests], ms=ms)


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    t_start = time.time(); N = int(sys.argv[1]) if len(sys.argv) > 1 else N_LAYOUTS
    audio = {_norm(k): v for k, v in load_audio_folder(AUDIO_DIR, FS).items()}; noise = [_norm(x) for x in NOISE]
    miss = [x for x in [TARGET] + noise if x not in audio]
    if miss: raise KeyError(f"Not found in AUDIO_FILES: {miss}. Available: {list(audio)}")
    mics = make_array(ARRAY); centre = mics.mean(axis=1); n = int(DUR_S * FS); front = GCCFront(mics, ROOM, FS)
    print(f"Step 5 (GCC-PHAT + multilateration): {ARRAY} ({mics.shape[1]} mics, {len(front.pairs)} pairs), {N} layouts x SIR {SIR_LIST} dB, detection = within {DET_DEG:.0f} deg\n")
    R = {s: [] for s in SIR_LIST}; rows = []
    for L in range(N):
        rng = np.random.default_rng(SEED * 1000 + L); pos = random_layout(rng, noise, centre); sig = source_signals(audio, pos, mics, n)
        tp = pos[TARGET]; mir = tp.copy(); mir[2] = 2 * centre[2] - tp[2]; npos = [p for k, p in pos.items() if k != TARGET]; dist = float(np.linalg.norm(tp - centre))
        for sir in SIR_LIST:
            r = run_one(front, mix_at_sir(sig, sir, np.random.default_rng(SEED * 7919 + L * 31 + sir + 50)), tp, mir, npos, centre); r.update(sir=sir, dist=dist, tp=tp); R[sir].append(r)
            rows.append([L, sir, *np.round(tp, 2), round(dist, 2), round(r["rate"]["target"], 3), int(r["whole"] == "target"), *[round(r["rate"][c], 3) for c in CLS[1:]],
                         round(float(np.median(r["a_det"])), 3) if r["a_det"] else "", round(float(np.median(r["e3_det"])), 3) if r["e3_det"] else "", round(float(np.median(r["e3_all"])), 3), round(r["ms"], 2)])
        print(f"  layout {L + 1:2d}/{N} done  ({time.time() - t_start:.0f} s)", flush=True)
    print(f"\n{'SIR':>5s} | {'BLIND win %':>14s} | {'-> mirror %':>11s}{'noise %':>9s}{'other %':>9s} | {'whole-rec %':>12s} | {'dir err med/p90 (deg)':>22s} | {'3-D err med (m): detected / ALL':>32s} | {'ms/hop':>7s}")
    for sir in SIR_LIST:
        rs = R[sir]; b = [100 * r["rate"]["target"] for r in rs]; ad = np.concatenate([r["a_det"] for r in rs]) if any(r["a_det"] for r in rs) else np.array([np.nan])
        ed = np.concatenate([r["e3_det"] for r in rs]) if any(r["e3_det"] for r in rs) else np.array([np.nan]); ea = np.concatenate([r["e3_all"] for r in rs])
        print(f"{sir:5d} | {np.mean(b):6.1f} +/- {ci95(b):4.1f} | {np.mean([100*r['rate']['mirror'] for r in rs]):11.1f}{np.mean([100*r['rate']['noise'] for r in rs]):9.1f}{np.mean([100*r['rate']['other'] for r in rs]):9.1f} | "
              f"{100 * np.mean([r['whole'] == 'target' for r in rs]):12.0f} | {np.nanmedian(ad):8.2f} / {np.nanpercentile(ad, 90):6.2f}     | {np.nanmedian(ed):14.2f} / {np.median(ea):6.2f}          | {np.mean([r['ms'] for r in rs]):7.1f}")
    import csv
    with open(os.path.join(HERE, f"step5_gcc_{ARRAY}_per_layout.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["layout", "SIR_dB", "tx", "ty", "tz", "dist_to_array_m", "window_blind_rate", "whole_blind", "win_mirror", "win_noise", "win_other", "dir_err_median_deg", "err3d_median_detected_m", "err3d_median_all_m", "ms_per_hop"]); w.writerows(rows)
    sirs = np.array(SIR_LIST); fig, ax = plt.subplots(2, 2, figsize=(14, 9)); col = dict(target="tab:green", mirror="tab:orange", noise="tab:red", other="gray")
    ax[0, 0].errorbar(sirs, [np.mean([100 * r["rate"]["target"] for r in R[s]]) for s in SIR_LIST], yerr=[ci95([100 * r["rate"]["target"] for r in R[s]]) for s in SIR_LIST], marker="o", capsize=4)
    ax[0, 0].set_ylim(-3, 103); ax[0, 0].set_ylabel("% of windows"); ax[0, 0].set_title(f"{ARRAY}: GCC-PHAT blind detection (mean +/- 95% CI, {N} layouts)")
    bottom = np.zeros(len(SIR_LIST))
    for c in CLS:
        v = np.array([100 * np.mean([r["rate"][c] for r in R[s]]) for s in SIR_LIST]); ax[0, 1].bar([str(s) for s in SIR_LIST], v, bottom=bottom, color=col[c], label=c, edgecolor="k", linewidth=.4); bottom += v
    ax[0, 1].set_ylabel("% of windows"); ax[0, 1].legend(title="estimate points at", fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12)); ax[0, 1].set_title("What the GCC estimate points at")
    cat = lambda s, k: np.concatenate([r[k] for r in R[s]]) if any(len(r[k]) for r in R[s]) else np.array([np.nan])
    ax[1, 0].plot(sirs, [np.nanmedian(cat(s, "a_det")) for s in SIR_LIST], "o-"); ax[1, 0].set_ylabel("deg"); ax[1, 0].set_title("Direction error when detected (median)")
    ax[1, 1].plot(sirs, [np.median(cat(s, "e3_all")) for s in SIR_LIST], "s-", label="all windows (median)"); ax[1, 1].plot(sirs, [np.nanmedian(cat(s, "e3_det")) for s in SIR_LIST], "o-", label="detected windows (median)")
    ax[1, 1].set_ylabel("m"); ax[1, 1].legend(); ax[1, 1].set_title("3-D position error")
    for a_ in (ax[0, 0], ax[1, 0], ax[1, 1]): a_.set_xlabel("SIR (dB)"); a_.invert_xaxis(); a_.grid(alpha=.3)
    ax[0, 1].set_xlabel("SIR (dB)"); plt.tight_layout(); plt.savefig(os.path.join(HERE, f"step5_gcc_{ARRAY}_results.png"), dpi=110); plt.close(fig)
    print(f"\nsaved step5_gcc_{ARRAY}_results.png and step5_gcc_{ARRAY}_per_layout.csv in {HERE}   (total {time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()