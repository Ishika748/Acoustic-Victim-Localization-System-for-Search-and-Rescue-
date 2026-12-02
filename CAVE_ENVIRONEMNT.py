"""
CAVE_SRP_GCC.py - SRP-PHAT vs GCC-PHAT in the CAVE-IN environment of "Listening through the cave-in" (the Three.js page), as a real signal simulation.

Environment (same assumptions as the page): tunnel 24 x 5 x 6 m on a 0.5 m grid (48 x 10 x 12 cells); a rubble zone (x = 9-15 m) of random solid cells plus 7 blobs;
sound travels ~SL = 7 times slower through debris than air; the arrival time at each microphone is the CHEAPEST (fastest) path through voids and rubble
(Dijkstra on 26-neighbour grid). Victim = the voice recording, placed at a random cell inside the rubble with a small void carved around it.
6 microphones (octahedron, 1 m radius) at the tunnel mouth (6, 1.6, 3) or a "borehole" (12, 3.7, 3) (a 3x3x3 void is carved around every microphone).
Signals: the voice is delayed by each microphone's path time (exact fractional delay), plus white sensor noise at the chosen SNR.
Localisers (the same code as in the room study): SRP-PHAT grid search and GCC-PHAT + multilateration. Both ASSUME straight-line sound travel at c = 343 m/s,
so any slow / detoured propagation through the rubble appears as a localisation error. The free-air case (straight paths, no rubble) is run on the same victims as a baseline.
Limits: first-arrival model only (no diffraction, echoes or frequency-dependent loss), constant 7x slowdown, single static source. It shows the effect of
sound-speed / path mismatch, not a full acoustic model of rubble.
Run: python CAVE_SRP_GCC.py            (all experiments, cached in cave_cache.json)   python CAVE_SRP_GCC.py quick   (3 victims per condition)
Output: cave_results.png (4 panels), cave_results.json, printed table. Needs numpy, scipy, matplotlib and AUDIO_FILES (voice) next to this script.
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



import json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
NX, NY, NZ, CS, SL = 48, 10, 12, 0.5, 7.0
NC = NX * NY * NZ; TUNNEL = [NX * CS, NY * CS, NZ * CS]; CAVE_ARRAY = "octa"; CAVE_RADIUS = 1.0
CENTRES = {"tunnel mouth": np.array([6.0, 1.6, 3.0]), "borehole": np.array([12.0, 3.7, 3.0])}
NBR = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
GX, GY, GZ = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
cid = lambda x, y, z: x + NX * (y + NY * z)


def gen_rubble(rng, dn):
    p = np.where((GX >= 18) & (GX < 30), dn * (1 - .45 * np.abs(GX - 23.5) / 6), 0.0); solid = rng.random((NX, NY, NZ)) < p
    for _ in range(7):
        cx, cy, cz, r = 18 + rng.random() * 12, rng.random() * 8, rng.random() * 12, 1.4 + rng.random() * 1.6
        solid |= (np.sqrt((GX - cx) ** 2 + (GY - cy) ** 2 + (GZ - cz) ** 2) < r) & (GX >= 16) & (GX < 32)
    return solid


def carve(solid, cell, rng=None, p=1.0):
    for a, b, c in [(0, 0, 0)] + NBR:
        x, y, z = cell[0] + a, cell[1] + b, cell[2] + c
        if 0 <= x < NX and 0 <= y < NY and 0 <= z < NZ and ((a, b, c) == (0, 0, 0) or rng is None or rng.random() < p): solid[x, y, z] = False


def graph(solid):
    w = np.where(solid, SL, 1.0); R, Cc, V = [], [], []
    for a, b, c in NBR:
        x2, y2, z2 = GX + a, GY + b, GZ + c; ok = (x2 >= 0) & (x2 < NX) & (y2 >= 0) & (y2 < NY) & (z2 >= 0) & (z2 < NZ)
        R.append(cid(GX[ok], GY[ok], GZ[ok])); Cc.append(cid(x2[ok], y2[ok], z2[ok])); V.append(np.sqrt(a * a + b * b + c * c) * CS * (w[ok] + w[x2[ok], y2[ok], z2[ok]]) / 2)
    return coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(Cc))), shape=(NC, NC)).tocsr()


def mic_cells(mics): return [tuple(int(np.floor(m[i] / CS)) for i in range(3)) for m in mics.T]


def delay_signal(x, tau, fs, n):
    pad = int(np.ceil(tau * fs)) + 256; X = np.fft.rfft(x, len(x) + pad); f = np.fft.rfftfreq(len(x) + pad, 1 / fs)
    return np.fft.irfft(X * np.exp(-2j * np.pi * f * tau), len(x) + pad)[:n]


def record(voice, equiv_len, snr_db, rng):
    n = len(voice); sig = np.stack([delay_signal(voice, d / C, FS, n) / max(1.0, d) for d in equiv_len]); sig = sig / np.sqrt(np.mean(sig ** 2))
    return sig + rng.standard_normal(sig.shape) * np.sqrt(10 ** (-snr_db / 10))


def estimate(mix, srp, gf):
    reset(srp); acc = 0; n = 0; k0 = int(WARMUP_S * FS / HOP)
    for k, s in enumerate(range(0, mix.shape[1] - HOP + 1, HOP)):
        o = srp.push(mix[:, s:s + HOP])
        if k >= k0: acc = acc + o["srp"]; n += 1
    e_srp = srp.grid[:, int(np.argmax(acc))]
    gf.buf[:] = 0; gf.G[:] = 0; gf.Pn = None; gf.Phist = []; tot = 0; n = 0
    for k, s in enumerate(range(0, mix.shape[1] - HOP + 1, HOP)):
        g = gf.gcc(mix[:, s:s + HOP])
        if k >= k0: tot = tot + g.astype(np.float64); n += 1
    return e_srp, gf.localise(tot / n)


def make_localisers(mics): return RealTimeSRP(mics, TUNNEL, FS), GCCFront(mics, TUNNEL, FS)


def trial(voice, t, dn, place, snr, locs, free=False):
    """one victim: returns errors of SRP and GCC (3-D m, direction deg) and the mean extra delay caused by the rubble (ms)"""
    rv = np.random.default_rng(1000 + t); vic = (20 + int(rv.random() * 9), 1 + int(rv.random() * 6), 2 + int(rv.random() * 8)); vp = (np.array(vic) + .5) * CS
    centre = CENTRES[place]; mics = build_octa(centre, CAVE_RADIUS * np.sqrt(2)) if CAVE_ARRAY == "octa" else build_tetra(centre, CAVE_RADIUS * np.sqrt(8 / 3))
    straight = np.linalg.norm(mics - vp[:, None], axis=0)
    if free: equiv = straight
    else:
        rr = np.random.default_rng(5000 + t); solid = gen_rubble(rr, dn); carve(solid, vic, rr, .35)
        for mc in mic_cells(mics): carve(solid, mc)
        d = dijkstra(graph(solid), directed=True, indices=cid(*vic)); equiv = np.array([d[cid(*mc)] + np.linalg.norm(m - (np.array(mc) + .5) * CS) for mc, m in zip(mic_cells(mics), mics.T)])
    mix = record(voice, equiv, snr, np.random.default_rng(9000 + t)); es, eg = estimate(mix, *locs)
    ang = lambda e: angle_deg(e, vp, centre)
    return dict(vp=vp.tolist(), srp=es.tolist(), gcc=eg.tolist(), e_srp=float(np.linalg.norm(es - vp)), e_gcc=float(np.linalg.norm(eg - vp)), a_srp=ang(es), a_gcc=ang(eg),
                excess_ms=float(np.mean(equiv - straight) / C * 1e3))


def run_condition(voice, n, dn, place, snr, free=False):
    locs = make_localisers(build_octa(CENTRES[place], CAVE_RADIUS * np.sqrt(2)) if CAVE_ARRAY == "octa" else build_tetra(CENTRES[place], CAVE_RADIUS * np.sqrt(8 / 3)))
    return [trial(voice, t, dn, place, snr, locs, free) for t in range(n)]


def main():
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"; N = 3 if quick else 20; cache = os.path.join(HERE, "cave_results.json")
    R = json.load(open(cache)) if (os.path.isfile(cache) and not quick) else {}
    audio = {_norm(k): v for k, v in load_audio_folder(AUDIO_DIR, FS).items()}; voice = tile_to(audio[TARGET], int(DUR_S * FS)); voice = voice / np.sqrt(np.mean(voice ** 2))
    jobs = [(f"dens{int(d * 100)}", dict(dn=d, place="tunnel mouth", snr=20)) for d in (.35, .55, .72, .95)] + [(f"snr{s}", dict(dn=.72, place="tunnel mouth", snr=s)) for s in (30, 10, 0, -10)] + \
           [("borehole", dict(dn=.72, place="borehole", snr=20)), ("free_mouth", dict(dn=0, place="tunnel mouth", snr=20, free=True)), ("free_borehole", dict(dn=0, place="borehole", snr=20, free=True))]
    jobs = [j for j in jobs if not (j[0] == "snr10" and False)]; t0 = time.time(); only = sys.argv[2:] if len(sys.argv) > 2 else None
    for name, kw in jobs:
        if name in R and len(R[name]) >= N: continue
        if only and name not in only: continue
        R[name] = run_condition(voice, N, **kw); print(f"  {name:14s} done ({time.time() - t0:.0f} s)", flush=True)
        if not quick: json.dump(R, open(cache, "w"))
    if any(j[0] not in R for j in jobs): print("\nSome conditions are not computed yet; rerun to continue (results are cached)."); return
    med = lambda name, k: float(np.median([r[k] for r in R[name]])); q = lambda name, k, p: float(np.percentile([r[k] for r in R[name]], p))
    print(f"\nCave-in simulation, {N} victims per condition, median 3-D error (m) [direction error deg]; free-air = same victims without rubble")
    print(f"{'condition':26s}{'SRP-PHAT':>18s}{'GCC-PHAT':>18s}{'extra delay (ms)':>18s}")
    for name, lab in [("free_mouth", "free air, mouth"), ("dens35", "rubble 35 %"), ("dens55", "rubble 55 %"), ("dens72", "rubble 72 %"), ("dens95", "rubble 95 %"), ("borehole", "borehole, rubble 72 %"), ("free_borehole", "free air, borehole")]:
        print(f"{lab:26s}{med(name, 'e_srp'):9.2f} [{med(name, 'a_srp'):5.1f}]{med(name, 'e_gcc'):9.2f} [{med(name, 'a_gcc'):5.1f}]{med(name, 'excess_ms'):18.1f}")
    for s in (30, 10, 0, -10): print(f"{'rubble 72 %, SNR ' + str(s) + ' dB':26s}{med(f'snr{s}', 'e_srp'):9.2f} [{med(f'snr{s}', 'a_srp'):5.1f}]{med(f'snr{s}', 'e_gcc'):9.2f} [{med(f'snr{s}', 'a_gcc'):5.1f}]{med(f'snr{s}', 'excess_ms'):18.1f}")
    fig, ax = plt.subplots(2, 2, figsize=(15, 10.5)); B, Rr = "#1f77b4", "#d62728"
    dens = [35, 55, 72, 95]
    for key, c, lab in [("e_srp", B, "SRP-PHAT"), ("e_gcc", Rr, "GCC-PHAT")]:
        m = [med(f"dens{d}", key) for d in dens]; ax[0, 0].errorbar(dens, m, yerr=[[a - q(f"dens{d}", key, 25) for a, d in zip(m, dens)], [q(f"dens{d}", key, 75) - a for a, d in zip(m, dens)]], marker="o", capsize=4, c=c, lw=2, label=lab)
        ax[0, 0].axhline(med("free_mouth", key), c=c, ls=":", alpha=.7)
    ax[0, 0].set_xlabel("debris density (%)"); ax[0, 0].set_ylabel("3-D error (m), median / quartiles"); ax[0, 0].legend(); ax[0, 0].grid(alpha=.3); ax[0, 0].set_title("1. Rubble adds error to both algorithms\n(dotted = free air, no rubble)", fontsize=11)
    sn = [30, 10, 0, -10]
    for key, c, lab in [("e_srp", B, "SRP-PHAT"), ("e_gcc", Rr, "GCC-PHAT")]:
        m = [med(f"snr{s}", key) for s in sn]; ax[0, 1].errorbar(sn, m, yerr=[[a - q(f"snr{s}", key, 25) for a, s in zip(m, sn)], [q(f"snr{s}", key, 75) - a for a, s in zip(m, sn)]], marker="o", capsize=4, c=c, lw=2, label=lab)
    ax[0, 1].invert_xaxis(); ax[0, 1].set_xlabel("sensor SNR (dB)"); ax[0, 1].set_ylabel("3-D error (m)"); ax[0, 1].legend(); ax[0, 1].grid(alpha=.3); ax[0, 1].set_title("2. Effect of noise at 72 % debris", fontsize=11)
    names = [("free_mouth", "mouth\nfree air"), ("dens72", "mouth\nrubble"), ("free_borehole", "borehole\nfree air"), ("borehole", "borehole\nrubble")]; x = np.arange(4); w = .38
    for k, (key, c, lab) in enumerate([("e_srp", B, "SRP-PHAT"), ("e_gcc", Rr, "GCC-PHAT")]): ax[1, 0].bar(x + (k - .5) * w, [med(n, key) for n, _ in names], w, color=c, label=lab)
    ax[1, 0].set_xticks(x); ax[1, 0].set_xticklabels([l for _, l in names]); ax[1, 0].set_ylabel("median 3-D error (m)"); ax[1, 0].legend(); ax[1, 0].grid(alpha=.3, axis="y"); ax[1, 0].set_title("3. Array placement: tunnel mouth vs borehole", fontsize=11)
    a = ax[1, 1]; a.axvspan(9, 15, color="gray", alpha=.2, label="rubble zone"); a.plot(*CENTRES["tunnel mouth"][:2], "k^", ms=12, label="array (mouth)")
    for r in R["dens72"]:
        v = r["vp"]; a.plot([v[0], r["srp"][0]], [v[1], r["srp"][1]], c=B, alpha=.5, lw=1); a.plot([v[0], r["gcc"][0]], [v[1], r["gcc"][1]], c=Rr, alpha=.5, lw=1)
        a.plot(v[0], v[1], "k*", ms=9); a.plot(r["srp"][0], r["srp"][1], "o", c=B, ms=5); a.plot(r["gcc"][0], r["gcc"][1], "s", c=Rr, ms=5)
    a.set_xlim(0, 24); a.set_ylim(0, 5); a.set_xlabel("x along tunnel (m)"); a.set_ylabel("y (m)"); a.set_title("4. True victim (star) vs SRP (blue) / GCC (red) estimate, 72 % debris, top-side view", fontsize=11); a.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Cave-in environment: SRP-PHAT vs GCC-PHAT assuming straight-line sound travel ({N} random victims per condition, {CAVE_ARRAY} array, debris {SL:.0f}x slower than air)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, .96)); plt.savefig(os.path.join(HERE, "cave_results.png"), dpi=115); plt.close(fig); print("\nsaved cave_results.png in", HERE)


if __name__ == "__main__":
    main()