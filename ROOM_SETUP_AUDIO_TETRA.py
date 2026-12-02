"""
ROOM_SETUP_AUDIO.py  -  STEP 1 + STEP 2 in ONE self-contained file (no other .py files needed).

* loads every .wav in the AUDIO_FILES folder (mono, resampled to FS)
* builds the 3D room (RT60 reverberation, image-source method), the mic array, places the sources
* simulates the multichannel mic recording and saves scene_<array>.npz  (input for Step 3: SRP-PHAT)

Requires:  pip install numpy scipy matplotlib
Folder layout:   SRP_CODE/
                    ROOM_SETUP_AUDIO.py
                    AUDIO_FILES/   (your .wav files)
"""
import os, re
from math import gcd
import numpy as np
import matplotlib; matplotlib.use("Agg")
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


# ======================= STEP 2: room, arrays, scene =======================
# =============================================================== USER SETTINGS
HERE       = os.path.dirname(os.path.abspath(__file__))   # folder containing this script
AUDIO_DIR  = os.path.join(HERE, "AUDIO_FILES")          # <-- your folder; or put a full path here, e.g. r"C:\Users\user\...\AUDIO_FILES"
FS         = 16000
DUR_S      = 5.0                       # length of the simulated recording
ROOM       = [20.0, 10.0, 20.0]        # x, y, z in metres (same as your scripts)
RT60       = 0.6                       # target reverberation time (s)
ARRAY      = "tetra"                    # "tetra" | "square" | "hexa" | "octa"
EDGE       = 1.0                       # array edge length (m), as in your scripts
CENTER     = [5.0, 4.0, ROOM[2] / 2 + 3]   # array centre (same as your scripts)

# which file is which source, and where it sits (x, y, z in metres).
# role "target" = the source we want to find; "noise" = interferer.
SOURCES = {
    "data_voice":      dict(pos=[17.5, 7.0, 10.0], role="target"),
    "data_ambient_engine_0": dict(pos=[12.0, 2.0,  6.0], role="noise"),
    "data_ambient_radio_0":  dict(pos=[ 8.0, 8.0, 16.0], role="noise"),
    "data_drone_00":       dict(pos=[15.0, 3.0, 15.0], role="noise"),
    "police_radio":        dict(pos=[ 3.0, 8.0,  8.0], role="noise"),
}
SIR_DB     = 10.0     # target vs. total noise level at the mics (active-level of target). None = no scaling
SENSOR_SNR = 25.0    # white sensor noise, dB below the total signal. None = no sensor noise
SEED       = 0
# ===============================================================================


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

def make_array(name, c=CENTER, edge=EDGE):
    return {"tetra": lambda: build_tetra(c, edge), "octa": lambda: build_octa(c, edge),
            "hexa": lambda: build_ring(c, edge, 6), "square": lambda: build_ring(c, edge, 4)}[name]()


# ------------------------------------------------------------------ scene
def tile_to(x, n):
    return np.tile(x, int(np.ceil(n / len(x))))[:n]

def build_scene(audio, mics, sources=SOURCES, room=ROOM, rt60=RT60, fs=FS, dur=DUR_S,
                sir_db=SIR_DB, snr_db=SENSOR_SNR, seed=SEED, max_len_s=0.9):
    n = int(dur * fs); M = mics.shape[1]
    e_abs, order = inverse_sabine(rt60, room)
    per, rirs = {}, {}
    for name, s in sources.items():
        sig = tile_to(audio[name], n)                       # loop short files to fill the recording
        h = [rir(s["pos"], mics[:, m], room, e_abs, order, fs, max_len_s) for m in range(M)]
        rirs[name] = h
        per[name] = np.stack([fftconvolve(sig, h[m])[:n] for m in range(M)])
    tgt = [k for k, s in sources.items() if s["role"] == "target"]
    noi = [k for k, s in sources.items() if s["role"] != "target"]
    if sir_db is not None and tgt and noi:
        # target level = ACTIVE level (loudest 50 % of 32 ms blocks), so speech pauses don't distort the SIR
        pt = 0.0
        for k in tgt:
            bp = np.mean(per[k][:, : n // 512 * 512].reshape(M, -1, 512) ** 2, axis=(0, 2))
            pt += np.mean(np.sort(bp)[len(bp) // 2:])
        pn = sum(np.mean(per[k] ** 2) for k in noi)
        g = np.sqrt(pt / pn / 10 ** (sir_db / 10))
        for k in noi: per[k] = per[k] * g
    mix = sum(per.values())
    if snr_db is not None:
        mix = mix + np.random.default_rng(seed).standard_normal(mix.shape) * np.sqrt(np.mean(mix**2) / 10**(snr_db/10))
    return mix, per, rirs, (e_abs, order)


# ------------------------------------------------------------------ plots
def plot_room(mics, sources, room=ROOM, out="step2_room_setup.png"):
    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(121, projection="3d")
    X, Y, Z = room
    for z in (0, Z):
        ax.plot([0, X, X, 0, 0], [0, 0, Y, Y, 0], [z]*5, "k-", alpha=.4)
    for cx, cy in [(0, 0), (X, 0), (X, Y), (0, Y)]:
        ax.plot([cx, cx], [cy, cy], [0, Z], "k-", alpha=.4)
    ax.scatter(*mics, c="b", s=40, label="mics")
    col = {"target": "g", "noise": "r"}
    for k, s in sources.items():
        ax.scatter(*s["pos"], c=col[s["role"]], marker="*", s=160)
        ax.text(*s["pos"], " " + k.replace("data_", ""), fontsize=7)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("3D room"); ax.legend()
    ax2 = fig.add_subplot(122)
    ax2.plot([0, X, X, 0, 0], [0, 0, Y, Y, 0], "k-")
    ax2.plot(mics[0], mics[1], "bo", label="mics")
    for k, s in sources.items():
        ax2.plot(s["pos"][0], s["pos"][1], col[s["role"]] + "*", ms=14)
        ax2.annotate(k.replace("data_", ""), s["pos"][:2], fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax2.set_aspect("equal"); ax2.grid(alpha=.3); ax2.set_title("top view (green = target, red = noise)")
    ax2.set_xlabel("x (m)"); ax2.set_ylabel("y (m)"); ax2.legend()
    plt.tight_layout(); plt.savefig(out, dpi=130); plt.close(fig); print("saved", out)

def plot_rir(rirs, sources, fs=FS, out="step2_rir_check.png"):
    k = next(k for k, s in sources.items() if s["role"] == "target"); h = rirs[k][0]
    t = np.arange(len(h)) / fs
    edc = 10 * np.log10(np.cumsum(h[::-1]**2)[::-1] / np.sum(h**2) + 1e-30)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
    ax[0].plot(t, h, lw=.5); ax[0].set_title(f"RIR  target -> mic 0"); ax[0].set_xlabel("s")
    ax[1].plot(t, edc); ax[1].set_ylim(-70, 3); ax[1].axhline(-60, c="gray", ls=":")
    ax[1].set_title(f"Energy decay, measured RT60 = {measure_rt60(h, fs):.2f} s (target {RT60} s)"); ax[1].set_xlabel("s")
    plt.tight_layout(); plt.savefig(out, dpi=130); plt.close(fig); print("saved", out)


def _norm(name):
    """'data_voice_0 (1)' and 'data_voice_0__1_' both become 'data_voice_0_1'."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


if __name__ == "__main__":
    audio = {_norm(k): v for k, v in load_audio_folder(AUDIO_DIR, FS).items()}
    SOURCES = {_norm(k): v for k, v in SOURCES.items()}
    missing = [k for k in SOURCES if k not in audio]
    if missing: raise KeyError(f"Not found in AUDIO_FILES: {missing}. Available: {list(audio)}")
    mics = make_array(ARRAY)
    print(f"Array: {ARRAY}, {mics.shape[1]} mics, centre {CENTER}, edge {EDGE} m")
    print(np.round(mics, 3))
    for k, s in SOURCES.items():
        d = np.linalg.norm(np.array(s["pos"]) - CENTER)
        print(f"  source {k:24s} {s['role']:6s} at {s['pos']}  distance to array {d:5.2f} m")
    mix, per, rirs, (e_abs, order) = build_scene(audio, mics, sources=SOURCES)
    print(f"\nWall absorption {e_abs:.3f}, max image order {order}, mic signals {mix.shape} (mics x samples)")
    plot_room(mics, SOURCES, out=os.path.join(HERE, "step2_room_setup.png")); plot_rir(rirs, SOURCES, out=os.path.join(HERE, "step2_rir_check.png"))
    np.savez(os.path.join(HERE, f"scene_{ARRAY}.npz"), mix=mix, mics=mics, fs=FS, room=ROOM, rt60=RT60, center=CENTER,
             names=list(SOURCES), roles=[s["role"] for s in SOURCES.values()],
             positions=np.array([s["pos"] for s in SOURCES.values()]),
             target_only=sum(per[k] for k, s in SOURCES.items() if s["role"] == "target"))
    print(f"saved scene_{ARRAY}.npz in {HERE}  ->  input for Step 3")