    import os, sys
    from math import gcd
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    AUDIO_DIR = "AUDIO_FILES"   # <-- your folder (relative to where you run the script, or an absolute path)
    FS = 16000                  # common sampling rate used by the SRP simulation
    MAX_SECONDS = 30.0          # keep at most this much of each file (None = keep everything)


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


    def load_audio_folder(folder=AUDIO_DIR, fs_out=FS, max_seconds=MAX_SECONDS, start_s=0.0):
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


    def summarize(audio, fs=FS):
        print(f"{'name':28s} {'dur (s)':>8s} {'RMS':>8s} {'peak':>7s}")
        for k, x in audio.items():
            print(f"{k:28s} {len(x)/fs:8.2f} {np.sqrt(np.mean(x**2)):8.4f} {np.max(np.abs(x)):7.3f}")


    def plot_overview(audio, fs=FS, out="audio_overview.png"):
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(audio)
        fig, axes = plt.subplots(n, 2, figsize=(13, 2.2 * n))
        axes = np.atleast_2d(axes)
        for r, (k, x) in enumerate(audio.items()):
            t = np.arange(len(x)) / fs
            axes[r, 0].plot(t, x, lw=0.4); axes[r, 0].set_ylabel(k, fontsize=8); axes[r, 0].set_ylim(-1, 1)
            axes[r, 1].specgram(x, NFFT=512, Fs=fs, noverlap=256, cmap="magma")
            axes[r, 1].set_ylim(0, fs / 2)
        axes[-1, 0].set_xlabel("time (s)"); axes[-1, 1].set_xlabel("time (s)")
        axes[0, 0].set_title("waveform"); axes[0, 1].set_title("spectrogram")
        plt.tight_layout(); plt.savefig(out, dpi=120); plt.close(fig)
        print("saved", out)


    if __name__ == "__main__":
        folder = sys.argv[1] if len(sys.argv) > 1 else AUDIO_DIR
        audio = load_audio_folder(folder)
        print(f"Loaded {len(audio)} files from '{folder}' at FS = {FS} Hz\n")
        summarize(audio)
        plot_overview(audio)

        