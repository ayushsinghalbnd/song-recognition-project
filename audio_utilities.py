import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter


def load_audio(path, duration=None):
    y, sr = librosa.load(path, sr=22050, duration=duration)
    return y, sr


def create_spectrogram(y, sr):
    D = librosa.stft(y, n_fft=2048, hop_length=512)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    return S_db


def plot_spectrogram(S_db, sr):
    plt.figure(figsize=(12, 5))
    librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="hz")
    plt.colorbar(format="%+2.0f dB")
    plt.title("Spectrogram")
    plt.tight_layout()
    plt.show()


def find_peaks(S_db, neighborhood_size=25, percentile=98):
    local_max = maximum_filter(S_db, size=neighborhood_size)
    peak_mask = (S_db == local_max)

    vals = S_db[peak_mask]
    thresh = np.percentile(vals, percentile)

    peak_mask &= (S_db >= thresh)

    freq_idx, time_idx = np.where(peak_mask)
    peaks = list(zip(time_idx, freq_idx))

    return peaks


def plot_constellation(peaks):
    t = [p[0] for p in peaks]
    f = [p[1] for p in peaks]

    plt.figure(figsize=(12, 5))
    plt.scatter(t, f, s=5, c="black")
    plt.title("Constellation Map")
    plt.xlabel("Time Bin")
    plt.ylabel("Frequency Bin")
    plt.tight_layout()
    plt.show()


def generate_hashes(peaks, fanout=10, min_dt=1, max_dt=200):
    hashes = []
    peaks = sorted(peaks, key=lambda x: x[0])

    for i in range(len(peaks)):
        t1, f1 = peaks[i]

        for j in range(i + 1, min(i + fanout + 1, len(peaks))):
            t2, f2 = peaks[j]
            dt = t2 - t1

            if min_dt <= dt <= max_dt:
                h = (int(f1), int(f2), int(dt))
                hashes.append((h, int(t1)))

    return hashes