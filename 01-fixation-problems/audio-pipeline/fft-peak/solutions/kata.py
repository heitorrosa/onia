"""Find the dominant frequency of a tone with the FFT (solution)."""
import numpy as np


def dominant_freq(signal, sr):
    spectrum = np.abs(np.fft.rfft(signal))
    return int(np.argmax(spectrum)) * sr / len(signal)


if __name__ == "__main__":
    sr = 8000
    t = np.arange(sr) / sr
    sig = np.sin(2 * np.pi * 440 * t)
    assert abs(dominant_freq(sig, sr) - 440) < 1
    print("ok")
