"""Find the dominant frequency of a tone with the FFT.

Syllabus: IOAI 2027 - Audio (spectral analysis)
"""
import numpy as np


def dominant_freq(signal, sr):
    # TODO: rfft magnitude, argmax bin, bin * sr / len(signal).
    raise NotImplementedError


if __name__ == "__main__":
    sr = 8000
    t = np.arange(sr) / sr
    sig = np.sin(2 * np.pi * 440 * t)
    assert abs(dominant_freq(sig, sr) - 440) < 1
    print("ok")
