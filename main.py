import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq, fftshift
from scipy.signal import windows, find_peaks

f1 = 100
A01 = 150
BW1 = 30

f2 = 10000
A02 = 90
BW2 = 100
tau2 = 0.1e-3

sampling_rate = 50000
T_end = 5/f1 + 2*tau2
N = int(sampling_rate * T_end)

t = np.linspace(0, T_end, N, endpoint=False)

def heaviside(t, tau):
    return np.where(t >= tau, 1, 0)

signal1 = A01 * np.exp(-t * BW1) * np.sin(2 * np.pi * f1 * t)
signal2 = A02 * np.exp(-(t - tau2) * BW2) * np.sin(2 * np.pi * f2 * (t - tau2)) * heaviside(t, tau2)

signal = signal1 + signal2

plt.figure(figsize=(12, 4))
plt.plot(t[:500]*1000, signal[:500])
plt.title('Sampled Signal (first 500 samples)')
plt.xlabel('Time (ms)')
plt.ylabel('Amplitude (mV)')
plt.grid()
plt.show()

window = windows.hann(N)
signal_windowed = signal * window

fft_vals = fft(signal_windowed)
freqs = fftfreq(N, 1/sampling_rate)

magnitude = np.abs(fft_vals) * 2 / N
magnitude_db = 20 * np.log10(magnitude + 1e-10)
peak_amplitude = np.max(magnitude_db)
normalized_spectrum = magnitude_db - peak_amplitude

positive_freqs = freqs[freqs >= 0]
positive_spectrum = normalized_spectrum[freqs >= 0]

plt.figure(figsize=(12, 6))
plt.plot(positive_freqs, positive_spectrum)
plt.title('Frequency Spectrum (normalized, dB)')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude (dB)')
plt.xlim(0, 2*f2)
plt.ylim(-60, 0)
plt.grid()
plt.show()

peaks, _ = find_peaks(positive_spectrum, height=-10)
peak_freqs = positive_freqs[peaks]
peak_mags = positive_spectrum[peaks]

print("Analysis Results:")
for freq, mag in zip(peak_freqs, peak_mags):
    print(f"Peak detected at {freq:.1f} Hz with level {mag:.1f} dB")