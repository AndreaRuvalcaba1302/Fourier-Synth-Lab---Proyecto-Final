import numpy as np

def direct_dft(x):
    x = np.asarray(x, dtype=np.complex128)
    n = len(x)
    indexes = np.arange(n)
    matrix = np.exp(-2j * np.pi * np.outer(indexes, indexes) / n)
    return matrix @ x
def analyze_signal(x, fs, window_name="Hann", logarithmic=False):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return np.array([]), np.array([]), np.array([])
    if window_name == "Hann":
        window = np.hanning(n)
    else:
        window = np.ones(n)
    xw = x * window
    spectrum = np.fft.rfft(xw)
    frequencies = np.fft.rfftfreq(n, d=1.0/fs)
    magnitude = np.abs(spectrum) * 2.0 / max(np.sum(window), 1e-12)
    magnitude[0] *= 0.5
    if n % 2 == 0 and len(magnitude) > 1:
        magnitude[-1] *= 0.5
    phase = np.angle(spectrum)
    if logarithmic:
        magnitude_to_plot = 20.0 * np.log10(np.maximum(magnitude, 1e-8))
    else:
        magnitude_to_plot = magnitude
    return frequencies, magnitude_to_plot, phase
def reconstruct_with_top_components(x, keep_percent=100):
    x = np.asarray(x, dtype=np.float64)
    spectrum = np.fft.fft(x)
    n = len(spectrum)
    keep_count = max(1, int(np.ceil(n * keep_percent / 100.0)))
    unique_bins = np.arange(n // 2 + 1)
    ranked = np.argsort(np.abs(spectrum[unique_bins]))[::-1]
    selected = unique_bins[ranked[:max(1, keep_count // 2 + 1)]]
    mask = np.zeros(n, dtype=bool)
    for k in selected:
        mask[k] = True
        if k != 0 and not (n % 2 == 0 and k == n // 2):
            mask[n-k] = True
    filtered_spectrum = spectrum * mask
    reconstructed = np.fft.ifft(filtered_spectrum).real
    mse = float(np.mean((x - reconstructed) ** 2))
    error_power = np.sum((x - reconstructed) ** 2)
    signal_power = np.sum(x ** 2)
    if error_power <= 1e-20:
        ser_db = float("inf")
    else:
        ser_db = float(10.0 * np.log10(max(signal_power, 1e-20) / error_power))
    return reconstructed, mse, ser_db, int(np.count_nonzero(mask))
