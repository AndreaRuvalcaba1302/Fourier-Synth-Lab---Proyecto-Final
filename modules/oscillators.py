import numpy as np

def oscillator(frequency, amplitude, phase, fs, n_samples, start_phase=0.0):
    if fs <= 0:
        raise ValueError("La frecuencia de muestreo debe ser positiva.")
    if frequency < 0:
        raise ValueError("La frecuencia no puede ser negativa.")
    phase_step = 2.0 * np.pi * frequency / fs
    phases = start_phase + phase_step * np.arange(n_samples)
    samples = amplitude * np.sin(phases + phase)
    final_phase = (start_phase + phase_step * n_samples) % (2.0 * np.pi)
    return samples, final_phase
def fourier_coefficients(waveform, count=8):
    k = np.arange(1, count + 1, dtype=float)
    coeff = np.zeros(count, dtype=float)
    phase = np.zeros(count, dtype=float)
    if waveform == "Sinusoidal":
        coeff[0] = 1.0
        scale = 1.0
    elif waveform == "Cuadrada":
        odd = (k.astype(int) % 2) == 1
        coeff[odd] = 1.0 / k[odd]
        scale = 4.0 / np.pi
    elif waveform == "Triangular":
        odd = (k.astype(int) % 2) == 1
        idx = np.arange(count)
        coeff[odd] = ((-1.0) ** idx[odd]) / (k[odd] ** 2)
        scale = 8.0 / (np.pi ** 2)
    elif waveform == "Diente de sierra":
        coeff = ((-1.0) ** (k + 1.0)) / k
        scale = 2.0 / np.pi
    else:
        raise ValueError(f"Forma de onda desconocida: {waveform}")
    negative = coeff < 0
    phase[negative] = np.pi
    coeff = np.abs(coeff) * scale
    return coeff, phase
def synthesize_block(f0, amplitudes, phases, enabled, fs, n_samples,
                     phase_states, gain=0.25):
    t = np.arange(n_samples, dtype=np.float64)
    output = np.zeros(n_samples, dtype=np.float64)
    new_states = phase_states.copy()
    for i in range(len(amplitudes)):
        if not enabled[i]:
            continue
        frequency = f0 * (i + 1)
        if frequency >= fs / 2:
            continue
        step = 2.0 * np.pi * frequency / fs
        theta = phase_states[i] + step * t + phases[i]
        output += amplitudes[i] * np.sin(theta)
        new_states[i] = (phase_states[i] + step * n_samples) % (2.0 * np.pi)
    active_bound = sum(abs(amplitudes[i]) for i in range(len(amplitudes))
                       if enabled[i] and f0 * (i + 1) < fs / 2)
    output = output * gain / max(1.0, active_bound)
    output = np.clip(output, -1.0, 1.0)
    return output.astype(np.float32), new_states
