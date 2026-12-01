import numpy as np
from .oscillators import fourier_coefficients, synthesize_block

class Synthesizer:
    def __init__(self, fs=48000, oscillator_count=8):
        self.fs = fs
        self.count = oscillator_count
        self.f0 = 440.0
        self.gain = 0.25
        self.amplitudes = np.zeros(self.count, dtype=float)
        self.phases = np.zeros(self.count, dtype=float)
        self.enabled = np.zeros(self.count, dtype=bool)
        self.phase_states = np.zeros(self.count, dtype=float)
        self.set_waveform("Sinusoidal")
    def set_waveform(self, waveform):
        coeff, phase = fourier_coefficients(waveform, self.count)
        self.amplitudes = coeff
        self.phases = phase
        self.enabled = coeff > 0
        self.phase_states[:] = 0.0
        self.waveform = waveform
    def generate(self, n_samples):
        samples, self.phase_states = synthesize_block(
            self.f0, self.amplitudes, self.phases, self.enabled,
            self.fs, n_samples, self.phase_states, self.gain
        )
        return samples
    def reset_phase(self):
        self.phase_states[:] = 0.0