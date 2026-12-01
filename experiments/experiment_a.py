import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from modules.oscillators import fourier_coefficients
from modules.fourier_analysis import analyze_signal
FS = 48000
F0 = 440
N = 4096
t = np.arange(N) / FS
names = ["Sinusoidal", "Cuadrada", "Triangular", "Diente de sierra"]
os.makedirs("resultados_experimento_a", exist_ok=True)
for name in names:
    coeff, phases = fourier_coefficients(name, 8)
    x = np.zeros(N)
    for i in range(8):
        x += coeff[i] * np.sin(2*np.pi*F0*(i+1)*t + phases[i])
    x = x / max(1.0, np.sum(coeff))
    f, mag, _ = analyze_signal(x, FS, "Hann", False)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(t[:600], x[:600])
    axes[0].set_title(f"{name} - Dominio del tiempo")
    axes[0].set_xlabel("Tiempo (s)")
    axes[0].set_ylabel("Amplitud")
    axes[0].grid(True)
    axes[1].plot(f, mag)
    axes[1].set_xlim(0, 5000)
    axes[1].set_title("Espectro de magnitud")
    axes[1].set_xlabel("Frecuencia (Hz)")
    axes[1].set_ylabel("Magnitud")
    axes[1].grid(True)
    fig.tight_layout()
    fig.savefig(f"resultados_experimento_a/{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)

print("Gráficas guardadas en resultados_experimento_a/")
