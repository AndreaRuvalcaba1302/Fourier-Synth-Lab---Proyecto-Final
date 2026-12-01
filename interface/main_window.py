import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from modules.synthesizer import Synthesizer
from modules.audio_engine import AudioEngine
from modules.fourier_analysis import analyze_signal, reconstruct_with_top_components

FS = 48000

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fourier Synth Lab | Análisis de señales")
        self.resize(1250, 850)
        self.synth = Synthesizer(fs=FS, oscillator_count=8)
        self.audio = AudioEngine(self.synth)
        self._build_ui()
        self._load_oscillator_controls()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh_plots)
        self.timer.start(50)

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        title = QtWidgets.QLabel("FOURIER SYNTH LAB")
        title.setStyleSheet("font-size: 22px; font-weight: bold; color: #46b6c8;")
        subtitle = QtWidgets.QLabel("Sintetizador aditivo y analizador espectral en tiempo real")
        root.addWidget(title)
        root.addWidget(subtitle)

        general = QtWidgets.QGroupBox("Configuración general")
        form = QtWidgets.QGridLayout(general)

        self.f0_spin = self._double_spin(20, 2000, 440, 1)
        self.gain_spin = self._double_spin(0, 1, 0.25, 0.01)
        self.wave_combo = QtWidgets.QComboBox()
        self.wave_combo.addItems(["Sinusoidal", "Cuadrada", "Triangular", "Diente de sierra"])
        self.wave_combo.currentTextChanged.connect(self.apply_waveform)
        self.start_button = QtWidgets.QPushButton("▶ Reproducir")
        self.stop_button = QtWidgets.QPushButton("■ Detener")
        self.start_button.clicked.connect(self.start_audio)
        self.stop_button.clicked.connect(self.stop_audio)

        form.addWidget(QtWidgets.QLabel("Frecuencia fundamental (Hz):"), 0, 0)
        form.addWidget(self.f0_spin, 0, 1)
        form.addWidget(QtWidgets.QLabel("Ganancia general:"), 0, 2)
        form.addWidget(self.gain_spin, 0, 3)
        form.addWidget(QtWidgets.QLabel("Forma de onda:"), 0, 4)
        form.addWidget(self.wave_combo, 0, 5)
        form.addWidget(self.start_button, 0, 6)
        form.addWidget(self.stop_button, 0, 7)
        self.f0_spin.valueChanged.connect(self.update_general)
        self.gain_spin.valueChanged.connect(self.update_general)
        root.addWidget(general)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        osc_group = QtWidgets.QGroupBox("Banco de 8 osciladores")
        osc_layout = QtWidgets.QVBoxLayout(osc_group)
        note = QtWidgets.QLabel("Activa cada armónico y ajusta amplitud y fase.")
        osc_layout.addWidget(note)

        self.osc_rows = []
        grid = QtWidgets.QGridLayout()
        for col, text in enumerate(["Activo", "Armónico", "Frecuencia", "Amplitud", "Fase (°)"]):
            grid.addWidget(QtWidgets.QLabel(f"<b>{text}</b>"), 0, col)
        for i in range(8):
            enabled = QtWidgets.QCheckBox()
            enabled.setChecked(i == 0)
            harmonic = QtWidgets.QLabel(str(i+1))
            frequency = QtWidgets.QLabel(f"{(i+1)*440} Hz")
            amplitude = self._double_spin(0, 2, 1 if i == 0 else 0, 0.01)
            phase = self._double_spin(-360, 360, 0, 1)
            enabled.stateChanged.connect(lambda _=None, idx=i: self.update_oscillator(idx))
            amplitude.valueChanged.connect(lambda _=None, idx=i: self.update_oscillator(idx))
            phase.valueChanged.connect(lambda _=None, idx=i: self.update_oscillator(idx))
            grid.addWidget(enabled, i+1, 0)
            grid.addWidget(harmonic, i+1, 1)
            grid.addWidget(frequency, i+1, 2)
            grid.addWidget(amplitude, i+1, 3)
            grid.addWidget(phase, i+1, 4)
            self.osc_rows.append((enabled, frequency, amplitude, phase))
        osc_layout.addLayout(grid)
        osc_layout.addStretch()
        splitter.addWidget(osc_group)

        plots_widget = QtWidgets.QWidget()
        plots_layout = QtWidgets.QVBoxLayout(plots_widget)
        self.time_plot = pg.PlotWidget(title="Dominio del tiempo")
        self.time_plot.setLabel("left", "Amplitud")
        self.time_plot.setLabel("bottom", "Tiempo", units="s")
        self.time_curve = self.time_plot.plot(pen=pg.mkPen("#39b8cf", width=2))
        self.fft_plot = pg.PlotWidget(title="Espectro de magnitud (FFT)")
        self.fft_plot.setLabel("left", "Magnitud")
        self.fft_plot.setLabel("bottom", "Frecuencia", units="Hz")
        self.fft_curve = self.fft_plot.plot(pen=pg.mkPen("#e7a34b", width=2))
        plots_layout.addWidget(self.time_plot)
        plots_layout.addWidget(self.fft_plot)
        splitter.addWidget(plots_widget)
        splitter.setSizes([480, 750])
        root.addWidget(splitter, 1)

        analysis = QtWidgets.QGroupBox("Configuración de análisis y reconstrucción IDFT")
        analysis_layout = QtWidgets.QGridLayout(analysis)
        self.block_combo = QtWidgets.QComboBox()
        self.block_combo.addItems(["2048", "4096", "8192"])
        self.block_combo.setCurrentText("4096")
        self.window_combo = QtWidgets.QComboBox()
        self.window_combo.addItems(["Hann", "Rectangular"])
        self.scale_combo = QtWidgets.QComboBox()
        self.scale_combo.addItems(["Lineal", "Decibeles"])
        self.keep_combo = QtWidgets.QComboBox()
        self.keep_combo.addItems(["100", "10", "1"])
        self.reconstruct_button = QtWidgets.QPushButton("Reconstruir señal")
        self.reconstruct_button.clicked.connect(self.reconstruct)
        self.analysis_label = QtWidgets.QLabel("MSE: -- | SER: -- | Componentes: --")
        analysis_layout.addWidget(QtWidgets.QLabel("Bloque FFT:"), 0, 0)
        analysis_layout.addWidget(self.block_combo, 0, 1)
        analysis_layout.addWidget(QtWidgets.QLabel("Ventana:"), 0, 2)
        analysis_layout.addWidget(self.window_combo, 0, 3)
        analysis_layout.addWidget(QtWidgets.QLabel("Escala:"), 0, 4)
        analysis_layout.addWidget(self.scale_combo, 0, 5)
        analysis_layout.addWidget(QtWidgets.QLabel("Conservar (%):"), 0, 6)
        analysis_layout.addWidget(self.keep_combo, 0, 7)
        analysis_layout.addWidget(self.reconstruct_button, 0, 8)
        analysis_layout.addWidget(self.analysis_label, 1, 0, 1, 9)
        root.addWidget(analysis)

        self.statusBar().showMessage("Listo. Inicia la reproducción con volumen bajo.")

    @staticmethod
    def _double_spin(minimum, maximum, value, step):
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setSingleStep(step)
        spin.setDecimals(2)
        return spin

    def _load_oscillator_controls(self):
        self.update_general()
        for i in range(8):
            self.update_oscillator(i)

    def update_general(self):
        with self.audio.lock:
            self.synth.f0 = self.f0_spin.value()
            self.synth.gain = self.gain_spin.value()
        for i, row in enumerate(self.osc_rows):
            row[1].setText(f"{self.f0_spin.value()*(i+1):.1f} Hz")

    def update_oscillator(self, index):
        enabled, _, amplitude, phase = self.osc_rows[index]
        with self.audio.lock:
            self.synth.enabled[index] = enabled.isChecked()
            self.synth.amplitudes[index] = amplitude.value()
            self.synth.phases[index] = np.deg2rad(phase.value())

    def apply_waveform(self, waveform):
        with self.audio.lock:
            self.synth.set_waveform(waveform)
            for i, row in enumerate(self.osc_rows):
                row[0].blockSignals(True)
                row[2].blockSignals(True)
                row[3].blockSignals(True)
                row[0].setChecked(bool(self.synth.enabled[i]))
                row[2].setValue(float(self.synth.amplitudes[i]))
                row[3].setValue(float(np.rad2deg(self.synth.phases[i])))
                row[0].blockSignals(False)
                row[2].blockSignals(False)
                row[3].blockSignals(False)
        self.update_general()

    def start_audio(self):
        try:
            self.audio.start()
            self.statusBar().showMessage("Audio reproduciéndose.")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, "No se pudo iniciar el audio",
                f"Revisa el dispositivo de salida y los permisos de audio.\n\nDetalle: {exc}"
            )

    def stop_audio(self):
        self.audio.stop()
        self.statusBar().showMessage("Reproducción detenida.")

    def refresh_plots(self):
        count = int(self.block_combo.currentText())
        data = self.audio.get_latest(count)
        time_axis = np.arange(count) / FS
        self.time_curve.setData(time_axis, data)

        window = self.window_combo.currentText()
        logarithmic = self.scale_combo.currentText() == "Decibeles"
        frequencies, magnitude, _ = analyze_signal(
            data, FS, window_name=window, logarithmic=logarithmic
        )
        self.fft_curve.setData(frequencies, magnitude)
        self.fft_plot.setXRange(0, min(6000, FS/2), padding=0)

    def reconstruct(self):
        count = int(self.block_combo.currentText())
        data = self.audio.get_latest(count)
        percent = int(self.keep_combo.currentText())
        reconstructed, mse, ser, components = reconstruct_with_top_components(data, percent)

        self.time_curve.setData(np.arange(count)/FS, reconstructed)
        ser_text = "infinita" if np.isinf(ser) else f"{ser:.2f} dB"
        self.analysis_label.setText(
            f"MSE: {mse:.6g} | SER: {ser_text} | Componentes conservadas: {components}"
        )
        self.statusBar().showMessage(
            f"Reconstrucción IDFT realizada conservando aproximadamente el {percent}%."
        )

    def closeEvent(self, event):
        self.timer.stop()
        self.audio.stop()
        event.accept()
