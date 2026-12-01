import threading
import numpy as np
import sounddevice as sd

class AudioEngine:
    def __init__(self, synthesizer, blocksize=512):
        self.synth = synthesizer
        self.blocksize = blocksize
        self.lock = threading.RLock()
        self.stream = None
        self.latest = np.zeros(8192, dtype=np.float32)
        self.write_pos = 0
        self.running = False

    def _callback(self, outdata, frames, time_info, status):
        with self.lock:
            samples = self.synth.generate(frames)
            outdata[:, 0] = samples
            n = len(samples)
            end = self.write_pos + n
            if end <= len(self.latest):
                self.latest[self.write_pos:end] = samples
            else:
                first = len(self.latest) - self.write_pos
                self.latest[self.write_pos:] = samples[:first]
                self.latest[:n-first] = samples[first:]
            self.write_pos = (self.write_pos + n) % len(self.latest)

    def start(self):
        if self.running:
            return
        self.stream = sd.OutputStream(
            samplerate=self.synth.fs, channels=1, dtype="float32",
            blocksize=self.blocksize, callback=self._callback
        )
        self.stream.start()
        self.running = True

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.running = False

    def get_latest(self, count=4096):
        with self.lock:
            data = np.concatenate((self.latest[self.write_pos:],
                                   self.latest[:self.write_pos]))
            return data[-count:].copy()
