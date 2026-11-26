"""Audio source abstraction for NeuroVox.

Provides a unified interface for ingesting audio across development (WAV files),
web application (browser microphone), and physical edge kiosk (USB microphone).
Ensures all downstream components (quality gates, feature extraction, model inference)
remain completely decoupled from the physical capture hardware.
"""
from abc import ABC, abstractmethod
import io
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import parselmouth
import soundfile as sf


class AudioSource(ABC):
    """Abstract base class defining the audio input contract for NeuroVox."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Name or identifier of the audio source for logging and provenance."""
        pass

    @abstractmethod
    def get_sound(self) -> parselmouth.Sound:
        """Obtain a parselmouth.Sound representation ready for Praat acoustic extraction."""
        pass

    @abstractmethod
    def get_audio_data(self) -> Tuple[np.ndarray, int]:
        """Obtain normalized 1D waveform array (float32, [-1, 1]) and sample rate (Hz)."""
        pass


class FileSource(AudioSource):
    """Audio source reading from a pre-recorded WAV file on the filesystem."""

    def __init__(self, file_path: Union[str, Path]):
        self.path = Path(file_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Audio file not found: {self.path}")

    @property
    def source_name(self) -> str:
        return f"FileSource({self.path.name})"

    def get_sound(self) -> parselmouth.Sound:
        return parselmouth.Sound(str(self.path))

    def get_audio_data(self) -> Tuple[np.ndarray, int]:
        sound = self.get_sound()
        samples = sound.values[0].astype(np.float32)
        sr = int(sound.sampling_frequency)
        return samples, sr


class WavBytesSource(AudioSource):
    """Decode an uploaded WAV without retaining its original filename."""

    def __init__(self, audio_bytes: Union[bytes, io.BytesIO], label: str = "wav_upload"):
        self.label = label
        if isinstance(audio_bytes, io.BytesIO):
            self.bytes_data = audio_bytes.getvalue()
        else:
            self.bytes_data = bytes(audio_bytes)

        if len(self.bytes_data) == 0:
            raise ValueError("WAV stream is empty (0 bytes received).")

    @property
    def source_name(self) -> str:
        return f"{type(self).__name__}({self.label})"

    def get_sound(self) -> parselmouth.Sound:
        # Decode the WAV container. Passing bytes to Sound directly can be
        # interpreted as a filename, and an upload name can contain identifiers.
        with sf.SoundFile(io.BytesIO(self.bytes_data)) as wav:
            if wav.format not in {"WAV", "WAVEX", "RF64"}:
                raise ValueError("Please provide a WAV recording.")
            return parselmouth.Sound(wav.read(always_2d=True).T, wav.samplerate)

    def get_audio_data(self) -> Tuple[np.ndarray, int]:
        sound = self.get_sound()
        samples = sound.values[0].astype(np.float32)
        sr = int(sound.sampling_frequency)
        return samples, sr


class BrowserMicSource(WavBytesSource):
    """A WAV returned by Streamlit browser capture."""

    def __init__(self, audio_bytes, label="browser_mic"):
        super().__init__(audio_bytes, label)


class UsbMicSource(AudioSource):
    """Hardware USB microphone source for edge kiosk deployment (Raspberry Pi 4).

    PENDING HARDWARE INTEGRATION:
    Physical deployment on Raspberry Pi with ALSA USB capture is scheduled for the
    next phase. When initialized or invoked without hardware drivers, this class
    raises a clear, informative NotImplementedError referencing docs/hardware_handoff.md.
    """

    def __init__(
        self,
        device_name: str = "hw:1,0",
        sample_rate: int = 44100,
        gain_db: float = 0.0,
        channels: int = 1,
        calibration_factor: float = 1.0,
    ):
        self.device_name = device_name
        self.sample_rate = sample_rate
        self.gain_db = gain_db
        self.channels = channels
        self.calibration_factor = calibration_factor

        # Sockets are fully defined; physical capture requires ALSA / sounddevice on Pi
        self._raise_pending_hardware()

    def _raise_pending_hardware(self):
        raise NotImplementedError(
            "PENDING HARDWARE: Physical USB microphone integration requires edge deployment "
            "on Raspberry Pi 4 with ALSA sound subsystem. See docs/hardware_handoff.md for "
            "hardware configuration, gain calibration, and driver bring-up instructions."
        )

    @property
    def source_name(self) -> str:
        return f"UsbMicSource({self.device_name}, {self.sample_rate}Hz)"

    def get_sound(self) -> parselmouth.Sound:
        self._raise_pending_hardware()

    def get_audio_data(self) -> Tuple[np.ndarray, int]:
        self._raise_pending_hardware()
