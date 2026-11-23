# NeuroVox Edge Hardware Handoff & Bring-Up Guide

**Project:** NeuroVox: Time-Aware Explainable ML for Parkinson's Disease  
**Target Milestone:** Edge Hardware Integration & In-Clinic Kiosk Deployment  
**Hardware Status:** PENDING PHYSICAL HARDWARE (Software architecture is 100% hardware-ready)  
**Date:** 2026-11-23  

---

## 1. Executive Summary & Architecture Overview

The software architecture of NeuroVox is completely decoupled from physical audio capture hardware via the `AudioSource` interface in `src/audio_source.py`.

```
                        ┌───────────────────────────────────────┐
                        │         AudioSource Interface         │
                        │  get_sound() -> parselmouth.Sound     │
                        │  get_audio_data() -> (samples, sr)    │
                        └───────────────────┬───────────────────┘
                                            │
         ┌──────────────────────────────────┼──────────────────────────────────┐
         │                                  │                                  │
┌────────┴────────┐                ┌────────┴────────┐                ┌────────┴────────┐
│   FileSource    │                │BrowserMicSource │                │  UsbMicSource   │
│  (WAV upload)   │                │(Streamlit audio)│                │ (ALSA Hardware) │
│   [READY NOW]   │                │   [READY NOW]   │                │[PENDING HARDWARE]
└─────────────────┘                └─────────────────┘                └────────┬────────┘
                                                                               │
                                                                 docs/hardware_handoff.md
```

All downstream layers—the **Acoustic Quality Screening Gate** (`src/features/quality.py`), **Praat Biomarker Extraction** (`src/features/audio.py`), and **ONNX Engine** (`artifacts/progression_model.onnx`)—consume audio strictly through this abstraction. Swapping to physical hardware requires zero modifications to feature extraction or inference pipelines.

---

## 2. Target Hardware Bill of Materials (BOM)

| Component | Specification | Purpose | Status |
| :--- | :--- | :--- | :--- |
| **SBC** | Raspberry Pi 4 Model B (4GB or 8GB RAM) | Local offline kiosk compute engine | Pending physical setup |
| **Operating System** | Raspberry Pi OS 64-bit (Debian Bookworm) | Linux execution environment | Pending physical setup |
| **Microphone** | Calibrated USB Condenser Cardioid Mic (e.g., Samson Go Mic, Blue Snowball, or Behringer C-1U) | Standardized sustained phonation capture | Pending physical setup |
| **Display** | 7-inch DSI / HDMI Touchscreen Display | Patient-facing kiosk interface | Pending physical setup |
| **Power Supply** | Official 5.1V / 3.0A USB-C Power Adapter | Stable power delivery preventing USB brownouts | Pending physical setup |
| **Enclosure** | Acoustic isolation shield + Tabletop stand | Reduces ambient clinic reverberation & noise | Pending physical setup |

---

## 3. Hardware Engineer Bring-Up Checklist (30-Day Deployment)

Follow these step-by-step instructions upon receiving physical hardware:

### Step 1: Verify USB Audio Hardware Detection
Connect the USB microphone to one of the blue USB 3.0 ports on the Raspberry Pi 4. Run:

```bash
# List all ALSA capture soundcards
arecord -l
```

**Expected output:**
```
**** List of CAPTURE Hardware Devices ****
card 1: Device [USB PnP Audio Device], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
  Subdevice #0: subdevice #0
```
Note the **card index** and **device index** (e.g., `card 1, device 0` corresponds to ALSA device string `plughw:1,0` or `hw:1,0`).

---

### Step 2: Validate 44.1 kHz, 16-Bit Mono Capture Pipeline
Record a 5-second test sustained vowel phonation `/a/` using ALSA command line:

```bash
arecord -D plughw:1,0 -f S16_LE -r 44100 -c 1 -d 5 /tmp/test_capture.wav
```

Inspect the recorded file properties:
```bash
file /tmp/test_capture.wav
# Expected: RIFF (little-endian) data, WAVE audio, Microsoft PCM, 16 bit, mono 44100 Hz
```

Run quality screening verification using NeuroVox CLI:
```bash
python scripts/record_session.py --source file --wav-path /tmp/test_capture.wav
```
Ensure the acoustic quality report shows `PASS` (Duration $\ge 3.0$s, SNR $> 15$ dB, clipping $< 0.1\%$).

---

### Step 3: Calibrate Hardware Microphone Gain
1. Launch `alsamixer` in the terminal:
   ```bash
   alsamixer -c 1
   ```
2. Adjust capture gain slider so that a sustained phonation `/a/` produced at a 15–20 cm mouth-to-microphone distance yields:
   - Peak waveform amplitude: **$0.50$ to $0.75$** (avoiding saturation $\ge 0.999$).
   - Digital clipping ratio: **$< 0.001$ ($0.1\%$)**.
   - Estimated acoustic SNR: **$\ge 25.0$ dB**.
3. Save mixer state permanently across reboots:
   ```bash
   sudo alsactl store
   ```

---

### Step 4: Configure `config.yaml`
Update the `hardware:` section in `/Volumes/YK's Space/Major_Project/config.yaml`:

```yaml
hardware:
  audio:
    sample_rate: 44100
    channels: 1
    bit_depth: 16
    device_name: "plughw:1,0"    # Update to your verified ALSA device identifier
    gain_db: 12.0                # Set calibrated hardware gain offset
    calibration_factor: 1.0      # Calibrated microphone sensitivity scalar
    format: "wav"
  edge:
    target_platform: "Raspberry Pi 4 (4GB)"
    target_os: "Raspberry Pi OS 64-bit (Debian Bookworm)"
    onnx_opset: 15
    max_inference_latency_ms: 100
    max_pipeline_latency_ms: 500
    max_model_memory_mb: 45.0
```

---

### Step 5: Implement Physical Capture in `src/audio_source.py`
In `src/audio_source.py`, replace the `_raise_pending_hardware()` stub inside `UsbMicSource` with ALSA / sounddevice stream capture:

```python
import sounddevice as sd
import scipy.io.wavfile as wavfile
import io

class UsbMicSource(AudioSource):
    def __init__(self, device_name="plughw:1,0", sample_rate=44100, gain_db=0.0):
        self.device_name = device_name
        self.sample_rate = sample_rate
        self.gain_db = gain_db

    def record(self, duration_sec: float = 4.0) -> parselmouth.Sound:
        # Record directly from sounddevice ALSA backend
        audio_data = sd.rec(
            int(duration_sec * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32"
        )
        sd.wait()
        # Apply calibrated digital gain
        if self.gain_db != 0.0:
            audio_data = audio_data * (10.0 ** (self.gain_db / 20.0))
        return parselmouth.Sound(audio_data.flatten(), sampling_frequency=self.sample_rate)
```

---

### Step 6: Execute Real Edge Benchmarks on the Raspberry Pi
On the Raspberry Pi 4, execute:

```bash
make test
python scripts/benchmark_edge.py
```

The script will automatically detect the ARM Cortex-A72 architecture and record:
- Single-sample ONNX inference latency (p50, p95, p99 over 10,000 iterations).
- End-to-end audio pipeline latency from capture to UPDRS estimation.
- Peak resident memory (RSS).
- Save results to `artifacts/edge_benchmark.json` and `artifacts/metrics.json`.

---

### Step 7: Update Documentation Status Rows
Once real measurements are collected on the Raspberry Pi 4:
1. Update `README.md` and `docs/model_card.md` status table rows:
   - Change `PENDING HARDWARE` to `MEASURED (Raspberry Pi 4)`.
   - Replace workstation latency figures with the measured ARM figures.
2. Verify that all claims match the newly generated `artifacts/edge_benchmark.json`.
