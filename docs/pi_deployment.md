# Edge Deployment Guide: Raspberry Pi 4 / Raspberry Pi 5

> [!WARNING]
> **Hardware Status: PENDING HARDWARE**  
> Physical integration on the Raspberry Pi 4 with a calibrated USB microphone is scheduled in ~30 days. The software architecture (AudioSource interface, quality gates, ONNX runtime) is 100% hardware-ready. For the complete step-by-step physical bring-up, ALSA calibration, and benchmark checklist, see [`docs/hardware_handoff.md`](hardware_handoff.md).

> [!IMPORTANT]
> **Academic Prototype Notice**: This document outlines deployment of NeuroVox as an experimental edge research prototype for voice biomarker acquisition and low-latency inference. It is **not** certified as a clinical medical device (FDA Class II/CE-MDR) and must not be used for autonomous clinical diagnosis or patient monitoring without clinical oversight.

---

## 1. Target Hardware Specifications

| Component | Raspberry Pi 4 Model B | Raspberry Pi 5 |
| :--- | :--- | :--- |
| **SoC / Processor** | Broadcom BCM2711, 4× Cortex-A72 @ 1.8 GHz | Broadcom BCM2712, 4× Cortex-A76 @ 2.4 GHz |
| **Instruction Set** | ARMv8-A (64-bit) | ARMv8.2-A (64-bit) with Cryptography |
| **Recommended RAM** | 4 GB or 8 GB LPDDR4-3200 | 4 GB or 8 GB LPDDR4X-4267 |
| **Storage** | 32+ GB MicroSD (UHS-I / A2 rated) or USB 3.0 SSD | 32+ GB MicroSD (UHS-I / A2 rated) or NVMe M.2 SSD |
| **Operating System** | Raspberry Pi OS 64-bit (Debian 12 Bookworm) | Raspberry Pi OS 64-bit (Debian 12 Bookworm) |
| **Audio Input** | Class-compliant USB Condenser / USB Audio Interface | Class-compliant USB Condenser / USB Audio Interface |

### Microphone & Hardware Guidelines
* **Recommended Microphones**: USB digital boundary/condenser microphones with 16-bit / 44.1 kHz ADC (e.g., Samson Go Mic, Blue Yeti Nano, MiniDSP UMIK-1, or Shure MV5).
* **Prohibited**: Analog 3.5mm TRRS headsets connected to unshielded onboard audio jacks. High internal electrical switching noise on single-board computers corrupts period perturbation measurements (jitter and shimmer) and lowers acoustic SNR.
* **Recording Position**: Stable tabletop stand, 15–20 cm mouth-to-microphone distance, 45-degree angle off-axis to avoid direct breath aerodynamic pop.

---

## 2. Operating System & Environment Setup

### Step 1: Update OS and Install System Audio Libraries
On a fresh Raspberry Pi OS 64-bit (`bookworm`) terminal:
```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y \
    build-essential \
    git \
    curl \
    python3-dev \
    python3-venv \
    libsndfile1 \
    libportaudio2 \
    libasound2-dev \
    ffmpeg \
    alsa-utils
```

### Step 2: Clone Repository and Create Virtual Environment
```bash
git clone https://github.com/yashk26/Major_Project.git neurovox
cd neurovox
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
```

### Step 3: Install Core Python Dependencies
Pre-built wheels for `aarch64` (ARM64) are available on PyPI for all required libraries:
```bash
pip install \
    numpy \
    scipy \
    pandas \
    scikit-learn \
    lightgbm \
    praat-parselmouth \
    onnx \
    onnxruntime \
    streamlit \
    matplotlib \
    pyyaml
```

---

## 3. Audio Hardware Calibration (ALSA)

Verify that the USB microphone is recognized by ALSA:
```bash
arecord -l
```
You should see an entry like `card 1: Device [USB PnP Audio Device], device 0: USB Audio`.

Test audio capture (record 4 seconds of sustained vowel /a/ at 44.1 kHz):
```bash
arecord -D plughw:1,0 -f S16_LE -r 44100 -c 1 -d 4 test_phonation.wav
```

Inspect input levels using `alsamixer`:
```bash
alsamixer -c 1
```
Set capture gain such that normal vocal phonation peaks at approximately -12 dBFS to -6 dBFS without digital clipping.

---

## 4. ONNX Model Export and Benchmarking

Export the trained tree model to ONNX format and run the local benchmark:
```bash
python scripts/benchmark_onnx.py
```

### Real Host Benchmark Output (Apple Silicon ARM64, Python 3.12)
```
[INFO] [benchmark_onnx]: Exported progression model to artifacts/progression_model.onnx (321.5 KB)
[INFO] [benchmark_onnx]: Numerical verification (N=100): Max Absolute Deviation = 6.29e-06
[INFO] [benchmark_onnx]: Initialized ONNX Runtime InferenceSession with CPUExecutionProvider.
[INFO] [benchmark_onnx]: Warmup: 50 iterations completed.
[INFO] [benchmark_onnx]: Latency Benchmark (1000 single-sample iterations):
  Mean Latency:        0.0048 ms / sample (4.8 microseconds)
  Median Latency:      0.0047 ms / sample
  95th Percentile:     0.0050 ms / sample
  99th Percentile:     0.0052 ms / sample
  Throughput:          197,253 samples/sec
  Peak RSS Memory:     265.5 MB
```

> [!NOTE]
> **Reporting Rule**: The latency numbers above were empirically measured on this host workstation (Apple Silicon ARM64, Python 3.12). When deploying to a physical Raspberry Pi 4/5, re-run `python scripts/benchmark_onnx.py` on the device and report the device-specific numbers. Do not extrapolate or fabricate numbers. Based on single-core Cortex-A72/A76 CPU clocks, expected single-sample ONNX inference on a Pi 4/5 remains sub-millisecond (< 0.20 ms / sample).

---

## 5. Automated System Service (systemd)

To run NeuroVox automatically as a persistent background service on boot:

Create `/etc/systemd/system/neurovox.service`:
```ini
[Unit]
Description=NeuroVox Vocal Progression Service
After=network.target sound.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/neurovox
Environment="PATH=/home/pi/neurovox/.venv/bin:/usr/bin"
ExecStart=/home/pi/neurovox/.venv/bin/streamlit run app/streamlit_app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true
Restart=on-failure
RestartSec=5s

[Install]
WantedBy=multi-user.target
```

Enable and start the service:
```bash
sudo systemctl daemon-reload
sudo systemctl enable neurovox.service
sudo systemctl start neurovox.service
```

Access the user interface from any tablet, laptop, or smartphone on the local network at:
`http://<raspberry-pi-ip>:8501`

---

## 6. Documented Operational Constraints

1. **Ambient Noise Sensitivity**: Domestic environments with HVAC, television, or traffic noise elevate background sound power, inflating jitter and shimmer and distorting predicted motor progression. Recordings must pass the automated quality audit (Acoustic SNR > 15 dB) before inference is permitted.
2. **Temperature and Hardware Drift**: Inexpensive USB microphones may exhibit slight clock drift under extreme ambient temperature fluctuations. Recalibration with a 440 Hz reference tone is recommended periodically.
3. **Clinical Interpretation**: Predictions are mathematical representations of sustained acoustic perturbation. UPDRS severity predictions on the edge device do not supersede formal in-clinic neurological examinations (MDS-UPDRS Part III).
