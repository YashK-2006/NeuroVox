# NeuroVox Hardware Month Handoff

**Status: PENDING HARDWARE.** This repository contains WAV and browser audio sources plus a USB source stub. No Raspberry Pi, microphone, ALSA capture, gain, kiosk, or real-recording measurements have been completed. The code does not claim otherwise.

## 1. Bring-up checklist

### A. Raspberry Pi OS and dependencies

Install Raspberry Pi OS 64-bit on the Pi, enable SSH if needed, then update packages:

```bash
sudo apt update
sudo apt full-upgrade -y
sudo apt install -y git python3 python3-venv python3-pip python3-dev build-essential \
  libsndfile1 libportaudio2 ffmpeg libatlas-base-dev alsa-utils
git clone https://github.com/YashK-2006/NeuroVox.git
cd NeuroVox
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install onnx onnxruntime skl2onnx onnxmltools
```

Save `uname -a`, `/etc/os-release`, `python --version`, `pip freeze`, and the install log under `hardware_runs/<date>/`.

### B. ALSA device and stable naming

Connect candidate USB microphones and list capture devices:

```bash
arecord -l
arecord -L
cat /proc/asound/cards
```

Record the microphone make/model, USB vendor/product IDs, card/device number, and supported formats. To inspect stable udev attributes:

```bash
lsusb
udevadm info --query=all --name=/dev/snd/pcmC1D0c
```

If card numbering changes across reboots, create and test a udev rule using the observed vendor/product IDs; do not copy example IDs. Save the rule, `udevadm` output, and before/after `arecord -l` output. Confirm group permissions for `/dev/snd` without running the app as root.

### C. Microphone selection and gain calibration

Compare at least two available microphones with the same speaker, room, mouth distance, and spoken task. Record at the configured format and duration:

```bash
arecord -D plughw:1,0 -f S16_LE -r 44100 -c 1 -d 5 hardware_runs/<date>/mic_a_01.wav
file hardware_runs/<date>/mic_a_01.wav
alsamixer -c 1
```

Replace `plughw:1,0` and `-c 1` with values observed on the device. Save raw recordings before any gain changes, mixer settings, peak/clipping/SNR/voiced-fraction reports, and the selected microphone rationale. Record multiple quiet-room and realistic-room samples from more than one speaker with consent. **Gain targets are not specified as measured values; calibrate them from these recordings.**

Update `hardware.audio` in `config.yaml` only after documenting the observed sample rate, channels, device, gain, calibration factor, and duration. Keep the original configuration in the run folder.

### D. Enable and test physical `UsbMicSource`

Complete `UsbMicSource` in `src/audio_source.py` using the tested ALSA/device API and settings. Preserve the `AudioSource` contract. Run the existing suite and verify that USB and WAV sources pass through the same `run_screening_pipeline`:

```bash
make test
python scripts/record_session.py --source usb --patient-id 1 --db-path hardware_runs/<date>/sessions.db
```

Save command output, config, logs, quality reports, and the database. Until this implementation and real device test are done, the result must remain **PENDING HARDWARE**.

### E. Measure the Pi

Run on the Pi after models and dependencies are installed:

```bash
python scripts/benchmark_edge.py
```

Save `artifacts/edge_benchmark.json`, `artifacts/metrics.json`, `uname -a`, `/etc/os-release`, Python version, dependency list, and CPU temperature/load. Repeat after a reboot and record thermal conditions. The script measures model-only ONNX latency, WAV screening latency, ONNX process peak RSS, and the Streamlit AppTest session peak RSS (the UI executes and loads models in an isolated process); it does not benchmark USB capture unless explicitly extended.

### F. Recalibrate quality gate and CUSUM on real recordings

Use the saved recordings and quality reports to assess current `quality_gates` values for SNR, voiced fraction, duration, and clipping. Do not optimize against model scores. Document acceptance/rejection counts and false rejections by recording condition before updating thresholds. Validate `src/features/cusum.py` thresholds on longitudinal real-microphone sessions with repeated visits; synthetic data is not sufficient. Save a threshold report, input manifest, and updated config with the run.

### G. Kiosk mode

Only after device capture and privacy/storage behavior are validated, configure a dedicated non-root OS user and kiosk session. Test startup, shutdown, network-off operation, display touch input, patient/session storage, recovery after power loss, and data deletion. Save service/unit files, screen captures, logs, and a checklist signed by the tester. Touchscreen kiosk operation remains **PENDING HARDWARE** until then.

## 2. Update documentation after measurements

After each measurement, update the artifact first and copy values only from that artifact:

1. `artifacts/edge_benchmark.json` and `artifacts/metrics.json`: platform, iteration counts, latency percentiles, RSS, and hardware status.
2. README edge status table: change individual rows from **PENDING HARDWARE** only when the corresponding Pi test has passed; retain host numbers as host numbers.
3. `docs/model_card.md` and `guide.md`: update measured latency/RSS and platform from the JSON artifact.
4. `docs/hardware_handoff.md`: record the actual tested OS, microphone, ALSA device, quality thresholds, and test outputs; preserve this checklist.
5. `config.yaml`: change placeholder defaults only with a calibration record; keep seed `42` and subject-wise CV unchanged.

Do not infer Pi latency or memory from macOS measurements. Do not describe source harmonisation, simulated microphone distortions, or workstation benchmarks as physical hardware mitigation.
