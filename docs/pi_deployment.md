# Raspberry Pi Deployment Status

**PENDING HARDWARE.** NeuroVox has not been installed or measured on a Raspberry Pi. The repository currently provides WAV and browser audio sources, a `UsbMicSource` stub that raises a clear `NotImplementedError`, config-driven quality gates, and a host-only benchmark. This page is a status pointer, not a claim of working Pi deployment.

| Hardware-dependent item | Status |
| --- | --- |
| Raspberry Pi OS installation and dependencies | **PENDING HARDWARE** |
| ALSA device discovery and udev naming | **PENDING HARDWARE** |
| USB microphone selection and gain calibration | **PENDING HARDWARE** |
| Physical `UsbMicSource` capture implementation | **PENDING HARDWARE** |
| Pi ONNX and full-app latency/RSS measurements | **PENDING HARDWARE** |
| Quality-gate and CUSUM recalibration on real recordings | **PENDING HARDWARE** |
| Touchscreen kiosk operation | **PENDING HARDWARE** |

Use [`hardware_handoff.md`](hardware_handoff.md) for the month checklist, commands, output capture requirements, and documentation update steps. Host results are in `artifacts/edge_benchmark.json` and must not be extrapolated to Pi hardware.
