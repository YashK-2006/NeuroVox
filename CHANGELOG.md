# Changelog

## v2.2.0 - 2026-11-26

- Corrected Track A forecasting to predict `y(t+H) - y(t)` and recorded negative comparisons against zero-change and per-subject-trend baselines.
- Added real-clinic-visit-only Track A ablations and a per-subject real/interpolated UPDRS figure.
- Added nested subject-wise threshold selection and subject-level bootstrap confidence intervals for Track B.
- Added cross-dataset AUROC results before and after quantile harmonisation, with bootstrap intervals.
- Added file/browser audio-source interfaces and a WAV-only screening pipeline. USB microphone support remains PENDING HARDWARE.
- Added host-only edge benchmark tooling and a hardware handoff checklist.
- Corrected documentation to distinguish measured host results from PENDING HARDWARE work.

## v2.1.0

- Added subject-grouped cross-conformal uncertainty analysis and multi-horizon forecasting evaluation.
- Added temporal, personalized progression, robustness, and explainability analyses.

## v2.0.0

- Added the initial NeuroVox Streamlit application, progression and screening models, reproducible metrics, and test suite.
