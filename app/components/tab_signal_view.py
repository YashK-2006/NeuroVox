"""Signal View Tab: High-resolution acoustic waveform, glottal pulse, and cycle perturbation explorer."""
from pathlib import Path
import tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.features.quality import check_audio_quality, QualityStatus
from src.features.signal_view import analyze_signal_view, get_zoom_window


def render_signal_view_tab():
    """Render the Signal View component in Streamlit."""
    st.markdown("### 🔬 Acoustic Signal View & Glottal Pulse Tracker")
    st.write(
        "Inspect high-resolution phonation waveforms, Praat glottal pulses (vocal fold closure instants), "
        "and cycle-by-cycle perturbation dynamics ($T_k$ and $A_k$) used to compute clinical Jitter and Shimmer."
    )

    # 1. Source selection
    c_src1, c_src2 = st.columns(2)
    with c_src1:
        st.markdown("**Option A: Microphone Recording**")
        rec_audio = st.audio_input("Record 3–5 seconds of sustained 'aaah'", key="sig_rec")
    with c_src2:
        st.markdown("**Option B: Upload .wav**")
        up_file = st.file_uploader("Upload .wav file", type=["wav"], key="sig_upload")

    sample_wav = Path("data/sample_audio.wav")
    load_demo = st.button("🎵 Load Demo Phonation (220 Hz Sample)", key="sig_demo_btn")

    active_bytes = None
    if rec_audio is not None:
        active_bytes = rec_audio.getvalue()
    elif up_file is not None:
        active_bytes = up_file.getvalue()
    elif load_demo and sample_wav.is_file():
        with open(sample_wav, "rb") as f:
            active_bytes = f.read()
    elif sample_wav.is_file() and "sig_active_bytes" in st.session_state:
        active_bytes = st.session_state["sig_active_bytes"]
    elif sample_wav.is_file():
        # Default load demo sample on initial visit
        with open(sample_wav, "rb") as f:
            active_bytes = f.read()

    if active_bytes:
        st.session_state["sig_active_bytes"] = active_bytes
        st.audio(active_bytes, format="audio/wav")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(active_bytes)
            temp_path = Path(f.name)

        try:
            # 2. Quality screening check
            quality_rep = check_audio_quality(temp_path)
            q_col1, q_col2, q_col3, q_col4 = st.columns(4)
            with q_col1:
                if quality_rep.status == QualityStatus.PASS:
                    st.success(f"Status: **{quality_rep.status.value}**")
                elif quality_rep.status == QualityStatus.WARN:
                    st.warning(f"Status: **{quality_rep.status.value}**")
                else:
                    st.error(f"Status: **{quality_rep.status.value}**")
            with q_col2:
                st.metric("Estimated SNR", f"{quality_rep.estimated_snr_db:.1f} dB")
            with q_col3:
                st.metric("Voiced Fraction", f"{quality_rep.voiced_fraction*100:.1f}%")
            with q_col4:
                st.metric("Duration", f"{quality_rep.duration_sec:.2f} s")

            if quality_rep.warnings:
                for w in quality_rep.warnings:
                    st.caption(f"⚠️ {w}")
            if quality_rep.rejection_reasons:
                for r in quality_rep.rejection_reasons:
                    st.error(f"❌ {r}")

            # 3. Analyze signal data
            with st.spinner("Analyzing glottal pulses and cycle perturbations..."):
                sig_data = analyze_signal_view(temp_path)

            st.markdown("---")

            # 4. Interactive Zoom Window Controls
            st.markdown("#### 🔍 Waveform & Zoom Glottal Pulse View")
            c_ctrl1, c_ctrl2 = st.columns([1, 1])
            with c_ctrl1:
                zoom_ms = st.slider(
                    "Zoom Window Width (ms)",
                    min_value=10.0,
                    max_value=200.0,
                    value=40.0,
                    step=5.0,
                    help="Default 40 ms captures ~8 pitch cycles for 200 Hz speech.",
                )
            with c_ctrl2:
                mid_t = sig_data.duration / 2.0
                center_sec = st.slider(
                    "Zoom Center Position (s)",
                    min_value=0.1,
                    max_value=max(0.2, sig_data.duration - 0.1),
                    value=mid_t,
                    step=0.05,
                )

            zoom_t, zoom_y, zoom_pulses = get_zoom_window(
                sig_data, center_time_sec=center_sec, window_ms=zoom_ms
            )

            # 5. Dual Waveform Plot: Full vs. Zoomed with Pulses
            fig_wave, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(11, 5.5))
            fig_wave.patch.set_facecolor("#0B132B")

            # Full waveform
            ax_full.set_facecolor("#1C2541")
            ax_full.plot(sig_data.times, sig_data.amplitudes, color="#5BC0BE", lw=0.7, alpha=0.85)
            # Highlight zoom window region
            half_win = (zoom_ms / 1000.0) / 2.0
            ax_full.axvspan(
                center_sec - half_win, center_sec + half_win, color="#F4D35E", alpha=0.3, label="Zoom Window"
            )
            ax_full.set_title(
                f"Full Phonation Waveform ({sig_data.duration:.2f} s, {sig_data.sampling_rate} Hz)",
                color="#FFFFFF",
                fontsize=11,
                fontweight="bold",
            )
            ax_full.set_xlabel("Time (s)", color="#A0AAB2", fontsize=9)
            ax_full.set_ylabel("Amplitude", color="#A0AAB2", fontsize=9)
            ax_full.tick_params(colors="#A0AAB2", labelsize=8)
            ax_full.grid(True, alpha=0.2, color="#5BC0BE")

            # Zoomed waveform with glottal pulse markers
            ax_zoom.set_facecolor("#1C2541")
            if len(zoom_t) > 0:
                ax_zoom.plot(zoom_t * 1000.0, zoom_y, color="#5BC0BE", lw=1.5, label="Waveform")
                for p in zoom_pulses:
                    ax_zoom.axvline(
                        p * 1000.0,
                        color="#E056FD",
                        linestyle="--",
                        lw=1.2,
                        alpha=0.9,
                        label="Glottal Pulse" if p == zoom_pulses[0] else "",
                    )
                ax_zoom.scatter(
                    zoom_pulses * 1000.0,
                    [0.0] * len(zoom_pulses),
                    color="#FF007F",
                    s=40,
                    zorder=5,
                    label="Pulse Epoch",
                )

            ax_zoom.set_title(
                f"Zoom View ({zoom_ms:.0f} ms around t={center_sec:.2f} s) — Glottal Pulses Overlaid",
                color="#FFFFFF",
                fontsize=11,
                fontweight="bold",
            )
            ax_zoom.set_xlabel("Time (ms)", color="#A0AAB2", fontsize=9)
            ax_zoom.set_ylabel("Amplitude", color="#A0AAB2", fontsize=9)
            ax_zoom.tick_params(colors="#A0AAB2", labelsize=8)
            ax_zoom.grid(True, alpha=0.2, color="#5BC0BE")
            handles, labels = ax_zoom.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax_zoom.legend(by_label.values(), by_label.keys(), loc="upper right", facecolor="#0B132B", edgecolor="#5BC0BE", labelcolor="#FFFFFF", fontsize=8)

            plt.tight_layout()
            st.pyplot(fig_wave)
            plt.close(fig_wave)

            # 6. Cycle-by-cycle perturbation plots
            st.markdown("---")
            st.markdown("#### 📈 Cycle-by-Cycle Dynamics: Period & Amplitude Perturbation")
            st.write(
                "Jitter measures cycle-to-cycle variation in duration ($T_k - T_{k-1}$), "
                "while Shimmer measures cycle-to-cycle variation in peak amplitude ($A_k - A_{k-1}$)."
            )

            if len(sig_data.cycle_periods_ms) > 1:
                fig_pert, (ax_p, ax_a) = plt.subplots(1, 2, figsize=(12, 4.2))
                fig_pert.patch.set_facecolor("#0B132B")

                # Period vs Cycle
                ax_p.set_facecolor("#1C2541")
                ax_p.plot(
                    sig_data.cycle_indices,
                    sig_data.cycle_periods_ms,
                    color="#00D2D3",
                    lw=1.0,
                    marker="o",
                    markersize=2,
                    alpha=0.85,
                )
                mean_p = np.mean(sig_data.cycle_periods_ms)
                ax_p.axhline(mean_p, color="#FF9F43", linestyle="--", lw=1.2, label=f"Mean: {mean_p:.2f} ms")
                ax_p.set_title("Cycle Period vs. Cycle Index ($T_k$)", color="#FFFFFF", fontsize=11, fontweight="bold")
                ax_p.set_xlabel("Cycle Index (k)", color="#A0AAB2", fontsize=9)
                ax_p.set_ylabel("Cycle Period (ms)", color="#A0AAB2", fontsize=9)
                ax_p.tick_params(colors="#A0AAB2", labelsize=8)
                ax_p.grid(True, alpha=0.2, color="#5BC0BE")
                ax_p.legend(facecolor="#0B132B", edgecolor="#FF9F43", labelcolor="#FFFFFF", fontsize=8)

                # Peak Amplitude vs Cycle
                ax_a.set_facecolor("#1C2541")
                ax_a.plot(
                    sig_data.cycle_indices,
                    sig_data.cycle_peak_amps,
                    color="#FF6B6B",
                    lw=1.0,
                    marker="o",
                    markersize=2,
                    alpha=0.85,
                )
                mean_a = np.mean(sig_data.cycle_peak_amps)
                ax_a.axhline(mean_a, color="#FEEAA1", linestyle="--", lw=1.2, label=f"Mean: {mean_a:.3f}")
                ax_a.set_title("Peak Amplitude vs. Cycle Index ($A_k$)", color="#FFFFFF", fontsize=11, fontweight="bold")
                ax_a.set_xlabel("Cycle Index (k)", color="#A0AAB2", fontsize=9)
                ax_a.set_ylabel("Peak |Amplitude|", color="#A0AAB2", fontsize=9)
                ax_a.tick_params(colors="#A0AAB2", labelsize=8)
                ax_a.grid(True, alpha=0.2, color="#5BC0BE")
                ax_a.legend(facecolor="#0B132B", edgecolor="#FEEAA1", labelcolor="#FFFFFF", fontsize=8)

                plt.tight_layout()
                st.pyplot(fig_pert)
                plt.close(fig_pert)

            # 7. Metrics Panel (Single source of truth via src.features.audio)
            st.markdown("---")
            st.markdown("#### 📋 Clinical Vocal Perturbation Metrics Panel")
            st.caption("Extracted via `src.features.audio` (single source of truth with 70 dB SPL normalization and trim).")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Fundamental Freq ($F_0$)", f"{sig_data.mean_f0:.1f} Hz")
                st.caption(f"Range: {sig_data.features_dict.get('MDVP:Flo(Hz)', 0):.1f}–{sig_data.features_dict.get('MDVP:Fhi(Hz)', 0):.1f} Hz")
            with m2:
                st.metric("Jitter (Local %)", f"{sig_data.jitter_local_pct:.3f}%")
                st.caption(f"Jitter Abs: {sig_data.features_dict.get('MDVP:Jitter(Abs)', 0)*1e6:.1f} µs | RAP: {sig_data.features_dict.get('MDVP:RAP', 0)*100:.3f}%")
            with m3:
                st.metric("Shimmer (Local)", f"{sig_data.shimmer_local:.4f}")
                st.caption(f"Shimmer dB: {sig_data.features_dict.get('MDVP:Shimmer(dB)', 0):.3f} dB | APQ3: {sig_data.features_dict.get('Shimmer:APQ3', 0):.4f}")
            with m4:
                st.metric("Harmonic-to-Noise (HNR)", f"{sig_data.hnr_db:.1f} dB")
                st.caption(f"NHR: {sig_data.features_dict.get('NHR', 0):.4f}")

        finally:
            if temp_path.exists():
                temp_path.unlink()
