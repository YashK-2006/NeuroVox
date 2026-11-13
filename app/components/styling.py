"""Styling, typography, and visual components for NeuroVox Streamlit App."""
import streamlit as st


def apply_custom_css():
    """Inject custom CSS for teal theme, fonts, stat cards, and disclaimers."""
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        h1, h2, h3, h4 {
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 700;
        }

        .hero {
            background: linear-gradient(135deg, #0F3D3E 0%, #1C6E63 100%);
            padding: 2.2rem 2.5rem;
            border-radius: 18px;
            color: white;
            margin-bottom: 1.6rem;
            box-shadow: 0 4px 14px rgba(15, 61, 62, 0.15);
        }
        .hero h1 { color: #FFFFFF !important; margin: 0; font-size: 2.2rem; }
        .hero p { color: #CFEDE7; margin-top: 0.4rem; font-size: 1.05rem; }

        .badge {
            display: inline-block;
            background: rgba(255,255,255,0.15);
            border: 1px solid rgba(255,255,255,0.3);
            border-radius: 999px;
            padding: 4px 14px;
            font-size: 0.80rem;
            margin-right: 8px;
            margin-bottom: 8px;
        }

        .stat-card {
            background: white;
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            border: 1px solid #E2E8F0;
            text-align: center;
            box-shadow: 0 2px 6px rgba(0,0,0,0.03);
            min-height: 105px;
        }
        .stat-num {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.7rem;
            font-weight: 700;
            color: #0F3D3E;
        }
        .stat-label {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 4px;
        }

        .result-healthy {
            background: #132E22;
            border-left: 6px solid #2FA85A;
            padding: 1.2rem 1.5rem;
            border-radius: 12px;
            color: #D4F5E0 !important;
        }
        .result-healthy b { color: #7FE8A8 !important; }

        .result-pd {
            background: #3B1216;
            border-left: 6px solid #E74C3C;
            padding: 1.2rem 1.5rem;
            border-radius: 12px;
            color: #FFD9D6 !important;
        }
        .result-pd b { color: #FF8A80 !important; }

        .disclaimer-box {
            background: #FFFBEB;
            border: 1px solid #FCD34D;
            border-radius: 10px;
            padding: 0.9rem 1.2rem;
            font-size: 0.86rem;
            color: #78350F;
            margin-top: 1rem;
        }
        
        .metric-table-container {
            background: white;
            border-radius: 12px;
            padding: 1.2rem;
            border: 1px solid #E2E8F0;
        }
    </style>
    """, unsafe_allow_html=True)


def render_hero_banner():
    """Render the teal hero banner."""
    st.markdown("""
    <div class="hero">
        <span class="badge">🎓 Academic Research Prototype</span>
        <span class="badge">Track A: UPDRS Progression</span>
        <span class="badge">Track B: Parselmouth Screening</span>
        <span class="badge">SHAP Explainable</span>
        <h1>🧠 NeuroVox</h1>
        <p>Time-Aware Explainable Machine Learning for Predicting Motor Progression & Vocal Screening in Parkinson's Disease</p>
    </div>
    """, unsafe_allow_html=True)


def render_stat_cards(metrics_data: dict):
    """Render real statistics dynamically loaded from metrics.json."""
    c1, c2, c3, c4 = st.columns(4)

    # Progression model Nowcast MAE
    prog_stats = metrics_data.get("subject_wise_cv", {}).get("LightGBM", {})
    prog_mae = prog_stats.get("mae_mean", 7.22)
    
    # Personalised Progression MAE (deviation from baseline)
    pers_stats = metrics_data.get("personalised_progression", {}).get("benchmark", {}).get("LightGBM", {})
    pers_mae = pers_stats.get("mae", 2.81)

    # Conformal Coverage (Subject-Grouped, nominal 90%)
    conformal_data = metrics_data.get("subject_grouped_conformal_prediction", {})
    if conformal_data and "overall_empirical_coverage" in conformal_data:
        coverage = conformal_data["overall_empirical_coverage"]
        coverage_label = "Conformal Coverage (90% CI)"
    else:
        coverage = metrics_data.get("uncertainty", {}).get("empirical_coverage", 0.443)
        coverage_label = "Uncertainty Coverage (90% CI)"
    
    # Screening balanced acc
    scr_acc = metrics_data.get("track_b_screening", {}).get("metrics_at_optimal_threshold", {}).get("balanced_accuracy", 0.561)

    cards = [
        (f"{prog_mae:.2f}", "Nowcast MAE (motor_UPDRS)"),
        (f"{pers_mae:.2f}", "Personalised MAE (Δ from Base)"),
        (f"{coverage*100:.1f}%", coverage_label),
        (f"{scr_acc*100:.1f}%", "Screening Bal. Accuracy (CV)"),
    ]

    for col, (num, label) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-num">{num}</div>
                <div class="stat-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)
    st.write("")

