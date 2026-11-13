"""Tab 3: Model Insights, Benchmarks, and Global SHAP Component."""
from pathlib import Path
import pandas as pd
import streamlit as st


def render_insights_tab(metrics_data: dict, figures_dir: Path):
    """Render Tab 3: Model Insights & Baseline Comparisons."""
    st.markdown("### 📊 Model Insights, Validation Schemes & Clinical Benchmarks")
    st.write(
        "Complete performance results across all mandatory clinical baselines and machine learning models, "
        "rigorously evaluated via 5-fold Subject-Wise GroupKFold cross-validation (zero patient leakage)."
    )

    # 1. Subject-Wise Benchmark Table
    st.markdown("#### Track A: Longitudinal Progression Benchmark (Nowcast motor_UPDRS)")
    cv_summary = metrics_data.get("subject_wise_cv", {})

    table_rows = []
    for model_name, stats in cv_summary.items():
        if model_name == "Quantile_Uncertainty":
            continue
        table_rows.append({
            "Model / Baseline": model_name.replace("_", " "),
            "MAE (Mean ± SD)": f"{stats.get('mae_mean', 0.0):.3f} ± {stats.get('mae_std', 0.0):.3f}",
            "RMSE (Mean ± SD)": f"{stats.get('rmse_mean', 0.0):.3f} ± {stats.get('rmse_std', 0.0):.3f}",
            "R² Score": f"{stats.get('r2_mean', 0.0):.3f}",
            "Spearman Rank (ρ)": f"{stats.get('spearman_rho_mean', 0.0):.3f}",
            "Bootstrap 95% CI (MAE)": f"[{stats.get('bootstrap_ci_95', {}).get('mae', [0,0])[0]:.2f}, {stats.get('bootstrap_ci_95', {}).get('mae', [0,0])[1]:.2f}]"
        })

    if table_rows:
        df_table = pd.DataFrame(table_rows)
        st.dataframe(df_table, use_container_width=True, hide_index=True)

    st.info(
        "💡 **Key Scientific Insight on Baselines:** The Persistence Baseline achieves near-perfect metrics (MAE 0.112, R² 0.991) "
        "because physical UPDRS was clinically administered only at months 0, 3, and 6, and intermediate daily targets were "
        "linearly interpolated. When predicting entirely unseen patients from voice alone without a clinical baseline calibration, "
        "models achieve an MAE of ~7.2 points."
    )

    st.markdown("---")

    # 2. Validation Scheme Diagram
    st.markdown("#### Cross-Validation Architecture")
    c_val1, c_val2 = st.columns(2)
    with c_val1:
        st.markdown("""
        **1. Subject-Wise GroupKFold (k=5)**
        * Grouping strictly by `subject#`.
        * Guarantees zero patient overlap between train and test splits.
        * Evaluates population generalizability to newly diagnosed patients.
        """)
    with c_val2:
        st.markdown(r"""
        **2. Temporal Forward-Chaining**
        * Train on study days $\le 90$ across 80% of subjects.
        * Test on future study days $> 90$ on the remaining 20% held-out subjects.
        * Evaluates simultaneous temporal forward projection and subject holdout.
        """)

    # 3. Global SHAP Visualizations
    st.markdown("---")
    st.markdown("#### Global Explainability & Feature Attributions")

    col_fig1, col_fig2 = st.columns(2)
    with col_fig1:
        beeswarm_img = figures_dir / "shap_summary_beeswarm.png"
        if beeswarm_img.is_file():
            st.image(str(beeswarm_img), caption="SHAP Global Beeswarm Summary (Feature Impact Direction)")
    with col_fig2:
        bar_img = figures_dir / "shap_bar_importance.png"
        if bar_img.is_file():
            st.image(str(bar_img), caption="Top 15 Features by Mean |SHAP| Attribution")

    col_fig3, col_fig4 = st.columns(2)
    with col_fig3:
        biomarker_img = figures_dir / "shap_biomarker_aggregation.png"
        if biomarker_img.is_file():
            st.image(str(biomarker_img), caption="SHAP Aggregated Across Temporal Slices by Base Biomarker")
    with col_fig4:
        pattern_img = figures_dir / "shap_temporal_pattern_aggregation.png"
        if pattern_img.is_file():
            st.image(str(pattern_img), caption="Attribution by Temporal Pattern Representation Type")
