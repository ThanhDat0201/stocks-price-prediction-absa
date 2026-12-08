"""
demo_app.py
===========
Interactive Streamlit web demo for:
"Stock Price Prediction Using LLMs and Transformer (ABSA-VADER)"

Run:
    streamlit run demo_app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.absa_sentiment import analyze_article_absa, run_vader_unit_test

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RES_DIR = BASE_DIR / "results"

st.set_page_config(
    page_title="ABSA-LLM: Stock Price Prediction Demo",
    page_icon="📈",
    layout="wide",
)

# Header
st.markdown(
    """
    <div style="background:#0018A8;padding:18px 24px;border-radius:10px;color:white;margin-bottom:18px;">
        <h2 style="margin:0;color:white;">📈 Stock Price Prediction Using LLMs &amp; Transformer (ABSA–VADER)</h2>
        <p style="margin:6px 0 0 0;opacity:0.92;">
            4-Aspect Sentiment Refinement (<b>ABSA–VADER</b>) · Formulaic Alpha Generation (<b>openai/gpt-oss-20b</b>) · <b>Encoder–Decoder Transformer</b>
            <br/>Author: <b>Dang Dinh Thanh Dat (22677551)</b> — Advisor: <b>PhD. Ho Dac Quan</b> — Industrial University of Ho Chi Minh City (IUH)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Framework Overview",
    "2. Live ABSA–VADER Demo",
    "3. LLM Formulaic Alphas & IC",
    "4. Model Benchmark & Figures",
])

# ==============================================================================
# TAB 1: FRAMEWORK OVERVIEW & DATA COVERAGE
# ==============================================================================
with tab1:
    c1, c2 = st.columns([1.05, 1.35])
    with c1:
        fw_img = RES_DIR / "fig_absa_vader_framework.png"
        if fw_img.exists():
            st.image(
                str(fw_img),
                caption="End-to-End Architecture: ABSA–VADER + LLM Formulaic Alphas + Encoder–Decoder Transformer",
                use_container_width=True,
            )
    with c2:
        st.subheader("Research Contributions & Experimental Protocol")
        st.markdown(
            """
            - **Dataset:** 5 cross-sector equities (`AAPL`, `HSBC`, `PEP`, `TM`, `TCEHY`), **2016-05-01 to 2024-05-08** (`1,999` aligned trading days/ticker, chronological `70/30` split, `MinMaxScaler` fit on train only, sliding window `L = 5`, `seed = 42`).
            - **Core Refinement (`ABSA–VADER`):** Splits each news article into sentences and classifies them into **4 corporate aspects** (*Financial 0.40, Product 0.35, Legal 0.15, Operations 0.10*; off-topic boilerplate mapped to `general`), reducing polarity cancellation in document-level VADER.
            - **Controlled Isolation:** Fixes a **shared set of 25 AST-validated formulaic alphas** (5 per ticker from `openai/gpt-oss-20b`) across both `Baseline_VADER` and `ABSA_VADER` arms to strictly isolate the effect of sentiment refinement.
            """
        )
        st.markdown("**Observed 4-Aspect Coverage Across EODHD Full-Text Financial Articles:**")
        cov_df = pd.DataFrame([
            {"Ticker": "AAPL", "News Days": "1,384 (68.75%)", "≥1 Aspect Coverage": "81.8%", "Financial": "55.3%", "Product": "68.9%", "Legal": "52.0%", "Operations": "41.0%"},
            {"Ticker": "HSBC", "News Days": "1,012 (50.27%)", "≥1 Aspect Coverage": "96.9%", "Financial": "68.7%", "Product": "68.3%", "Legal": "92.3%", "Operations": "52.5%"},
            {"Ticker": "PEP",  "News Days": "1,098 (54.55%)", "≥1 Aspect Coverage": "94.0%", "Financial": "89.7%", "Product": "76.7%", "Legal": "55.5%", "Operations": "48.7%"},
            {"Ticker": "TM",   "News Days": "1,142 (56.73%)", "≥1 Aspect Coverage": "94.2%", "Financial": "64.6%", "Product": "87.9%", "Legal": "57.1%", "Operations": "66.7%"},
            {"Ticker": "TCEHY","News Days": "587 (29.16%)",   "≥1 Aspect Coverage": "90.4%", "Financial": "63.2%", "Product": "77.1%", "Legal": "74.1%", "Operations": "45.9%"},
        ])
        st.dataframe(cov_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: LIVE ABSA-VADER SENTIMENT DEMO & UNIT TEST
# ==============================================================================
with tab2:
    st.subheader("Interactive Sentiment Comparison: Baseline VADER vs. ABSA–VADER")
    samples = []
    sample_file = DATA_DIR / "news" / "sample_articles.json"
    if sample_file.exists():
        samples = json.loads(sample_file.read_text(encoding="utf-8"))

    preset_options = ["— Custom English Financial Text —"] + [
        f"[{s['ticker']} | {s['date']}] {s['title']}" for s in samples
    ]
    choice = st.selectbox("Select a real EODHD sample article or enter custom text:", preset_options, index=1 if samples else 0)

    default_text = (
        "Apple reported record quarterly revenue and strong profit growth beating analyst expectations. "
        "However, the company faces an antitrust investigation and potential regulatory fine in Europe. "
        "Before you buy stock, subscribe to our newsletter for monster returns."
    )
    if choice != preset_options[0]:
        idx_sel = preset_options.index(choice) - 1
        default_text = samples[idx_sel]["content"]

    input_text = st.text_area("Financial News Article (English):", value=default_text, height=190)

    if st.button("Analyze Sentiment (Run Baseline VADER & ABSA–VADER)", type="primary"):
        res = analyze_article_absa(input_text)
        m1, m2, m3 = st.columns(3)
        m1.metric("Baseline VADER (Document-Level)", f"{res['baseline_vader']:+.4f}")
        m2.metric("ABSA–VADER (4-Aspect Weighted)", f"{res['absa_vader']:+.4f}", delta=f"{res['absa_vader'] - res['baseline_vader']:+.4f}")
        m3.metric("Sentences Analyzed", f"{len(res['sentences'])}")

        if res["aspect_means"]:
            st.markdown("**Detected Aspect-Level Polarity Breakdown:**")
            asp_rows = [
                {
                    "Aspect": k.capitalize(),
                    "Weight (w_a)": v["weight"],
                    "Matched Sentences": v["count"],
                    "Mean VADER Score": f"{v['mean']:+.4f}",
                }
                for k, v in res["aspect_means"].items()
            ]
            st.dataframe(pd.DataFrame(asp_rows), use_container_width=True, hide_index=True)

        st.markdown("**Sentence-Level Decomposition:**")
        sent_df = pd.DataFrame(res["sentences"])
        sent_df.columns = ["Sentence", "Assigned Aspect", "VADER Compound"]
        st.dataframe(sent_df, use_container_width=True, hide_index=True)

    st.divider()
    with st.expander("Run VADER 9-Sentence Financial Unit Sanity Check"):
        test_rows, acc = run_vader_unit_test()
        passed = sum(r["Match"] == "Pass" for r in test_rows)
        st.info(
            f"Unit-test accuracy: **{acc:.1f}%** ({passed}/{len(test_rows)}). "
            "Highlights general-domain lexicon limitations on domain-specific terms such as 'Securities' (+0.2960) and 'higher margin' (0.0000)."
        )
        st.dataframe(pd.DataFrame(test_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: LLM FORMULAIC ALPHAS & INFORMATION COEFFICIENT (IC)
# ==============================================================================
with tab3:
    st.subheader("Shared 25 LLM-Generated Formulaic Alphas (openai/gpt-oss-20b) & IC Evaluation")
    sel_ticker = st.selectbox("Select ticker to inspect its 5 alpha formulas:", ["PEP", "AAPL", "HSBC", "TM", "TCEHY"])

    alpha_path = RES_DIR / "alphas" / f"{sel_ticker}_alphas.json"
    if alpha_path.exists():
        adata = json.loads(alpha_path.read_text(encoding="utf-8"))
        st.caption(f"LLM Model: `{adata.get('model', 'openai/gpt-oss-20b')}` — All expressions passed Python AST safety validation.")
        adf = pd.DataFrame(adata["alphas"])
        adf.columns = ["Alpha Name", "Formula Expression (Python AST)", "Financial Rationale"]
        st.dataframe(adf, use_container_width=True, hide_index=True)

    st.markdown("**Out-of-Sample Mean Absolute Pearson |IC| Comparison (Shared 25 Formulas):**")
    ic_df = pd.read_csv(RES_DIR / "shared_from_absa_ic.csv")
    ic_df["abs_ic"] = ic_df["Test_Pearson_IC"].abs()
    piv_ic = ic_df.groupby(["Sentiment", "Ticker"])["abs_ic"].mean().unstack()[["AAPL", "HSBC", "PEP", "TM", "TCEHY"]]
    piv_ic["Mean"] = piv_ic.mean(axis=1)
    piv_ic = piv_ic.loc[["Baseline_VADER", "ABSA_VADER"]].round(4)
    st.dataframe(piv_ic, use_container_width=True)
    st.success(
        "ABSA–VADER increases overall mean |IC| from **0.0311** to **0.0349** (**+12.2%**), "
        "with strong gains on TCEHY (+33.4%), PEP (+24.2%), and AAPL (+8.6%)."
    )

# ==============================================================================
# TAB 4: BENCHMARK RESULTS & FIGURES
# ==============================================================================
with tab4:
    st.subheader("Controlled Benchmark Results Across 5 Tickers & 5 Models (RQ1 – RQ3)")
    bdf = pd.read_csv(RES_DIR / "shared_from_absa_benchmark.csv")

    tf_absa = bdf[(bdf["Model"] == "Transformer") & (bdf["Sentiment"] == "ABSA_VADER")]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Transformer Mean MSE (ABSA)", f"{tf_absa['MSE'].mean():.6f}", delta="-8.74%", delta_color="inverse")
    k2.metric("Transformer Mean MAE (ABSA)", f"{tf_absa['MAE'].mean():.6f}", delta="-3.51%", delta_color="inverse")
    k3.metric("Transformer Mean RMSE (ABSA)", f"{tf_absa['RMSE'].mean():.6f}", delta="-3.72%", delta_color="inverse")
    k4.metric("Transformer Mean MAPE (ABSA)", f"{tf_absa['MAPE(%)'].mean():.4f}%", delta="-3.28%", delta_color="inverse")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Test MSE Across 5 Models under ABSA–VADER (RQ1):**")
        piv_m = bdf[bdf["Sentiment"] == "ABSA_VADER"].pivot(index="Model", columns="Ticker", values="MSE")[["AAPL", "HSBC", "PEP", "TM", "TCEHY"]]
        piv_m["Mean"] = piv_m.mean(axis=1)
        piv_m = piv_m.loc[["Transformer", "LSTM", "Random Forest", "XGBoost", "SVR"]].round(6)
        st.dataframe(piv_m, use_container_width=True)

    with col_r:
        st.markdown("**Relative Error Change (%) — ABSA–VADER vs. Baseline VADER (RQ3):**")
        grp = bdf.groupby(["Model", "Sentiment"])[["MSE", "MAE", "RMSE", "MAPE(%)"]].mean()
        delta_rows = []
        for m in ["Transformer", "LSTM", "XGBoost", "SVR", "Random Forest"]:
            row = {"Model": m}
            for met in ["MSE", "MAE", "RMSE", "MAPE(%)"]:
                bv, av = grp.loc[(m, "Baseline_VADER"), met], grp.loc[(m, "ABSA_VADER"), met]
                row[f"Δ {met}"] = f"{(av - bv) / bv * 100:+.2f}%"
            delta_rows.append(row)
        st.dataframe(pd.DataFrame(delta_rows), use_container_width=True, hide_index=True)

    st.divider()
    img_c1, img_c2 = st.columns(2)
    with img_c1:
        f41 = RES_DIR / "fig_4_1_HSBC_models.png"
        if f41.exists():
            st.image(str(f41), caption="Figure 4.1: Actual vs. Predicted Prices Across 5 Models (HSBC)", use_container_width=True)
    with img_c2:
        f42 = RES_DIR / "fig_4_2_absa_improvement.png"
        if f42.exists():
            st.image(str(f42), caption="Figure 4.2: Relative Error Change (%) of ABSA–VADER vs. Baseline VADER", use_container_width=True)
