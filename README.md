# ABSA-LLM: Stock Price Prediction Using Aspect-Based Sentiment Analysis, LLM Formulaic Alphas, and Transformer

- **Author:** Dang Dinh Thanh Dat (`22677551`)
- **Advisor:** PhD. Ho Dac Quan
- **Research Scope:** Refining financial news sentiment via 4-aspect sentence-level **ABSA–VADER**, generating AST-validated formulaic alphas with **`openai/gpt-oss-20b`**, and benchmarking an **Encoder–Decoder Transformer** against `LSTM`, `SVR (RBF)`, `Random Forest`, and `XGBoost` across 5 cross-sector equities (`AAPL`, `HSBC`, `PEP`, `TM`, `TCEHY`, `2016-05-01` to `2024-05-08`).

## Repository Structure

```text
.
├── config.yaml                          # Central experiment hyperparameters & paths
├── main.py                              # Unified CLI entry point (unit-test, gen-alphas, eval, plot)
├── demo_app.py                          # Interactive Streamlit web demo
├── requirements.txt                     # Python dependencies
├── .env.example                         # Environment variable template (GROQ_API_KEY, EODHD_API_TOKEN)
├── src/
│   ├── __init__.py
│   ├── absa_sentiment.py                # 4-aspect ABSA-VADER scoring & 9-sentence unit test
│   ├── alpha_llm.py                     # 11 technical indicators, AST-safe evaluator & Groq LLM alpha generator
│   ├── evaluate.py                      # 5-model controlled benchmark & Pearson IC computation
│   └── plotting.py                      # Relative error-reduction figure generation
├── data/
│   ├── prices/                          # Historical OHLCV CSVs (AAPL, HSBC, PEP, TM, TCEHY)
│   └── news/
│       ├── sentiment_features_baseline/ # Daily document-level Baseline VADER features
│       ├── sentiment_features_aspect/   # Daily 4-aspect ABSA-VADER features
│       └── sample_articles.json         # Real EODHD full-text sample articles for live demo
└── results/
    ├── alphas/                          # Cached 25 AST-validated LLM formulaic alphas (JSON)
    ├── shared_from_absa_benchmark.csv   # Full 5-ticker × 5-model × 2-arm test metrics
    ├── shared_from_absa_ic.csv          # Out-of-sample Pearson IC per alpha
    └── fig_*.png                        # Architecture & experimental figures
```

> **Note on Raw News Articles:** To keep the repository lightweight and compliant with GitHub file-size limits, full raw EODHD article archives (`~124 MB`, with `AAPL` alone exceeding `80 MB`) are excluded from Git. All processed daily sentiment series (`data/news/sentiment_features_*`) and representative real articles (`data/news/sample_articles.json`) are included so the entire pipeline and demo run out of the box. Full raw articles can be re-fetched via the EODHD Financial News API using your own `EODHD_API_TOKEN`.

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (only needed if regenerating alphas via --force)
cp .env.example .env
# Then edit .env and set GROQ_API_KEY
```

## Usage

### 1. Unified CLI (`main.py`)

```bash
# Run the 9-sentence VADER financial sentiment unit test
python main.py unit-test

# Inspect cached 25 LLM formulaic alphas (add --force to regenerate via Groq API)
python main.py gen-alphas

# Reproduce the full 5-ticker × 5-model controlled benchmark
python main.py eval

# Evaluate a subset of tickers without overwriting results CSVs
python main.py eval --tickers AAPL PEP --no-save

# Regenerate the relative error-reduction figure (results/fig_4_2_absa_improvement.png)
python main.py plot
```

### 2. Interactive Web Demo (`Streamlit`)

```bash
streamlit run demo_app.py
```

The web app provides four interactive tabs:
1. **Framework Overview** — architecture diagram, experimental protocol, and EODHD aspect coverage statistics.
2. **Live ABSA–VADER Demo** — sentence-by-sentence aspect decomposition comparing Baseline VADER vs. ABSA–VADER on real EODHD articles or custom financial news, plus the 9-sentence unit test.
3. **LLM Formulaic Alphas & IC** — inspection of all 25 AST-validated formulas and out-of-sample Pearson `|IC|` gains.
4. **Model Benchmark & Figures** — 5-model comparison tables and publication-ready plots.
