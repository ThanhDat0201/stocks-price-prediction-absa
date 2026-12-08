"""
src/alpha_llm.py
================
Technical indicator computation (11 indicators), AST-validated safe formula
evaluator, and Groq LLM (openai/gpt-oss-20b) formulaic alpha generator.
"""
import ast
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

TICKERS = ["AAPL", "HSBC", "PEP", "TM", "TCEHY"]
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
TRAIN_RATIO = 0.70

TECH_COLS = [
    "SMA_5", "SMA_20", "EMA_10", "Momentum_3", "Momentum_10",
    "RSI_14", "MACD", "MACD_Signal", "BB_Upper", "BB_Lower", "OBV",
]


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 11 standard technical indicators from OHLCV history."""
    df = df.copy()
    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)

    df["SMA_5"] = close.rolling(5).mean()
    df["SMA_20"] = close.rolling(20).mean()
    df["EMA_10"] = close.ewm(span=10, adjust=False).mean()
    df["Momentum_3"] = close - close.shift(3)
    df["Momentum_10"] = close - close.shift(10)

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    std_20 = close.rolling(20).std()
    df["BB_Upper"] = df["SMA_20"] + 2.0 * std_20
    df["BB_Lower"] = df["SMA_20"] - 2.0 * std_20

    direction = np.sign(close.diff()).fillna(0.0)
    df["OBV"] = (direction * volume).cumsum()

    return df.dropna(subset=TECH_COLS + ["Close", "Open", "High", "Low", "Volume"]).reset_index(drop=True)


class UnsafeFormulaError(ValueError):
    """Raised when a formula contains disallowed or unsafe Python syntax."""


_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}

_CMPOPS = {
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
}


def _to_numeric(x):
    if isinstance(x, (pd.Series, np.ndarray)) and x.dtype == bool:
        return x.astype(np.float64)
    if isinstance(x, (bool, np.bool_)):
        return float(x)
    return x


def _eval_node(node, columns: dict):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, columns)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeFormulaError(f"Invalid constant: {node.value!r}")
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in columns:
            raise UnsafeFormulaError(f"Disallowed column: '{node.id}'")
        return columns[node.id]
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        left = _to_numeric(_eval_node(node.left, columns))
        right = _to_numeric(_eval_node(node.right, columns))
        if op_type is ast.Div:
            return left / (right + 1e-9)
        if op_type not in _BINOPS:
            raise UnsafeFormulaError(f"Disallowed operator: {op_type.__name__}")
        return _BINOPS[op_type](left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, columns)
        if isinstance(node.op, ast.USub):
            return -_to_numeric(operand)
        if isinstance(node.op, ast.UAdd):
            return _to_numeric(operand)
        if isinstance(node.op, ast.Not):
            return np.logical_not(operand)
        raise UnsafeFormulaError(f"Disallowed unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        vals = [_eval_node(v, columns) for v in node.values]
        res = vals[0]
        if isinstance(node.op, ast.And):
            for v in vals[1:]:
                res = res & v
            return res
        if isinstance(node.op, ast.Or):
            for v in vals[1:]:
                res = res | v
            return res
        raise UnsafeFormulaError("Disallowed boolean operator")
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, columns)
        result = None
        for op, comparator in zip(node.ops, node.comparators):
            op_type = type(op)
            if op_type not in _CMPOPS:
                raise UnsafeFormulaError(f"Disallowed comparison: {op_type.__name__}")
            right = _eval_node(comparator, columns)
            cmp_res = _CMPOPS[op_type](left, right)
            result = cmp_res if result is None else (result & cmp_res)
            left = right
        return result
    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test, columns)
        return np.where(cond, _eval_node(node.body, columns), _eval_node(node.orelse, columns))
    raise UnsafeFormulaError(f"Unsupported AST node: {type(node).__name__}")


def safe_eval_formula(formula: str, df: pd.DataFrame, allowed_columns) -> pd.Series:
    """Safely evaluate an LLM-generated alpha expression via Python AST."""
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as e:
        raise UnsafeFormulaError(f"SyntaxError: {e}") from e
    columns = {c: df[c].astype(float) for c in allowed_columns if c in df.columns}
    res = _eval_node(tree, columns)
    if not isinstance(res, pd.Series):
        res = pd.Series(res, index=df.index)
    return res.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)


PROMPT_TEMPLATE = """Task: Generating Predictive Alphas for {company}'s Stock Prices

Objective: Generate formulaic alpha signals to predict {company}'s stock prices using:
1. Stock features (Close, Open, High, Low, Volume),
2. Technical indicators (SMA_5, SMA_20, EMA_10, Momentum_3, Momentum_10, RSI_14, MACD, MACD_Signal, BB_Upper, BB_Lower, OBV),
3. Market news sentiment polarity for {company} ({sent_col}).

Sample input data (5 rows from training set with non-zero news sentiment, JSON):
{sample_json}

Columns you are ALLOWED to reference:
{columns_list}

Requirements:
1. Propose exactly 5 formulaic alphas combining {sent_col} additively with stock/technical features.
2. Each "formula" must be a SINGLE valid Python expression (arithmetic, comparisons, boolean logic, ternary X if COND else Y).
3. Respond with ONLY a raw JSON array of 5 objects: [{{"name": "alpha_1", "formula": "...", "rationale": "..."}}]
"""


def generate_alphas_for_ticker(ticker: str, force: bool = False) -> list:
    """Load cached alphas from results/alphas/ or query Groq API to generate new ones."""
    cache_path = BASE_DIR / "results" / "alphas" / f"{ticker}_alphas.json"
    if cache_path.exists() and not force:
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)["alphas"]

    from groq import Groq
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY in .env (see .env.example).")

    p_df = pd.read_csv(BASE_DIR / "data" / "prices" / f"{ticker}_price.csv")
    p_df["date"] = pd.to_datetime(p_df["date"]).dt.strftime("%Y-%m-%d")
    p_df = add_technical_indicators(p_df.sort_values("date").reset_index(drop=True))

    s_df = pd.read_csv(BASE_DIR / "data" / "news" / "sentiment_features_aspect" / f"{ticker}.csv")
    s_df["date"] = pd.to_datetime(s_df["date"]).dt.strftime("%Y-%m-%d")
    df = p_df.merge(s_df, on="date", how="left")
    sent_col = f"{ticker}_polarity"
    df[sent_col] = df[sent_col].fillna(0.0)
    allowed_cols = ["Open", "High", "Low", "Close", "Volume"] + TECH_COLS + [sent_col]

    train_df = df.iloc[: int(len(df) * TRAIN_RATIO)]
    with_news = train_df[train_df[sent_col] != 0]
    sample_df = (with_news if len(with_news) >= 5 else train_df)[allowed_cols].tail(5)

    prompt = PROMPT_TEMPLATE.format(
        company=ticker, sent_col=sent_col,
        sample_json=sample_df.to_json(), columns_list=", ".join(allowed_cols),
    )

    client = Groq(api_key=api_key)
    for attempt in range(1, 6):
        try:
            resp = client.chat.completions.create(messages=[{"role": "user", "content": prompt}], model=LLM_MODEL)
            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r"^```(json)?|```$", "", raw).strip()
            alphas = json.loads(raw[raw.find("[") : raw.rfind("]") + 1])
            if len(alphas) != 5:
                raise ValueError(f"Expected 5 alphas, got {len(alphas)}")
            for item in alphas:
                safe_eval_formula(item["formula"], df, allowed_cols)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"ticker": ticker, "model": LLM_MODEL, "alphas": alphas}, f, ensure_ascii=False, indent=2)
            return alphas
        except Exception as e:
            print(f"[{ticker}] Attempt {attempt} failed: {e}")
            time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to generate valid alphas for {ticker}")
