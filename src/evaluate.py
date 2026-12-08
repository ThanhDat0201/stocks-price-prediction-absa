"""
src/evaluate.py
===============
Controlled benchmark over the shared 25 LLM-generated alpha formulas:
- Sentiment arms: Baseline_VADER vs. ABSA_VADER
- Predictors: TransformerEncDec, LSTM, SVR (RBF), Random Forest, XGBoost
- Metrics: Pearson IC, MSE, MAE, RMSE, MAPE (%)
"""
import json
import math
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

from src.alpha_llm import BASE_DIR, TECH_COLS, TICKERS, TRAIN_RATIO, add_technical_indicators, safe_eval_formula

ARMS = ["Baseline_VADER", "ABSA_VADER"]
WINDOW = 5
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TransformerEncDec(nn.Module):
    def __init__(self, enc_in=5, dec_in=1, d_model=64, nhead=4, num_enc_layers=2, num_dec_layers=1):
        super().__init__()
        self.enc_conv = nn.Conv1d(enc_in, d_model, kernel_size=1)
        self.dec_conv = nn.Conv1d(dec_in, d_model, kernel_size=1)
        self.pos_enc = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers)
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128, activation="gelu", batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_dec_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, enc_x, dec_x):
        e = self.pos_enc(self.enc_conv(enc_x.transpose(1, 2)).transpose(1, 2))
        memory = self.encoder(e)
        d = self.pos_enc(self.dec_conv(dec_x.transpose(1, 2)).transpose(1, 2))
        out = self.decoder(d, memory)
        return self.head(out[:, -1, :])


class LSTMRegressor(nn.Module):
    def __init__(self, input_dim=6, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100.0)
    return {"MSE": round(mse, 6), "MAE": round(mae, 6), "RMSE": round(rmse, 6), "MAPE(%)": round(mape, 4)}


def evaluate_all_models(df: pd.DataFrame, alpha_cols: list, seed: int = SEED) -> list:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_enc_raw = df[alpha_cols].values
    X_dec_raw = df[["Close"]].values
    y_raw = df["Close"].values

    n_train = int(len(df) * TRAIN_RATIO)
    sc_e = MinMaxScaler().fit(X_enc_raw[:n_train])
    sc_d = MinMaxScaler().fit(X_dec_raw[:n_train])
    sc_y = MinMaxScaler().fit(y_raw[:n_train].reshape(-1, 1))

    Xe, Xd, ys = sc_e.transform(X_enc_raw), sc_d.transform(X_dec_raw), sc_y.transform(y_raw.reshape(-1, 1)).flatten()

    enc_s, dec_s, tgs = [], [], []
    for i in range(len(df) - WINDOW):
        enc_s.append(Xe[i : i + WINDOW])
        dec_s.append(Xd[i : i + WINDOW])
        tgs.append(ys[i + WINDOW])

    enc_s, dec_s, tgs = np.array(enc_s, np.float32), np.array(dec_s, np.float32), np.array(tgs, np.float32)
    tr_end = n_train - WINDOW
    tr_e, te_e = enc_s[:tr_end], enc_s[tr_end:]
    tr_d, te_d = dec_s[:tr_end], dec_s[tr_end:]
    tr_y, te_y = tgs[:tr_end], tgs[tr_end:]

    crit = nn.MSELoss()
    results = []

    # 1. Transformer
    torch.manual_seed(seed)
    tf = TransformerEncDec(enc_in=len(alpha_cols)).to(DEVICE)
    opt = torch.optim.Adam(tf.parameters(), lr=0.001)
    ldr = DataLoader(TensorDataset(torch.tensor(tr_e), torch.tensor(tr_d), torch.tensor(tr_y).unsqueeze(1)), batch_size=64, shuffle=True)
    for _ in range(12):
        tf.train()
        for be, bd, by in ldr:
            opt.zero_grad()
            loss = crit(tf(be.to(DEVICE), bd.to(DEVICE)), by.to(DEVICE))
            loss.backward()
            opt.step()
    tf.eval()
    with torch.no_grad():
        pred_tf = tf(torch.tensor(te_e).to(DEVICE), torch.tensor(te_d).to(DEVICE)).cpu().numpy().flatten()
    results.append(("Transformer", compute_metrics(te_y, pred_tf)))

    # 2. LSTM
    tr_seq = np.concatenate([tr_e, tr_d], axis=-1)
    te_seq = np.concatenate([te_e, te_d], axis=-1)
    torch.manual_seed(seed)
    lstm = LSTMRegressor(input_dim=tr_seq.shape[-1]).to(DEVICE)
    opt_l = torch.optim.Adam(lstm.parameters(), lr=0.001)
    ldr_l = DataLoader(TensorDataset(torch.tensor(tr_seq), torch.tensor(tr_y).unsqueeze(1)), batch_size=64, shuffle=True)
    for _ in range(12):
        lstm.train()
        for bx, by in ldr_l:
            opt_l.zero_grad()
            loss = crit(lstm(bx.to(DEVICE)), by.to(DEVICE))
            loss.backward()
            opt_l.step()
    lstm.eval()
    with torch.no_grad():
        pred_l = lstm(torch.tensor(te_seq).to(DEVICE)).cpu().numpy().flatten()
    results.append(("LSTM", compute_metrics(te_y, pred_l)))

    tr_flat, te_flat = tr_seq.reshape(len(tr_seq), -1), te_seq.reshape(len(te_seq), -1)

    # 3. SVR (RBF)
    svr = SVR(kernel="rbf", C=1.0, epsilon=0.01).fit(tr_flat, tr_y)
    results.append(("SVR", compute_metrics(te_y, svr.predict(te_flat))))

    # 4. Random Forest
    rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=seed, n_jobs=-1).fit(tr_flat, tr_y)
    results.append(("Random Forest", compute_metrics(te_y, rf.predict(te_flat))))

    # 5. XGBoost
    xgb = XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=seed, n_jobs=-1, verbosity=0).fit(tr_flat, tr_y)
    results.append(("XGBoost", compute_metrics(te_y, xgb.predict(te_flat))))

    return results


def run_benchmark(tickers: List[str] = None, save: bool = True):
    tickers = tickers or TICKERS
    out_dir = BASE_DIR / "results"
    bench_rows, ic_rows = [], []

    for ticker in tickers:
        p_df = pd.read_csv(BASE_DIR / "data" / "prices" / f"{ticker}_price.csv")
        p_df["date"] = pd.to_datetime(p_df["date"]).dt.strftime("%Y-%m-%d")
        p_df = add_technical_indicators(p_df.sort_values("date").reset_index(drop=True))
        p_df["log_ret_next"] = np.log(p_df["Close"].shift(-1) / p_df["Close"]).fillna(0.0)

        with open(out_dir / "alphas" / f"{ticker}_alphas.json", encoding="utf-8") as f:
            shared_alphas = json.load(f)["alphas"]

        for arm in ARMS:
            sub_dir = "sentiment_features_baseline" if arm == "Baseline_VADER" else "sentiment_features_aspect"
            s_df = pd.read_csv(BASE_DIR / "data" / "news" / sub_dir / f"{ticker}.csv")
            s_df["date"] = pd.to_datetime(s_df["date"]).dt.strftime("%Y-%m-%d")

            df = p_df.merge(s_df, on="date", how="left")
            sent_col = f"{ticker}_polarity"
            df[sent_col] = df[sent_col].fillna(0.0)
            allowed = ["Open", "High", "Low", "Close", "Volume"] + TECH_COLS + [sent_col]

            alpha_cols = []
            n_train = int(len(df) * TRAIN_RATIO)
            test_slice = df.iloc[n_train:-1]

            for idx, item in enumerate(shared_alphas, 1):
                col = f"alpha_{idx}"
                df[col] = safe_eval_formula(item["formula"], df, allowed)
                alpha_cols.append(col)
                sig = df.loc[test_slice.index, col].values
                ret = test_slice["log_ret_next"].values
                pe = float(pearsonr(sig, ret)[0]) if np.std(sig) > 1e-12 else 0.0
                ic_rows.append({
                    "Ticker": ticker, "Sentiment": arm, "Alpha": col,
                    "Formula": item["formula"],
                    "Test_Pearson_IC": round(pe if not np.isnan(pe) else 0.0, 4),
                })

            print(f"\n=== {ticker} | {arm} ===")
            for m_name, metrics in evaluate_all_models(df, alpha_cols, seed=SEED):
                bench_rows.append({"Ticker": ticker, "Sentiment": arm, "Model": m_name, **metrics})
                print(f"  {m_name:14s} | MSE={metrics['MSE']:.6f} | MAE={metrics['MAE']:.6f} | RMSE={metrics['RMSE']:.6f} | MAPE={metrics['MAPE(%)']:.4f}%")

    if save and set(tickers) == set(TICKERS):
        pd.DataFrame(bench_rows).to_csv(out_dir / "shared_from_absa_benchmark.csv", index=False)
        pd.DataFrame(ic_rows).to_csv(out_dir / "shared_from_absa_ic.csv", index=False)
        print(f"\n[OK] Saved results to {out_dir}")
