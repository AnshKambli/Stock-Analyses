"""
engine.py — Signal generation + 5-day price forecast
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# ─────────────────────────────────────────────────────────────────
# SEARCH  (works for ANY listed stock — NSE / BSE / US / Crypto)
# ─────────────────────────────────────────────────────────────────
def search_ticker(query: str) -> list[dict]:
    """
    Given a company name or partial ticker, return candidate tickers.
    Tries NSE (.NS) first, then BSE (.BO), then raw symbol.
    """
    q = query.strip().upper()
    candidates = []

    # Build variants to probe
    variants = []
    if not q.endswith(".NS") and not q.endswith(".BO"):
        variants.append(q + ".NS")   # NSE first
        variants.append(q + ".BO")   # BSE second
    variants.append(q)               # raw (US / index / crypto)

    for sym in variants:
        try:
            df = yf.download(sym, period="5d", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if df.empty:
                continue
            price = round(float(df["Close"].iloc[-1]), 2)
            exchange = "NSE" if sym.endswith(".NS") else ("BSE" if sym.endswith(".BO") else "OTHER")
            candidates.append({"symbol": sym, "exchange": exchange, "price": price})
        except Exception:
            continue

    return candidates


# ─────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING  (stationary only — no raw price levels)
# ─────────────────────────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # Returns at multiple horizons
    for n in [1, 3, 5, 10, 20]:
        d[f"ret_{n}d"] = d["Close"].pct_change(n)

    # Price / MA ratios  (stationary)
    for w in [5, 10, 20, 50, 200]:
        ma = d["Close"].rolling(w).mean()
        d[f"pma_{w}"] = d["Close"] / ma - 1

    # MA cross ratios
    d["ma5_20"]  = d["Close"].rolling(5).mean()  / d["Close"].rolling(20).mean()  - 1
    d["ma10_50"] = d["Close"].rolling(10).mean() / d["Close"].rolling(50).mean() - 1

    # Volatility
    d["vol10"]     = d["ret_1d"].rolling(10).std()
    d["vol20"]     = d["ret_1d"].rolling(20).std()
    d["vol_ratio"] = d["vol10"] / (d["vol20"] + 1e-9)

    # RSI(14)
    delta = d["Close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100 - 100 / (1 + gain / (loss + 1e-9))

    # MACD normalised
    ema12 = d["Close"].ewm(span=12).mean()
    ema26 = d["Close"].ewm(span=26).mean()
    macd  = ema12 - ema26
    d["macd_n"]  = macd / (d["Close"] + 1e-9)
    d["macd_hn"] = (macd - macd.ewm(span=9).mean()) / (d["Close"] + 1e-9)

    # Bollinger Band position
    bb_mid = d["Close"].rolling(20).mean()
    bb_std = d["Close"].rolling(20).std()
    d["bb_pct"] = (d["Close"] - (bb_mid - 2*bb_std)) / (4*bb_std + 1e-9)

    # Volume
    vol_ma = d["Volume"].rolling(20).mean()
    d["vol_ratio_v"] = d["Volume"] / (vol_ma + 1e-9)
    d["vol_tr"]      = d["Volume"].rolling(5).mean() / (vol_ma + 1e-9)

    # Candlestick
    rng = d["High"] - d["Low"] + 1e-9
    d["body"]  = (d["Close"] - d["Open"]) / rng
    d["ushadow"] = (d["High"] - d[["Close","Open"]].max(axis=1)) / rng
    d["lshadow"] = (d[["Close","Open"]].min(axis=1) - d["Low"]) / rng

    # Direction target (classification)
    d["target_dir"] = (d["Close"].shift(-1) > d["Close"]).astype(int)

    return d.dropna()


FEAT_EXCLUDE = {"target_dir","Open","High","Low","Close","Volume","Adj Close"}


# ─────────────────────────────────────────────────────────────────
# MAIN ENGINE
# ─────────────────────────────────────────────────────────────────
class StockEngine:
    def __init__(self, ticker: str, capital: float = 500_000):
        self.ticker  = ticker
        self.capital = capital
        self._clf    = RandomForestClassifier(n_estimators=300, max_depth=5,
                                              min_samples_leaf=30, max_features="sqrt",
                                              random_state=42)
        self._reg    = RandomForestRegressor(n_estimators=300, max_depth=5,
                                             min_samples_leaf=20, max_features="sqrt",
                                             random_state=42)
        self._scaler_clf = StandardScaler()
        self._scaler_reg = StandardScaler()
        self.trained = False

    # ── public interface ──────────────────────────────────────────

    def load(self, years: int = 5):
        raw = yf.download(self.ticker, period=f"{years}y", auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)
        if raw.empty or len(raw) < 120:
            raise ValueError(f"Not enough data for {self.ticker}")
        self._raw  = raw
        self._data = build_features(raw)
        self._train()
        return self

    def signal(self) -> dict:
        assert self.trained
        row    = self._data[self._fcols].iloc[[-1]]
        row_sc = self._scaler_clf.transform(row)
        proba  = self._clf.predict_proba(row_sc)[0]
        pred   = int(self._clf.predict(row_sc)[0])

        conf    = round(float(max(proba)) * 100, 1)
        up_prob = round(float(proba[1]) * 100, 1)
        dn_prob = round(float(proba[0]) * 100, 1)

        close  = float(self._data["Close"].iloc[-1])
        prev   = float(self._data["Close"].iloc[-2])
        vol20  = float(self._data["vol20"].iloc[-1])
        rsi    = round(float(self._data["rsi"].iloc[-1]), 1)
        bb_pct = round(float(self._data["bb_pct"].iloc[-1]), 2)
        vol_r  = round(float(self._data["vol_ratio_v"].iloc[-1]), 2)
        macd_h = float(self._data["macd_hn"].iloc[-1])
        day_chg = round((close - prev) / prev * 100, 2)

        stop_pct   = max(0.015, vol20 * 2.0)
        target_pct = stop_pct * 2.5
        direction  = 1 if pred == 1 else -1

        if conf < 62:
            sig = "HOLD"
        elif pred == 1:
            sig = "BUY"
        else:
            sig = "SELL"

        stop_loss = round(close * (1 - direction * stop_pct), 2)
        target    = round(close * (1 + direction * target_pct), 2)
        rr        = round(abs(target - close) / (abs(close - stop_loss) + 1e-9), 2)
        risk_amt  = abs(close - stop_loss)
        pos_size  = int((self.capital * 0.02) / risk_amt) if risk_amt > 0 else 0

        high52 = round(float(self._data["Close"].tail(252).max()), 2)
        low52  = round(float(self._data["Close"].tail(252).min()), 2)

        return {
            "ticker": self.ticker, "signal": sig,
            "confidence": conf, "up_prob": up_prob, "dn_prob": dn_prob,
            "close": round(close, 2), "day_change": day_chg,
            "stop_loss": stop_loss, "target": target,
            "risk_reward": rr, "position_size": pos_size,
            "position_value": round(pos_size * close, 2),
            "rsi": rsi, "bb_pct": bb_pct, "vol_ratio": vol_r,
            "macd_positive": macd_h > 0,
            "volatility": round(vol20 * 100, 2),
            "high_52w": high52, "low_52w": low52,
            "accuracy": self._accuracy,
        }

    def forecast_5d(self) -> list[dict]:
        """Predict next 5 trading-day closing prices with confidence band."""
        assert self.trained
        history  = self._data.copy()
        raw_copy = self._raw.copy()
        forecasts = []

        for day in range(1, 6):
            feat_row = build_features(raw_copy)
            if feat_row.empty:
                break
            fcols = [c for c in feat_row.columns if c not in FEAT_EXCLUDE | {"target_dir"}]
            # align columns
            missing = set(self._rcols) - set(fcols)
            for m in missing:
                feat_row[m] = 0
            row    = feat_row[self._rcols].iloc[[-1]]
            row_sc = self._scaler_reg.transform(row)
            pred_price = float(self._reg.predict(row_sc)[0])

            # Confidence band via volatility
            vol = float(feat_row["vol20"].iloc[-1]) if "vol20" in feat_row.columns else 0.015
            band_low  = round(pred_price * (1 - vol * 1.5), 2)
            band_high = round(pred_price * (1 + vol * 1.5), 2)

            # Direction vs today
            current = float(raw_copy["Close"].iloc[-1])
            chg = round((pred_price - current) / current * 100, 2)

            forecasts.append({
                "day": day,
                "price": round(pred_price, 2),
                "low":   band_low,
                "high":  band_high,
                "change": chg,
            })

            # Extend raw_copy with predicted row for chaining
            new_row = pd.DataFrame({
                "Open":   [pred_price * 0.999],
                "High":   [band_high],
                "Low":    [band_low],
                "Close":  [pred_price],
                "Volume": [float(raw_copy["Volume"].rolling(5).mean().iloc[-1])],
            }, index=[raw_copy.index[-1] + pd.tseries.offsets.BDay(1)])
            raw_copy = pd.concat([raw_copy, new_row])

        return forecasts

    def get_history(self) -> pd.DataFrame:
        return self._raw.copy()

    def get_data(self) -> pd.DataFrame:
        return self._data.copy()

    # ── private ──────────────────────────────────────────────────

    def _train(self):
        data = self._data
        self._fcols = [c for c in data.columns if c not in FEAT_EXCLUDE]
        # Regression uses same features but target = next close return
        data = data.copy()
        data["target_ret"] = data["Close"].shift(-1)
        data = data.dropna(subset=["target_ret"])

        self._rcols = self._fcols  # same feature set

        X = data[self._fcols].values
        y_dir = data["target_dir"].values
        y_reg = data["target_ret"].values

        split = int(len(data) * 0.8)
        Xtr, Xte   = X[:split], X[split:]
        ytr_d, yte_d = y_dir[:split], y_dir[split:]
        ytr_r, yte_r = y_reg[:split], y_reg[split:]

        Xtr_sc_c = self._scaler_clf.fit_transform(Xtr)
        Xte_sc_c = self._scaler_clf.transform(Xte)
        Xtr_sc_r = self._scaler_reg.fit_transform(Xtr)

        self._clf.fit(Xtr_sc_c, ytr_d)
        self._reg.fit(Xtr_sc_r, ytr_r)

        ypred_d      = self._clf.predict(Xte_sc_c)
        self._accuracy = round(accuracy_score(yte_d, ypred_d) * 100, 1)
        self.trained = True