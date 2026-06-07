import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')


class StockSignalEngine:
    def __init__(self, ticker: str, capital: float = 1_000_000):
        self.ticker = ticker
        self.capital = capital
        self.model = RandomForestClassifier(
            n_estimators=300, max_depth=5,
            min_samples_leaf=30, max_features='sqrt',
            random_state=42
        )
        self.scaler = StandardScaler()
        self.trained = False
        self._data = None

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d['return_1d']  = d['Close'].pct_change()
        d['return_3d']  = d['Close'].pct_change(3)
        d['return_5d']  = d['Close'].pct_change(5)
        d['return_10d'] = d['Close'].pct_change(10)
        d['return_20d'] = d['Close'].pct_change(20)

        for w in [5, 10, 20, 50]:
            ma = d['Close'].rolling(w).mean()
            d[f'price_ma_ratio_{w}'] = d['Close'] / ma - 1

        d['ma5_ma20_ratio']  = d['Close'].rolling(5).mean() / d['Close'].rolling(20).mean() - 1
        d['ma10_ma50_ratio'] = d['Close'].rolling(10).mean() / d['Close'].rolling(50).mean() - 1

        d['vol_10']   = d['return_1d'].rolling(10).std()
        d['vol_20']   = d['return_1d'].rolling(20).std()
        d['vol_ratio'] = d['vol_10'] / d['vol_20']

        delta = d['Close'].diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        d['rsi'] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
        d['rsi_normalized'] = (d['rsi'] - 50) / 50

        ema12 = d['Close'].ewm(span=12).mean()
        ema26 = d['Close'].ewm(span=26).mean()
        macd  = ema12 - ema26
        d['macd_normalized']      = macd / d['Close']
        d['macd_hist_normalized'] = (macd - macd.ewm(span=9).mean()) / d['Close']

        bb_mid = d['Close'].rolling(20).mean()
        bb_std = d['Close'].rolling(20).std()
        d['bb_pct'] = (d['Close'] - (bb_mid - 2*bb_std)) / (4 * bb_std + 1e-9)

        vol_ma = d['Volume'].rolling(20).mean()
        d['volume_ratio'] = d['Volume'] / (vol_ma + 1e-9)
        d['volume_trend'] = d['Volume'].rolling(5).mean() / (vol_ma + 1e-9)

        d['body_ratio']   = (d['Close'] - d['Open']) / (d['High'] - d['Low'] + 1e-9)
        d['upper_shadow'] = (d['High'] - d[['Close','Open']].max(axis=1)) / (d['High'] - d['Low'] + 1e-9)
        d['lower_shadow'] = (d[['Close','Open']].min(axis=1) - d['Low']) / (d['High'] - d['Low'] + 1e-9)

        d['target'] = (d['Close'].shift(-1) > d['Close']).astype(int)
        return d.dropna()

    @property
    def feature_cols(self):
        exclude = {'target','Open','High','Low','Close','Volume','Adj Close'}
        return [c for c in self._data.columns if c not in exclude]

    def train(self, years: int = 5):
        df = yf.download(self.ticker, period=f'{years}y', auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError(f"No data for {self.ticker}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)

        self._data = self._build_features(df)
        if len(self._data) < 100:
            raise ValueError("Insufficient data")

        X = self._data[self.feature_cols]
        y = self._data['target']
        split = int(len(self._data) * 0.8)

        X_tr, X_te = X.iloc[:split], X.iloc[split:]
        y_tr, y_te = y.iloc[:split], y.iloc[split:]

        X_tr_sc = self.scaler.fit_transform(X_tr)
        X_te_sc = self.scaler.transform(X_te)

        self.model.fit(X_tr_sc, y_tr)
        self.trained = True

        y_pred = self.model.predict(X_te_sc)
        self.accuracy = round(accuracy_score(y_te, y_pred) * 100, 1)
        return self

    def get_history(self) -> pd.DataFrame:
        return self._data.copy()

    def predict(self) -> dict:
        assert self.trained
        row    = self._data[self.feature_cols].iloc[-1:]
        row_sc = self.scaler.transform(row)
        proba  = self.model.predict_proba(row_sc)[0]
        pred   = int(self.model.predict(row_sc)[0])

        up_prob = round(float(proba[1]) * 100, 1)
        dn_prob = round(float(proba[0]) * 100, 1)
        conf    = round(max(proba) * 100, 1)

        close   = float(self._data['Close'].iloc[-1])
        vol_20  = float(self._data['vol_20'].iloc[-1])
        prev_close = float(self._data['Close'].iloc[-2])
        day_change = round((close - prev_close) / prev_close * 100, 2)

        stop_pct   = max(0.015, vol_20 * 2.0)
        target_pct = stop_pct * 2.5

        if conf < 62:
            signal = 'HOLD'
        elif pred == 1:
            signal = 'BUY'
        else:
            signal = 'SELL'

        direction  = 1 if pred == 1 else -1
        stop_loss  = round(close * (1 - direction * stop_pct), 2)
        target_px  = round(close * (1 + direction * target_pct), 2)
        rr         = round(abs(target_px - close) / (abs(close - stop_loss) + 1e-9), 2)
        risk_per   = abs(close - stop_loss)
        pos_size   = int((self.capital * 0.02) / risk_per) if risk_per > 0 else 0

        # Additional indicators
        rsi    = round(float(self._data['rsi'].iloc[-1]), 1)
        bb_pct = round(float(self._data['bb_pct'].iloc[-1]), 2)
        vol_rt = round(float(self._data['volume_ratio'].iloc[-1]), 2)

        # 52-week high/low
        high_52 = round(float(self._data['Close'].tail(252).max()), 2)
        low_52  = round(float(self._data['Close'].tail(252).min()), 2)

        return {
            "ticker": self.ticker, "signal": signal,
            "confidence": conf, "up_probability": up_prob,
            "dn_probability": dn_prob, "entry": round(close, 2),
            "stop_loss": stop_loss, "target": target_px,
            "risk_reward": rr, "position_size": pos_size,
            "position_value": round(pos_size * close, 2),
            "rsi": rsi, "bb_pct": bb_pct,
            "volatility": round(vol_20 * 100, 2),
            "vol_ratio": vol_rt, "day_change": day_change,
            "high_52w": high_52, "low_52w": low_52,
            "accuracy": getattr(self, 'accuracy', 0),
        }