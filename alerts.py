"""alerts.py — Rule-based alert engine"""
from datetime import datetime


class AlertEngine:
    def __init__(self):
        self._prev   = {}
        self.history = []          # all alerts ever fired

    def evaluate(self, result: dict) -> list[dict]:
        tkr   = result["ticker"]
        prev  = self._prev.get(tkr, {})
        ts    = datetime.now().strftime("%d %b %H:%M")
        fired = []

        def add(level, msg):
            a = {"ticker": tkr, "level": level, "msg": msg, "time": ts}
            fired.append(a)
            self.history.insert(0, a)      # newest first

        # Signal flip
        if prev.get("signal") and prev["signal"] != result["signal"]:
            add("danger", f"Signal flipped  {prev['signal']} → {result['signal']}")

        # Confidence
        if result["confidence"] < 62:
            add("warning", f"Low confidence {result['confidence']}% — stay out of trade")

        # RSI extremes
        if result["rsi"] >= 75:
            add("danger",  f"Overbought — RSI {result['rsi']}. Possible reversal soon.")
        elif result["rsi"] <= 28:
            add("success", f"Oversold — RSI {result['rsi']}. Watch for bounce.")

        # Volatility spike
        if result["volatility"] > 3.5:
            add("warning", f"Volatility spike {result['volatility']}%/day — reduce position size")

        # Poor risk:reward
        if result["risk_reward"] < 1.5 and result["signal"] != "HOLD":
            add("danger",  f"Poor R:R {result['risk_reward']}:1 — skip this trade")

        # Volume surge
        if result["vol_ratio"] > 2.5:
            add("warning", f"Volume {result['vol_ratio']}x average — unusual activity")

        # Sharp single-day move
        if result["day_change"] <= -4:
            add("danger",  f"Sharp drop {result['day_change']}% today — wait for stabilisation")
        elif result["day_change"] >= 4:
            add("success", f"Strong surge {result['day_change']}% today — momentum building")

        self._prev[tkr] = result
        return fired