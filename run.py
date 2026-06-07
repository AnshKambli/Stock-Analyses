from model import StockSignalEngine
from alerts import AlertSystem

WATCHLIST = [
    "AAPL", "MSFT",
    "RELIANCE.NS", "INFY.NS",
    "^NSEI",        # Nifty 50 — correct ticker
    "HDFCBANK.NS", "TCS.NS"
]
CAPITAL = 1_000_000

alert_system = AlertSystem()

for ticker in WATCHLIST:
    try:
        engine = StockSignalEngine(ticker, capital=CAPITAL)
        engine.train(years=5)
        result = engine.predict()
        alerts = alert_system.check_and_alert(result)

        print(f"\n{'='*55}")
        print(f"  {result['ticker']:<15} {result['signal']:<6} | Conf: {result['confidence']}%")
        print(f"  UP: {result['up_probability']}%  DOWN: {result['dn_probability']}%")
        print(f"  Entry: ₹{result['entry']} | Stop: ₹{result['stop_loss']} | Target: ₹{result['target']}")
        print(f"  R:R: {result['risk_reward']} | Size: {result['position_size']} shares | Val: ₹{result['position_value']:,}")
        print(f"  RSI: {result['rsi']} | Vol: {result['volatility']}% | BB: {result['bb_pct']}")
        if alerts:
            for a in alerts:
                print(f"  {a}")

    except Exception as e:
        print(f"\nFailed {ticker}: {e}")