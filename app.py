"""
app.py — Indian Stock Intelligence Dashboard
Run:  streamlit run app.py
"""
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import time

from engine import StockEngine, search_ticker
from alerts import AlertEngine

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Indian Stock Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
.mono { font-family: 'JetBrains Mono', monospace !important; }

/* Metric cards */
div[data-testid="stMetric"] {
  background: #0d1117;
  border: 1px solid #21262d;
  border-radius: 12px;
  padding: 14px 18px;
}
div[data-testid="stMetric"] label {
  font-size: 10px !important;
  color: #8b949e !important;
  text-transform: uppercase;
  letter-spacing: 0.09em;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
  font-family: 'JetBrains Mono', monospace;
  font-size: 22px !important;
  font-weight: 600;
}

/* Signal pill */
.pill-buy  { display:inline-block; background:#0d3b2e; color:#3fb950; border:1px solid #3fb950; border-radius:20px; padding:4px 16px; font-weight:700; font-size:15px; font-family:'JetBrains Mono',monospace; }
.pill-sell { display:inline-block; background:#3b0d0d; color:#f85149; border:1px solid #f85149; border-radius:20px; padding:4px 16px; font-weight:700; font-size:15px; font-family:'JetBrains Mono',monospace; }
.pill-hold { display:inline-block; background:#3b2f0d; color:#e3b341; border:1px solid #e3b341; border-radius:20px; padding:4px 16px; font-weight:700; font-size:15px; font-family:'JetBrains Mono',monospace; }

/* Info cards */
.card { background:#0d1117; border:1px solid #21262d; border-radius:12px; padding:18px 22px; margin-bottom:10px; }
.card-title { font-size:11px; color:#8b949e; text-transform:uppercase; letter-spacing:0.09em; margin-bottom:12px; }

/* Row items */
.kv-row { display:flex; justify-content:space-between; align-items:center; padding:7px 0; border-bottom:1px solid #21262d; font-size:13px; }
.kv-row:last-child { border-bottom:none; }
.kv-label { color:#8b949e; }
.kv-val   { font-family:'JetBrains Mono',monospace; font-weight:500; color:#e6edf3; }

/* Alert boxes */
.al-danger  { background:rgba(248,81,73,0.08);  border-left:3px solid #f85149; padding:9px 14px; border-radius:0 8px 8px 0; margin:4px 0; font-size:13px; line-height:1.5; }
.al-warning { background:rgba(227,179,65,0.08); border-left:3px solid #e3b341; padding:9px 14px; border-radius:0 8px 8px 0; margin:4px 0; font-size:13px; line-height:1.5; }
.al-success { background:rgba(63,185,80,0.08);  border-left:3px solid #3fb950; padding:9px 14px; border-radius:0 8px 8px 0; margin:4px 0; font-size:13px; line-height:1.5; }
.al-info    { background:rgba(88,166,255,0.08); border-left:3px solid #58a6ff; padding:9px 14px; border-radius:0 8px 8px 0; margin:4px 0; font-size:13px; line-height:1.5; }

/* Explainer box */
.explain { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px 18px; font-size:13px; line-height:1.7; color:#c9d1d9; margin-top:8px; }
.explain b { color:#e6edf3; }

/* Forecast card */
.fc-card { background:#0d1117; border:1px solid #21262d; border-radius:10px; padding:14px; text-align:center; }
.fc-day   { font-size:11px; color:#8b949e; text-transform:uppercase; margin-bottom:4px; }
.fc-price { font-size:20px; font-weight:700; font-family:'JetBrains Mono',monospace; }
.fc-range { font-size:11px; color:#8b949e; margin-top:2px; }
.fc-chg   { font-size:12px; font-weight:500; margin-top:4px; }

/* Watchlist ticker */
.wl-row  { display:flex; justify-content:space-between; align-items:center; padding:8px 0; border-bottom:1px solid #21262d; font-size:13px; }
.wl-sym  { font-family:'JetBrains Mono',monospace; font-weight:600; color:#e6edf3; }
.wl-name { color:#8b949e; font-size:12px; }
.wl-price{ font-family:'JetBrains Mono',monospace; color:#e6edf3; }
.up   { color:#3fb950; font-weight:500; }
.down { color:#f85149; font-weight:500; }

/* Section tag */
.stab { display:inline-block; background:#1f2937; color:#9ca3af; border-radius:6px; padding:2px 10px; font-size:11px; text-transform:uppercase; letter-spacing:0.07em; margin-right:6px; }

/* Breadcrumb */
.breadcrumb { font-size:12px; color:#8b949e; margin-bottom:8px; }

/* Tooltip hint */
.hint { font-size:11px; color:#8b949e; font-style:italic; margin-top:4px; }

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.2rem; padding-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────
def _init():
    defaults = {
        "portfolio":    {},   # ticker -> {name, qty, avg_cost}
        "alerts_eng":   AlertEngine(),
        "all_alerts":   [],
        "last_result":  None,
        "last_ticker":  "",
        "last_engine":  None,
        "watchlist":    ["RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ITC.NS"],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
_init()

# ── Static data ────────────────────────────────────────────────────────────
POPULAR_NSE = {
    "Reliance Industries": "RELIANCE.NS",
    "TCS":                 "TCS.NS",
    "HDFC Bank":           "HDFCBANK.NS",
    "Infosys":             "INFY.NS",
    "ICICI Bank":          "ICICIBANK.NS",
    "SBI":                 "SBIN.NS",
    "Wipro":               "WIPRO.NS",
    "ITC":                 "ITC.NS",
    "Bajaj Finance":       "BAJFINANCE.NS",
    "Kotak Bank":          "KOTAKBANK.NS",
    "HUL":                 "HINDUNILVR.NS",
    "L&T":                 "LT.NS",
    "Maruti":              "MARUTI.NS",
    "Sun Pharma":          "SUNPHARMA.NS",
    "Asian Paints":        "ASIANPAINT.NS",
    "Titan":               "TITAN.NS",
    "ONGC":                "ONGC.NS",
    "Adani Ports":         "ADANIPORTS.NS",
    "Power Grid":          "POWERGRID.NS",
    "NTPC":                "NTPC.NS",
    "Tata Motors":         "TATAMOTORS.NS",
    "M&M":                 "M&M.NS",
    "Bharti Airtel":       "BHARTIARTL.NS",
    "Axis Bank":           "AXISBANK.NS",
    "HCL Tech":            "HCLTECH.NS",
    "JSW Steel":           "JSWSTEEL.NS",
    "Tata Steel":          "TATASTEEL.NS",
    "UltraTech Cement":    "ULTRACEMCO.NS",
    "Nestle India":        "NESTLEIND.NS",
    "Dr Reddy's":          "DRREDDY.NS",
}

SECTORS = {
    "🏦 Banking":    ["HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","KOTAKBANK.NS","AXISBANK.NS"],
    "💻 IT":         ["TCS.NS","INFY.NS","WIPRO.NS","HCLTECH.NS"],
    "🧴 FMCG":       ["ITC.NS","HINDUNILVR.NS","NESTLEIND.NS"],
    "🚗 Auto":       ["MARUTI.NS","TATAMOTORS.NS","M&M.NS"],
    "💊 Pharma":     ["SUNPHARMA.NS","DRREDDY.NS"],
    "🏗️ Infra":      ["LT.NS","POWERGRID.NS","NTPC.NS","ADANIPORTS.NS"],
    "⛽ Energy":     ["RELIANCE.NS","ONGC.NS"],
    "🏠 Materials":  ["JSWSTEEL.NS","TATASTEEL.NS","ULTRACEMCO.NS","ASIANPAINT.NS"],
}

# ── Helpers ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=180)
def get_quote(ticker: str) -> dict:
    try:
        df = yf.download(ticker, period="5d", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        if df.empty:
            return {}
        c = float(df["Close"].iloc[-1])
        p = float(df["Close"].iloc[-2]) if len(df) > 1 else c
        return {"close": round(c, 2), "change": round((c-p)/p*100, 2),
                "volume": int(df["Volume"].iloc[-1]),
                "high": round(float(df["High"].iloc[-1]), 2),
                "low":  round(float(df["Low"].iloc[-1]),  2)}
    except:
        return {}

@st.cache_data(ttl=180)
def get_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        return df
    except:
        return pd.DataFrame()

@st.cache_resource(ttl=1800)
def get_engine(ticker: str) -> StockEngine:
    eng = StockEngine(ticker)
    eng.load(years=5)
    return eng

def sig_pill(s: str) -> str:
    cls = {"BUY": "pill-buy", "SELL": "pill-sell", "HOLD": "pill-hold"}.get(s, "pill-hold")
    return f'<span class="{cls}">{s}</span>'

def sig_color(s):
    return {"BUY": "#3fb950", "SELL": "#f85149", "HOLD": "#e3b341"}.get(s, "#8b949e")

def chg_html(v, suffix="%"):
    c = "#3fb950" if v >= 0 else "#f85149"
    arrow = "▲" if v >= 0 else "▼"
    return f'<span style="color:{c};font-weight:500;">{arrow} {abs(v)}{suffix}</span>'

def plot_defaults(fig, height=400):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#8b949e", height=height, margin=dict(l=0,r=8,t=10,b=0),
        legend=dict(orientation="h", y=1.06, font_size=11),
    )
    fig.update_xaxes(gridcolor="#21262d", showgrid=True, zeroline=False)
    fig.update_yaxes(gridcolor="#21262d", showgrid=True, zeroline=False)
    return fig

# ─── Explainer helpers (beginner tooltips) ─────────────────────────────────
EXPLAINERS = {
    "rsi": """
<b>RSI (Relative Strength Index)</b> — measures how fast the stock is moving.<br>
• RSI &gt; 70 = Overbought (stock may fall soon ⚠️)<br>
• RSI &lt; 30 = Oversold (stock may bounce soon 💡)<br>
• RSI 40–60 = Neutral zone ✅
""",
    "signal": """
<b>What does the Signal mean?</b><br>
• <b style='color:#3fb950'>BUY</b> — Model says price likely to go UP tomorrow. Consider entering.<br>
• <b style='color:#f85149'>SELL</b> — Model says price likely to go DOWN. Avoid buying / consider exiting.<br>
• <b style='color:#e3b341'>HOLD</b> — Not confident either way. Best to wait and watch.<br>
<i>Confidence below 62% always shows HOLD regardless.</i>
""",
    "stop_target": """
<b>Stop Loss &amp; Target — your safety net</b><br>
• <b>Stop Loss</b> = the price at which you EXIT to limit your loss. Never skip this.<br>
• <b>Target</b> = the price at which you take profit.<br>
• <b>R:R (Risk : Reward)</b> = for every ₹1 you risk, how much you could gain. Aim for &gt; 2:1.
""",
    "forecast": """
<b>5-Day Price Forecast</b><br>
The model predicts where the closing price <i>could</i> be over the next 5 trading days.<br>
• <b>Centre line</b> = most likely price.<br>
• <b>Shaded band</b> = realistic range (low to high).<br>
⚠️ Forecasts are estimates, not guarantees. Use them as a guide, not a guarantee.
""",
    "macd": """
<b>MACD (Moving Average Convergence Divergence)</b><br>
Shows momentum — whether a trend is speeding up or slowing down.<br>
• Green bars above 0 = bullish momentum 📈<br>
• Red bars below 0 = bearish momentum 📉<br>
• When MACD line crosses Signal line upward = potential BUY signal.
""",
    "bollinger": """
<b>Bollinger Bands</b><br>
Shows how "stretched" the price is compared to its recent average.<br>
• Price near <b>upper band</b> = overbought territory ⚠️<br>
• Price near <b>lower band</b> = oversold territory 💡<br>
• Band squeeze (narrow) = big move coming soon 🚀
""",
}

# ── SIDEBAR ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Stock Intelligence")
    st.markdown("<div class='hint'>Built for Indian markets (NSE + BSE)</div>", unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio("", [
        "🏠  Market Overview",
        "🔍  Analyse Any Stock",
        "📊  Market Scanner",
        "💼  My Portfolio",
        "🔔  Alerts",
        "📚  Learn",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**Quick Search**")
    quick_sym = st.text_input("Type ticker e.g. TATAMOTORS.NS", label_visibility="collapsed", key="quick_sym")
    if st.button("Search →", use_container_width=True):
        st.session_state["goto_ticker"] = quick_sym.strip().upper()

    st.markdown("---")
    st.markdown("**Your Capital**")
    capital = st.number_input("₹", value=500_000, step=50_000, label_visibility="collapsed")
    st.markdown(f"<div class='hint'>2% risk rule = <b>₹{capital*0.02:,.0f}</b> max loss per trade</div>", unsafe_allow_html=True)

    # Popular picks quick-nav
    st.markdown("---")
    st.markdown("**Popular Stocks**")
    for name, sym in list(POPULAR_NSE.items())[:10]:
        q = get_quote(sym)
        if q:
            c = "#3fb950" if q["change"] >= 0 else "#f85149"
            st.markdown(
                f"<div class='wl-row'>"
                f"<span><span class='wl-sym'>{sym.replace('.NS','')}</span>"
                f"<br><span class='wl-name'>{name}</span></span>"
                f"<span><span class='wl-price'>₹{q['close']:,}</span><br>"
                f"<span style='color:{c};font-size:11px;'>{'▲' if q['change']>=0 else '▼'}{abs(q['change'])}%</span></span>"
                f"</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# PAGE 1 — MARKET OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
if page == "🏠  Market Overview":
    st.markdown("## 🏠 Market Overview")
    st.markdown("<div class='hint'>Live Indian market snapshot — prices update every 3 minutes</div>", unsafe_allow_html=True)
    st.markdown("---")

    # Index strip
    indices = {
        "Nifty 50":   "^NSEI",
        "Sensex":     "^BSESN",
        "Nifty Bank": "^NSEBANK",
        "Nifty IT":   "^CNXIT",
        "Nifty Mid":  "^NSMIDCP",
    }
    cols = st.columns(len(indices))
    for col, (name, sym) in zip(cols, indices.items()):
        q = get_quote(sym)
        if q:
            col.metric(name, f"{q['close']:,}", f"{'▲' if q['change']>=0 else '▼'}{abs(q['change'])}%")

    st.markdown("---")

    # Nifty 1Y chart
    col_chart, col_wl = st.columns([3, 1])
    with col_chart:
        st.markdown("### Nifty 50 — 1 Year")
        ndf = get_history("^NSEI", "1y")
        if not ndf.empty:
            ndf["MA20"] = ndf["Close"].rolling(20).mean()
            ndf["MA50"] = ndf["Close"].rolling(50).mean()

            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                row_heights=[0.72,0.28], vertical_spacing=0.02)
            fig.add_trace(go.Candlestick(
                x=ndf.index, open=ndf["Open"], high=ndf["High"],
                low=ndf["Low"], close=ndf["Close"],
                increasing_line_color="#3fb950", decreasing_line_color="#f85149",
                name="Nifty 50"
            ), row=1, col=1)
            fig.add_trace(go.Scatter(x=ndf.index, y=ndf["MA20"], line=dict(color="#e3b341",width=1.2), name="MA 20"), row=1, col=1)
            fig.add_trace(go.Scatter(x=ndf.index, y=ndf["MA50"], line=dict(color="#58a6ff",width=1.2), name="MA 50"), row=1, col=1)
            vol_colors = ["#3fb950" if c>=o else "#f85149" for c,o in zip(ndf["Close"],ndf["Open"])]
            fig.add_trace(go.Bar(x=ndf.index, y=ndf["Volume"], marker_color=vol_colors, opacity=0.5, name="Volume"), row=2, col=1)
            fig.update_xaxes(rangeslider_visible=False)
            plot_defaults(fig, height=440)
            st.plotly_chart(fig, use_container_width=True)

    with col_wl:
        st.markdown("### All Stocks")
        for name, sym in POPULAR_NSE.items():
            q = get_quote(sym)
            if q:
                c = "#3fb950" if q["change"] >= 0 else "#f85149"
                st.markdown(
                    f"<div class='wl-row'>"
                    f"<span class='wl-sym'>{name[:14]}</span>"
                    f"<span><span class='wl-price'>₹{q['close']:,}</span> "
                    f"<span style='color:{c};font-size:11px;'>{'▲' if q['change']>=0 else '▼'}{abs(q['change'])}%</span></span>"
                    f"</div>", unsafe_allow_html=True)

    # Heatmap
    st.markdown("---")
    st.markdown("### Sector Heatmap — Today's Performance")
    heat_data = []
    for sector, tickers in SECTORS.items():
        for sym in tickers:
            q = get_quote(sym)
            if q:
                name = next((n for n,s in POPULAR_NSE.items() if s==sym), sym.replace(".NS",""))
                heat_data.append({"Sector": sector, "Stock": name, "Change": q["change"], "Price": q["close"]})

    if heat_data:
        hdf = pd.DataFrame(heat_data)
        fig_h = px.treemap(
            hdf, path=["Sector","Stock"], values=[1]*len(hdf),
            color="Change",
            color_continuous_scale=["#f85149","#21262d","#3fb950"],
            color_continuous_midpoint=0,
            custom_data=["Change","Price"],
        )
        fig_h.update_traces(
            texttemplate="<b>%{label}</b><br>%{customdata[1]}<br>%{customdata[0]:+.2f}%",
            hovertemplate="%{label}<br>₹%{customdata[1]}<br>%{customdata[0]:+.2f}%"
        )
        fig_h.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e6edf3",
                            height=400, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig_h, use_container_width=True)

    # Top movers
    st.markdown("---")
    col_g, col_l = st.columns(2)
    movers = []
    for name, sym in POPULAR_NSE.items():
        q = get_quote(sym)
        if q:
            movers.append({"Stock": name, "Symbol": sym, "Change": q["change"], "Price": q["close"]})

    mdf = pd.DataFrame(movers)
    with col_g:
        st.markdown("### 🟢 Top Gainers")
        top5 = mdf.nlargest(6,"Change")
        fig_g = px.bar(top5, x="Change", y="Stock", orientation="h",
                       color_discrete_sequence=["#3fb950"], text="Change")
        fig_g.update_traces(texttemplate="%{text:+.2f}%", textposition="outside")
        plot_defaults(fig_g, height=260)
        fig_g.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        st.plotly_chart(fig_g, use_container_width=True)

    with col_l:
        st.markdown("### 🔴 Top Losers")
        bot5 = mdf.nsmallest(6,"Change")
        fig_l = px.bar(bot5, x="Change", y="Stock", orientation="h",
                       color_discrete_sequence=["#f85149"], text="Change")
        fig_l.update_traces(texttemplate="%{text:+.2f}%", textposition="outside")
        plot_defaults(fig_l, height=260)
        fig_l.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        st.plotly_chart(fig_l, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# PAGE 2 — ANALYSE ANY STOCK
# ══════════════════════════════════════════════════════════════════════════
elif page == "🔍  Analyse Any Stock":
    st.markdown("## 🔍 Analyse Any Stock")
    st.markdown("""
    <div class='explain'>
    You can search <b>any stock listed on NSE or BSE</b>.<br>
    • For NSE stocks: add <b>.NS</b> suffix — e.g. <code>TATAMOTORS.NS</code><br>
    • For BSE stocks: add <b>.BO</b> suffix — e.g. <code>500325.BO</code><br>
    • For indices: <code>^NSEI</code> (Nifty 50), <code>^BSESN</code> (Sensex)<br>
    Not sure about the code? Just type the company name and click Search.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("")

    # ── Search bar ──
    col_inp, col_period, col_btn = st.columns([3, 1, 1])
    with col_inp:
        default_t = st.session_state.get("goto_ticker", "RELIANCE.NS")
        ticker_in = st.text_input("🔎 Company name or ticker", value=default_t,
                                  placeholder="e.g. Reliance, TCS.NS, WIPRO.NS …",
                                  label_visibility="visible")
    with col_period:
        period = st.selectbox("Chart period", ["3mo","6mo","1y","2y","5y"], index=2)
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        analyse = st.button("Analyse →", type="primary", use_container_width=True)

    # Name → ticker map (fuzzy)
    def resolve_ticker(q: str) -> str:
        q = q.strip()
        # exact match in popular list
        uq = q.upper()
        for sym in POPULAR_NSE.values():
            if uq == sym.upper() or uq == sym.replace(".NS","").upper():
                return sym
        # name match
        for name, sym in POPULAR_NSE.items():
            if q.lower() in name.lower():
                return sym
        # try as-is, then add .NS
        candidates = search_ticker(q)
        if candidates:
            return candidates[0]["symbol"]
        return q.upper()

    if analyse or ticker_in:
        ticker = resolve_ticker(ticker_in)

        # If multiple candidates found, show selector
        cands = search_ticker(ticker_in)
        if len(cands) > 1:
            labels = [f"{c['symbol']} ({c['exchange']})  ₹{c['price']}" for c in cands]
            chosen = st.radio("Multiple matches found — pick one:", labels, horizontal=True)
            ticker = cands[labels.index(chosen)]["symbol"]

        df = get_history(ticker, period)
        if df.empty:
            st.error(f"❌ No data found for **{ticker}**. Try adding `.NS` (NSE) or `.BO` (BSE).")
        else:
            # ── Technical indicators ──
            df = df.copy()
            df["MA20"]  = df["Close"].rolling(20).mean()
            df["MA50"]  = df["Close"].rolling(50).mean()
            df["MA200"] = df["Close"].rolling(200).mean()

            delta = df["Close"].diff()
            gain  = delta.clip(lower=0).rolling(14).mean()
            loss  = (-delta.clip(upper=0)).rolling(14).mean()
            df["RSI"] = 100 - 100 / (1 + gain / (loss + 1e-9))

            ema12 = df["Close"].ewm(span=12).mean()
            ema26 = df["Close"].ewm(span=26).mean()
            df["MACD"]   = ema12 - ema26
            df["MacdSig"]= df["MACD"].ewm(span=9).mean()
            df["MacdH"]  = df["MACD"] - df["MacdSig"]

            bb_mid = df["Close"].rolling(20).mean()
            bb_std = df["Close"].rolling(20).std()
            df["BB_Hi"] = bb_mid + 2*bb_std
            df["BB_Lo"] = bb_mid - 2*bb_std

            close_now = float(df["Close"].iloc[-1])
            close_prv = float(df["Close"].iloc[-2]) if len(df) > 1 else close_now
            chg_pct   = (close_now - close_prv) / close_prv * 100
            rsi_now   = float(df["RSI"].iloc[-1])
            high52    = float(df["Close"].tail(252).max())
            low52     = float(df["Close"].tail(252).min())

            # ── ML signal + forecast ──
            result = None
            forecasts = []
            with st.spinner(f"Training model on {ticker} (5 years of data)..."):
                try:
                    eng = get_engine(ticker)
                    result   = eng.signal()
                    forecasts = eng.forecast_5d()
                    # fire alerts
                    new_a = st.session_state.alerts_eng.evaluate(result)
                    st.session_state.all_alerts = new_a + st.session_state.all_alerts
                except Exception as e:
                    st.warning(f"ML model error: {e}. Showing chart only.")

            # ── Header bar ──
            st.markdown("---")
            hc1, hc2, hc3, hc4, hc5, hc6 = st.columns(6)
            hc1.metric("Price",    f"₹{close_now:,.2f}", f"{chg_pct:+.2f}%")
            hc2.metric("RSI(14)",  f"{rsi_now:.1f}", "Overbought" if rsi_now>70 else ("Oversold" if rsi_now<30 else "Neutral"))
            hc3.metric("52W High", f"₹{high52:,.2f}")
            hc4.metric("52W Low",  f"₹{low52:,.2f}")
            if result:
                hc5.metric("Signal",   result["signal"], f"Conf {result['confidence']}%")
                hc6.metric("R:R",      f"{result['risk_reward']}:1", f"Stop ₹{result['stop_loss']}")

            st.markdown("---")

            # ══ TAB LAYOUT ══
            tab_price, tab_rsi_macd, tab_signal, tab_forecast, tab_learn = st.tabs([
                "📊 Price Chart",
                "📉 RSI & MACD",
                "🎯 Signal & Trade Plan",
                "🔮 5-Day Forecast",
                "📚 Explain to Me",
            ])

            # ── TAB 1: Price chart ──
            with tab_price:
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                    row_heights=[0.73, 0.27], vertical_spacing=0.02)
                fig.add_trace(go.Candlestick(
                    x=df.index, open=df["Open"], high=df["High"],
                    low=df["Low"], close=df["Close"],
                    increasing_line_color="#3fb950", decreasing_line_color="#f85149",
                    name="Price"
                ), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df["MA20"],  line=dict(color="#e3b341",width=1.2), name="MA 20"), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df["MA50"],  line=dict(color="#58a6ff",width=1.2), name="MA 50"), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df["MA200"], line=dict(color="#bc8cff",width=1),   name="MA 200"), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df["BB_Hi"], line=dict(color="#30363d",width=0.8,dash="dot"), name="BB Upper"), row=1, col=1)
                fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lo"], line=dict(color="#30363d",width=0.8,dash="dot"), name="BB Lower",
                                         fill="tonexty", fillcolor="rgba(255,255,255,0.02)"), row=1, col=1)
                # Trade levels
                if result:
                    fig.add_hline(y=result["stop_loss"], line_color="#f85149", line_width=1.5, line_dash="dash",
                                  annotation_text=f"Stop ₹{result['stop_loss']}", annotation_font_color="#f85149", row=1, col=1)
                    fig.add_hline(y=result["target"],    line_color="#3fb950", line_width=1.5, line_dash="dash",
                                  annotation_text=f"Target ₹{result['target']}", annotation_font_color="#3fb950", row=1, col=1)
                vol_c = ["#3fb950" if c>=o else "#f85149" for c,o in zip(df["Close"], df["Open"])]
                fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_c, opacity=0.5, name="Volume"), row=2, col=1)
                fig.update_xaxes(rangeslider_visible=False)
                plot_defaults(fig, height=520)
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("<div class='hint'>Green candles = price went UP that day. Red candles = price went DOWN.</div>", unsafe_allow_html=True)

            # ── TAB 2: RSI + MACD ──
            with tab_rsi_macd:
                st.markdown(f"<div class='explain'>{EXPLAINERS['rsi']}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='explain'>{EXPLAINERS['macd']}</div>", unsafe_allow_html=True)
                st.markdown("")

                fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                     row_heights=[0.5,0.5], vertical_spacing=0.06,
                                     subplot_titles=("RSI (14) — Momentum Indicator",
                                                     "MACD — Trend Strength"))
                # RSI
                rsi_colors = []
                for v in df["RSI"].fillna(50):
                    if v > 70: rsi_colors.append("#f85149")
                    elif v < 30: rsi_colors.append("#3fb950")
                    else: rsi_colors.append("#58a6ff")

                fig2.add_trace(go.Scatter(x=df.index, y=df["RSI"], line=dict(color="#a371f7",width=2), name="RSI"), row=1, col=1)
                fig2.add_hrect(y0=70, y1=100, fillcolor="rgba(248,81,73,0.06)",  line_width=0, row=1, col=1)
                fig2.add_hrect(y0=0,  y1=30,  fillcolor="rgba(63,185,80,0.06)",  line_width=0, row=1, col=1)
                fig2.add_hline(y=70, line_dash="dot", line_color="#f85149", annotation_text="Overbought 70", row=1, col=1)
                fig2.add_hline(y=30, line_dash="dot", line_color="#3fb950", annotation_text="Oversold 30",   row=1, col=1)
                fig2.add_hline(y=50, line_dash="dot", line_color="#30363d", row=1, col=1)

                # MACD
                hist_c = ["#3fb950" if v>=0 else "#f85149" for v in df["MacdH"].fillna(0)]
                fig2.add_trace(go.Bar(x=df.index, y=df["MacdH"], marker_color=hist_c, opacity=0.7, name="Histogram"), row=2, col=1)
                fig2.add_trace(go.Scatter(x=df.index, y=df["MACD"],    line=dict(color="#58a6ff",width=1.5), name="MACD Line"),   row=2, col=1)
                fig2.add_trace(go.Scatter(x=df.index, y=df["MacdSig"], line=dict(color="#e3b341",width=1.5), name="Signal Line"), row=2, col=1)
                plot_defaults(fig2, height=520)
                st.plotly_chart(fig2, use_container_width=True)

            # ── TAB 3: Signal & Trade Plan ──
            with tab_signal:
                if not result:
                    st.warning("Model could not run for this ticker.")
                else:
                    st.markdown(f"<div class='explain'>{EXPLAINERS['signal']}</div>", unsafe_allow_html=True)
                    st.markdown(f"<div class='explain'>{EXPLAINERS['stop_target']}</div>", unsafe_allow_html=True)
                    st.markdown("---")

                    sc1, sc2, sc3 = st.columns([1,1,1])

                    with sc1:
                        sig_c = sig_color(result["signal"])
                        conf_bar_color = "#3fb950" if result["confidence"]>=70 else ("#e3b341" if result["confidence"]>=60 else "#f85149")
                        st.markdown(f"""
                        <div class='card'>
                          <div class='card-title'>Today's Signal</div>
                          <div style='font-size:48px;font-weight:800;color:{sig_c};font-family:"JetBrains Mono",monospace;letter-spacing:-1px;'>{result['signal']}</div>
                          <div style='font-size:13px;color:#8b949e;margin-top:4px;margin-bottom:12px;'>Model confidence</div>
                          <div style='background:#21262d;border-radius:8px;height:10px;margin-bottom:4px;'>
                            <div style='width:{result["confidence"]}%;height:10px;border-radius:8px;background:{conf_bar_color};'></div>
                          </div>
                          <div style='font-size:13px;color:{conf_bar_color};font-family:"JetBrains Mono",monospace;'>{result["confidence"]}%</div>
                          <div style='margin-top:14px;'>
                            <div class='kv-row'><span class='kv-label'>UP probability</span><span class='kv-val' style='color:#3fb950;'>{result["up_prob"]}%</span></div>
                            <div class='kv-row'><span class='kv-label'>DOWN probability</span><span class='kv-val' style='color:#f85149;'>{result["dn_prob"]}%</span></div>
                            <div class='kv-row'><span class='kv-label'>Model accuracy</span><span class='kv-val'>{result["accuracy"]}%</span></div>
                            <div class='kv-row'><span class='kv-label'>Today change</span><span class='kv-val'>{chg_html(result["day_change"])}</span></div>
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

                    with sc2:
                        st.markdown(f"""
                        <div class='card'>
                          <div class='card-title'>Trade Levels</div>
                          <div style='display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:16px;'>
                            <div style='background:#161b22;border-radius:8px;padding:10px;text-align:center;'>
                              <div style='font-size:10px;color:#8b949e;text-transform:uppercase;'>Entry</div>
                              <div style='font-size:17px;font-weight:700;color:#58a6ff;font-family:monospace;'>₹{result["close"]}</div>
                            </div>
                            <div style='background:#161b22;border-radius:8px;padding:10px;text-align:center;'>
                              <div style='font-size:10px;color:#8b949e;text-transform:uppercase;'>Stop Loss</div>
                              <div style='font-size:17px;font-weight:700;color:#f85149;font-family:monospace;'>₹{result["stop_loss"]}</div>
                            </div>
                            <div style='background:#161b22;border-radius:8px;padding:10px;text-align:center;'>
                              <div style='font-size:10px;color:#8b949e;text-transform:uppercase;'>Target</div>
                              <div style='font-size:17px;font-weight:700;color:#3fb950;font-family:monospace;'>₹{result["target"]}</div>
                            </div>
                          </div>
                          <div class='kv-row'><span class='kv-label'>Risk : Reward</span><span class='kv-val'>{result["risk_reward"]}:1</span></div>
                          <div class='kv-row'><span class='kv-label'>Position size</span><span class='kv-val'>{result["position_size"]} shares</span></div>
                          <div class='kv-row'><span class='kv-label'>Position value</span><span class='kv-val'>₹{result["position_value"]:,}</span></div>
                          <div class='kv-row'><span class='kv-label'>Capital at risk</span><span class='kv-val' style='color:#f85149;'>₹{round(capital*0.02):,}</span></div>
                          <div class='kv-row'><span class='kv-label'>52W High</span><span class='kv-val'>₹{result["high_52w"]:,}</span></div>
                          <div class='kv-row'><span class='kv-label'>52W Low</span><span class='kv-val'>₹{result["low_52w"]:,}</span></div>
                        </div>
                        """, unsafe_allow_html=True)

                    with sc3:
                        checks = [
                            (result["confidence"] >= 62,                     f"Confidence ≥ 62% — ({result['confidence']}%)"),
                            (result["risk_reward"] >= 2.0,                   f"Risk:Reward ≥ 2:1 — ({result['risk_reward']}:1)"),
                            (30 <= result["rsi"] <= 70,                      f"RSI in safe zone — ({result['rsi']})"),
                            (result["volatility"] <= 3.5,                    f"Volatility OK — ({result['volatility']}%/day)"),
                            (0.8 <= result["vol_ratio"] <= 2.5,              f"Volume normal — ({result['vol_ratio']}x avg)"),
                            (result["macd_positive"] and result["signal"]=="BUY" or
                             not result["macd_positive"] and result["signal"]=="SELL" or
                             result["signal"]=="HOLD",                       f"MACD aligned with signal"),
                        ]
                        items_html = ""
                        score = sum(1 for p,_ in checks if p)
                        for passed, label in checks:
                            icon  = "✅" if passed else "❌"
                            color = "#3fb950" if passed else "#f85149"
                            items_html += f"<div style='padding:6px 0;font-size:13px;color:{color};border-bottom:1px solid #21262d;'>{icon} {label}</div>"

                        grade_color = "#3fb950" if score>=5 else ("#e3b341" if score>=3 else "#f85149")
                        grade_label = "Strong" if score>=5 else ("Moderate" if score>=3 else "Weak")
                        st.markdown(f"""
                        <div class='card'>
                          <div class='card-title'>Pre-Trade Checklist</div>
                          <div style='font-size:28px;font-weight:700;color:{grade_color};font-family:monospace;margin-bottom:8px;'>{score}/6 — {grade_label}</div>
                          {items_html}
                        </div>
                        """, unsafe_allow_html=True)

            # ── TAB 4: 5-Day Forecast ──
            with tab_forecast:
                st.markdown(f"<div class='explain'>{EXPLAINERS['forecast']}</div>", unsafe_allow_html=True)
                st.markdown("")

                if not forecasts:
                    st.warning("Forecast unavailable for this ticker.")
                else:
                    # Forecast cards
                    cols_fc = st.columns(5)
                    for i, fc in enumerate(forecasts):
                        chg_c = "#3fb950" if fc["change"] >= 0 else "#f85149"
                        chg_arr = "▲" if fc["change"] >= 0 else "▼"
                        cols_fc[i].markdown(f"""
                        <div class='fc-card'>
                          <div class='fc-day'>Day {fc['day']}</div>
                          <div class='fc-price' style='color:{chg_c};'>₹{fc['price']:,.1f}</div>
                          <div class='fc-range'>₹{fc['low']:,.0f} – ₹{fc['high']:,.0f}</div>
                          <div class='fc-chg' style='color:{chg_c};'>{chg_arr} {abs(fc['change'])}%</div>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("")

                    # Forecast chart
                    today_close = close_now
                    last_date   = df.index[-1]
                    future_dates = [last_date + pd.tseries.offsets.BDay(i) for i in range(1,6)]

                    fig_fc = go.Figure()

                    # Historical last 60 days
                    hist60 = df.tail(60)
                    fig_fc.add_trace(go.Scatter(
                        x=hist60.index, y=hist60["Close"],
                        line=dict(color="#58a6ff", width=2),
                        name="Historical Price"
                    ))

                    fc_prices = [today_close] + [f["price"] for f in forecasts]
                    fc_hi     = [today_close] + [f["high"]  for f in forecasts]
                    fc_lo     = [today_close] + [f["low"]   for f in forecasts]
                    fc_dates  = [last_date]   + future_dates

                    # Confidence band
                    fig_fc.add_trace(go.Scatter(
                        x=fc_dates + fc_dates[::-1],
                        y=fc_hi + fc_lo[::-1],
                        fill="toself", fillcolor="rgba(163,113,247,0.12)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="Forecast Range"
                    ))
                    # Forecast line
                    fig_fc.add_trace(go.Scatter(
                        x=fc_dates, y=fc_prices,
                        line=dict(color="#a371f7", width=2.5, dash="dash"),
                        mode="lines+markers",
                        marker=dict(size=8, color="#a371f7"),
                        name="Forecast"
                    ))
                    # Divider — manual vertical line (avoids Plotly add_vline annotation bug)
                    fig_fc.add_trace(go.Scatter(
                        x=[last_date, last_date],
                        y=[df["Close"].tail(60).min() * 0.98, df["Close"].tail(60).max() * 1.02],
                        mode="lines+text",
                        line=dict(color="#30363d", width=1.5, dash="dot"),
                        text=["", "Today"],
                        textposition="top center",
                        textfont=dict(color="#8b949e", size=11),
                        showlegend=False,
                        name="Today"
                    ))

                    plot_defaults(fig_fc, height=400)
                    fig_fc.update_layout(
                        legend=dict(orientation="h", y=1.06),
                        xaxis_title="", yaxis_title="Price (₹)",
                    )
                    st.plotly_chart(fig_fc, use_container_width=True)

                    # Table
                    fc_df = pd.DataFrame([{
                        "Trading Day": f"Day {f['day']}",
                        "Predicted Price": f"₹{f['price']:,.2f}",
                        "Low Estimate":    f"₹{f['low']:,.2f}",
                        "High Estimate":   f"₹{f['high']:,.2f}",
                        "Change from today": f"{f['change']:+.2f}%",
                    } for f in forecasts])
                    st.dataframe(fc_df, use_container_width=True, hide_index=True)

            # ── TAB 5: Learn / Explain ──
            with tab_learn:
                st.markdown("### 📚 What do all these numbers mean?")
                st.markdown("*Click each section to learn — designed for beginners.*")

                with st.expander("📊 What is a Candlestick chart?"):
                    st.markdown("""
A candlestick shows the price activity in a single day:
- **Green candle** = closing price was **higher** than opening price (good day 📈)
- **Red candle** = closing price was **lower** than opening price (bad day 📉)
- The **thin lines** (wicks) show the highest and lowest price of the day
- The **thick body** shows opening and closing price
                    """)

                with st.expander("📈 What are Moving Averages (MA 20, MA 50, MA 200)?"):
                    st.markdown("""
A moving average smooths out the price to show the overall trend:
- **MA 20** (yellow) = average of last 20 days — short-term trend
- **MA 50** (blue) = average of last 50 days — medium-term trend
- **MA 200** (purple) = average of last 200 days — long-term trend

**Golden rule:** When price is **above** the MA line → uptrend ✅. When **below** → downtrend ⚠️
                    """)

                with st.expander("📉 What is RSI?"):
                    st.markdown(EXPLAINERS["rsi"])

                with st.expander("📉 What is MACD?"):
                    st.markdown(EXPLAINERS["macd"])

                with st.expander("📊 What are Bollinger Bands?"):
                    st.markdown(EXPLAINERS["bollinger"])

                with st.expander("🎯 What is Stop Loss and Target?"):
                    st.markdown(EXPLAINERS["stop_target"])

                with st.expander("🔮 How does the 5-Day Forecast work?"):
                    st.markdown(EXPLAINERS["forecast"])

                with st.expander("📐 What is Risk:Reward (R:R)?"):
                    st.markdown("""
If R:R is **2.5:1**, it means:
- You risk ₹1 to potentially make ₹2.50
- Even if you're right only 50% of the time, you'll still be profitable

**Rule of thumb:** Never take a trade with R:R below **2:1**.
                    """)

                with st.expander("💰 What is Position Sizing?"):
                    st.markdown(f"""
Position sizing answers: **how many shares should I buy?**

We use the **2% rule** — never risk more than 2% of your total capital on one trade.

Example with your capital of ₹{capital:,}:
- 2% = ₹{capital*0.02:,.0f} maximum loss allowed per trade
- If stop loss is ₹50 away from entry → buy ₹{capital*0.02:,.0f} ÷ ₹50 = **{int(capital*0.02/50)} shares**

This way even 5 losing trades in a row only costs you 10% of capital.
                    """)


# ══════════════════════════════════════════════════════════════════════════
# PAGE 3 — SCANNER
# ══════════════════════════════════════════════════════════════════════════
elif page == "📊  Market Scanner":
    st.markdown("## 📊 Market Scanner")
    st.markdown("<div class='explain'>Scan an entire sector at once. Get BUY / SELL / HOLD signals for all stocks in that sector.</div>", unsafe_allow_html=True)
    st.markdown("")

    sec_choice = st.selectbox("Choose sector to scan", list(SECTORS.keys()))
    tickers_to_scan = SECTORS[sec_choice]

    if st.button(f"🚀 Scan {sec_choice}", type="primary", use_container_width=True):
        results = []
        prog    = st.progress(0)
        status  = st.empty()
        for i, sym in enumerate(tickers_to_scan):
            status.text(f"Analysing {sym} …")
            try:
                eng = get_engine(sym)
                res = eng.signal()
                q   = get_quote(sym)
                res["price"]  = q.get("close", res["close"])
                res["change"] = q.get("change", res["day_change"])
                results.append(res)
            except Exception as e:
                pass
            prog.progress((i+1)/len(tickers_to_scan))
        prog.empty(); status.empty()
        st.session_state["scan_results"] = results

    results = st.session_state.get("scan_results", [])
    if results:
        buys  = sum(1 for r in results if r["signal"]=="BUY")
        sells = sum(1 for r in results if r["signal"]=="SELL")
        holds = sum(1 for r in results if r["signal"]=="HOLD")

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Scanned", len(results))
        c2.metric("🟢 BUY",  buys)
        c3.metric("🔴 SELL", sells)
        c4.metric("🟡 HOLD", holds)

        # Summary pie
        fig_pie = go.Figure(go.Pie(
            labels=["BUY","HOLD","SELL"], values=[buys, holds, sells],
            marker_colors=["#3fb950","#e3b341","#f85149"], hole=0.6,
            textinfo="label+value"
        ))
        fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#8b949e",
                              height=220, margin=dict(l=0,r=0,t=0,b=0))
        st.plotly_chart(fig_pie, use_container_width=True)

        # Table
        rows = []
        for r in results:
            name = next((n for n,s in POPULAR_NSE.items() if s==r["ticker"]), r["ticker"])
            rows.append({
                "Company": name, "Ticker": r["ticker"],
                "Price ₹": r["price"], "Today": f"{r['change']:+.2f}%",
                "Signal": r["signal"], "Confidence": r["confidence"],
                "RSI": r["rsi"], "Volatility": r["volatility"],
                "R:R": r["risk_reward"], "Stop ₹": r["stop_loss"],
                "Target ₹": r["target"],
            })
        scan_df = pd.DataFrame(rows).sort_values("Confidence", ascending=False)

        def _sig_color(v):
            return {"BUY":"color:#3fb950;font-weight:600","SELL":"color:#f85149;font-weight:600","HOLD":"color:#e3b341"}.get(v,"")
        def _chg_color(v):
            try:
                return "color:#3fb950" if float(v.replace("%","")) >= 0 else "color:#f85149"
            except:
                return ""

        styled = (scan_df.style
                  .applymap(_sig_color, subset=["Signal"])
                  .applymap(_chg_color, subset=["Today"])
                  .format({"Price ₹":"₹{:,.2f}","Confidence":"{:.1f}%",
                            "RSI":"{:.1f}","Volatility":"{:.2f}%",
                            "R:R":"{:.1f}","Stop ₹":"₹{:,.2f}","Target ₹":"₹{:,.2f)"}))
        st.dataframe(styled, use_container_width=True, height=380)

        # Scatter
        st.markdown("### Confidence vs RSI")
        sdf = pd.DataFrame(rows)
        sdf["Confidence"] = pd.to_numeric(sdf["Confidence"])
        fig_sc = px.scatter(sdf, x="RSI", y="Confidence", color="Signal",
                            color_discrete_map={"BUY":"#3fb950","SELL":"#f85149","HOLD":"#e3b341"},
                            hover_data=["Company","Price ₹","R:R"], text="Company")
        fig_sc.update_traces(textposition="top center", textfont_size=9, marker_size=10)
        fig_sc.add_hrect(y0=62, y1=100, fillcolor="rgba(63,185,80,0.04)", line_width=0)
        fig_sc.add_hline(y=62, line_dash="dot", line_color="#3fb950",
                         annotation_text="Confidence threshold 62%", annotation_font_size=10)
        plot_defaults(fig_sc, height=380)
        st.plotly_chart(fig_sc, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# PAGE 4 — PORTFOLIO
# ══════════════════════════════════════════════════════════════════════════
elif page == "💼  My Portfolio":
    st.markdown("## 💼 My Portfolio")
    st.markdown("<div class='explain'>Track all your holdings, live P&L, and allocation in one place.</div>", unsafe_allow_html=True)

    # Add stock form
    with st.expander("➕ Add a new holding"):
        ac1, ac2, ac3, ac4 = st.columns([2,1,1,1])
        new_sym   = ac1.text_input("Ticker (e.g. RELIANCE.NS)", key="p_sym")
        new_qty   = ac2.number_input("Quantity", min_value=1, value=10, key="p_qty")
        new_price = ac3.number_input("Avg Buy Price ₹", min_value=0.1, value=100.0, key="p_price")
        ac4.markdown("<br>", unsafe_allow_html=True)
        if ac4.button("Add", use_container_width=True):
            t = new_sym.strip().upper()
            name = next((n for n,s in POPULAR_NSE.items() if s==t), t)
            st.session_state.portfolio[t] = {"name": name, "qty": new_qty, "avg": new_price}
            st.success(f"Added {name}")

    if not st.session_state.portfolio:
        st.info("No holdings yet. Add stocks above.")
    else:
        rows = []; total_inv = total_cur = 0
        for sym, h in st.session_state.portfolio.items():
            q = get_quote(sym)
            if not q: continue
            inv = h["qty"] * h["avg"]
            cur = h["qty"] * q["close"]
            pnl = cur - inv
            pnl_pct = pnl / inv * 100
            total_inv += inv; total_cur += cur
            rows.append({
                "Stock": h["name"], "Ticker": sym, "Qty": h["qty"],
                "Avg Cost": h["avg"], "CMP": q["close"],
                "Invested": round(inv,2), "Current": round(cur,2),
                "P&L ₹": round(pnl,2), "P&L %": round(pnl_pct,2),
                "Today %": q["change"],
            })

        total_pnl = total_cur - total_inv
        total_pct = total_pnl / total_inv * 100 if total_inv > 0 else 0

        mc1,mc2,mc3,mc4 = st.columns(4)
        mc1.metric("Invested",  f"₹{total_inv:,.0f}")
        mc2.metric("Current",   f"₹{total_cur:,.0f}", f"{total_pct:+.2f}%")
        mc3.metric("Total P&L", f"₹{total_pnl:,.0f}", f"{total_pct:+.2f}%")
        mc4.metric("Positions", len(rows))

        pdf = pd.DataFrame(rows)

        def _pnl_c(v):
            return "color:#3fb950" if v >= 0 else "color:#f85149"

        st.dataframe(
            pdf.style.applymap(_pnl_c, subset=["P&L ₹","P&L %","Today %"])
               .format({"Avg Cost":"₹{:.2f}","CMP":"₹{:.2f}","Invested":"₹{:,.0f}",
                        "Current":"₹{:,.0f}","P&L ₹":"₹{:,.0f}",
                        "P&L %":"{:+.2f}%","Today %":"{:+.2f}%"}),
            use_container_width=True, hide_index=True
        )

        col_pie, col_bar = st.columns(2)
        with col_pie:
            st.markdown("### Allocation")
            fig_a = go.Figure(go.Pie(labels=pdf["Stock"], values=pdf["Current"], hole=0.5, textinfo="label+percent"))
            fig_a.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#8b949e",
                                height=320, margin=dict(l=0,r=0,t=0,b=0))
            st.plotly_chart(fig_a, use_container_width=True)

        with col_bar:
            st.markdown("### P&L per Stock")
            bar_c = ["#3fb950" if v>=0 else "#f85149" for v in pdf["P&L %"]]
            fig_b = go.Figure(go.Bar(x=pdf["Stock"], y=pdf["P&L %"],
                                     marker_color=bar_c, text=pdf["P&L %"],
                                     texttemplate="%{text:+.2f}%"))
            plot_defaults(fig_b, height=320)
            fig_b.update_layout(showlegend=False, yaxis_title="P&L %")
            st.plotly_chart(fig_b, use_container_width=True)

        if st.button("🗑️ Clear Portfolio"):
            st.session_state.portfolio = {}
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════
# PAGE 5 — ALERTS
# ══════════════════════════════════════════════════════════════════════════
elif page == "🔔  Alerts":
    st.markdown("## 🔔 Alerts")

    ac1, ac2 = st.columns([3,1])
    with ac1:
        mon_tickers = st.multiselect(
            "Tickers to monitor",
            list(POPULAR_NSE.values()),
            default=["RELIANCE.NS","TCS.NS","HDFCBANK.NS"],
            format_func=lambda s: next((n for n,x in POPULAR_NSE.items() if x==s), s)
        )
    with ac2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔔 Run Scan", type="primary", use_container_width=True):
            new_a = []
            prog  = st.progress(0)
            for i, sym in enumerate(mon_tickers):
                try:
                    eng = get_engine(sym)
                    res = eng.signal()
                    fired = st.session_state.alerts_eng.evaluate(res)
                    new_a.extend(fired)
                except:
                    pass
                prog.progress((i+1)/len(mon_tickers))
            prog.empty()
            st.session_state.all_alerts = new_a + st.session_state.all_alerts

    alerts = st.session_state.all_alerts
    if not alerts:
        st.info("No alerts yet. Click 'Run Scan' above.")
    else:
        d = sum(1 for a in alerts if a["level"]=="danger")
        w = sum(1 for a in alerts if a["level"]=="warning")
        s = sum(1 for a in alerts if a["level"]=="success")

        c1,c2,c3 = st.columns(3)
        c1.metric("🔴 Critical", d)
        c2.metric("🟡 Warning",  w)
        c3.metric("🟢 Info",     s)
        st.markdown("---")

        for a in alerts[:60]:
            icon = {"danger":"🔴","warning":"🟡","success":"🟢","info":"🔵"}.get(a["level"],"⚪")
            st.markdown(f"""
            <div class='al-{a["level"]}'>
              {icon} <b>{a["ticker"]}</b> — {a["msg"]}
              <span style='float:right;color:#8b949e;font-size:11px;'>{a["time"]}</span>
            </div>""", unsafe_allow_html=True)

        if st.button("🗑️ Clear Alerts"):
            st.session_state.all_alerts = []
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════
# PAGE 6 — LEARN
# ══════════════════════════════════════════════════════════════════════════
elif page == "📚  Learn":
    st.markdown("## 📚 Stock Market Basics — For Beginners")
    st.markdown("<div class='explain'>You don't need to be an expert to use this dashboard. This page explains everything.</div>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 🔤 Glossary")
    terms = [
        ("NSE", "National Stock Exchange — the main exchange where Indian stocks trade (suffix: .NS)"),
        ("BSE", "Bombay Stock Exchange — older exchange, same stocks (suffix: .BO)"),
        ("Nifty 50", "Index of top 50 companies on NSE. Shows how the overall market is doing."),
        ("Sensex", "Index of top 30 companies on BSE. Similar to Nifty."),
        ("Market Cap", "Total value of a company = share price × number of shares"),
        ("Volume", "Number of shares traded that day. High volume = more activity."),
        ("Candlestick", "Chart showing open, high, low, close price for each day."),
        ("Moving Average", "Average price over N days — smooths out noise, shows trend."),
        ("RSI", "Momentum indicator: >70 overbought, <30 oversold."),
        ("MACD", "Trend strength indicator. Green bars = bullish, red bars = bearish."),
        ("Bollinger Bands", "Volatility bands. Price touching upper = stretched, lower = cheap."),
        ("Stop Loss", "A pre-set exit price to limit your loss. ALWAYS use one."),
        ("Target", "Your profit exit point — where you'll sell to take gains."),
        ("R:R (Risk:Reward)", "How much you gain per ₹1 risked. Aim for 2:1 or better."),
        ("Bull Market", "Market going UP for an extended period. Good time for buying."),
        ("Bear Market", "Market going DOWN. Caution needed."),
        ("Position Size", "How many shares to buy — calculated using the 2% risk rule."),
        ("Volatility", "How much the price swings daily. High vol = higher risk."),
        ("52-Week High/Low", "Highest and lowest price in the past 1 year. Key reference levels."),
    ]
    for term, definition in terms:
        st.markdown(f"""
        <div style='padding:10px 0;border-bottom:1px solid #21262d;font-size:13px;'>
          <span style='color:#58a6ff;font-weight:600;font-family:"JetBrains Mono",monospace;min-width:200px;display:inline-block;'>{term}</span>
          <span style='color:#c9d1d9;'>{definition}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📐 The 2% Rule — How Much to Invest")
    st.markdown(f"""
    <div class='explain'>
    Never risk more than <b>2% of your total capital</b> on a single trade.<br><br>
    With ₹{capital:,} capital:<br>
    • Max loss per trade = <b>₹{capital*0.02:,.0f}</b><br>
    • If stop loss is ₹100 below entry → buy <b>{int(capital*0.02/100)} shares</b><br>
    • If stop loss is ₹50 below entry → buy <b>{int(capital*0.02/50)} shares</b><br>
    • If stop loss is ₹20 below entry → buy <b>{int(capital*0.02/20)} shares</b><br><br>
    This means even 10 losing trades in a row only costs you 20% of capital — not everything.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚠️ Important Disclaimer")
    st.markdown("""
    <div style='background:rgba(248,81,73,0.08);border:1px solid #f85149;border-radius:10px;padding:16px 20px;font-size:13px;line-height:1.8;color:#c9d1d9;'>
    <b style='color:#f85149;'>Please read before trading:</b><br>
    • This tool uses a Random Forest ML model trained on historical price patterns.<br>
    • Past patterns do NOT guarantee future performance.<br>
    • The model accuracy ranges 50–58% — better than random, but not perfect.<br>
    • Always use a stop loss. Never invest money you cannot afford to lose.<br>
    • Paper trade (simulate without real money) for at least 1–2 months before using real capital.<br>
    • This dashboard is for <b>educational and informational purposes only</b> — not financial advice.
    </div>
    """, unsafe_allow_html=True)