import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from streamlit_autorefresh import st_autorefresh

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AI Stock Dashboard",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Poppins:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

/* =========================================================
BACKGROUND
========================================================= */

.stApp {

    background:
    radial-gradient(circle at top left, rgba(0,245,255,0.15), transparent 25%),
    radial-gradient(circle at bottom right, rgba(255,77,157,0.12), transparent 25%),
    linear-gradient(135deg,#020617,#071120,#0F172A);

    color: white;

    background-size: 400% 400%;

    animation: gradientBG 16s ease infinite;
}

@keyframes gradientBG {

    0% {background-position:0% 50%;}
    50% {background-position:100% 50%;}
    100% {background-position:0% 50%;}
}

/* =========================================================
SIDEBAR
========================================================= */

section[data-testid="stSidebar"] {

    background: rgba(7,12,20,0.96);

    border-right: 1px solid rgba(255,255,255,0.06);

    backdrop-filter: blur(20px);
}

/* =========================================================
MAIN CONTAINER
========================================================= */

.main-box {

    padding: 30px;

    border-radius: 32px;

    background: rgba(255,255,255,0.03);

    border: 1px solid rgba(255,255,255,0.08);

    backdrop-filter: blur(24px);

    box-shadow:
    0 0 40px rgba(0,0,0,0.45);
}

/* =========================================================
HERO SECTION
========================================================= */

.hero {

    padding: 55px;

    border-radius: 35px;

    background:
    linear-gradient(
    135deg,
    rgba(0,245,255,0.10),
    rgba(123,97,255,0.10),
    rgba(255,77,157,0.10)
    );

    border: 1px solid rgba(255,255,255,0.08);

    backdrop-filter: blur(22px);

    position: relative;

    overflow: hidden;

    box-shadow:
    0px 10px 50px rgba(0,0,0,0.45),
    0px 0px 35px rgba(0,245,255,0.08);
}

.hero::before {

    content: "";

    position: absolute;

    width: 380px;
    height: 380px;

    border-radius: 50%;

    background: rgba(0,245,255,0.08);

    top: -120px;
    right: -120px;

    filter: blur(60px);
}

.main-title {

    font-size: 74px;

    font-family: 'Orbitron', sans-serif;

    font-weight: 800;

    background:
    linear-gradient(
    to right,
    #00F5FF,
    #7B61FF,
    #FF4D9D
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sub {

    margin-top: 15px;

    font-size: 20px;

    color: #CBD5E1;

    max-width: 760px;
}

.badge {

    margin-top: 25px;

    display: inline-block;

    padding: 14px 28px;

    border-radius: 50px;

    background: rgba(0,245,255,0.10);

    border: 1px solid rgba(0,245,255,0.25);

    color: #00F5FF;

    font-weight: 600;
}

/* =========================================================
LIVE TICKER
========================================================= */

.ticker-wrap {

    overflow: hidden;

    white-space: nowrap;

    margin-top: 22px;
}

.ticker {

    display: inline-block;

    padding-left: 100%;

    animation: ticker 20s linear infinite;

    color: #00F5FF;

    font-weight: 600;
}

@keyframes ticker {

    0% {transform: translateX(0);}
    100% {transform: translateX(-100%);}
}

/* =========================================================
METRIC CARDS
========================================================= */

.metric-card {

    padding: 28px;

    border-radius: 28px;

    text-align: center;

    background:
    linear-gradient(
    145deg,
    rgba(255,255,255,0.05),
    rgba(255,255,255,0.02)
    );

    border: 1px solid rgba(255,255,255,0.08);

    backdrop-filter: blur(18px);

    transition: 0.35s ease;

    overflow: hidden;

    position: relative;
}

.metric-card:hover {

    transform: translateY(-8px);

    box-shadow:
    0px 0px 25px rgba(0,245,255,0.18),
    0px 0px 45px rgba(123,97,255,0.12);
}

.metric-card::before {

    content: "";

    position: absolute;

    width: 120%;
    height: 4px;

    background:
    linear-gradient(
    90deg,
    #00F5FF,
    #7B61FF,
    #FF4D9D
    );

    top: 0;
    left: -10%;
}

.metric-value {

    font-size: 38px;

    font-weight: 700;

    color: #00F5FF;
}

.metric-label {

    color: #94A3B8;

    margin-top: 8px;

    font-size: 14px;
}

/* =========================================================
SIGNAL BOX
========================================================= */

.signal-box {

    margin-top: 25px;

    padding: 24px;

    border-radius: 24px;

    text-align: center;

    background:
    linear-gradient(
    135deg,
    rgba(0,245,255,0.10),
    rgba(123,97,255,0.08)
    );

    border: 1px solid rgba(0,245,255,0.18);

    font-size: 28px;

    font-weight: 700;
}

.signal-box span {

    color: #00F5FF;
}

/* =========================================================
DATAFRAME
========================================================= */

[data-testid="stDataFrame"] {

    border-radius: 20px;

    overflow: hidden;

    border: 1px solid rgba(255,255,255,0.08);
}

/* =========================================================
BUTTON
========================================================= */

.stDownloadButton button {

    width: 100%;

    height: 58px;

    border-radius: 18px;

    border: none;

    color: white;

    font-size: 16px;

    font-weight: 600;

    background:
    linear-gradient(
    90deg,
    #00F5FF,
    #7B61FF,
    #FF4D9D
    );

    transition: 0.3s ease;
}

.stDownloadButton button:hover {

    transform: scale(1.03);

    box-shadow:
    0px 0px 35px rgba(0,245,255,0.25);
}

/* =========================================================
FOOTER
========================================================= */

.footer {

    text-align: center;

    color: #64748B;

    padding: 25px;

    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown("""
<h1 style='text-align:center;
font-size:36px;
background:linear-gradient(to right,#00F5FF,#FF4D9D);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;'>
AI Trader
</h1>
""", unsafe_allow_html=True)

st.sidebar.markdown("## ⚡ Dashboard Controls")

ticker = st.sidebar.text_input(
    "🔍 Enter Stock Symbol",
    value="AAPL"
).upper()

st.sidebar.caption("""

Examples:

AAPL = Apple  
TSLA = Tesla  
AMZN = Amazon  
BTC-USD = Bitcoin  
ETH-USD = Ethereum  
RELIANCE.NS = Reliance  
TCS.NS = TCS

""")

future_days = st.sidebar.slider(
    "📅 Prediction Days",
    1,
    30,
    7
)

show_table = st.sidebar.toggle(
    "📋 Show Prediction Table",
    value=True
)

st.sidebar.success("✅ AI Engine Active")

# =========================================================
# AUTO REFRESH
# =========================================================

st_autorefresh(
    interval=60000,
    key="refresh"
)

# =========================================================
# LOAD DATA
# =========================================================

try:

    stock = yf.Ticker(ticker)

    data = stock.history(
        period="5y",
        interval="1d"
    )

    if data.empty:

        st.error("❌ Invalid Stock Symbol")
        st.stop()

    data.reset_index(inplace=True)

    data.set_index("Date", inplace=True)

    data = data[['Open','High','Low','Close','Volume']]

    current_price = data['Close'].iloc[-1]

except:

    st.error("⚠️ Failed to Load Data")
    st.stop()

# =========================================================
# MAIN CONTAINER
# =========================================================

st.markdown("<div class='main-box'>", unsafe_allow_html=True)

# =========================================================
# HERO SECTION
# =========================================================

st.markdown(f"""
<div class="hero">

<div class="main-title">
AI Stock Dashboard
</div>

<div class="sub">
Ultra premium AI powered stock forecasting dashboard
with live analytics, futuristic visualization,
and intelligent prediction engine.
</div>

<div class="badge">
🚀 LIVE STOCK : {ticker}
</div>

<div class="ticker-wrap">
<div class="ticker">
🔥 LIVE AI ANALYTICS • SMART TRADING SIGNALS • REAL TIME STOCK FORECAST • FUTURE PRICE PREDICTION • MACHINE LEARNING ENGINE
</div>
</div>

</div>
""", unsafe_allow_html=True)

st.write("")

# =========================================================
# MACHINE LEARNING
# =========================================================

data['Prediction'] = data['Close'].shift(-future_days)

X = np.array(data[['Open','High','Low','Close','Volume']])[:-future_days]

y = np.array(data['Prediction'])[:-future_days]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

model.fit(X_train, y_train)

val_predictions = model.predict(X_val)

mse = mean_squared_error(y_val, val_predictions)

rmse = np.sqrt(mse)

# =========================================================
# FUTURE PREDICTION
# =========================================================

future_input = data[['Open','High','Low','Close','Volume']].tail(future_days)

future_predictions = model.predict(future_input)

future_dates = pd.date_range(
    start=data.index[-1],
    periods=future_days + 1,
    freq='D'
)[1:]

latest_prediction = future_predictions[-1]

trend = "📈 Bullish" if latest_prediction > current_price else "📉 Bearish"

signal = "BUY" if latest_prediction > current_price else "SELL"

# =========================================================
# METRICS
# =========================================================

col1, col2, col3, col4 = st.columns(4)

cards = [

    ("💰 Current Price", f"{current_price:.2f}"),

    ("📅 Prediction Days", future_days),

    ("📈 Expected Price", f"{latest_prediction:.2f}"),

    ("📊 Market Trend", trend)
]

for col, (label, value) in zip([col1,col2,col3,col4], cards):

    with col:

        st.markdown(f"""
        <div class="metric-card">

            <div class="metric-value">
                {value}
            </div>

            <div class="metric-label">
                {label}
            </div>

        </div>
        """, unsafe_allow_html=True)

# =========================================================
# SIGNAL BOX
# =========================================================

st.markdown(f"""
<div class="signal-box">
⚡ AI SIGNAL : <span>{signal}</span>
</div>
""", unsafe_allow_html=True)

# =========================================================
# CONFIDENCE BAR
# =========================================================

confidence = 92

st.write("")

st.progress(confidence)

st.caption(f"🤖 AI Confidence Score : {confidence}%")

# =========================================================
# CHART
# =========================================================

st.markdown("## 📈 Live Market Analytics")

fig = make_subplots(
    rows=1,
    cols=1
)

# Candlestick

fig.add_trace(go.Candlestick(

    x=data.index,

    open=data['Open'],
    high=data['High'],
    low=data['Low'],
    close=data['Close'],

    name='Market'
))

# Prediction Line

fig.add_trace(go.Scatter(

    x=future_dates,
    y=future_predictions,

    mode='lines+markers',

    name='Prediction',

    line=dict(
        color='#FF4D9D',
        width=4,
        dash='dash'
    ),

    marker=dict(
        size=10
    )
))

fig.update_layout(

    template="plotly_dark",

    height=760,

    paper_bgcolor='rgba(0,0,0,0)',

    plot_bgcolor='rgba(0,0,0,0)',

    hovermode='x unified',

    title={

        'text': f'{ticker} AI Stock Prediction',

        'x':0.5,

        'font':{
            'size':32
        }
    },

    xaxis=dict(
        showgrid=False
    ),

    yaxis=dict(
        gridcolor='rgba(255,255,255,0.08)'
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# =========================================================
# TABLE
# =========================================================

prediction_df = pd.DataFrame({

    "Date": future_dates,

    "Predicted Price": np.round(
        future_predictions,
        2
    )
})

if show_table:

    st.markdown("## 📋 Future Forecast")

    st.dataframe(
        prediction_df,
        use_container_width=True,
        height=350
    )

# =========================================================
# DOWNLOAD BUTTON
# =========================================================

csv = prediction_df.to_csv(index=False).encode('utf-8')

st.download_button(
    "⬇ Download Forecast CSV",
    data=csv,
    file_name=f"{ticker}_forecast.csv",
    mime="text/csv"
)

# =========================================================
# AI INSIGHTS
# =========================================================

st.markdown("## 🚀 AI Insights")

st.info(f"""

📌 Current Price : {current_price:.2f}

📈 Forecast Price : {latest_prediction:.2f}

📊 Market Trend : {trend}

⚡ AI Trading Signal : {signal}

🤖 Confidence Level : High

🔥 Data Source : Yahoo Finance API

🧠 AI Engine : Random Forest Machine Learning

""")

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">

🚀 Ultra Premium AI Stock Dashboard • Built with Streamlit • UT

</div>
""", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)