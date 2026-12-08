import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

NEON = "#00d4ff"
NEON_COLORS = ["#00d4ff", "#3a7bff", "#7c4dff", "#00ffa3", "#ff4ecd", "#ffd24d"]


def apply():
    """Call once at the top of app.py, after st.set_page_config."""
    # ---------- charts ----------
    plt.rcParams.update({
        "figure.facecolor": "#0b1220",
        "axes.facecolor": "#0b1220",
        "savefig.facecolor": "#0b1220",
        "axes.edgecolor": "#1f4fff",
        "axes.labelcolor": "#bfe6ff",
        "axes.titlecolor": "#00d4ff",
        "axes.titleweight": "bold",
        "xtick.color": "#9cc9ec",
        "ytick.color": "#9cc9ec",
        "text.color": "#e6f4ff",
        "grid.color": "#16315c",
        "legend.facecolor": "#0b1220",
        "legend.edgecolor": "#1f4fff",
        "axes.prop_cycle": plt.cycler(color=NEON_COLORS),
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    sns.set_palette(NEON_COLORS)

    # ---------- page style ----------
    st.markdown("""
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 0%, #0a1a3a 0%, #05080f 45%, #02040a 100%);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 1.5rem; max-width: 1200px; }

    /* sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #07101f 0%, #02050c 100%);
        border-right: 1px solid #0e3a73;
        box-shadow: 4px 0 24px rgba(0, 150, 255, 0.15);
    }

    /* headings */
    h1, h2, h3 { color: #e6f4ff; letter-spacing: 0.3px; }
    h2, h3 { text-shadow: 0 0 12px rgba(0, 212, 255, 0.45); }

    /* metric cards */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #0b1830, #070d1a);
        border: 1px solid #0e5ea8;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 0 18px rgba(0, 170, 255, 0.25);
    }
    [data-testid="stMetricValue"] { color: #00d4ff; text-shadow: 0 0 10px #00d4ff88; }
    [data-testid="stMetricLabel"] { color: #9cc9ec; }

    /* buttons */
    .stButton > button {
        background: linear-gradient(90deg, #0066ff, #00d4ff);
        color: #02040a; font-weight: 700; border: none;
        border-radius: 10px; padding: 0.6rem 1.6rem;
        box-shadow: 0 0 16px rgba(0, 212, 255, 0.6);
        transition: all .2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 0 28px rgba(0, 212, 255, 0.95);
        color: #000;
    }

    /* tables, images, alerts */
    [data-testid="stDataFrame"], .stPlotlyChart, [data-testid="stImage"] {
        border: 1px solid #0e3a73; border-radius: 12px;
        box-shadow: 0 0 14px rgba(0, 120, 255, 0.2);
    }
    [data-testid="stPyplot"] img, [data-testid="stImage"] img {
        border-radius: 12px; border: 1px solid #0e3a73;
        box-shadow: 0 0 16px rgba(0, 140, 255, 0.25);
    }
    [data-testid="stAlert"] {
        background: #0b1830; border: 1px solid #0e5ea8; border-radius: 12px;
    }

    /* select boxes and sliders */
    [data-baseweb="select"] > div { background: #0b1830; border-color: #0e5ea8; }
    .stSlider [role="slider"] { background: #00d4ff; box-shadow: 0 0 10px #00d4ff; }

    /* hero banner */
    .hero {
        padding: 26px 30px; border-radius: 18px; margin-bottom: 22px;
        background: linear-gradient(120deg, #06142e 0%, #0a2a5e 55%, #0b1220 100%);
        border: 1px solid #0e6fd1;
        box-shadow: 0 0 30px rgba(0, 150, 255, 0.35), inset 0 0 40px rgba(0, 100, 255, 0.12);
    }
    .hero h1 {
        margin: 0; font-size: 2.1rem; color: #fff;
        text-shadow: 0 0 8px #00d4ff, 0 0 22px #0077ff;
    }
    .hero p { margin: 6px 0 0 0; color: #9cc9ec; font-size: 1rem; }
    hr { border-color: #0e3a73; }
    </style>
    """, unsafe_allow_html=True)


def hero(title, subtitle=""):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)