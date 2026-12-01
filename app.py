from __future__ import annotations

import streamlit as st


st.set_page_config(
    page_title="HAND GESTURE AI",
    page_icon="✋",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #f4f0ff;
        --muted: #aaa4bd;
        --panel: #171522;
        --panel-soft: #1d1a2b;
        --line: rgba(195, 176, 255, .13);
        --lavender: #c4b5fd;
        --violet: #8b5cf6;
    }
    .stApp {
        color: var(--ink);
        background:
            radial-gradient(ellipse at 82% 0%, rgba(107, 62, 173, .17), transparent 34%),
            linear-gradient(145deg, #100f17 0%, #151321 55%, #100f17 100%);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #171421 0%, #12111b 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1 {
        color: var(--lavender);
        letter-spacing: .08em;
        font-size: 1.15rem;
    }
    h1, h2, h3 { color: #f4f0ff; letter-spacing: -.025em; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(35, 31, 51, .92), rgba(24, 22, 35, .92));
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px 20px;
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--lavender); }
    [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] {
        gap: 1rem;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid rgba(196, 181, 253, .28);
        background: linear-gradient(100deg, #7550cf, #8b5cf6);
        color: white;
        font-weight: 600;
        transition: filter .15s ease, transform .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        filter: brightness(1.12);
        border-color: var(--lavender);
        transform: translateY(-1px);
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-baseweb="tab-list"] { gap: .35rem; }
    [data-baseweb="tab"] {
        background: rgba(35, 31, 51, .65);
        border-radius: 10px 10px 0 0;
    }
    hr { border-color: var(--line); }
    .hero-kicker {
        color: #c4b5fd;
        text-transform: uppercase;
        letter-spacing: .22em;
        font-size: .76rem;
        font-weight: 700;
    }
    .hero-title {
        font-size: clamp(2.2rem, 5vw, 3.6rem);
        line-height: 1.03;
        font-weight: 800;
        margin: .35rem 0 .65rem;
        background: linear-gradient(100deg, #fff 5%, #c4b5fd 55%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle { color: #b8b2c8; font-size: 1.02rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("# HAND GESTURE AI")
st.sidebar.caption("REAL-TIME CLASSIFICATION SYSTEM")

pages = [
    st.Page("pages/1_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Dataset_Manager.py", title="Dataset Management", icon=":material/add_a_photo:"),
    st.Page("pages/3_Dataset_Explorer.py", title="Dataset Explorer", icon=":material/table_view:"),
    st.Page("pages/4_Model_Training.py", title="Model Training", icon=":material/model_training:"),
    st.Page("pages/5_Live_Prediction.py", title="Live Prediction", icon=":material/videocam:"),
    st.Page("pages/6_Model_Information.py", title="Model Information", icon=":material/analytics:"),
]

selected_page = st.navigation(pages, position="sidebar")
camera = st.session_state.get("_hand_camera")
camera_mode = st.session_state.get("_camera_mode")
expected_page = {
    "collection": "Dataset Management",
    "prediction": "Live Prediction",
}.get(camera_mode)
if camera is not None and selected_page.title != expected_page:
    camera.close()
    st.session_state.pop("_hand_camera", None)
    st.session_state.pop("_camera_mode", None)
selected_page.run()
