
import os
import sys
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = APP_DIR
PLOTS_DIR = os.path.join(PROJECT_DIR, "output", "plots")
MODELS_DIR = os.path.join(PROJECT_DIR, "output", "models")
SRC_DIR = os.path.join(PROJECT_DIR, "src")
sys.path.insert(0, SRC_DIR)

st.set_page_config(
    page_title="ICU Ventilation Predictor",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700;800;900&family=Source+Serif+4:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Source Serif 4', 'Times New Roman', Times, serif !important; }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Playfair Display', 'Times New Roman', Times, serif !important;
        color:
    }

    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Force light background and dark text globally */
    .stApp {
        background-color:
        color:
    }
    .stApp p, .stApp span, .stApp li, .stApp div, .stApp label,
    .stApp .stMarkdown, .stApp .stMarkdown p, .stApp .stMarkdown span,
    .stApp .stMarkdown li, .stApp .stMarkdown div,
    .stApp blockquote, .stApp blockquote p,
    .stApp code, .stApp small, .stApp b, .stApp i, .stApp strong, .stApp em {
        color:
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color:
        border-right: 1px solid
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] div,
    [data-testid="stSidebar"] label {
        color:
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4, [data-testid="stSidebar"] h5 {
        color:
    }
    [data-testid="stSidebar"] hr {
        border-color:
    }
    [data-testid="stSidebar"] .stRadio label span {
        color:
    }

    /* Stat cards */
    .stat-card {
        background-color:
        border: 1px solid
        border-radius: 8px;
        padding: 20px;
        text-align: center;
    }
    .stat-card .stat-val {
        font-size: 2.2rem;
        font-weight: 700;
        color:
    }
    .stat-card .stat-lbl {
        font-size: 0.85rem;
        color:
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
        margin-top: 4px;
    }

    /* Winner card - white text on blue */
    .winner-card {
        background-color:
        border-radius: 8px;
        padding: 24px;
        text-align: center;
    }
    .winner-card, .winner-card * {
        color:
    }
    .winner-card .wc-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color:
    }
    .winner-card .wc-name {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 6px 0;
        color:
    }
    .winner-card .wc-stats {
        font-size: 0.9rem;
        color:
    }

    /* Info card */
    .info-card {
        background-color:
        border: 1px solid
        border-radius: 8px;
        padding: 18px;
    }
    .info-card, .info-card * {
        color:
    }

    /* Model cards */
    .model-card {
        background-color:
        border: 1px solid
        border-radius: 8px;
        padding: 20px;
        text-align: center;
    }
    .model-card, .model-card * {
        color:
    }
    .model-card h4 {
        color:
    }

    /* Pipeline step */
    .pipe-step {
        background-color:
        border-left: 3px solid
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    .pipe-step, .pipe-step * {
        color:
    }
    .pipe-step .ps-num {
        font-weight: 700;
        color:
        font-size: 0.8rem;
    }

    /* Prediction cards */
    .pred-pos {
        background-color:
        border: 2px solid
        border-radius: 8px;
        padding: 20px;
        text-align: center;
    }
    .pred-pos, .pred-pos * {
        color:
    }
    .pred-neg {
        background-color:
        border: 2px solid
        border-radius: 8px;
        padding: 20px;
        text-align: center;
    }
    .pred-neg, .pred-neg * {
        color:
    }
    .pred-name { font-size: 1rem; font-weight: 600; color:
    .pred-lbl { font-size: 1.2rem; font-weight: 700; margin: 6px 0; }
    .pred-prob { font-size: 1.8rem; font-weight: 700; }

    /* Feature row */
    .feat-row {
        display: flex;
        align-items: center;
        padding: 8px 0;
        border-bottom: 1px solid
    }
    .feat-row, .feat-row * {
        color:
    }
    .feat-num {
        background-color:
        color: white !important;
        border-radius: 50%;
        width: 26px; height: 26px;
        display: flex; align-items: center; justify-content: center;
        font-size: 0.75rem; font-weight: 700;
        margin-right: 12px; flex-shrink: 0;
    }

    /* CV card */
    .cv-card {
        background-color:
        border: 1px solid
        border-radius: 8px;
        padding: 18px;
        text-align: center;
    }
    .cv-card, .cv-card * {
        color:
    }

    /* Tabs - force dark text */
    .stTabs [data-baseweb="tab-list"] { gap: 2px; }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-weight: 500;
        color:
    }

    /* Button - broad selectors for all Streamlit versions */
    .stButton > button,
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"],
    button[kind="primary"],
    [data-testid="stBaseButton-primary"] {
        background-color:
        color:
        border: none !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 12px 24px !important;
        border-radius: 6px !important;
    }
    .stButton > button *,
    .stButton > button p,
    .stButton > button span,
    .stButton > button div {
        color:
    }
    .stButton > button:hover,
    .stButton > button[kind="primary"]:hover,
    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {
        background-color:
        color:
    }

    /* Misc label text for sidebar items */
    .sub-lbl { color:

    hr { border-color:

    /* Force dark text on streamlit native elements */
    .stAlert p, .stAlert span { color: inherit !important; }
    [data-testid="stMetricValue"] { color:
    [data-testid="stMetricLabel"] { color:
    [data-testid="stCaptionContainer"] p { color:
</style>
    MIMIC-III Demo v1.4  
    100 patients, 136 ICU stays  
    79 engineered features
            <div class="stat-card">
                <div class="stat-val">{val}</div>
                <div class="stat-lbl">{lbl}</div>
            </div>
        > Predict whether an ICU patient will require **mechanical ventilation**
        > using clinical data from the MIMIC-III database, comparing **three ML approaches**
        > with a focus on interpretability.
            <div class="pipe-step">
                <span class="ps-num">STEP {num}</span><br>
                {text}
            </div>
        <div class="winner-card">
            <div class="wc-label">Recommended</div>
            <div class="wc-name">Random Forest</div>
            <div class="wc-stats">
                ROC-AUC: <b>0.979</b> &nbsp;|&nbsp; F1: <b>0.897</b><br>
                Precision: <b>1.000</b> &nbsp;|&nbsp; Recall: <b>0.813</b>
            </div>
        </div>
        <div class="info-card">
            <b>Predicting ICU Interventions</b><br>
            <small>A Transparent Decision Support Model Based on
            Multivariate Time Series Graph Convolutional Neural Network</small><br><br>
            <small><i>Xu et al., IEEE JBHI 2024</i></small>
        </div>
            <div style="padding:6px 0;border-bottom:1px solid
                <b>{name}</b><br>
                <small style="color:
            </div>
            <div class="stat-card" style="margin-bottom:12px">
                <div class="stat-val">76</div>
                <div class="stat-lbl">Ventilated (55.9%)</div>
            </div>
            <div class="stat-card">
                <div class="stat-val">60</div>
                <div class="stat-lbl">Not Ventilated (44.1%)</div>
            </div>
            <div class="info-card">
                <b>Insight:</b> Target is reasonably balanced.
                No aggressive oversampling needed.
            </div>
            <div class="info-card">
                <b>Finding:</b> Ventilated patients skew older (60-90 range).
                Age is a moderate predictor.
            </div>
            <div class="info-card">
                <b>Finding:</b> MICU (Medical ICU) has the most ventilated patients.
                CCU has relatively fewer.
            </div>
        <div class="model-card">
            <h4>Random Forest</h4>
            <p style="color:
            <p><b>100</b> trees, depth <b>5</b><br>
            Features: <b>log2</b><br>
            CV F1: <b>0.843</b></p>
        </div>
        <div class="model-card">
            <h4>XGBoost</h4>
            <p style="color:
            <p><b>200</b> rounds, depth <b>7</b><br>
            LR: <b>0.1</b>, subsample: <b>0.9</b><br>
            CV F1: <b>0.785</b></p>
        </div>
        <div class="model-card">
            <h4>Neural Network</h4>
            <p style="color:
            <p><b>128, 64, 32</b> neurons<br>
            ReLU, Adam, Early Stopping<br>
            CV F1: <b>0.799</b></p>
        </div>
            <div class="feat-row">
                <span class="feat-num">{i}</span>
                <div>
                    <code>{feat}</code><br>
                    <small style="color:
                </div>
            </div>
        <div class="info-card" style="margin-bottom:10px">
            <b>Low SpO2</b> -- Oxygen deprivation -- Ventilation needed
        </div>
        <div class="info-card" style="margin-bottom:10px">
            <b>High lactate</b> -- Tissue hypoperfusion -- Critical illness
        </div>
        <div class="info-card" style="margin-bottom:10px">
            <b>Longer ICU stay</b> -- Sicker patients -- More interventions
        </div>
        <div class="info-card">
            <b>Respiratory rate changes</b> -- Breathing difficulty -- Ventilation
        </div>
        <div class="cv-card">
            <h4>Random Forest</h4>
            <p style="color:
            <p><b>F1: 0.843 +/- 0.061</b></p>
        </div>
        <div class="cv-card">
            <h4>Neural Network</h4>
            <p style="color:
            <p><b>AUC: 0.848 +/- 0.049</b></p>
        </div>
        <div class="cv-card">
            <h4>XGBoost</h4>
            <p style="color:
            <p><b>F1: 0.785 +/- 0.040</b></p>
        </div>
                <div class="{card_class}">
                    <div class="pred-name">{name}</div>
                    <div class="pred-lbl" style="color:{color}">{label}</div>
                    <div class="pred-prob" style="color:{color}">{prob:.1%}</div>
                </div>
