import os
import base64

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
import tensorflow as tf

from PIL import Image, ImageOps
from tensorflow.keras.applications.resnet50 import preprocess_input
from groq import Groq
from supabase import create_client


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="PCOS Insight",
    page_icon="♀️",
    layout="wide",
    initial_sidebar_state="auto"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GROQ_MODEL = "openai/gpt-oss-120b"
ADVISORY_DISCLAIMER = (
    "This AI-generated information is for educational purposes only. "
    "It is not a medical diagnosis or treatment recommendation. "
    "Please consult a qualified healthcare professional."
)

FEATURES = [
    "Hair_Growth", "Blood_Sugar", "Hormonal_Disruption", "AMH",
    "Androgen_Score", "HOMA_IR", "FSH_LH_raw", "Total_Follicles",
    "Follicle_L", "LH", "FSH", "LH_FSH_Ratio", "Cycle_Length",
    "Fast_Food", "TSH", "BP_Diastolic", "BMI", "Progesterone",
    "Marriage_Years", "RR"
]

CLASSES = [
    "Insulin Resistant",
    "Inflammatory",
    "Adrenal",
    "Post-Pill"
]

CNN_CLASSES = ["Normal", "PCO", "Dominant_Follicle"]


def preprocess_ultrasound_image(image):
    """Match the ultrasound CNN notebook preprocessing pipeline."""
    # 1. Convert to grayscale.
    image = image.convert("L")

    # 2. Centre-crop to a square so the aspect ratio matches training.
    width, height = image.size
    min_side = min(width, height)
    left = (width - min_side) // 2
    top = (height - min_side) // 2
    image = image.crop((left, top, left + min_side, top + min_side))

    # 3. Resize to the CNN input size using bicubic interpolation.
    image = image.resize((224, 224), Image.Resampling.BICUBIC)

    # 4. Apply the same intensity equalization used during training.
    image = ImageOps.equalize(image)

    # 5. Convert to RGB float32 and apply ResNet50 preprocessing.
    image_array = np.asarray(image.convert("RGB"), dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array.copy())
    return image_array


CLINICAL_MODEL_PATH = os.path.join(BASE_DIR, "xgboost_model.json")


# ==================================================
# RESPONSIVE LAVENDER THEME
# ==================================================

st.markdown("""
<style>
/* Remove the entire empty Streamlit top header strip, not just its icons */
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
#MainMenu,
.stDeployButton {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
    min-height: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}

/* Keep Streamlit's native sidebar toggle available as the mobile hamburger menu. */
header[data-testid="stHeader"] {
    display: block !important;
    visibility: visible !important;
    height: 2.75rem !important;
    min-height: 2.75rem !important;
    background: transparent !important;
    z-index: 1001 !important;
}
/* Do not hide the toolbar: Streamlit places the sidebar hamburger there
   in some versions. Hide only the deploy/menu decorations above. */
header[data-testid="stHeader"] [data-testid="stToolbar"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
}
/* Dark, high-contrast sidebar hamburger/collapse control.
   Streamlit has used several test IDs for this control across releases. */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebar"] button[kind="header"],
[data-testid="stSidebar"] button[aria-label*="sidebar" i],
header button[aria-label*="sidebar" i] {
    color: #FFFFFF !important;
    background: #352044 !important;
    border: 1px solid #24142F !important;
    border-radius: 10px !important;
    min-width: 44px !important;
    min-height: 44px !important;
    opacity: 1 !important;
    box-shadow: 0 2px 8px rgba(25, 12, 35, .28) !important;
}
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapseButton"] button svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] button svg,
[data-testid="stSidebar"] button[kind="header"] svg,
[data-testid="stSidebar"] button[aria-label*="sidebar" i] svg,
header button[aria-label*="sidebar" i] svg {
    stroke: #FFFFFF !important;
    color: #FFFFFF !important;
    fill: none !important;
    opacity: 1 !important;
    stroke-width: 3px !important;
}
[data-testid="stSidebarCollapseButton"]:hover,
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebarCollapsedControl"] button:hover,
[data-testid="stSidebar"] button[kind="header"]:hover {
    background: #24142F !important;
    border-color: #170D20 !important;
}

/* Prevent a leftover dark band where the header used to be */
[data-testid="stAppViewContainer"] > .main {
    margin-top: 0 !important;
    padding-top: 0 !important;
}

/* ---------- Global page ---------- */
.stApp,
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #FAF8FE 0%, #F1ECFA 100%) !important;
}
.block-container {
    max-width: 1480px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    padding-left: clamp(1.5rem, 4vw, 4rem);
    padding-right: clamp(1.5rem, 4vw, 4rem);
}
h1, h2, h3, h4 {
    color: #604582 !important;
}
p, li, label, [data-testid="stMarkdownContainer"] {
    color: #493B5D;
}
[data-testid="stSidebar"] {
    background: #EAE2F7 !important;
}

/* ---------- Inputs: login, signup and analysis ---------- */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
    color: #30243D !important;
    background-color: #FFFFFF !important;
    border: 1px solid #CDBBE2 !important;
    border-radius: 10px !important;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #786B86 !important;
    opacity: 1 !important;
}
.stTextInput input:focus,
.stNumberInput input:focus,
.stTextArea textarea:focus {
    border: 1.5px solid #8064A8 !important;
    box-shadow: 0 0 0 2px rgba(128, 100, 168, .13) !important;
}
.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stFileUploader label,
.stRadio label {
    color: #493B5D !important;
    font-weight: 600 !important;
}
/* Selectbox selected value and dropdown text */
[data-baseweb="select"] *,
[role="listbox"] *,
[role="option"] {
    color: #30243D !important;
}

/* ---------- Buttons ---------- */
.stButton > button,
.stFormSubmitButton > button {
    background: #8064A8 !important;
    color: #FFFFFF !important;
    border: 1px solid #8064A8 !important;
    border-radius: 11px !important;
    font-weight: 650 !important;
    min-height: 42px;
    transition: background .15s ease, transform .15s ease;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #674B91 !important;
    border-color: #674B91 !important;
    color: #FFFFFF !important;
}
.stButton > button:focus,
.stFormSubmitButton > button:focus {
    box-shadow: 0 0 0 3px rgba(128,100,168,.22) !important;
}

/* ---------- Clear, box-free status and warning messages ---------- */
[data-testid="stAlert"] {
    background: transparent !important;
    border: 0 !important;
    border-left: 3px solid transparent !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    padding: .35rem 0 .35rem .8rem !important;
    margin: .55rem 0 !important;
}
[data-testid="stAlert"] > div {
    background: transparent !important;
    box-shadow: none !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    color: #40334F !important;
    font-weight: 550 !important;
    line-height: 1.55 !important;
}
[data-testid="stAlert"] svg {
    opacity: 1 !important;
}
/* Informational notes: deep lavender text and a subtle accent. */
[data-testid="stAlert"][kind="info"] {
    border-left-color: #8064A8 !important;
}
[data-testid="stAlert"][kind="info"] p,
[data-testid="stAlert"][kind="info"] [data-testid="stMarkdownContainer"] {
    color: #49335F !important;
}
/* Warnings: dark amber text, without a filled warning panel. */
[data-testid="stAlert"][kind="warning"] {
    border-left-color: #B7791F !important;
}
[data-testid="stAlert"][kind="warning"] p,
[data-testid="stAlert"][kind="warning"] [data-testid="stMarkdownContainer"] {
    color: #754B0E !important;
}
/* Errors: accessible dark red text. */
[data-testid="stAlert"][kind="error"] {
    border-left-color: #B43C4B !important;
}
[data-testid="stAlert"][kind="error"] p,
[data-testid="stAlert"][kind="error"] [data-testid="stMarkdownContainer"] {
    color: #8E2635 !important;
}
/* Success messages: readable dark green text. */
[data-testid="stAlert"][kind="success"] {
    border-left-color: #38845A !important;
}
[data-testid="stAlert"][kind="success"] p,
[data-testid="stAlert"][kind="success"] [data-testid="stMarkdownContainer"] {
    color: #24613F !important;
}

/* One shared hero panel containing both the introduction and image. */
.st-key-home_hero {
    background: linear-gradient(112deg, #B69ADD 0%, #C6B0E5 58%, #D4C4EB 100%) !important;
    border-radius: 20px !important;
    padding: clamp(22px, 4vw, 42px) !important;
    overflow: hidden !important;
}
.st-key-home_hero [data-testid="stHorizontalBlock"] {
    align-items: center !important;
    gap: clamp(18px, 3vw, 38px) !important;
}
.st-key-home_hero .hero-content {
    min-width: 0;
}
.st-key-home_hero [data-testid="stImage"] {
    width: 100% !important;
}
.st-key-home_hero [data-testid="stImage"] img {
    width: 100% !important;
    height: auto !important;
    max-height: 390px !important;
    object-fit: cover !important;
    object-position: center !important;
    border-radius: 14px !important;
}
@media (min-width: 1100px) {
    .st-key-home_hero { min-height: 350px; display: flex; justify-content: center; }
}
@media (max-width: 768px) {
    .st-key-home_hero {
        padding: 22px 19px !important;
        border-radius: 16px !important;
    }
    .st-key-home_hero [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 18px !important;
    }
    .st-key-home_hero [data-testid="column"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
    .st-key-home_hero [data-testid="stImage"] img {
        max-height: 260px !important;
        object-fit: cover !important;
        object-position: center 35% !important;
    }
}

/* ---------- Cards and expanders ---------- */
[data-testid="stMetric"],
[data-testid="stForm"],
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E5D9F3;
    border-radius: 14px;
}
[data-testid="stMetric"] {
    padding: 14px;
}
[data-testid="stExpander"] summary {
    color: #604582 !important;
    font-weight: 700 !important;
}
[data-testid="stExpander"] details {
    border-radius: 14px !important;
}

/* Shared brand header: compact horizontal logo + title on desktop. */
.st-key-brand_header {
    width: fit-content !important;
    max-width: 100% !important;
    margin: 0 0 14px 0 !important;
    padding: 0 !important;
    border: 0 !important;
    box-shadow: none !important;
}
.st-key-brand_header .brand-inline-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 10px !important;
    width: fit-content !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
}
.st-key-brand_header .brand-logo-inline {
    display: block !important;
    width: 54px !important;
    height: 54px !important;
    max-width: 54px !important;
    max-height: 54px !important;
    flex: 0 0 54px !important;
    object-fit: contain !important;
    margin: 0 !important;
}
.st-key-brand_header .brand-inline-text {
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: flex-start !important;
    width: auto !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
}
.st-key-brand_header .brand-name {
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.1 !important;
}
.st-key-brand_header .brand-subtitle {
    margin: 4px 0 0 !important;
    padding: 0 !important;
    line-height: 1.2 !important;
    border: 0 !important;
}

/* ---------- Brand and hero ---------- */
.brand-row {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 0 12px;
}
.brand-name {
    color: #302640;
    font-size: 25px;
    font-weight: 800;
    line-height: 1.1;
}
.brand-subtitle {
    color: #715C89;
    font-size: 10px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-top: 4px;
}
.hero-panel {
    background: linear-gradient(112deg, #B69ADD 0%, #C6B0E5 58%, #D4C4EB 100%);
    border-radius: 20px;
    padding: clamp(22px, 4vw, 42px);
    min-height: 300px;
}
.hero-kicker {
    color: #5D437E;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 14px;
}
.hero-title {
    color: #30243F !important;
    font-size: clamp(29px, 4vw, 46px);
    line-height: 1.13;
    font-weight: 800;
    margin: 0 0 16px;
}
.hero-copy {
    color: #40334F !important;
    font-size: 16px;
    line-height: 1.6;
}
.hero-note {
    color: #5B4771 !important;
    font-size: 12px;
    margin-top: 14px;
}
.info-card {
    background: #F0E8FA;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #E2D5F2;
    min-height: 150px;
}
.info-card h3 {
    margin-top: 0;
    color: #7652A4 !important;
}
.stat-card {
    background: #F0E8FA;
    padding: 20px 14px;
    border-radius: 16px;
    text-align: center;
    border: 1px solid #E2D5F2;
    min-height: 118px;
}
.stat-number {
    font-size: 32px;
    font-weight: 800;
    color: #7656A3;
}
.stat-label {
    font-weight: 700;
    color: #443451;
}
.stat-note {
    font-size: 12px;
    color: #766783;
}

/* ---------- Navigation ---------- */
.nav-wrap {
    background: rgba(255,255,255,.72);
    border: 1px solid #E5D9F3;
    border-radius: 16px;
    padding: 12px 20px 4px;
    margin: 8px 0 26px;
    box-shadow: 0 5px 18px rgba(83, 59, 112, .055);
}
.st-key-main_navigation [role="radiogroup"] {
    display: flex;
    flex-wrap: wrap !important;
    gap: 10px !important;
    align-items: center;
    justify-content: center !important;
    width: 100%;
}
.st-key-main_navigation [role="radiogroup"] label {
    background: transparent !important;
    border: 0 !important;
    border-radius: 9px !important;
    padding: 9px 17px !important;
    color: #493B5D !important;
    font-size: 14px !important;
    font-weight: 650 !important;
}
.st-key-main_navigation [role="radiogroup"] label:has(input:checked) {
    background: #8060B2 !important;
    color: #FFFFFF !important;
}
.st-key-main_navigation [role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
}

/*
   Responsive dashboard navigation:
   - Desktop: account/branding sidebar + horizontal top navigation.
   - Mobile/tablet: top navigation becomes a hamburger-triggered Streamlit drawer;
     the drawer contains branding, signed-in email, quote, page links and logout.
*/
@media (min-width: 769px) {
    [data-testid="stSidebar"] [data-testid="stRadio"] { display: none !important; }
    .nav-wrap { display: block !important; }
}
@media (max-width: 768px) {
    .nav-wrap { display: none !important; }
    header[data-testid="stHeader"] {
        height: 3rem !important;
        min-height: 3rem !important;
    }
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stSidebar"] button[kind="header"],
    header button[aria-label*="sidebar" i] {
        color: #FFFFFF !important;
        background: #352044 !important;
        border: 1px solid #24142F !important;
        min-width: 44px !important;
        min-height: 44px !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="stSidebar"] button[kind="header"] svg,
    header button[aria-label*="sidebar" i] svg {
        stroke: #FFFFFF !important;
        color: #FFFFFF !important;
        stroke-width: 3px !important;
        opacity: 1 !important;
    }
    .block-container {
        padding-top: .75rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    /* Keep the logo below the floating hamburger and beside the app name. */
    .st-key-brand_header {
        margin-top: 58px !important;
    }
    .st-key-brand_header .brand-inline-row {
        display: flex !important;
        flex-direction: row !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 8px !important;
        width: fit-content !important;
        max-width: 100% !important;
    }
    .st-key-brand_header .brand-logo-inline {
        width: 48px !important;
        height: 48px !important;
        object-fit: contain !important;
        flex: 0 0 48px !important;
        display: block !important;
    }
    .st-key-brand_header .brand-inline-text {
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        min-width: 0 !important;
        margin: 0 !important;
    }
    .brand-name { font-size: 22px !important; }
    .hero-panel { min-height: auto !important; }
    [data-testid="stSidebar"] {
        min-width: min(84vw, 340px) !important;
        max-width: min(84vw, 340px) !important;
        background: #EAE2F7 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        min-height: 42px !important;
        display: flex !important;
        align-items: center !important;
    }
    [data-testid="stSidebar"] .stButton > button {
        min-height: 46px !important;
    }
}

/* ---------- Result headings and footer ---------- */
.prediction-title {
    font-size: clamp(20px, 3vw, 25px);
    font-weight: 800;
    color: #604582;
    overflow-wrap: anywhere;
}
.app-footer {
    border-top: 1px solid #E2D5F2;
    margin-top: 32px;
    padding-top: 14px;
    color: #786B86;
    font-size: 12px;
    text-align: center;
}

/* ---------- Remove unwanted dark outline/shadow around login card ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    box-shadow: none !important;
    outline: none !important;
    border-color: #E5D9F3 !important;
}
[data-testid="stForm"] {
    box-shadow: none !important;
}

/* ---------- Login / signup split-screen design ---------- */
.auth-brand-panel {
    /* A true vertical branding sidebar, not a floating rounded card */
    min-height: 560px;
    height: 100%;
    width: 100%;
    box-sizing: border-box;
    padding: 48px 34px;
    border-radius: 0 !important;
    background: linear-gradient(180deg, #EAE2F7 0%, #D8C8EE 100%);
    border: 0 !important;
    border-right: 1px solid #D1BFE8;
    box-shadow: none !important;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: flex-start;
    overflow-wrap: normal;
}
.auth-lock {
    width: 62px;
    height: 62px;
    border-radius: 18px;
    background: rgba(255,255,255,.78);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    margin-bottom: 30px;
    box-shadow: 0 8px 22px rgba(82,55,115,.10);
}
.auth-brand-logo {
    display: block;
    width: 64px;
    height: 64px;
    object-fit: contain;
    border-radius: 18px;
    margin: 0 0 18px 0;
    background: rgba(255,255,255,.78);
    padding: 8px;
    box-sizing: border-box;
    box-shadow: 0 8px 22px rgba(82,55,115,.10);
}
.auth-login-lock {
    width: 58px;
    height: 58px;
    border-radius: 18px;
    background: #F0E8FA;
    border: 1px solid #E1D4F0;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 27px;
    margin: 4px auto 10px;
}
.auth-brand-title {
    color: #30243F;
    font-size: clamp(28px, 2.2vw, 36px);
    font-weight: 850;
    line-height: 1.12;
    letter-spacing: -.8px;
    max-width: 100%;
    white-space: normal;
}
.auth-brand-subtitle {
    color: #674C89;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2.2px;
    margin-top: 12px;
}
.auth-brand-divider {
    width: 68px;
    height: 4px;
    border-radius: 8px;
    background: #8064A8;
    margin: 24px 0 18px;
}
.auth-quote {
    color: #453454;
    font-size: clamp(16px, 1.25vw, 19px);
    font-weight: 550;
    line-height: 1.55;
    max-width: 360px;
}
.auth-brand-foot {
    color: #6D5785;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-top: 30px;
}
.auth-form-title {
    text-align: center;
    margin-top: 12px;
}
.auth-form-subtitle {
    text-align: center;
    color: #786B86 !important;
    margin-bottom: 28px;
}
@media (min-width: 1100px) {
    .auth-brand-panel { min-height: 500px; }
}
@media (max-width: 768px) {
    .auth-brand-panel {
        min-height: 250px;
        padding: 26px 24px;
        border-radius: 0 !important;
        border-right: 0;
        border-bottom: 1px solid #D1BFE8;
        margin-bottom: 10px;
    }
    .auth-lock { width: 48px; height: 48px; font-size: 24px; margin-bottom: 16px; }
    .auth-brand-title { font-size: 32px; }
    .auth-brand-subtitle { font-size: 9px; letter-spacing: 1.5px; }
    .auth-brand-divider { margin: 18px 0 14px; }
    .auth-quote { font-size: 16px; }
    .auth-brand-foot { margin-top: 20px; font-size: 9px; }
}

/* ---------- Desktop and large-screen refinement ---------- */
@media (min-width: 769px) {
    .st-key-brand_header { margin-top: 0 !important; }
}
@media (min-width: 1100px) {
    .block-container {
        max-width: 1480px !important;
        padding-left: clamp(2.5rem, 4.2vw, 4.5rem) !important;
        padding-right: clamp(2.5rem, 4.2vw, 4.5rem) !important;
    }
    .brand-name { font-size: 28px; }
    .brand-subtitle { font-size: 11px; }
    .hero-panel {
        min-height: 350px;
        padding: 46px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .hero-title { font-size: clamp(38px, 3.2vw, 52px); }
    .hero-copy { max-width: 620px; font-size: 17px; }
    .info-card { min-height: 170px; padding: 28px; }
    .stat-card { min-height: 132px; padding: 24px 18px; }
    .nav-wrap { padding-left: 24px; padding-right: 24px; }
}

/* ---------- Small screens ---------- */
@media (max-width: 768px) {
    .block-container {
        max-width: 100% !important;
        padding-top: .65rem !important;
        padding-left: .85rem !important;
        padding-right: .85rem !important;
    }
    .brand-name { font-size: 21px; }
    .brand-subtitle { font-size: 9px; letter-spacing: 1px; }
    .hero-panel {
        min-height: unset;
        padding: 22px 19px;
        border-radius: 16px;
    }
    .hero-title { font-size: 30px; }
    .hero-copy { font-size: 14px; }
    .info-card { min-height: unset; padding: 18px; }
    .stat-card { min-height: 105px; padding: 15px 10px; }
    .stat-number { font-size: 27px; }
    .st-key-main_navigation [role="radiogroup"] {
        gap: 2px !important;
        justify-content: flex-start !important;
    }
    .st-key-main_navigation [role="radiogroup"] label {
        padding: 6px 7px !important;
        font-size: 12px !important;
    }
    [data-testid="stImage"] img {
        max-width: 100% !important;
        height: auto !important;
    }
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        max-width: 100%;
        overflow-x: auto;
    }
    .stButton > button,
    .stFormSubmitButton > button {
        width: 100%;
        min-height: 46px;
    }
}
@media (max-width: 480px) {
    .brand-name { font-size: 19px; }
    .hero-title { font-size: 27px; }
    .hero-kicker { font-size: 10px; letter-spacing: 1.4px; }
    .st-key-main_navigation [role="radiogroup"] label {
        padding: 5px 6px !important;
        font-size: 11px !important;
    }
}

/* Hide decorative Streamlit chrome; retain app content */
[data-testid="stDecoration"] { display: none !important; }

/* Professional text-only desktop navigation with subtle pipe separators. */
@media (min-width: 769px) {
    .nav-wrap {
        background: transparent !important;
        border: 0 !important;
        border-radius: 0 !important;
        padding: 0 !important;
        margin: 12px 0 26px !important;
        box-shadow: none !important;
    }
    .st-key-main_navigation [role="radiogroup"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: wrap !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 0 !important;
        width: 100% !important;
        background: transparent !important;
    }
    .st-key-main_navigation [role="radiogroup"] label {
        position: relative !important;
        display: inline-flex !important;
        align-items: center !important;
        background: transparent !important;
        border: 0 !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        padding: 7px 13px !important;
        margin: 0 !important;
        color: #594B68 !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        cursor: pointer !important;
        white-space: nowrap !important;
    }
    /* Remove the radio circle while keeping Streamlit's accessible selection. */
    .st-key-main_navigation [role="radiogroup"] label > div:first-child {
        display: none !important;
    }
    .st-key-main_navigation [role="radiogroup"] label p {
        color: inherit !important;
        margin: 0 !important;
    }
    .st-key-main_navigation [role="radiogroup"] label:not(:last-child)::after {
        content: "|" !important;
        position: absolute !important;
        right: -2px !important;
        top: 50% !important;
        transform: translateY(-50%) !important;
        color: #B8A9C7 !important;
        font-weight: 400 !important;
        pointer-events: none !important;
    }
    .st-key-main_navigation [role="radiogroup"] label:has(input:checked),
    .st-key-main_navigation [role="radiogroup"] label:has(input:checked) p {
        color: #704A9B !important;
        background: transparent !important;
        font-weight: 750 !important;
    }
    .st-key-main_navigation [role="radiogroup"] label:hover,
    .st-key-main_navigation [role="radiogroup"] label:hover p {
        color: #8B65B3 !important;
        background: transparent !important;
    }
}


/* Refined desktop navigation: balanced spacing and readable text-only hover. */
@media (min-width: 769px) {
    .nav-wrap {
        background: transparent !important;
        border: 0 !important;
        border-radius: 0 !important;
        padding: 0 !important;
        margin: 12px 0 26px !important;
        box-shadow: none !important;
    }
    .nav-wrap [data-testid="stHorizontalBlock"] {
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 0 !important;
    }
    .nav-wrap [data-testid="column"] {
        min-width: 0 !important;
    }
    .nav-wrap [data-testid="stButton"] {
        width: max-content !important;
    }
    .nav-wrap [data-testid="stButton"] > button,
    .nav-wrap [data-testid="stButton"] > button:focus,
    .nav-wrap [data-testid="stButton"] > button:focus-visible,
    .nav-wrap [data-testid="stButton"] > button:active {
        width: auto !important;
        min-width: 0 !important;
        min-height: 38px !important;
        height: 38px !important;
        padding: 6px 10px !important;
        margin: 0 !important;
        border: 0 !important;
        outline: none !important;
        box-shadow: none !important;
        border-radius: 6px !important;
        background: transparent !important;
        color: #493653 !important;
        font-family: inherit !important;
        font-size: 15px !important;
        font-weight: 600 !important;
        line-height: 1.2 !important;
        white-space: nowrap !important;
        transition: color .15s ease !important;
    }
    .nav-wrap [data-testid="stButton"] > button:hover {
        color: #7650A2 !important;
        background: transparent !important;
        border: 0 !important;
        box-shadow: none !important;
    }
    .nav-wrap [data-testid="stButton"] > button p {
        color: inherit !important;
        font-size: inherit !important;
        font-weight: inherit !important;
        margin: 0 !important;
        white-space: nowrap !important;
    }
    .nav-wrap .nav-pipe {
        color: #B9A9C9 !important;
        text-align: center !important;
        font-size: 16px !important;
        line-height: 38px !important;
        padding: 0 !important;
        font-weight: 400 !important;
    }
}


/* Final navigation overrides: compact, consistent and touch-friendly. */
@media (min-width: 769px) {
    .nav-wrap {
        width: 100% !important;
        max-width: 980px !important;
        margin: 10px 0 24px !important;
        padding: 0 !important;
        background: transparent !important;
        border: 0 !important;
        box-shadow: none !important;
    }
    .nav-wrap [data-testid="stHorizontalBlock"] {
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: clamp(4px, 0.8vw, 12px) !important;
        width: 100% !important;
    }
    .nav-wrap [data-testid="column"] {
        min-width: 0 !important;
    }
    .nav-wrap [data-testid="stButton"] {
        width: 100% !important;
    }
    .nav-wrap [data-testid="stButton"] > button,
    .nav-wrap [data-testid="stButton"] > button:hover,
    .nav-wrap [data-testid="stButton"] > button:focus,
    .nav-wrap [data-testid="stButton"] > button:focus-visible,
    .nav-wrap [data-testid="stButton"] > button:active {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 100% !important;
        min-width: 0 !important;
        min-height: 42px !important;
        height: auto !important;
        padding: 8px 6px !important;
        margin: 0 !important;
        background: transparent !important;
        color: #493653 !important;
        border: 0 !important;
        border-radius: 8px !important;
        outline: none !important;
        box-shadow: none !important;
        font-size: clamp(12px, 1.05vw, 15px) !important;
        font-weight: 600 !important;
        line-height: 1.25 !important;
        white-space: nowrap !important;
        transition: color .16s ease, background-color .16s ease !important;
    }
    .nav-wrap [data-testid="stButton"] > button:hover {
        color: #7650A2 !important;
        background: rgba(128, 100, 168, .07) !important;
    }
    .nav-wrap [data-testid="stButton"] > button:focus-visible {
        outline: 2px solid rgba(128, 100, 168, .35) !important;
        outline-offset: 2px !important;
    }
    .nav-wrap [data-testid="stButton"] > button p {
        color: inherit !important;
        font-size: inherit !important;
        font-weight: inherit !important;
        line-height: inherit !important;
        margin: 0 !important;
        white-space: nowrap !important;
    }
}

/* On phones and narrow tablets, use the sidebar drawer rather than squeezing
   five links into a tiny row. Keep each drawer link easy to tap. */
@media (max-width: 768px) {
    .nav-wrap { display: none !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        min-height: 46px !important;
        padding: 8px 12px !important;
        border-radius: 9px !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(128, 100, 168, .10) !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label p {
        font-size: 14px !important;
        font-weight: 600 !important;
    }
}


/* Final neutral surface and clean navigation: no lavender navigation box. */
.stApp,
[data-testid="stAppViewContainer"] {
    background: #FFFFFF !important;
}
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
}
.st-key-nav_wrap {
    width: 100% !important;
    max-width: 100% !important;
    margin: 8px 0 28px !important;
    padding: 0 !important;
    background: transparent !important;
    border: 0 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
}
.st-key-nav_wrap [data-testid="stHorizontalBlock"] {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: clamp(2px, 1vw, 14px) !important;
    width: 100% !important;
}
.st-key-nav_wrap [data-testid="column"] { min-width: 0 !important; }
.st-key-nav_wrap [data-testid="stButton"] { width: 100% !important; }
.st-key-nav_wrap [data-testid="stButton"] > button,
.st-key-nav_wrap [data-testid="stButton"] > button:hover,
.st-key-nav_wrap [data-testid="stButton"] > button:focus,
.st-key-nav_wrap [data-testid="stButton"] > button:focus-visible,
.st-key-nav_wrap [data-testid="stButton"] > button:active {
    width: 100% !important;
    min-width: 0 !important;
    min-height: 42px !important;
    height: auto !important;
    padding: 8px 5px !important;
    margin: 0 !important;
    background: transparent !important;
    color: #30243D !important;
    border: 0 !important;
    border-radius: 0 !important;
    outline: none !important;
    box-shadow: none !important;
    font-size: clamp(12px, 1vw, 15px) !important;
    font-weight: 600 !important;
    line-height: 1.25 !important;
    white-space: normal !important;
    transition: color .15s ease !important;
}
.st-key-nav_wrap [data-testid="stButton"] > button:hover { color: #7650A2 !important; }
.st-key-nav_wrap [data-testid="stButton"] > button:focus-visible {
    outline: 2px solid #A58BC4 !important;
    outline-offset: 2px !important;
}
.st-key-nav_wrap [data-testid="stButton"] > button p {
    color: inherit !important;
    font-size: inherit !important;
    font-weight: inherit !important;
    line-height: inherit !important;
    margin: 0 !important;
    white-space: normal !important;
}
@media (max-width: 768px) {
    .st-key-nav_wrap { display: none !important; }
    .stApp, [data-testid="stAppViewContainer"] { background: #FFFFFF !important; }
    [data-testid="stSidebar"] { background: #FFFFFF !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        min-height: 46px !important;
        padding: 9px 12px !important;
        border-radius: 7px !important;
        background: transparent !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #F7F4FA !important;
    }
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# GROQ CLIENT AND ADVISORIES
# ==================================================

def get_groq_client():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets["GROQ_API_KEY"]
        except Exception:
            key = None
    return Groq(api_key=key) if key else None


def generate_clinical_advisory(subtype, confidence, patient_features, shap_features):
    client = get_groq_client()
    if client is None:
        return "Groq API key not found. Please check Streamlit Cloud Secrets."

    prompt = f"""
You are an educational PCOS health information assistant.

Clinical model predicted subtype: {subtype}
Prediction confidence: {confidence:.2f}

Patient input features:
{patient_features}

Top SHAP contributing features:
{shap_features}

Explain the model prediction cautiously. SHAP values indicate model
contributions, not medical causes.

Provide:
1. Simple explanation of the model result.
2. General dietary guidance.
3. Physical activity suggestions.
4. Sleep and stress management suggestions.
5. Tests or follow-up topics to discuss with a doctor.

Do not diagnose, prescribe medicines or supplements, suggest doses,
or infer unmeasured hormone levels. Keep the response clear and concise.
"""
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4
    )
    return response.choices[0].message.content


def generate_ultrasound_advisory(prediction, class_probabilities):
    client = get_groq_client()
    if client is None:
        return "Groq API key not found. Please check Streamlit Cloud Secrets."

    probability_text = "\\n".join(
        f"{class_name}: {probability:.2%}"
        for class_name, probability in zip(CNN_CLASSES, class_probabilities)
    )

    prompt = f"""
You are an educational PCOS health information assistant.

CNN ultrasound classification: {prediction}

Class probabilities:
{probability_text}

Explain the image classification in simple language.

Provide:
1. Explanation of the CNN result.
2. General information about ultrasound findings.
3. Limitations of AI-based ultrasound classification.
4. Questions to discuss with a qualified healthcare professional.

Do not diagnose PCOS or infer clinical subtypes or hormone levels.
Do not prescribe medicines, supplements or doses.
Keep the response clear and concise.
"""
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4
    )
    return response.choices[0].message.content


# ==================================================
# SUPABASE AUTHENTICATION
# ==================================================

def get_supabase_client():
    try:
        return create_client(
            st.secrets["SUPABASE_URL"],
            st.secrets["SUPABASE_ANON_KEY"]
        )
    except Exception:
        return None


def show_auth_page():
    supabase = get_supabase_client()
    if supabase is None:
        st.error(
            "Login is not configured. Add SUPABASE_URL and "
            "SUPABASE_ANON_KEY to Streamlit Cloud Secrets."
        )
        st.stop()

    if "auth_mode" not in st.session_state:
        st.session_state.auth_mode = "login"

    # Two-panel authentication layout: brand panel on the left, form on the right.
    # Keep the branding panel compact; give the login form more room.
    brand_col, form_col = st.columns([0.85, 1.55], gap="large")

    with brand_col:
        # Reuse the exact logo asset displayed in the Home page navigation.
        # Embed it as a data URI so it renders reliably inside the branded panel.
        import base64
        logo_path = os.path.join(BASE_DIR, "pcos_insight_logo.png")
        logo_html = ""
        if os.path.exists(logo_path):
            with open(logo_path, "rb") as logo_file:
                logo_data = base64.b64encode(logo_file.read()).decode("utf-8")
            logo_html = (
                f'<img class="auth-brand-logo" '
                f'src="data:image/png;base64,{logo_data}" '
                f'alt="PCOS Insight logo">'
            )

        st.markdown(
            f"""
            <div class="auth-brand-panel">
                {logo_html}
                <div class="auth-brand-title">PCOS Insight</div>
                <div class="auth-brand-subtitle">WOMEN'S HEALTH RESEARCH</div>
                <div class="auth-brand-divider"></div>
                <div class="auth-quote">
                    “Turning clinical data and ultrasound insights into
                    clearer, explainable research.”
                </div>
                <div class="auth-brand-foot">MULTIMODAL AI · EXPLAINABLE INSIGHTS</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with form_col:
        with st.container(border=False):
            st.markdown(
                "<div class='auth-login-lock'>🔒</div><h2 class='auth-form-title'>Welcome back</h2>",
                unsafe_allow_html=True
            )
            st.markdown(
                "<p class='auth-form-subtitle'>Sign in to continue to PCOS Insight</p>",
                unsafe_allow_html=True
            )

            if st.session_state.auth_mode == "login":
                with st.form("pcos_login_form"):
                    email = st.text_input(
                        "Email", placeholder="Enter your email address", key="login_email"
                    )
                    password = st.text_input(
                        "Password", type="password",
                        placeholder="Enter your password", key="login_password"
                    )
                    login_clicked = st.form_submit_button(
                        "🔒  Login securely", use_container_width=True
                    )

                if login_clicked:
                    if not email.strip() or not password:
                        st.warning("Please enter both your email and password.")
                    else:
                        try:
                            response = supabase.auth.sign_in_with_password({
                                "email": email.strip(), "password": password
                            })
                            if response.user:
                                st.session_state.authenticated = True
                                st.session_state.user_email = email.strip()
                                st.rerun()
                            else:
                                st.error("Login failed. Please check your details.")
                        except Exception as exc:
                            message = str(exc).lower()
                            if "email not confirmed" in message:
                                st.error(
                                    "Please verify your email using the confirmation "
                                    "link sent to your inbox."
                                )
                            elif "invalid login credentials" in message:
                                st.error("Incorrect email or password.")
                            else:
                                st.error(
                                    "Unable to log in. Please check your details and try again."
                                )

                st.caption("New to PCOS Insight?")
                if st.button("Create Account", use_container_width=True, key="go_to_signup"):
                    st.session_state.auth_mode = "signup"
                    st.rerun()

            else:
                with st.form("pcos_signup_form"):
                    new_email = st.text_input(
                        "Email", placeholder="Enter your email address", key="signup_email"
                    )
                    new_password = st.text_input(
                        "Create password", type="password",
                        placeholder="At least 8 characters", key="signup_password"
                    )
                    confirm_password = st.text_input(
                        "Confirm password", type="password",
                        placeholder="Re-enter your password", key="confirm_password"
                    )
                    signup_clicked = st.form_submit_button(
                        "Create Account", use_container_width=True
                    )

                if signup_clicked:
                    if not new_email.strip() or not new_password or not confirm_password:
                        st.warning("Please complete all fields.")
                    elif new_password != confirm_password:
                        st.error("The passwords do not match.")
                    elif len(new_password) < 8:
                        st.error("Please choose a password with at least 8 characters.")
                    else:
                        try:
                            response = supabase.auth.sign_up({
                                "email": new_email.strip(), "password": new_password
                            })
                            if response.session:
                                st.session_state.authenticated = True
                                st.session_state.user_email = new_email.strip()
                                st.success("Account created successfully.")
                                st.rerun()
                            else:
                                st.success(
                                    "Account created. Please check your email, "
                                    "verify your account, and then log in."
                                )
                                st.session_state.auth_mode = "login"
                        except Exception:
                            st.error(
                                "We couldn't create this account. The email may "
                                "already be registered, or the details may be invalid."
                            )

                st.caption("Already have an account?")
                if st.button("← Back to Login", use_container_width=True, key="back_to_login"):
                    st.session_state.auth_mode = "login"
                    st.rerun()

    st.markdown(
        "<div class='app-footer'>PCOS Insight · Research and education only · "
        "Not for medical diagnosis</div>",
        unsafe_allow_html=True
    )


if not st.session_state.get("authenticated", False):
    show_auth_page()
    st.stop()


# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource
def load_clinical_model():
    model = xgb.Booster()
    model.load_model(CLINICAL_MODEL_PATH)
    return model


@st.cache_resource
def load_ultrasound_model():
    from huggingface_hub import hf_hub_download
    model_path = hf_hub_download(
        repo_id="MahaHuggy/pcos-insight-models",
        filename="cnn_model.keras"
    )
    return tf.keras.models.load_model(model_path, compile=False)


# ==================================================
# NAVIGATION
# ==================================================

NAV_PAGES = [
    "Home",
    "Clinical Analysis",
    "Ultrasound Analysis",
    "About Us",
    "Contact Us"
]

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "main_navigation" not in st.session_state:
    st.session_state.main_navigation = st.session_state.page
if "mobile_navigation" not in st.session_state:
    st.session_state.mobile_navigation = st.session_state.page


def set_page(page_name):
    st.session_state.page = page_name
    st.session_state.main_navigation = page_name
    st.session_state.mobile_navigation = page_name


def logout_user():
    try:
        auth_client = get_supabase_client()
        if auth_client is not None:
            auth_client.auth.sign_out()
    except Exception:
        pass
    st.session_state.authenticated = False
    st.session_state.pop("user_email", None)
    st.session_state.pop("clinical_result", None)
    st.session_state.pop("ultrasound_result", None)
    st.session_state.auth_mode = "login"
    st.rerun()


def render_navigation():
    # Brand header is shared by desktop and mobile layouts.
    logo_path = os.path.join(BASE_DIR, "pcos_insight_logo.png")
    with st.container(key="brand_header"):
        if os.path.exists(logo_path):
            with open(logo_path, "rb") as logo_file:
                logo_b64 = base64.b64encode(logo_file.read()).decode("utf-8")
            logo_html = f"<img src='data:image/png;base64,{logo_b64}' class='brand-logo-inline'/>"
        else:
            logo_html = "<span class='brand-logo-inline fallback-logo'>♀️</span>"
        st.markdown(
            f"<div class='brand-inline-row'>{logo_html}"
            "<div class='brand-inline-text'><div class='brand-name'>PCOS Insight</div>"
            "<div class='brand-subtitle'>Women's health research</div></div></div>",
            unsafe_allow_html=True
        )

    # Desktop account panel; on narrow screens Streamlit turns this into the
    # hamburger-triggered drawer containing account details and page navigation.
    with st.sidebar:
        if os.path.exists(logo_path):
            st.image(logo_path, width=76)
        else:
            st.markdown("## ♀️")
        st.markdown("## PCOS Insight")
        st.caption("Women's health research")
        st.divider()
        st.caption("SIGNED IN AS")
        st.markdown(f"**{st.session_state.get('user_email', '')}**")
        st.markdown(
            "<div style='background:#F7F2FC;border-left:4px solid #8064A8;"
            "padding:13px;border-radius:8px;color:#493B5D;font-style:italic;'>"
            "Knowledge empowers better health.</div>",
            unsafe_allow_html=True
        )
        st.markdown(" ")
        st.radio(
            "Dashboard navigation",
            NAV_PAGES,
            key="mobile_navigation",
            label_visibility="collapsed",
            on_change=lambda: set_page(st.session_state.mobile_navigation)
        )
        st.divider()
        if st.button("Log out", key="sidebar_logout", use_container_width=True):
            logout_user()

    # Clean desktop navigation with no coloured background container.
    with st.container(key="nav_wrap"):
        nav_cols = st.columns([1, 1.65, 1.8, 1, 1], gap="small")
        for idx, page_name in enumerate(NAV_PAGES):
            with nav_cols[idx]:
                if st.button(
                    page_name,
                    key=f"top_nav_{idx}",
                    type="tertiary",
                    help=None,
                    use_container_width=True
                ):
                    set_page(page_name)
                    st.rerun()
    return st.session_state.page


page = render_navigation()


# ==================================================
# HOME
# ==================================================

if page == "Home":
    # Keep the hero copy and hero_women.png together inside one responsive panel.
    with st.container(key="home_hero"):
        hero_text, hero_image = st.columns([1.12, 0.88], gap="large",
                                           vertical_alignment="center")
        with hero_text:
            st.markdown("""
            <div class="hero-content">
              <div class="hero-kicker">AI-powered PCOS research</div>
              <div class="hero-title">A smarter perspective<br>on women's health</div>
              <div class="hero-copy">
                Explore PCOS-related clinical biomarkers and ultrasound image
                patterns through machine learning, deep learning, and explainable AI.
              </div>
              <div class="hero-note">
                Research-focused insights · Multimodal analysis · Explainable results
              </div>
            </div>
            """, unsafe_allow_html=True)
        with hero_image:
            hero_path = os.path.join(BASE_DIR, "hero_women.png")
            if os.path.exists(hero_path):
                st.image(hero_path, use_container_width=True)
            else:
                st.markdown("""
                <div class="info-card">
                  <h3>Clinical + Ultrasound Intelligence</h3>
                  <p>Two independent AI analysis pathways for research exploration.</p>
                </div>
                """, unsafe_allow_html=True)

    st.write("")
    st.header("Explore PCOS Insight")
    card1, card2 = st.columns(2, gap="large")
    with card1:
        st.markdown("""
        <div class="info-card">
          <h3>Clinical Analysis</h3>
          <p>Explore clinical biomarkers, four-class subtype predictions,
          probability scores and SHAP-based model explanations.</p>
        </div>
        """, unsafe_allow_html=True)
        st.button("Open Clinical Analysis", key="home_clinical",
                  use_container_width=True,
                  on_click=set_page, args=("Clinical Analysis",))
    with card2:
        st.markdown("""
        <div class="info-card">
          <h3>Ultrasound Analysis</h3>
          <p>Upload an ovarian ultrasound image and view the CNN-based
          Normal, PCO or Dominant_Follicle prediction.</p>
        </div>
        """, unsafe_allow_html=True)
        st.button("Open Ultrasound Analysis", key="home_ultrasound",
                  use_container_width=True,
                  on_click=set_page, args=("Ultrasound Analysis",))

    st.write("")
    st.header("Research at a glance")
    s1, s2, s3 = st.columns(3)
    for col, number, label, note in [
        (s1, "4", "Clinical subtypes", "XGBoost classification"),
        (s2, "3", "Ultrasound classes", "CNN image classification"),
        (s3, "XAI", "Explainable insights", "SHAP-based interpretation")
    ]:
        with col:
            st.markdown(
                f"<div class='stat-card'><div class='stat-number'>{number}</div>"
                f"<div class='stat-label'>{label}</div>"
                f"<div class='stat-note'>{note}</div></div>",
                unsafe_allow_html=True
            )

    st.write("")
    st.header("About PCOS Insight")
    st.write(
        "PCOS Insight is a research-focused platform that explores clinical "
        "biomarkers and ultrasound image patterns using machine learning, "
        "deep learning and explainable AI."
    )
    st.info(
        "For educational and research purposes only. It is not a medical "
        "diagnostic tool."
    )


# ==================================================
# ABOUT US
# ==================================================

elif page == "About Us":
    st.title("About PCOS Insight")
    st.write(
        "PCOS Insight is a research-oriented application designed to explore "
        "PCOS-related clinical information and ovarian ultrasound images "
        "using machine-learning and deep-learning techniques."
    )
    st.subheader("Project Overview")
    st.write(
        "The application contains two independent analysis modules. The "
        "Clinical Analysis module uses an XGBoost model for four-class PCOS "
        "subtype classification and provides patient-specific SHAP explanations. "
        "The Ultrasound Analysis module uses a CNN to classify uploaded images "
        "into Normal, PCO and Dominant_Follicle."
    )
    st.subheader("Research Objectives")
    st.markdown("""
    - Explore clinical biomarker patterns for PCOS subtype classification.
    - Analyse ovarian ultrasound images using deep learning.
    - Provide model explainability for clinical predictions.
    - Present cautious, educational AI-generated result summaries.
    """)
    st.subheader("Technologies Used")
    st.markdown("""
    - Python and Streamlit
    - XGBoost for clinical classification
    - TensorFlow / Keras for ultrasound image classification
    - SHAP for clinical model explainability
    - Groq API for educational AI advisories
    - Supabase for user authentication
    """)
    st.info(
        "The clinical and ultrasound models perform separate tasks. "
        "The ultrasound model does not predict the four clinical subtypes."
    )


# ==================================================
# CONTACT US
# ==================================================

elif page == "Contact Us":
    st.title("Contact Us")
    st.write(
        "For questions or feedback about the PCOS Insight research project, "
        "contact our team."
    )
    st.subheader("Project Team")
    st.markdown("""
    **Team Members**
    - Madhu Parameswari Ganesan
    - Mahalakshmi M
    - Dhivyalakshmi S

    **Department of CSE**  
    SASTRA Deemed University  
    Thanjavur, India

    **Project Guide**  
    Dr. Anushiadevi R  
    Department of ICT  
    SASTRA Deemed University  
    Thanjavur, India
    """)
    st.subheader("Contact Email")
    st.markdown("[triotech1203@gmail.com](mailto:triotech1203@gmail.com)")


# ==================================================
# CLINICAL ANALYSIS
# ==================================================

elif page == "Clinical Analysis":
    st.title("Clinical Analysis")
    st.write("Enter the clinical measurements below.")

    with st.form("clinical_form"):
        st.subheader("Clinical and Biomarker Information")
        col1, col2 = st.columns(2)

        with col1:
            hair = st.selectbox("Hair Growth", ["No", "Yes"])
            blood_sugar = st.number_input("Blood Sugar", min_value=0.0, value=100.0)
            hormonal = st.number_input("Hormonal Disruption", min_value=0.0, value=1.0)
            amh = st.number_input("AMH", min_value=0.0, value=3.0)
            androgen = st.number_input("Androgen Score", min_value=0.0, value=1.0)
            homa = st.number_input("HOMA_IR", min_value=0.0, value=1.0)
            fsh_lh_raw = st.number_input("FSH_LH_raw", min_value=0.0, value=1.0)
            total_follicles = st.number_input("Total Follicles", min_value=0.0, value=20.0)
            follicle_l = st.number_input("Follicle_L", min_value=0.0, value=10.0)
            lh = st.number_input("LH", min_value=0.0, value=8.0)

        with col2:
            fsh = st.number_input("FSH", min_value=0.0, value=5.0)
            lh_fsh_ratio = st.number_input("LH_FSH_Ratio", min_value=0.0, value=1.6)
            cycle_length = st.number_input("Cycle Length", min_value=0.0, value=35.0)
            fast_food = st.selectbox("Fast Food Consumption", ["No", "Yes"])
            tsh = st.number_input("TSH", min_value=0.0, value=2.5)
            bp = st.number_input("BP Diastolic", min_value=0.0, value=80.0)
            bmi = st.number_input("BMI", min_value=0.0, value=25.0)
            progesterone = st.number_input("Progesterone", min_value=0.0, value=1.0)
            marriage_years = st.number_input("Marriage Years", min_value=0.0, value=0.0)
            rr = st.number_input("RR", min_value=0.0, value=18.0)

        submitted = st.form_submit_button("Predict Subtype", use_container_width=True)

    if submitted:
        values = {
            "Hair_Growth": 1 if hair == "Yes" else 0,
            "Blood_Sugar": blood_sugar,
            "Hormonal_Disruption": hormonal,
            "AMH": amh,
            "Androgen_Score": androgen,
            "HOMA_IR": homa,
            "FSH_LH_raw": fsh_lh_raw,
            "Total_Follicles": total_follicles,
            "Follicle_L": follicle_l,
            "LH": lh,
            "FSH": fsh,
            "LH_FSH_Ratio": lh_fsh_ratio,
            "Cycle_Length": cycle_length,
            "Fast_Food": 1 if fast_food == "Yes" else 0,
            "TSH": tsh,
            "BP_Diastolic": bp,
            "BMI": bmi,
            "Progesterone": progesterone,
            "Marriage_Years": marriage_years,
            "RR": rr
        }

        try:
            with st.spinner("Analyzing clinical measurements..."):
                model = load_clinical_model()
                input_df = pd.DataFrame([values], columns=FEATURES)
                probabilities = model.predict(xgb.DMatrix(input_df))
                if probabilities.ndim == 1:
                    probabilities = probabilities.reshape(1, -1)
                probabilities = probabilities[0]
                predicted_index = int(np.argmax(probabilities))

                import shap
                explainer = shap.TreeExplainer(model)
                shap_values = np.asarray(explainer.shap_values(input_df))
                patient_shap = shap_values[0, :, predicted_index]

                shap_df = pd.DataFrame({
                    "Feature": FEATURES,
                    "SHAP Value": patient_shap
                })
                shap_df["Absolute SHAP"] = np.abs(shap_df["SHAP Value"])
                shap_df = shap_df.sort_values(
                    "Absolute SHAP", ascending=False
                ).head(5)

                advisory = None
                advisory_error = None
                try:
                    advisory = generate_clinical_advisory(
                        subtype=CLASSES[predicted_index],
                        confidence=float(probabilities[predicted_index]),
                        patient_features=values,
                        shap_features=shap_df[
                            ["Feature", "SHAP Value"]
                        ].to_dict(orient="records")
                    )
                except Exception as exc:
                    advisory_error = str(exc)

                st.session_state["clinical_result"] = {
                    "values": values,
                    "probabilities": probabilities.tolist(),
                    "predicted_index": predicted_index,
                    "shap_df": shap_df,
                    "advisory": advisory,
                    "advisory_error": advisory_error
                }
        except Exception as exc:
            st.error(f"Clinical prediction error: {exc}")
            st.session_state.pop("clinical_result", None)

    clinical_result = st.session_state.get("clinical_result")
    if clinical_result:
        probabilities = np.asarray(clinical_result["probabilities"])
        predicted_index = clinical_result["predicted_index"]

        st.markdown(
            f"<div class='prediction-title'>Predicted PCOS Subtype: "
            f"{CLASSES[predicted_index]}</div>",
            unsafe_allow_html=True
        )
        st.metric(
            "Prediction Confidence",
            f"{probabilities[predicted_index] * 100:.2f}%"
        )

        probability_df = pd.DataFrame({
            "Subtype": CLASSES,
            "Probability (%)": (probabilities * 100).round(2)
        })

        with st.expander("📊 Subtype Probability Analysis", expanded=True):
            st.bar_chart(
                probability_df.set_index("Subtype")["Probability (%)"],
                color="#9B7BC4"
            )
            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

        with st.expander("🔍 SHAP Explainability", expanded=False):
            st.caption(
                "Top five features contributing to this model prediction. "
                "SHAP values represent model contributions, not medical causes."
            )
            shap_df = clinical_result["shap_df"]
            st.bar_chart(
                shap_df.set_index("Feature")["SHAP Value"],
                color="#9B7BC4"
            )
            st.dataframe(
                shap_df[["Feature", "SHAP Value"]],
                use_container_width=True,
                hide_index=True
            )

        with st.expander("💡 Clinical AI Advisory", expanded=False):
            if clinical_result["advisory"]:
                st.markdown(clinical_result["advisory"])
                st.info(ADVISORY_DISCLAIMER)
            else:
                st.warning(
                    "The clinical advisory could not be generated. "
                    f"{clinical_result['advisory_error'] or ''}"
                )

        with st.expander("📋 Input Summary", expanded=False):
            input_summary = pd.DataFrame(
                list(clinical_result["values"].items()),
                columns=["Clinical Feature", "Entered Value"]
            )
            st.dataframe(
                input_summary,
                use_container_width=True,
                hide_index=True
            )


# ==================================================
# ULTRASOUND ANALYSIS
# ==================================================

elif page == "Ultrasound Analysis":
    st.title("Ultrasound Analysis")
    st.write("Upload an ovarian ultrasound image for model-based classification.")

    uploaded_file = st.file_uploader(
        "Upload ultrasound image",
        type=["jpg", "jpeg", "png"],
        help="Choose a JPG, JPEG or PNG ultrasound image."
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("L")

        # Keep the preview compact and centred without changing the image
        # used by the model for inference.
        preview_left, preview_center, preview_right = st.columns([1, 2, 1])
        with preview_center:
            st.image(
                image,
                caption="Uploaded Ultrasound Image",
                width=420
            )

        if st.button("Analyze Ultrasound", use_container_width=True):
            try:
                with st.spinner("Analyzing ultrasound image..."):
                    model = load_ultrasound_model()
                    image_array = preprocess_ultrasound_image(image)

                    raw_output = model.predict(image_array, verbose=0)

                    # Support Keras models that return either one tensor,
                    # a list/tuple of output tensors, or a dictionary.
                    if isinstance(raw_output, dict):
                        output_values = list(raw_output.values())
                    elif isinstance(raw_output, (list, tuple)):
                        output_values = list(raw_output)
                    else:
                        output_values = [raw_output]

                    # Flatten each output head and combine its values.
                    class_probabilities = np.concatenate([
                        np.asarray(value, dtype=float).reshape(-1)
                        for value in output_values
                    ])

                    if class_probabilities.size != len(CNN_CLASSES):
                        raise ValueError(
                            "The CNN model produced "
                            f"{class_probabilities.size} values (model output "
                            f"shape: {model.output_shape}), but this app expects "
                            f"{len(CNN_CLASSES)} class scores for "
                            f"{CNN_CLASSES}. Please ensure the downloaded "
                            "cnn_model.keras is the 3-class model."
                        )

                    # If the model returns logits, convert them to probabilities.
                    if (np.any(class_probabilities < 0) or
                            np.any(class_probabilities > 1) or
                            not np.isclose(class_probabilities.sum(), 1.0,
                                          atol=1e-3)):
                        shifted = class_probabilities - np.max(class_probabilities)
                        exp_values = np.exp(shifted)
                        class_probabilities = exp_values / exp_values.sum()

                    predicted_index = int(np.argmax(class_probabilities))
                    prediction = CNN_CLASSES[predicted_index]
                    confidence = float(class_probabilities[predicted_index])

                    advisory = None
                    advisory_error = None
                    try:
                        advisory = generate_ultrasound_advisory(
                            prediction, class_probabilities
                        )
                    except Exception as exc:
                        advisory_error = str(exc)

                    st.session_state["ultrasound_result"] = {
                        "prediction": prediction,
                        "confidence": confidence,
                        "class_probabilities": class_probabilities.tolist(),
                        "advisory": advisory,
                        "advisory_error": advisory_error,
                        "filename": uploaded_file.name,
                        "image_size": image.size
                    }
            except Exception as exc:
                st.error(f"Ultrasound prediction error: {exc}")
                st.session_state.pop("ultrasound_result", None)

    ultrasound_result = st.session_state.get("ultrasound_result")
    if ultrasound_result:
        current_filename = (
            uploaded_file.name if uploaded_file is not None else None
        )
        if current_filename == ultrasound_result["filename"]:
            prediction = ultrasound_result["prediction"]
            st.markdown(
                f"<div class='prediction-title'>Predicted Class: "
                f"{prediction}</div>",
                unsafe_allow_html=True
            )

            confidence = ultrasound_result["confidence"]
            st.metric("Prediction Confidence", f"{confidence * 100:.2f}%")

            probability_df = pd.DataFrame({
                "Class": CNN_CLASSES,
                "Probability (%)": (
                    np.asarray(ultrasound_result["class_probabilities"]) * 100
                ).round(2)
            })

            with st.expander("📊 Probability Analysis", expanded=True):
                st.bar_chart(
                    probability_df.set_index("Class")["Probability (%)"],
                    color="#9B7BC4"
                )
                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True
                )

            with st.expander("💡 Ultrasound AI Advisory", expanded=False):
                if ultrasound_result["advisory"]:
                    st.markdown(ultrasound_result["advisory"])
                    st.info(ADVISORY_DISCLAIMER)
                else:
                    st.warning(
                        "The ultrasound advisory could not be generated. "
                        f"{ultrasound_result['advisory_error'] or ''}"
                    )

            with st.expander("🖼️ Image Details", expanded=False):
                st.write(f"**File name:** {ultrasound_result['filename']}")
                st.write(
                    f"**Original image dimensions:** "
                    f"{ultrasound_result['image_size'][0]} × "
                    f"{ultrasound_result['image_size'][1]} pixels"
                )
                st.caption(
                    "The CNN classifies the uploaded image as Normal, PCO or "
                    "Dominant_Follicle. It does not predict the four "
                    "clinical PCOS subtypes."
                )
        else:
            st.info("Upload and analyze an image to view its prediction.")


# ==================================================
# FOOTER
# ==================================================

st.markdown(
    "<div class='app-footer'>PCOS Insight · Research and educational use only · "
    "Not a medical diagnostic tool</div>",
    unsafe_allow_html=True
)
