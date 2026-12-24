import io
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from docx import Document
from huggingface_hub import hf_hub_download
from pypdf import PdfReader
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# SMART HIRE AI | CAREER INTELLIGENCE
# Complete Streamlit application
# =========================================================

st.set_page_config(
    page_title="SmartHire AI | Career Intelligence",
    page_icon="SH",
    layout="wide",
    initial_sidebar_state="collapsed",
)

HF_REPO_ID = "ErumAwan/SmartHire-AI-Data"
DATA_FILE = "SmartHire_Cleaned_Dataset.csv"
VECTORIZER_FILE = "SmartHire_TFIDF_Vectorizer.pkl"
MATRIX_FILE = "SmartHire_TFIDF_Matrix.pkl"

USER_IMAGE_RESUME = 'https://images.unsplash.com/photo-1758518730380-04c8e0d57b68?auto=format&fit=crop&fm=jpg&q=85&w=1400'
USER_IMAGE_WORKFLOW = 'https://images.unsplash.com/photo-1758518729908-d4220a678d81?auto=format&fit=crop&fm=jpg&q=85&w=1400'
USER_IMAGE_HANDSHAKE = 'https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1600&q=85'
USER_IMAGE_CONTACT = 'https://images.unsplash.com/photo-1551836022-d5d88e9218df?auto=format&fit=crop&w=1400&q=85'
USER_IMAGE_OFFICE = 'https://images.unsplash.com/photo-1497366754035-f200968a6e72?auto=format&fit=crop&w=1400&q=85'
HERO_IMAGE_DATA = 'https://images.unsplash.com/photo-1758518730380-04c8e0d57b68?auto=format&fit=crop&fm=jpg&q=85&w=1400'
USER_IMAGE_HANDSHAKE = 'https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1600&q=85'
USER_IMAGE_WORKFLOW = 'https://images.unsplash.com/photo-1758518729908-d4220a678d81?auto=format&fit=crop&fm=jpg&q=85&w=1400'
USER_IMAGE_RESUME = 'https://images.unsplash.com/photo-1758518730380-04c8e0d57b68?auto=format&fit=crop&fm=jpg&q=85&w=1400'
# =========================================================
# DESIGN SYSTEM
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #10283F;
        --navy-2: #183B55;
        --teal: #218C89;
        --teal-dark: #176E70;
        --ink: #20364A;
        --muted: #718096;
        --line: #E5EBF0;
        --surface: #FFFFFF;
        --canvas: #F4F7F9;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 82% 8%, #EAF1FF 0, #F7F9FD 34%, #F4F7F9 72%);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(244,247,249,0.92);
    }

    .main .block-container {
        max-width: 1280px;
        padding: 1.5rem 2rem 3rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif;
        color: var(--navy);
        letter-spacing: -0.5px;
    }

    p, label, .stMarkdown {
        color: #52677A;
    }

    /* Brand header */
    .brand-shell {
        display: flex;
        align-items: center;
        gap: 14px;
        background: linear-gradient(110deg, rgba(16,40,63,.97), rgba(27,82,98,.94));
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 18px;
        padding: 16px 22px;
        margin-bottom: 16px;
        box-shadow: 0 12px 30px rgba(16,40,63,.16);
    }

    .brand-symbol {
        width: 48px;
        height: 48px;
        flex: 0 0 48px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 14px;
        color: #FFFFFF;
        background: linear-gradient(135deg, #10283F, #218C89);
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 16px;
        letter-spacing: -1px;
    }

    .brand-name {
        color: #FFFFFF;
        font-family: 'Manrope', sans-serif;
        font-size: 25px;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -1px;
    }

    .brand-name span {
        color: var(--teal);
    }

    .brand-caption {
        color: #C6DCE4;
        font-size: 9px;
        font-weight: 800;
        letter-spacing: 2.2px;
        margin-top: 5px;
    }

    /* Navigation */
    div[data-testid="stHorizontalBlock"] {
        gap: 10px;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        min-height: 43px;
        border-radius: 10px;
        border: 1px solid rgba(33,140,137,.48);
        background: rgba(255,255,255,.30);
        backdrop-filter: blur(10px);
        color: #176E70 !important;
        font-weight: 700;
        transition: all 0.18s ease;
    }

    .stButton > button p,
    .stFormSubmitButton > button p {
        color: inherit !important;
        font-weight: 700;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: linear-gradient(120deg, #176E70, #218C89) !important;
        border-color: #176E70 !important;
        color: #FFFFFF !important;
    }

    /* Main hero */
    .eyebrow {
        color: var(--teal);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2.5px;
        margin-bottom: 15px;
    }

    .hero-title {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: clamp(38px, 4.5vw, 59px);
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -2.4px;
        margin: 0;
    }

    .hero-title span {
        color: var(--teal);
    }

    .hero-copy {
        color: #66798A;
        font-size: 16px;
        line-height: 1.85;
        max-width: 590px;
        margin-top: 20px;
    }

    .hero-note {
        color: #8795A2;
        font-size: 11px;
        line-height: 1.8;
        letter-spacing: 0.3px;
        margin-top: 18px;
    }

    .hero-panel {
        background: linear-gradient(135deg, #10283F, #1B5262);
        border-radius: 22px;
        padding: 35px;
        color: #FFFFFF;
        min-height: 225px;
        box-shadow: 0 16px 38px rgba(16,40,63,0.12);
    }

    .hero-panel h3 {
        color: #FFFFFF !important;
        font-size: 23px;
        margin-bottom: 10px;
    }

    .hero-panel p {
        color: #D9E7EC !important;
        line-height: 1.8;
        font-size: 14px;
    }

    /* Section labels and cards */
    .section-kicker {
        color: var(--teal);
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-top: 28px;
        margin-bottom: 7px;
    }

    .section-title {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 27px;
        font-weight: 800;
        letter-spacing: -0.8px;
        margin-bottom: 18px;
    }

    .stat-card, .feature-card, .content-card {
        background: rgba(255,255,255,.96);
        border: 1px solid rgba(220,231,237,.95);
        border-radius: 16px;
        padding: 23px;
        box-shadow: 0 10px 28px rgba(16,40,63,0.075);
        height: 100%;
        min-height: 190px;
    }
    .content-card { min-height: 220px; }
    .stat-card {
        min-height: 164px;
        position: relative;
        overflow: hidden;
        padding: 22px 24px;
        background-size: cover;
        background-position: center;
        isolation: isolate;
    }
    .stat-card:before {
        content: "";
        position: absolute;
        inset: 0;
        z-index: -1;
        background: linear-gradient(105deg, rgba(12,39,60,.91), rgba(24,92,105,.76));
    }
    .stat-card .stat-label { color: #DCEBF0; }
    .stat-card .stat-number {
        color: #FFFFFF;
        font-size: clamp(24px, 2.4vw, 30px);
        line-height: 1.2;
    }
    .stat-icon {
        display: inline-flex;
        width: 38px;
        height: 38px;
        align-items: center;
        justify-content: center;
        border-radius: 12px;
        color: #FFFFFF;
        background: rgba(255,255,255,.17);
        border: 1px solid rgba(255,255,255,.24);
        font-size: 19px;
        margin-bottom: 13px;
    }

    .stat-label {
        color: #7B8A98;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .stat-number {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 31px;
        font-weight: 800;
        margin-top: 9px;
    }

    .feature-card h3, .content-card h3 {
        color: var(--navy);
        font-size: 17px;
        font-weight: 800;
        margin-bottom: 9px;
    }

    .feature-card p, .content-card p {
        color: #6B7D8D;
        font-size: 13px;
        line-height: 1.8;
        margin-bottom: 0;
    }

    .feature-index {
        color: var(--teal);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1px;
        margin-bottom: 15px;
    }

    .feature-card {
        overflow: hidden;
        padding: 0 0 22px 0;
        min-height: 365px;
        height: 100%;
        display: flex;
        flex-direction: column;
        transition: transform .22s ease, box-shadow .22s ease;
    }
    .workflow-card {
        min-height: 190px;
        padding: 24px;
        justify-content: flex-start;
    }
    .workflow-card .feature-index,
    .workflow-card h3,
    .workflow-card p { margin-left: 0; margin-right: 0; }
    .about-grid-card {
        height: 100%;
        min-height: 330px;
        overflow: hidden;
        border: 1px solid #E1E9F5;
        border-radius: 18px;
        background: rgba(255,255,255,.97);
        box-shadow: 0 10px 26px rgba(27,58,110,.07);
        margin-bottom: 18px;
    }
    .about-grid-card img {
        display: block;
        width: 100%;
        height: 158px;
        min-height: 158px;
        object-fit: cover;
        object-position: center;
    }
    .about-grid-copy { padding: 18px 20px 22px; }
    .about-grid-copy .feature-index { margin: 0 0 8px; }
    .about-grid-copy h3 { margin: 0 0 8px; font-size: 17px; }
    .about-grid-copy p { margin: 0; font-size: 13px; line-height: 1.7; }
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 16px 34px rgba(16,40,63,.11);
    }
    .feature-card .feature-image {
        display: block;
        width: 100%;
        height: 190px;
        min-height: 190px;
        object-fit: cover;
        object-position: center;
        padding: 0;
        background: #EEF4F6;
        margin: 0 0 20px 0;
    }
    .feature-card .feature-index,
    .feature-card h3,
    .feature-card p {
        margin-left: 22px;
        margin-right: 22px;
    }
    .feature-card .feature-index { margin-bottom: 10px; }
    .feature-card h3 { margin-top: 0; }

    .hero-artwork {
        display: block;
        width: 100%;
        height: auto;
        max-height: 620px;
        object-fit: contain;
        object-position: center;
        border: 0;
        border-radius: 0;
        background: transparent;
        box-shadow: none;
        filter: drop-shadow(0 18px 38px rgba(0, 177, 255, .25));
    }
    .hero-photo-caption {
        position: absolute;
        left: 22px;
        right: 22px;
        bottom: 22px;
        padding: 18px 20px;
        border: 1px solid rgba(255,255,255,.35);
        border-radius: 15px;
        background: rgba(16,40,63,.76);
        backdrop-filter: blur(8px);
        color: white;
    }
    .hero-photo-caption strong {
        display: block;
        color: white;
        font: 800 18px 'Manrope', sans-serif;
        margin-bottom: 5px;
    }
    .hero-photo-caption span {
        color: #E3EEF2;
        font-size: 12px;
        line-height: 1.6;
    }

    .callout {
        background: linear-gradient(100deg, rgba(11,35,55,.94), rgba(18,76,91,.78)), url("https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1800&q=90") center 42% / cover;
        border-radius: 19px;
        padding: 34px;
        margin-top: 28px;
    }

    .callout h2 {
        color: #FFFFFF !important;
        font-size: 26px;
        margin-bottom: 8px;
    }

    .callout p {
        color: #D9E7EC !important;
        font-size: 14px;
        line-height: 1.8;
        margin: 0;
    }

    /* Analyzer */
    .page-intro {
        background: rgba(255,255,255,.94);
        border: 1px solid rgba(229,235,240,.9);
        border-radius: 17px;
        padding: 25px 28px;
        margin: 12px 0 22px;
        box-shadow: 0 10px 30px rgba(16,40,63,.045);
    }

    .page-intro p {
        margin-bottom: 0;
        line-height: 1.8;
    }

    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1px dashed #A9C5CC;
        border-radius: 14px;
        padding: 15px;
    }

    .stTextArea textarea, .stTextInput input {
        background: #FFFFFF;
        border: 1px solid #DCE5EB;
        border-radius: 10px;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 17px;
        box-shadow: 0 5px 18px rgba(16,40,63,0.035);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    /* Footer */
    .footer {
        border-top: 1px solid var(--line);
        margin-top: 42px;
        padding: 24px 0 5px;
        text-align: center;
        color: #8795A2;
        font-size: 11px;
        line-height: 1.9;
    }

    hr {
        border-color: var(--line);
    }

    @media (max-width: 768px) {
        .main .block-container {
            padding: 1rem 1rem 2rem;
        }
        .brand-shell {
            padding: 13px 15px;
        }
        .brand-name {
            font-size: 22px;
        }
        .hero-title {
            font-size: 39px;
        }
        .hero-panel, .callout {
            padding: 24px;
        }
    }

    /* SMART HIRE - premium midnight visual system */
    :root { --ink:#EAF4FF; --muted:#AFC5DC; --line:rgba(115,185,235,.22); --surface:#102844; --canvas:#071426; }
    .stApp { background: radial-gradient(ellipse at 80% 10%, rgba(0,145,220,.22), transparent 34%), radial-gradient(ellipse at 10% 55%, rgba(37,91,170,.18), transparent 38%), linear-gradient(135deg,#061326 0%,#0A1D35 52%,#0B2441 100%) !important; color:#EAF4FF !important; }
    [data-testid="stHeader"] { background:rgba(5,17,34,.88) !important; }
    .main .block-container { color:#EAF4FF !important; }
    h1,h2,h3,h4,p,label,.stMarkdown,[data-testid="stCaptionContainer"] { color:#EAF4FF; }
    .hero-title { color:#F5FAFF !important; }
    .hero-title span,.eyebrow,.section-kicker,.feature-index { color:#45C8FF !important; }
    .hero-copy,.page-intro p { color:#C2D5E9 !important; }
    .hero-note { color:#91B1CF !important; }
    .stat-card,.feature-card,.content-card,.workflow-card,.about-grid-card,.page-intro,div[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(17,43,72,.96),rgba(8,27,51,.98)) !important; border:1px solid rgba(86,174,231,.24) !important; box-shadow:0 18px 42px rgba(0,0,0,.25) !important; color:#EAF4FF !important; }
    .feature-card h3,.content-card h3,.section-title,.stat-card .stat-number,.about-grid-card h3 { color:#F4F9FF !important; }
    .feature-card p,.content-card p,.stat-card .stat-label,.about-grid-card p { color:#B8CDE2 !important; }
    .page-intro { background:linear-gradient(120deg,rgba(12,39,66,.96),rgba(15,57,87,.94)) !important; }
    .stButton>button,.stFormSubmitButton>button { background:linear-gradient(110deg,#087DBB,#1765B4) !important; border:1px solid rgba(95,202,255,.45) !important; color:#FFF !important; }
    .stTextInput input,.stTextArea textarea,[data-testid="stFileUploader"] { background:rgba(10,31,55,.94) !important; color:#F3F8FF !important; border-color:rgba(100,174,225,.35) !important; }
    [data-testid="stFileUploader"] section { background:rgba(10,31,55,.65) !important; }
    .hero-artwork { background:transparent !important; border:0 !important; box-shadow:none !important; }
    .about-grid-card img { width:100%; height:180px; object-fit:cover; }
    .page-visual { width:100%; border-radius:18px; border:1px solid rgba(89,181,239,.28); box-shadow:0 18px 44px rgba(0,0,0,.28); margin:8px 0 24px; }
    .visual-strip { border-radius:18px; overflow:hidden; border:1px solid rgba(89,181,239,.28); box-shadow:0 18px 44px rgba(0,0,0,.28); margin:18px 0 26px; }


    /* Final premium dark visual polish */
    .hero-artwork, .overview-art, .analyzer-hero img, .analyze-action-visual img,
    .page-feature-banner img, .contact-hero img, .footer-art {
        display:block; width:100%; height:auto; object-fit:contain;
        background:transparent !important; border:0 !important; box-shadow:none !important;
        filter:drop-shadow(0 14px 34px rgba(0,170,255,.25));
    }
    .hero-artwork { max-height:650px; object-position:center; }
    .overview-panel, .analyzer-hero, .input-panel, .page-feature-banner, .contact-hero {
        border:1px solid rgba(94,184,244,.24); border-radius:22px;
        background:linear-gradient(135deg,rgba(12,35,61,.94),rgba(10,53,83,.84));
        box-shadow:0 18px 48px rgba(0,0,0,.24);
    }
    .overview-panel { padding:28px; min-height:250px; }
    .overview-panel h2, .analyzer-hero h2, .page-feature-banner h2, .contact-hero h2 {
        color:#F4FAFF !important; font:800 clamp(23px,2.5vw,32px) 'Manrope',sans-serif;
        margin:0 0 10px; letter-spacing:-.8px;
    }
    .overview-panel p, .analyzer-hero p, .page-feature-banner p, .contact-hero p {
        color:#C2D8EC !important; line-height:1.8; margin:0;
    }
    .overview-pills { display:flex; gap:10px; flex-wrap:wrap; margin:20px 0 12px; }
    .overview-pills span { border:1px solid rgba(73,194,255,.35); background:rgba(0,145,220,.13); color:#DFF6FF; border-radius:99px; padding:8px 13px; font-size:12px; font-weight:700; }
    .overview-panel small { color:#8FAFCB; font-size:10px; }
    .overview-art { max-height:285px; object-position:center; }
    .analyzer-hero, .page-feature-banner, .contact-hero {
        display:grid; grid-template-columns:1.1fr .9fr; align-items:center; gap:16px;
        padding:18px 28px; margin:14px 0 24px; overflow:hidden;
    }
    .analyzer-hero img { max-height:290px; }
    .page-feature-banner img, .contact-hero img { max-height:245px; }
    .input-panel { padding:22px; height:100%; min-height:280px; }
    .input-panel h3 { color:#F3F9FF !important; margin:5px 0 8px; }
    .input-panel p { color:#AFC8DF !important; font-size:13px; line-height:1.7; }
    .panel-kicker { color:#50C8FF; font-size:10px; font-weight:800; letter-spacing:1.6px; }
    [data-testid="stFileUploader"] { border:1px dashed rgba(82,190,255,.55) !important; border-radius:14px !important; }
    .analyze-action-visual { display:flex; align-items:center; justify-content:center; gap:12px; margin:8px auto 2px; color:#B9D8F0; font-size:12px; }
    .analyze-action-visual img { width:76px; height:76px; }
    .footer { border-top:1px solid rgba(105,185,236,.22); color:#A9C3DB; padding:18px 0 8px; }
    .footer-art { width:150px; height:95px; margin:0 auto 4px; object-position:center 42%; }
    .footer-brand { color:#F5FAFF; font:800 18px 'Manrope',sans-serif; }
    .footer-brand span { color:#45C8FF; }
    .footer-caption { color:#9FD5F2; font-size:11px; margin-top:4px; letter-spacing:.7px; }
    .footer-note { color:#829FB9; font-size:10px; margin-top:6px; }
    .about-grid-card { border-color:rgba(91,174,230,.26) !important; }
    .about-grid-card img { height:160px !important; object-fit:cover; }
    .page-intro { border-color:rgba(89,181,239,.24) !important; }
    .callout { background:linear-gradient(110deg,rgba(5,24,45,.96),rgba(10,64,100,.86)) !important; }
    @media(max-width:800px) {
        .analyzer-hero, .page-feature-banner, .contact-hero { grid-template-columns:1fr; }
        .analyzer-hero img, .page-feature-banner img, .contact-hero img { max-height:220px; }
        .overview-panel { min-height:0; }
    }

    
    /* REAL PHOTOGRAPHY DIRECTION — no robots, holograms or generated AI artwork */
    .hero-artwork, .overview-art, .analyzer-hero img, .page-feature-banner img, .contact-hero img {
        width:100%; height:100%; max-height:440px; object-fit:cover; object-position:center;
        border-radius:20px; border:1px solid rgba(125,190,230,.22);
        box-shadow:0 18px 48px rgba(0,0,0,.28); background:#102844;
    }
    .hero-artwork { max-height:520px; min-height:340px; object-position:center; }
    .overview-art { max-height:280px; min-height:230px; }
    .analyzer-hero img, .page-feature-banner img, .contact-hero img { max-height:300px; min-height:230px; }
    .feature-image, .about-grid-card img { width:100%; height:180px; object-fit:cover; object-position:center; }
    .contact-hero { display:grid; grid-template-columns:1.15fr .85fr; gap:26px; align-items:center; padding:28px; margin:16px 0 22px; border:1px solid rgba(94,184,244,.24); border-radius:22px; background:linear-gradient(135deg,rgba(12,35,61,.97),rgba(10,53,83,.90)); box-shadow:0 18px 48px rgba(0,0,0,.24); }
    .contact-hero h2 { color:#F4FAFF !important; font:800 clamp(24px,2.5vw,34px) 'Manrope',sans-serif; margin:0 0 12px; }
    .contact-hero p { color:#C2D8EC !important; line-height:1.85; }
    .contact-tags { display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; }
    .contact-tags span { border:1px solid rgba(73,194,255,.35); background:rgba(0,145,220,.13); color:#DFF6FF; border-radius:99px; padding:7px 12px; font-size:11px; font-weight:700; }
    .contact-info-card { min-height:155px; height:100%; padding:20px; border:1px solid rgba(86,174,231,.24); border-radius:17px; background:linear-gradient(145deg,rgba(17,43,72,.96),rgba(8,27,51,.98)); box-shadow:0 14px 32px rgba(0,0,0,.18); }
    .contact-info-card p { color:#C2D5E9 !important; font-size:13px; line-height:1.8; margin:12px 0 0; }
    .footer-art, .analyze-action-visual { display:none !important; }
    @media(max-width:800px) { .contact-hero { grid-template-columns:1fr; } .contact-hero img { max-height:230px; } }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD DATA AND MODEL FROM HUGGING FACE
# Keep the existing repository and filenames unchanged.
# =========================================================

@st.cache_resource(show_spinner="Loading SmartHire AI project data...")
def load_project():
    if "HF_TOKEN" not in st.secrets:
        raise RuntimeError(
            "HF_TOKEN is missing. Add it in Streamlit app Secrets."
        )

    token = st.secrets["HF_TOKEN"]

    data_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=DATA_FILE,
        repo_type="model",
        token=token,
    )
    vectorizer_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=VECTORIZER_FILE,
        repo_type="model",
        token=token,
    )
    matrix_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MATRIX_FILE,
        repo_type="model",
        token=token,
    )

    data = pd.read_csv(data_path)
    vectorizer = joblib.load(vectorizer_path)
    matrix = joblib.load(matrix_path)

    if len(data) != matrix.shape[0]:
        raise ValueError(
            "Dataset and TF-IDF matrix row counts do not match."
        )

    return data, vectorizer, matrix


try:
    df, vectorizer, tfidf_matrix = load_project()
    project_ready = True
    project_error = None
except Exception as error:
    df = None
    vectorizer = None
    tfidf_matrix = None
    project_ready = False
    project_error = str(error)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def clean_text(value):
    value = str(value).lower()
    value = re.sub(r"[^a-zA-Z0-9+#. ]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def extract_resume(uploaded_file):
    content = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):
        return content.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    if filename.endswith(".docx"):
        document = Document(io.BytesIO(content))
        return "\n".join(
            paragraph.text for paragraph in document.paragraphs
        )

    raise ValueError("Unsupported file type.")


def find_column(data, possible_names):
    normalized = {
        str(column).strip().lower(): column
        for column in data.columns
    }
    for name in possible_names:
        if name in normalized:
            return normalized[name]
    return None


SKILLS = [
    "python", "java", "javascript", "html", "css", "react",
    "node.js", "sql", "mysql", "mongodb", "machine learning",
    "data analysis", "communication", "project management",
    "excel", "c++", "git", "cloud computing",
    "artificial intelligence", "problem solving",
    "teamwork", "leadership", "flask", "django",
    "power bi", "tableau", "typescript", "bootstrap",
]


def compare_skills(resume_text, job_text):
    resume_lower = resume_text.lower()
    job_lower = job_text.lower()

    required = [skill for skill in SKILLS if skill in job_lower]
    matched = [skill for skill in required if skill in resume_lower]
    missing = [skill for skill in required if skill not in resume_lower]
    return matched, missing


def render_footer():
    st.markdown(
        f"""
        <div class="footer">
            <div class="footer-brand">SmartHire <span>AI</span> · Career Intelligence</div>
            <div class="footer-caption">Resume analysis · Skills comparison · Candidate similarity</div>
            <div class="footer-note">A machine-learning demonstration designed to support structured resume review.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_page_intro(title, description):
    st.markdown(
        f"""
        <div class="page-intro">
            <div class="eyebrow">SMART HIRE AI · CAREER INTELLIGENCE</div>
            <h1 style="margin:0 0 8px 0;">{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# BRAND HEADER AND NAVIGATION
# =========================================================

st.markdown(
    """
    <div class="brand-shell">
        <div class="brand-symbol">SH</div>
        <div>
            <div class="brand-name">SmartHire <span>AI</span></div>
            <div class="brand-caption">CAREER INTELLIGENCE PLATFORM</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"


def change_page(page_name):
    st.session_state.current_page = page_name


nav_columns = st.columns(4)
navigation = [
    ("Home", "nav_home"),
    ("Resume Analyzer", "nav_analyzer"),
    ("About", "nav_about"),
    ("Contact", "nav_contact"),
]

for column, (page_name, button_key) in zip(nav_columns, navigation):
    with column:
        st.button(
            page_name,
            key=button_key,
            use_container_width=True,
            on_click=change_page,
            args=(page_name,),
        )

selected_page = st.session_state.current_page
st.divider()


# =========================================================
# HOME PAGE
# =========================================================

if selected_page == "Home":
    hero_text, hero_visual = st.columns([1.25, 0.85], gap="large")

    with hero_text:
        st.markdown(
            """
            <div style="padding:34px 4px 18px 2px;">
                <div class="eyebrow">CAREER INTELLIGENCE PLATFORM</div>
                <h1 class="hero-title">
                    Smarter Hiring.<br>
                    <span>Better Careers.</span>
                </h1>
                <p class="hero-copy">
                    A structured resume analysis platform designed to
                    compare CV content with job requirements, review
                    relevant skills and explore similar candidate profiles.
                </p>
                <p class="hero-note">
                    RESUME EVALUATION &nbsp; · &nbsp;
                    SKILLS COMPARISON &nbsp; · &nbsp;
                    CANDIDATE SIMILARITY
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(
            "Explore Resume Analyzer",
            key="home_analyzer_button",
            type="primary",
        ):
            st.session_state.current_page = "Resume Analyzer"
            st.rerun()

    with hero_visual:
        st.markdown(
            f'<img class="hero-artwork" src="{HERO_IMAGE_DATA}" alt="Recruiter conducting a professional resume review">',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-kicker">AT A GLANCE</div>'
        '<div class="section-title">Platform Overview</div>',
        unsafe_allow_html=True,
    )

    if project_ready:
        total_records = len(df)
        category_column = find_column(df, ["category"])
        categories = (
            int(df[category_column].nunique())
            if category_column is not None else 0
        )
        feature_count = int(tfidf_matrix.shape[1])
    else:
        total_records = 0
        categories = 0
        feature_count = 0

    stat1, stat2, stat3 = st.columns(3)
    stats = [
        (stat1, "CV RECORDS", f"{total_records:,}"),
        (stat2, "CV CATEGORIES", f"{categories:,}"),
        (stat3, "TF-IDF FEATURES", f"{feature_count:,}"),
    ]

    for column, label, value in stats:
        with column:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-icon">✦</div>
                    <div class="stat-label">{label}</div>
                    <div class="stat-number">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    overview_left, overview_right = st.columns([1.15, 0.85], gap="large")
    with overview_left:
        st.markdown(
            f"""
            <div class="overview-panel">
                <div class="eyebrow">DATA-DRIVEN FOUNDATION</div>
                <h2>Built on structured CV intelligence</h2>
                <p>Explore the project dataset, resume categories and TF-IDF features that support text-based similarity analysis.</p>
                <div class="overview-pills"><span>{total_records:,} CV records</span><span>{categories:,} CV categories</span><span>{feature_count:,} TF-IDF features</span></div>
                <small>Live figures are loaded from the connected dataset and model.</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with overview_right:
        st.markdown(
            f'<img class="overview-art" src="{HERO_IMAGE_DATA}" alt="Professional recruitment team reviewing candidate information">',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-kicker">WHAT THE PLATFORM OFFERS</div>'
        '<div class="section-title">Built for structured evaluation</div>',
        unsafe_allow_html=True,
    )

    feature_columns = st.columns(3)
    feature_items = [
        (
            "01",
            "Resume Evaluation",
            "Compare resume text with a job description using text similarity.",
            USER_IMAGE_RESUME,
        ),
        (
            "02",
            "Skills Comparison",
            "Review listed skills that appear in both the resume and job requirements.",
            USER_IMAGE_WORKFLOW,
        ),
        (
            "03",
            "Candidate Matching",
            "Explore similar dataset records using TF-IDF and cosine similarity.",
            USER_IMAGE_HANDSHAKE,
        ),
    ]

    for column, (number, title, description, image_url) in zip(
        feature_columns, feature_items
    ):
        with column:
            st.markdown(
                f"""
                <div class="feature-card">
                    <img class="feature-image" src="{image_url}" alt="{title}">
                    <div class="feature-index">FEATURE {number}</div>
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="callout">
            <h2>Make every resume count.</h2>
            <p>
                Bring more structure and clarity to resume evaluation
                with an easy-to-use analysis workflow.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not project_ready:
        st.error("The dataset or model files could not be loaded.")
        st.code(project_error)


# =========================================================
# RESUME ANALYZER PAGE
# =========================================================

elif selected_page == "Resume Analyzer":
    render_page_intro(
        "Resume Analyzer",
        "Upload a resume and add a job description to review text similarity, listed skills and related dataset profiles.",
    )
    st.markdown(
        f'<div class="analyzer-hero"><div><div class="eyebrow">AI-POWERED RESUME REVIEW</div><h2>Upload. Match. Discover.</h2><p>Compare resume content with role requirements through the connected TF-IDF model.</p></div><img src="{USER_IMAGE_RESUME}" alt="HR manager reviewing a candidate resume"></div>',
        unsafe_allow_html=True,
    )

    if not project_ready:
        st.error("Project data is currently unavailable.")
        st.code(project_error)
    else:
        upload_column, job_column = st.columns(2, gap="large")

        with upload_column:
            st.markdown('<div class="input-panel"><div class="panel-kicker">01 · CANDIDATE DOCUMENT</div><h3>Upload Resume</h3><p>Choose a PDF, DOCX or TXT file for text extraction and analysis.</p>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Choose a PDF, DOCX or TXT file",
                type=["pdf", "docx", "txt"],
                help="Upload a text-based resume for analysis.",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with job_column:
            st.markdown('<div class="input-panel"><div class="panel-kicker">02 · ROLE REQUIREMENTS</div><h3>Job Description</h3><p>Paste the role summary, required skills and responsibilities to compare.</p>', unsafe_allow_html=True)
            job_description = st.text_area(
                "Paste the job requirements",
                height=190,
                placeholder=(
                    "Add the role summary, required skills "
                    "and job responsibilities..."
                ),
            )
            st.markdown("</div>", unsafe_allow_html=True)
        analyze_clicked = st.button(
            "Analyze Resume",
            key="analyze_resume_button",
            type="primary",
            use_container_width=True,
        )

        if analyze_clicked:
            if uploaded_file is None:
                st.warning("Please upload a resume first.")
            elif not job_description.strip():
                st.warning("Please enter a job description.")
            else:
                try:
                    with st.spinner("Analyzing resume content..."):
                        resume_text = extract_resume(uploaded_file)

                        if not resume_text.strip():
                            st.error(
                                "No readable text was found. "
                                "Please try another text-based document."
                            )
                        else:
                            resume_clean = clean_text(resume_text)
                            job_clean = clean_text(job_description)

                            resume_vector = vectorizer.transform(
                                [resume_clean]
                            )
                            job_vector = vectorizer.transform(
                                [job_clean]
                            )

                            similarity = float(
                                cosine_similarity(
                                    resume_vector, job_vector
                                )[0][0]
                            )
                            similarity_percent = round(
                                similarity * 100, 2
                            )

                            st.divider()
                            st.markdown(
                                '<div class="section-kicker">ANALYSIS OUTPUT</div>'
                                '<div class="section-title">Resume assessment</div>',
                                unsafe_allow_html=True,
                            )

                            metric_col, explanation_col = st.columns(
                                [0.75, 1.25], gap="large"
                            )

                            with metric_col:
                                st.metric(
                                    "Text Similarity",
                                    f"{similarity_percent}%",
                                )
                                st.progress(
                                    min(max(similarity, 0.0), 1.0)
                                )

                            with explanation_col:
                                st.markdown(
                                    """
                                    <div class="content-card">
                                        <h3>How to read this result</h3>
                                        <p>
                                            This percentage represents textual
                                            similarity between the uploaded
                                            resume and the job description.
                                            It is not a hiring probability,
                                            professional assessment or guarantee.
                                        </p>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

                            matched, missing = compare_skills(
                                resume_text, job_description
                            )

                            st.markdown(
                                '<div class="section-kicker">SKILL REVIEW</div>'
                                '<div class="section-title">Skills comparison</div>',
                                unsafe_allow_html=True,
                            )

                            matched_col, missing_col = st.columns(2)

                            with matched_col:
                                st.markdown("#### Matched listed skills")
                                if matched:
                                    for skill in matched:
                                        st.success(skill.title())
                                else:
                                    st.info(
                                        "No listed matching skills were found."
                                    )

                            with missing_col:
                                st.markdown("#### Skills to review")
                                if missing:
                                    for skill in missing:
                                        st.warning(skill.title())
                                else:
                                    st.success(
                                        "No missing listed skills were found."
                                    )

                            resume_column = find_column(
                                df,
                                [
                                    "cleaned_resume",
                                    "resume_cleaned",
                                    "cleaned_text",
                                    "resume",
                                    "text",
                                ],
                            )
                            category_column = find_column(
                                df, ["category"]
                            )

                            if (
                                resume_column is not None
                                and category_column is not None
                            ):
                                st.markdown(
                                    '<div class="section-kicker">DATASET EXPLORATION</div>'
                                    '<div class="section-title">Similar dataset profiles</div>',
                                    unsafe_allow_html=True,
                                )

                                profile_scores = cosine_similarity(
                                    resume_vector, tfidf_matrix
                                ).flatten()

                                top_indices = profile_scores.argsort()[
                                    -5:
                                ][::-1]

                                results = df.iloc[top_indices][
                                    [category_column]
                                ].copy()
                                results.rename(
                                    columns={
                                        category_column: "Resume Category"
                                    },
                                    inplace=True,
                                )
                                results["Similarity"] = [
                                    round(
                                        float(profile_scores[index]) * 100,
                                        2,
                                    )
                                    for index in top_indices
                                ]
                                results.index = range(
                                    1, len(results) + 1
                                )

                                st.dataframe(
                                    results,
                                    use_container_width=True,
                                )
                            else:
                                st.info(
                                    "Similar profiles are unavailable because "
                                    "the dataset does not contain the expected "
                                    "resume text and category columns."
                                )

                except Exception as error:
                    st.error("The analysis could not be completed.")
                    st.exception(error)


# =========================================================
# ABOUT PAGE
# =========================================================

elif selected_page == "About":
    render_page_intro(
        "About SmartHire AI",
        "Explore the purpose, data foundation and machine-learning workflow behind structured resume analysis.",
    )

    st.markdown(
        f'<div class="page-feature-banner"><div><div class="eyebrow">INSIDE THE PLATFORM</div><h2>How SmartHire AI works</h2><p>From document extraction to similarity scoring, each stage supports a clearer review.</p></div><img src="{USER_IMAGE_WORKFLOW}" alt="Business professionals collaborating in a modern office"></div>',
        unsafe_allow_html=True,
    )

    about_items = [
        ("01", "Our Purpose", "Support a clearer, more structured review of resume content against job requirements.", USER_IMAGE_HANDSHAKE),
        ("02", "Technology Stack", "Built with Python, Streamlit, Pandas, Scikit-learn and Hugging Face Hub.", USER_IMAGE_WORKFLOW),
        ("03", "Dataset Foundation", "Uses the project resume dataset and its available category and text fields.", USER_IMAGE_WORKFLOW),
        ("04", "Text Extraction", "Reads supported PDF, DOCX and TXT resume files for text-based analysis.", USER_IMAGE_RESUME),
        ("05", "Text Preparation", "Normalizes text and removes unnecessary formatting before comparison.", USER_IMAGE_RESUME),
        ("06", "TF-IDF Vectorization", "Converts resume and job-description text into numerical feature vectors.", USER_IMAGE_WORKFLOW),
        ("07", "Cosine Similarity", "Measures the similarity between the resume and the supplied job description.", USER_IMAGE_RESUME),
        ("08", "Skills Comparison", "Highlights skills found in both texts and skills listed only in the job requirements.", USER_IMAGE_HANDSHAKE),
        ("09", "Profile Exploration", "Finds similar records from the project dataset using the stored TF-IDF matrix.", USER_IMAGE_WORKFLOW),
        ("10", "Responsible Review", "Presents analysis as decision support; final hiring decisions remain with people.", USER_IMAGE_HANDSHAKE),
    ]

    st.markdown(
        '<div class="section-kicker">THE SMART HIRE FRAMEWORK</div>'
        '<div class="section-title">Ten building blocks of the platform</div>',
        unsafe_allow_html=True,
    )

    for row_start in range(0, len(about_items), 2):
        card_columns = st.columns(2, gap="large")
        for column, item in zip(card_columns, about_items[row_start:row_start + 2]):
            number, title, description, image_url = item
            with column:
                st.markdown(
                    f"""
                    <div class="about-grid-card">
                        <img src="{image_url}" alt="{title}" loading="lazy">
                        <div class="about-grid-copy">
                            <div class="feature-index">OVERVIEW {number}</div>
                            <h3>{title}</h3>
                            <p>{description}</p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# =========================================================
# CONTACT PAGE
# =========================================================

elif selected_page == "Contact":
    render_page_intro(
        "Contact SmartHire AI",
        "Share feedback about this demonstration platform.",
    )
    st.markdown(
        f'<div class="contact-hero"><div><div class="eyebrow">SMART HIRE AI · PROJECT OVERVIEW</div><h2>Bringing clarity to resume evaluation</h2><p>SmartHire AI is an academic machine-learning project that compares resume text with job requirements, highlights shared and missing skills, and explores similar records from the connected CV dataset.</p><div class="contact-tags"><span>Resume analysis</span><span>Skills comparison</span><span>Candidate similarity</span></div></div><img src="{USER_IMAGE_CONTACT}" alt="Real business professionals collaborating in a modern workplace"></div>',
        unsafe_allow_html=True,
    )

    contact_a, contact_b, contact_c = st.columns(3, gap="large")
    contact_overview = [
        (contact_a, "PROJECT PURPOSE", "Support a more structured review of resume content against a specific job description."),
        (contact_b, "MACHINE-LEARNING METHOD", "Use TF-IDF vectors and cosine similarity to compare text, alongside a transparent skills review."),
        (contact_c, "HUMAN-CENTRED USE", "Present results as decision support only; people remain responsible for recruitment decisions."),
    ]
    for col, heading, copy in contact_overview:
        with col:
            st.markdown(f'<div class="contact-info-card"><div class="panel-kicker">{heading}</div><p>{copy}</p></div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="content-card">
            <h3>Project feedback</h3>
            <p>Use the form below to share comments or suggestions about the SmartHire AI project demonstration. This form is a front-end preview and does not send or store messages.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("contact_feedback_form", clear_on_submit=False):
        name = st.text_input("Your Name")
        email = st.text_input("Your Email")
        message = st.text_area(
            "Your Message",
            height=150,
            placeholder="Write your feedback here...",
        )
        submitted = st.form_submit_button(
            "Submit Feedback",
            use_container_width=True,
        )

        if submitted:
            if not name.strip() or not email.strip() or not message.strip():
                st.warning("Please complete all fields.")
            elif not re.match(
                r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email.strip()
            ):
                st.warning("Please enter a valid email address.")
            else:
                st.success(
                    "Thank you for your feedback. "
                    "This is a demonstration form; no message was sent or stored."
                )


# =========================================================
# FOOTER
# =========================================================

render_footer()
