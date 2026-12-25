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
# SMART HIRE AI | COMPLETE STREAMLIT FRONTEND REBUILD
# Existing Hugging Face dataset and ML assets are preserved.
# =========================================================

st.set_page_config(
    page_title="SmartHire AI | Talent Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

HF_REPO_ID = "ErumAwan/SmartHire-AI-Data"
DATA_FILE = "SmartHire_Cleaned_Dataset.csv"
VECTORIZER_FILE = "SmartHire_TFIDF_Vectorizer.pkl"
MATRIX_FILE = "SmartHire_TFIDF_Matrix.pkl"

# Fresh professional photography references
HERO_IMAGE = "https://images.unsplash.com/photo-1523240795612-9a054b0db644?auto=format&fit=crop&w=1500&q=85"
ANALYSIS_IMAGE = "https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1200&q=85"
ABOUT_IMAGE = "https://images.unsplash.com/photo-1522202176988-66273c2fd55f?auto=format&fit=crop&w=1400&q=85"
PROJECT_OVERVIEW_IMAGE = "https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1800&q=85"
STREAMLIT_IMAGE = "https://images.unsplash.com/photo-1555066931-4365d14bab8c?auto=format&fit=crop&w=900&q=85"
PANDAS_IMAGE = "https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=900&q=85"
SKLEARN_IMAGE = "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=900&q=85"
FEEDBACK_IMAGE = "https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1200&q=85"
FOOTER_IMAGE = "https://images.unsplash.com/photo-1523240795612-9a054b0db644?auto=format&fit=crop&w=1600&q=85"

# ------------------------- DESIGN SYSTEM -------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --forest: #173D35;
        --forest-deep: #102D28;
        --lime: #C9F27A;
        --lime-soft: #EAF5D8;
        --paper: #F5F6F0;
        --white: #FFFFFF;
        --ink: #18231F;
        --muted: #748078;
        --line: #E1E7DF;
        --orange: #E58A58;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }
    .stApp {
        background: var(--paper);
        background-image:
            radial-gradient(circle at 90% 4%, rgba(201,242,122,.18), transparent 24%),
            linear-gradient(180deg, #F7F8F3 0%, #F1F4ED 100%);
    }
    [data-testid="stHeader"] { background: rgba(245,246,240,.88); }
    [data-testid="stToolbar"] { right: 1rem; }
    .main .block-container {
        max-width: 1480px;
        padding: 1.5rem 2.5rem 3.5rem;
    }

    /* Sidebar becomes the primary navigation rail */
    section[data-testid="stSidebar"] {
        background: var(--forest-deep);
        border-right: 0;
    }
    section[data-testid="stSidebar"] > div { padding: 1.4rem 1rem; }
    section[data-testid="stSidebar"] * { color: #F3F7EF; }
    .side-brand {
        padding: 12px 10px 26px;
        border-bottom: 1px solid rgba(255,255,255,.14);
        margin-bottom: 25px;
    }
    .side-mark {
        display: inline-flex; width: 42px; height: 42px;
        align-items: center; justify-content: center;
        background: var(--lime); color: var(--forest-deep);
        border-radius: 14px; font: 800 15px Manrope;
        margin-bottom: 13px;
    }
    .side-name { font: 800 22px Manrope; color: white; letter-spacing: -.8px; }
    .side-name span { color: var(--lime); }
    .side-caption { color: #AFC1B7; font-size: 9px; letter-spacing: 2px; margin-top: 5px; }
    .side-label {
        color: #AFC1B7; font-size: 9px; font-weight: 800;
        letter-spacing: 2px; margin: 22px 10px 9px;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #EAF1EA !important; font-weight: 600;
        padding: 7px 3px;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 8px; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] input:checked + div {
        color: var(--lime) !important;
    }
    .sidebar-note {
        margin-top: 30px; padding: 15px;
        border: 1px solid rgba(255,255,255,.15);
        border-radius: 14px; color: #C3D0C8;
        font-size: 11px; line-height: 1.7;
    }
    .sidebar-note strong { color: var(--lime); }

    /* Typography and reusable blocks */
    h1, h2, h3, h4 { font-family: 'Manrope', sans-serif; color: var(--ink); letter-spacing: -.8px; }
    p, label, .stMarkdown { color: var(--muted); }
    .eyebrow {
        color: #638348; text-transform: uppercase; font-size: 10px;
        font-weight: 800; letter-spacing: 2.2px;
    }
    .page-heading {
        font: 800 clamp(34px, 4.5vw, 62px)/1.02 Manrope;
        letter-spacing: -3px; color: var(--forest-deep); margin: 8px 0 14px;
    }
    .page-lead { max-width: 660px; font-size: 15px; line-height: 1.85; color: #68766E; }
    .section-head { margin: 38px 0 17px; }
    .section-head h2 { font: 800 27px Manrope; color: var(--forest-deep); margin: 5px 0; }
    .section-head p { margin: 0; font-size: 13px; }
    .surface {
        background: var(--white); border: 1px solid var(--line);
        border-radius: 20px; padding: 23px;
        box-shadow: 0 12px 35px rgba(26,54,43,.045);
    }
    .surface-green {
        background: var(--forest); color: white;
        border-radius: 22px; padding: 27px;
    }
    .surface-green h2, .surface-green h3 { color: white; }
    .surface-green p { color: #D2E0D7; }
    .mini-label { color: #78916D; font-size: 9px; font-weight: 800; letter-spacing: 1.8px; }
    .big-number { font: 800 32px Manrope; color: var(--forest-deep); margin-top: 7px; }
    .stat-caption { color: #819087; font-size: 11px; margin-top: 2px; }
    .pill {
        display: inline-block; padding: 7px 11px; margin: 4px 5px 0 0;
        border-radius: 30px; background: var(--lime-soft);
        color: #46633C; font-size: 10px; font-weight: 700;
    }
    .feature-number { color: #91A78A; font: 800 11px Manrope; letter-spacing: 1px; }
    .feature-title { color: var(--forest-deep); font: 800 18px Manrope; margin: 12px 0 7px; }
    .feature-copy { color: #758179; font-size: 12px; line-height: 1.75; }
    .photo-card {
        border-radius: 20px; overflow: hidden; background: white;
        border: 1px solid var(--line); height: 100%;
    }
    .photo-card img {
        width: 100%; height: 190px; object-fit: cover;
        object-position: center center; display: block;
    }
    .photo-card-copy { padding: 18px; }
    .image-frame {
        width: 100%; overflow: hidden; border-radius: 24px;
        background: #E8EDE5; border: 1px solid var(--line);
        aspect-ratio: 4 / 3;
    }
    .hero-photo {
        width: 100%; height: 100%; min-height: 280px;
        max-height: 430px; object-fit: cover;
        object-position: center 24%; display: block;
        border-radius: 24px;
        box-shadow: 0 24px 50px rgba(16,45,40,.12);
    }
    .content-photo {
        width: 100%; height: 260px; object-fit: cover;
        object-position: center center; display: block;
        border-radius: 20px; border: 1px solid var(--line);
    }
    /* Preserve the six stage image layout; only the lead photo avoids face cropping. */
    [data-testid="stImage"] img {
        width: 100%; height: 320px; object-fit: cover; object-position: center;
        border-radius: 24px; border: 1px solid var(--line);
        box-shadow: 0 18px 42px rgba(16,45,40,.10);
    }
    [data-testid="stImage"]:has(img[src*="photo-1522202176988-66273c2fd55f"]) img {
        height: auto; max-height: 460px; object-fit: contain;
        object-position: center center; background: #E8EDE5;
    }
    .project-overview-banner {
        min-height: 235px; border-radius: 24px; overflow: hidden; margin: 22px 0 28px;
        display: flex; align-items: end; padding: 28px;
        background-image: linear-gradient(90deg, rgba(13,39,33,.86), rgba(13,39,33,.18)),
                          url("https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1800&q=85");
        background-size: cover; background-position: center 32%;
        box-shadow: 0 18px 42px rgba(16,45,40,.12);
    }
    .project-overview-banner h2 { color: white; font: 800 clamp(24px,3vw,38px) Manrope; margin: 0 0 7px; }
    .project-overview-banner p { color: #E7F0E8; max-width: 620px; margin: 0; line-height: 1.7; }
    .tech-card { overflow: hidden; padding: 0; }
    .tech-card img { display:block; width:100%; height:145px; object-fit:cover; }
    .tech-card-copy { padding:18px 20px 21px; }
    .feedback-glass-note {
        border: 1px solid rgba(255,255,255,.68); border-radius: 18px; padding: 18px 20px;
        background: linear-gradient(120deg, rgba(255,255,255,.72), rgba(238,245,232,.58)),
                    url("https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1200&q=85") center/cover;
        backdrop-filter: blur(12px); box-shadow: 0 12px 32px rgba(16,45,40,.07);
    }
    div[data-testid="stForm"]:has(input[aria-label="Your name"]) {
        background: rgba(255,255,255,.52) !important; backdrop-filter: blur(14px);
        border: 1px solid rgba(255,255,255,.82) !important; border-radius: 20px !important;
        padding: 20px !important; box-shadow: 0 14px 38px rgba(16,45,40,.07) !important;
    }
    div[data-testid="stForm"]:has(input[aria-label="Your name"]) input,
    div[data-testid="stForm"]:has(textarea[aria-label="Your feedback"]) textarea {
        background: rgba(255,255,255,.66) !important; backdrop-filter: blur(8px);
        border-color: rgba(189,205,188,.78) !important;
    }
    .footer-visual {
        margin-top: 44px; min-height: 175px; border-radius: 22px; padding: 27px 30px;
        display:flex; flex-direction:column; justify-content:center;
        background-image: linear-gradient(90deg, rgba(12,40,34,.91), rgba(12,40,34,.46)),
                          url("https://images.unsplash.com/photo-1523240795612-9a054b0db644?auto=format&fit=crop&w=1600&q=85");
        background-size:cover; background-position:center 38%; color:#EAF2E9;
        box-shadow: 0 18px 42px rgba(16,45,40,.12);
    }
    .footer-visual strong { color:white; font:800 22px Manrope; }
    .footer-visual p { color:#E2EDE4; margin:6px 0 0; font-size:12px; line-height:1.7; }
    .hero-stamp {
        display: inline-block; background: var(--lime); color: var(--forest-deep);
        border-radius: 30px; padding: 8px 13px; font-size: 10px;
        font-weight: 800; letter-spacing: 1px;
    }
    .workflow-step {
        background: white; border: 1px solid var(--line); border-radius: 16px;
        padding: 17px; min-height: 142px;
    }
    .workflow-step b { display: block; color: #79916E; font: 800 11px Manrope; }
    .workflow-step strong { display: block; color: var(--forest-deep); margin: 10px 0 5px; font: 800 15px Manrope; }
    .workflow-step span { color: #7B877F; font-size: 11px; line-height: 1.6; }
    .footer {
        border-top: 1px solid #DDE5DB; margin-top: 45px; padding: 24px 0 8px;
        color: #87928A; font-size: 11px;
    }
    .footer strong { color: var(--forest-deep); font: 800 17px Manrope; }


    /* Premium minimal header search */
    [data-testid="stForm"] {
        border: 0 !important;
        padding: 0 !important;
        background: transparent !important;
        margin: 0 !important;
    }
    [data-testid="stForm"] input {
        min-height: 46px !important;
        border-radius: 14px !important;
        padding: 0 19px !important;
        background: rgba(255,255,255,.96) !important;
        border: 1px solid #D9E3D8 !important;
        box-shadow: 0 7px 22px rgba(23,61,53,.055) !important;
        font-size: 13px !important;
        transition: border-color .2s ease, box-shadow .2s ease;
    }
    [data-testid="stForm"] input:focus {
        border-color: #8EAF73 !important;
        box-shadow: 0 0 0 3px rgba(142,175,115,.13), 0 8px 24px rgba(23,61,53,.06) !important;
    }
    [data-testid="stForm"] button {
        min-height: 46px !important;
        min-width: 54px !important;
        border-radius: 14px !important;
        background: #173D35 !important;
        border: 1px solid #173D35 !important;
        font-size: 19px !important;
        font-weight: 600 !important;
    }
    [data-testid="stForm"] button:hover {
        background: #24584B !important;
        border-color: #24584B !important;
        transform: translateY(-1px);
    }
    /* Native Streamlit controls */
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 12px !important; min-height: 46px;
        border: 1px solid var(--forest) !important;
        background: var(--forest) !important; color: white !important;
        font-weight: 800 !important; transition: .2s ease;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: #24584B !important; border-color: #24584B !important;
        transform: translateY(-2px);
    }
    .stButton > button[kind="secondary"] {
        background: white !important; color: var(--forest) !important;
    }
    .stTextInput input, .stTextArea textarea, .stSelectbox [data-baseweb="select"] {
        background: white !important; border: 1px solid #DCE4DA !important;
        border-radius: 12px !important; color: var(--ink) !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #8EAF73 !important;
        box-shadow: 0 0 0 2px rgba(142,175,115,.13) !important;
    }
    [data-testid="stFileUploader"] {
        background: #FBFCF8; border: 1px dashed #A9BBA2;
        border-radius: 16px; padding: 14px;
    }
    [data-testid="stFileUploader"] button {
        background: var(--forest) !important; color: white !important;
        border-radius: 10px !important;
    }
    .stProgress > div > div > div > div { background: #8EB66A !important; }
    [data-testid="stMetric"] {
        background: white; padding: 15px; border: 1px solid var(--line);
        border-radius: 14px;
    }
    [data-testid="stMetricValue"] { color: var(--forest-deep); font-family: Manrope; }
    hr { border-color: #DFE6DC !important; }
    @media (max-width: 900px) {
        .main .block-container { padding: 1rem 1rem 2rem; }
        .hero-photo { min-height: 230px; max-height: 300px; margin-top: 18px; }
        .image-frame { aspect-ratio: 5 / 4; }
        .content-photo { height: 220px; }
        .page-heading { letter-spacing: -1.8px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- MODEL / DATA -------------------------
@st.cache_resource(show_spinner="Loading SmartHire AI dataset and ML model...")
def load_project():
    if "HF_TOKEN" not in st.secrets:
        raise RuntimeError("HF_TOKEN is missing. Add it in Streamlit app Secrets.")
    token = st.secrets["HF_TOKEN"]
    data_path = hf_hub_download(
        repo_id=HF_REPO_ID, filename=DATA_FILE, repo_type="model", token=token
    )
    vectorizer_path = hf_hub_download(
        repo_id=HF_REPO_ID, filename=VECTORIZER_FILE, repo_type="model", token=token
    )
    matrix_path = hf_hub_download(
        repo_id=HF_REPO_ID, filename=MATRIX_FILE, repo_type="model", token=token
    )
    data = pd.read_csv(data_path)
    vectorizer = joblib.load(vectorizer_path)
    matrix = joblib.load(matrix_path)
    if len(data) != matrix.shape[0]:
        raise ValueError("Dataset and TF-IDF matrix row counts do not match.")
    return data, vectorizer, matrix

try:
    df, vectorizer, tfidf_matrix = load_project()
    project_ready, project_error = True, None
except Exception as error:
    df, vectorizer, tfidf_matrix = None, None, None
    project_ready, project_error = False, str(error)

# ------------------------- ML / FILE HELPERS -------------------------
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
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if filename.endswith(".docx"):
        document = Document(io.BytesIO(content))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    raise ValueError("Unsupported file type.")

def find_column(data, possible_names):
    normalized = {str(column).strip().lower(): column for column in data.columns}
    for name in possible_names:
        if name in normalized:
            return normalized[name]
    return None

SKILLS = [
    "python", "java", "javascript", "html", "css", "react", "node.js",
    "sql", "mysql", "mongodb", "machine learning", "data analysis",
    "communication", "project management", "excel", "c++", "git",
    "cloud computing", "artificial intelligence", "problem solving",
    "teamwork", "leadership", "flask", "django", "power bi", "tableau",
    "typescript", "bootstrap",
]

def compare_skills(resume_text, job_text):
    resume_lower, job_lower = resume_text.lower(), job_text.lower()
    required = [skill for skill in SKILLS if skill in job_lower]
    matched = [skill for skill in required if skill in resume_lower]
    missing = [skill for skill in required if skill not in resume_lower]
    return matched, missing

def section_heading(kicker, title, copy=""):
    st.markdown(
        f'<div class="section-head"><div class="eyebrow">{kicker}</div>'
        f'<h2>{title}</h2><p>{copy}</p></div>',
        unsafe_allow_html=True,
    )

def footer():
    st.markdown(
        '<div class="footer-visual"><strong>SmartHire AI</strong>'
        '<p>Intelligent CV &amp; Internship Matching System<br>'
        'Student CV analysis · Internship description matching · Skills comparison<br>'
        'Machine-learning decision support. Match scores are guidance, not selection decisions.</p></div>',
        unsafe_allow_html=True,
    )

# ------------------------- MINIMAL BRAND HEADER + PREMIUM SEARCH -------------------------
def set_public_page(destination):
    st.session_state.page = destination
    st.session_state.main_navigation = destination


def search_public_site():
    query = st.session_state.get("public_search", "").strip().lower()
    destinations = [
        (("home", "overview", "dataset", "cv records", "categories", "tf-idf"), "Overview"),
        (("resume", "upload", "job description", "skills", "matching", "candidate"), "Resume Studio"),
        (("how it works", "workflow", "cosine", "vectorizer", "preprocessing", "model"), "How It Works"),
        (("about", "project", "technology", "contact", "feedback"), "Project Details"),
    ]
    destination = next((page_name for terms, page_name in destinations
                        if any(term in query for term in terms)), None)
    if destination:
        set_public_page(destination)
        st.session_state.public_search_message = ""
    elif query:
        st.session_state.public_search_message = (
            "No matching section found. Try searching for internships, skills, CV matching or project details."
        )

header_brand, search_area = st.columns(
    [2.1, 4.2], gap="large", vertical_alignment="center"
)
with header_brand:
    st.markdown(
        '<div style="padding:5px 0 8px;font:800 22px Manrope;color:#102D28;'
        'letter-spacing:-.8px">SmartHire <span style="color:#789B5D">AI</span></div>'
        '<div style="font:600 9px Manrope;letter-spacing:.35px;color:#748078;line-height:1.45">'
        'Intelligent CV &amp; Internship Matching System</div>',
        unsafe_allow_html=True,
    )
with search_area:
    with st.form("public_global_search", clear_on_submit=False):
        search_input_col, search_button_col = st.columns([7, 0.72], gap="small")
        with search_input_col:
            st.text_input(
                "Search",
                placeholder="Search internships, skills or CV insights",
                label_visibility="collapsed", key="public_search",
            )
        with search_button_col:
            st.form_submit_button("⌕", use_container_width=True, on_click=search_public_site)
if st.session_state.get("public_search_message"):
    st.info(st.session_state.public_search_message)
st.markdown('<div style="height:1px;background:#E1E7DF;margin:2px 0 18px"></div>',
            unsafe_allow_html=True)

# ------------------------- SIDEBAR NAVIGATION -------------------------
with st.sidebar:
    st.markdown(
        '<div class="side-brand"><div class="side-mark">SH</div>'
        '<div class="side-name">SmartHire <span>AI</span></div>'
        '<div class="side-caption">INTELLIGENT CV &amp; INTERNSHIP MATCHING SYSTEM</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-label">WORKSPACE</div>', unsafe_allow_html=True)
    if "page" not in st.session_state:
        st.session_state.page = "Overview"
    if st.session_state.get("main_navigation") in ["Overview", "Resume Studio", "How It Works", "Project Details"]:
        st.session_state.page = st.session_state.main_navigation
    page = st.radio(
        "Main navigation",
        ["Overview", "Resume Studio", "How It Works", "Project Details"],
        label_visibility="collapsed",
        key="main_navigation",
        index=["Overview", "Resume Studio", "How It Works", "Project Details"].index(
            st.session_state.page
        ),
    )
    st.session_state.page = page
    st.markdown(
        '<div class="sidebar-note"><strong>SMARTER REVIEW</strong><br>'
        'A smarter way to compare student CVs with internship requirements '
        'using text-based machine learning.</div>',
        unsafe_allow_html=True,
    )

# ------------------------- OVERVIEW PAGE -------------------------
if page == "Overview":
    hero_left, hero_right = st.columns([1.08, 0.92], gap="large")
    with hero_left:
        st.markdown(
            '<div style="padding:24px 0 8px">'
            '<span class="hero-stamp">✦ CV &amp; INTERNSHIP MATCHING</span>'
            '<div class="page-heading" style="margin-top:20px">Find internships<br>'
            '<span style="color:#789B5D">that match your skills.</span></div>'
            '<p class="page-lead">Upload a student CV, add an internship description and discover '
            'how closely the skills and experience align. SmartHire AI uses machine learning '
            'to show a clear match score, matched skills and skills to strengthen.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Resume Studio  →", type="primary", key="overview_start"):
            st.session_state.page = "Resume Studio"
            st.session_state.main_navigation = "Resume Studio"
            st.rerun()
        st.markdown(
            '<div style="margin-top:18px"><span class="pill">Student CV analysis</span>'
            '<span class="pill">Internship matching</span><span class="pill">Skill gap review</span></div>',
            unsafe_allow_html=True,
        )
    with hero_right:
        st.markdown(
            f'<div class="image-frame"><img class="hero-photo" src="{HERO_IMAGE}" '
            'alt="University students collaborating on career preparation"></div>',
            unsafe_allow_html=True,
        )

    if project_ready:
        total_records = len(df)
        category_col = find_column(df, ["category"])
        category_count = int(df[category_col].nunique()) if category_col else 0
        feature_count = int(tfidf_matrix.shape[1])
    else:
        total_records = category_count = feature_count = 0

    section_heading("LIVE PROJECT SNAPSHOT", "The intelligence behind the interface",
                    "Figures are read from the connected dataset and saved TF-IDF model.")
    metric_cols = st.columns(3, gap="medium")
    metrics = [
        (metric_cols[0], "CV RECORDS", f"{total_records:,}", "Connected resume dataset"),
        (metric_cols[1], "CATEGORIES", f"{category_count:,}", "Distinct dataset categories"),
        (metric_cols[2], "TF-IDF FEATURES", f"{feature_count:,}", "Model vocabulary dimensions"),
    ]
    for col, label, value, caption in metrics:
        with col:
            st.markdown(
                f'<div class="surface"><div class="mini-label">{label}</div>'
                f'<div class="big-number">{value}</div><div class="stat-caption">{caption}</div></div>',
                unsafe_allow_html=True,
            )

    section_heading("THE PLATFORM", "A smarter path to internship alignment",
                    "Understand how a student CV compares with the requirements of a target internship.")
    feature_cols = st.columns(3, gap="medium")
    feature_data = [
        ("01", "Student CV analysis", "Extract readable education, experience and skills text from PDF, DOCX and TXT CVs.", "CV REVIEW"),
        ("02", "Internship alignment", "Compare the CV with a target internship description using TF-IDF and cosine similarity.", "MATCH SCORE"),
        ("03", "Skill gap insights", "See listed skills found in the CV and requirements that may need further development.", "SKILL REVIEW"),
    ]
    for col, (num, title, copy, tag) in zip(feature_cols, feature_data):
        with col:
            st.markdown(
                f'<div class="surface" style="min-height:210px">'
                f'<div class="feature-number">{num} / {tag}</div>'
                f'<div class="feature-title">{title}</div>'
                f'<div class="feature-copy">{copy}</div></div>',
                unsafe_allow_html=True,
            )

    section_heading("INTERNSHIP MATCHING FLOW", "From student CV to match insights")
    steps = st.columns(4, gap="small")
    workflow = [
        ("01", "Upload CV", "Add your student CV in PDF, DOCX or TXT format."),
        ("02", "Add internship", "Paste the internship description and required skills."),
        ("03", "Match", "Calculate text similarity and review matched skills."),
        ("04", "Improve", "Use missing-skill insights to guide your preparation."),
    ]
    for col, (number, title, copy) in zip(steps, workflow):
        with col:
            st.markdown(
                f'<div class="workflow-step"><b>STEP {number}</b>'
                f'<strong>{title}</strong><span>{copy}</span></div>',
                unsafe_allow_html=True,
            )

    if not project_ready:
        st.error("The dataset or model could not be loaded. Check the Streamlit Secrets and Hugging Face files.")
        st.code(project_error)

# ------------------------- RESUME STUDIO -------------------------
elif page == "Resume Studio":
    st.markdown('<div class="eyebrow">STUDENT WORKSPACE / 01</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-heading">CV &amp; Internship <span style="color:#789B5D">Match Studio.</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-lead">Upload a student CV and paste the description of the internship you are interested in. '
        'SmartHire AI compares the text, highlights matched skills and shows relevant profile similarities from its CV dataset.</p>',
        unsafe_allow_html=True,
    )
    if not project_ready:
        st.error("Project data is currently unavailable.")
        st.code(project_error)
    else:
        upload_col, job_col = st.columns([0.9, 1.1], gap="large")
        with upload_col:
            st.markdown(
                '<div class="surface"><div class="mini-label">STEP 01 / STUDENT CV</div>'
                '<h3 style="margin:8px 0">Upload your CV</h3>'
                '<p style="font-size:12px">Accepted formats: PDF, DOCX and TXT.</p></div>',
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Choose student CV",
                type=["pdf", "docx", "txt"],
                help="Upload a text-based resume for analysis.",
            )
            if uploaded_file:
                st.success(f"Ready to analyze: {uploaded_file.name}")
        with job_col:
            st.markdown(
                '<div class="surface"><div class="mini-label">STEP 02 / TARGET INTERNSHIP</div>'
                '<h3 style="margin:8px 0">Add internship details</h3>'
                '<p style="font-size:12px">Include the internship role, responsibilities, eligibility and required skills.</p></div>',
                unsafe_allow_html=True,
            )
            job_description = st.text_area(
                "Internship description",
                height=205,
                placeholder="Paste the internship summary, responsibilities, eligibility and required skills here...",
            )

        analyze = st.button("Run internship match analysis  →", type="primary", use_container_width=True)
        if analyze:
            if uploaded_file is None:
                st.warning("Please upload a resume first.")
            elif not job_description.strip():
                st.warning("Please enter an internship description.")
            else:
                try:
                    with st.spinner("Extracting resume text and running the ML comparison..."):
                        resume_text = extract_resume(uploaded_file)
                        if not resume_text.strip():
                            st.error("No readable text was found. Please try another text-based document.")
                        else:
                            resume_clean = clean_text(resume_text)
                            job_clean = clean_text(job_description)
                            resume_vector = vectorizer.transform([resume_clean])
                            job_vector = vectorizer.transform([job_clean])
                            similarity = float(cosine_similarity(resume_vector, job_vector)[0][0])
                            similarity_percent = round(similarity * 100, 2)

                            st.divider()
                            section_heading("INTERNSHIP MATCH REPORT", "Your CV-to-internship alignment",
                                            "This is a text-similarity measure, not a selection probability.")
                            result_a, result_b = st.columns([0.72, 1.28], gap="large")
                            with result_a:
                                st.markdown(
                                    f'<div class="surface-green"><div class="mini-label" style="color:#C9F27A">TEXT SIMILARITY</div>'
                                    f'<div style="font:800 54px Manrope;color:white;margin:12px 0">{similarity_percent}%</div>'
                                    f'<p>Similarity between your uploaded CV and the internship description you provided.</p></div>',
                                    unsafe_allow_html=True,
                                )
                                st.progress(min(max(similarity, 0.0), 1.0))
                            with result_b:
                                st.markdown(
                                    '<div class="surface"><div class="mini-label">INTERPRETATION</div>'
                                    '<h3 style="margin:9px 0">What this score means</h3>'
                                    '<p style="font-size:13px;line-height:1.8">The score represents textual similarity '
                                    'between two pieces of text after TF-IDF vectorization. It does not measure '
                                    'candidate quality, guarantee suitability or make a hiring decision.</p></div>',
                                    unsafe_allow_html=True,
                                )

                            matched, missing = compare_skills(resume_text, job_description)
                            section_heading("SKILL REVIEW", "What appears in the comparison")
                            skill_a, skill_b = st.columns(2, gap="large")
                            with skill_a:
                                st.markdown('<div class="surface"><h3>✓ Matched listed skills</h3>', unsafe_allow_html=True)
                                if matched:
                                    st.write("  ·  ".join(skill.title() for skill in matched))
                                else:
                                    st.info("No listed matching skills were found.")
                                st.markdown("</div>", unsafe_allow_html=True)
                            with skill_b:
                                st.markdown('<div class="surface"><h3>＋ Skills to review</h3>', unsafe_allow_html=True)
                                if missing:
                                    st.write("  ·  ".join(skill.title() for skill in missing))
                                else:
                                    st.success("No missing listed skills were found.")
                                st.markdown("</div>", unsafe_allow_html=True)

                            resume_col = find_column(
                                df, ["cleaned_resume", "resume_cleaned", "cleaned_text", "resume", "text"]
                            )
                            category_col = find_column(df, ["category"])
                            if resume_col is not None and category_col is not None:
                                section_heading("CV DATASET INSIGHTS", "Similar CV profiles",
                                                "These are similar resume records from the connected dataset, not live internship vacancies.")
                                profile_scores = cosine_similarity(resume_vector, tfidf_matrix).flatten()
                                top_indices = profile_scores.argsort()[-5:][::-1]
                                results = df.iloc[top_indices][[category_col]].copy()
                                results.rename(columns={category_col: "Resume Category"}, inplace=True)
                                results["Similarity"] = [
                                    round(float(profile_scores[index]) * 100, 2)
                                    for index in top_indices
                                ]
                                results.index = range(1, len(results) + 1)
                                st.dataframe(results, use_container_width=True)
                            else:
                                st.info("Similar profiles are unavailable because expected resume text/category columns were not found.")
                except Exception as error:
                    st.error("The analysis could not be completed.")
                    st.exception(error)

# ------------------------- HOW IT WORKS -------------------------
elif page == "How It Works":
    st.markdown('<div class="eyebrow">METHOD / 02</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-heading">Behind the <span style="color:#789B5D">match.</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-lead">See how SmartHire AI processes a student CV and a target internship description '
        'to produce a text-based match score and skill comparison.</p>',
        unsafe_allow_html=True,
    )
    # Render through Streamlit's image component instead of a raw HTML img tag.
    # This is more reliable on Streamlit Cloud and avoids a broken-image placeholder.
    st.image(
        ABOUT_IMAGE,
        use_container_width=True,
        output_format="auto",
    )
    method_items = [
        ("01", "Document extraction", "Reads text from supported PDF, DOCX and TXT files.",
         "https://images.unsplash.com/photo-1455390582262-044cdead277a?auto=format&fit=crop&w=1000&q=85"),
        ("02", "Text cleaning", "Converts text to lowercase, removes unsupported characters and normalizes whitespace.",
         "https://images.unsplash.com/photo-1456324504439-367cee3b3c32?auto=format&fit=crop&w=1000&q=85"),
        ("03", "TF-IDF vectorization", "Transforms resume and job-description text into numerical feature vectors using the saved vectorizer.",
         "https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=1000&q=85"),
        ("04", "Cosine similarity", "Computes similarity between the resume vector and job-description vector.",
         "https://images.unsplash.com/photo-1460925895917-afdab827c52f?auto=format&fit=crop&w=1000&q=85"),
        ("05", "Skills comparison", "Checks a predefined list of skills against the resume and job description.",
         "https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1000&q=85"),
        ("06", "Dataset profile search", "Compares the resume vector with the stored TF-IDF matrix and returns the closest records.",
         "https://images.unsplash.com/photo-1556761175-b413da4baf72?auto=format&fit=crop&w=1000&q=85"),
    ]
    section_heading("MODEL PIPELINE", "Six stages of the analysis")
    for start in range(0, len(method_items), 2):
        cols = st.columns(2, gap="medium")
        for col, (number, title, copy, image_url) in zip(cols, method_items[start:start + 2]):
            with col:
                st.image(image_url, use_container_width=True)
                st.markdown(
                    f'<div class="surface" style="margin-bottom:18px;min-height:145px">'
                    f'<div class="feature-number">STAGE {number}</div>'
                    f'<div class="feature-title">{title}</div>'
                    f'<div class="feature-copy">{copy}</div></div>',
                    unsafe_allow_html=True,
                )
    st.markdown(
        '<div class="surface-green"><h3>Responsible use</h3>'
        '<p>Similarity scores and skill lists are limited indicators. They should support human review, '
        'not replace contextual evaluation, interviews or fair recruitment practices.</p></div>',
        unsafe_allow_html=True,
    )

# ------------------------- PROJECT DETAILS -------------------------
elif page == "Project Details":
    st.markdown('<div class="eyebrow">ABOUT SMART HIRE AI / PROJECT INFORMATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-heading">Built for clearer <span style="color:#789B5D">decisions.</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-lead">SmartHire AI – Intelligent CV &amp; Internship Matching System is an academic machine-learning project that helps students compare their CV content with internship requirements and understand their skill alignment.'
        '</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="project-overview-banner"><div><h2>Technology with a clear purpose.</h2>'
        '<p>A focused student project combining Python, data processing and machine-learning methods '
        'to make CV-to-internship comparison easier to understand.</p></div></div>',
        unsafe_allow_html=True,
    )
    detail_left, detail_right = st.columns([1, 1], gap="large")
    with detail_left:
        st.markdown(
            '<div class="surface"><div class="mini-label">PROJECT PURPOSE</div>'
            '<h3 style="margin:10px 0">A focused internship matching experience</h3>'
            '<p style="font-size:13px;line-height:1.8">The platform compares a student CV with a target internship description, calculates text similarity, checks a predefined skills list and explores related CV profiles from the connected dataset. It does not currently fetch live internship vacancies.'
            ''
            '</p></div>',
            unsafe_allow_html=True,
        )
    with detail_right:
        st.markdown(
            f'<div class="image-frame" style="aspect-ratio:5/4">'
            f'<img class="hero-photo" style="min-height:0;max-height:none" src="{ABOUT_IMAGE}" '
            'alt="Students collaborating on study and career development"></div>',
            unsafe_allow_html=True,
        )
    section_heading("TECHNOLOGY", "Application components")
    tech_cols = st.columns(3, gap="medium")
    tech = [
        ("Streamlit + Python", "Application interface and backend workflow.", STREAMLIT_IMAGE, "Application layer"),
        ("Pandas + Hugging Face", "Dataset loading, tabular data handling and model asset retrieval.", PANDAS_IMAGE, "Data layer"),
        ("Scikit-learn", "TF-IDF vectorization and cosine similarity calculations.", SKLEARN_IMAGE, "Machine-learning layer"),
    ]
    for col, (title, copy, image_url, label) in zip(tech_cols, tech):
        with col:
            st.markdown(
                f'<div class="surface tech-card"><img src="{image_url}" alt="{label} technology visual">'
                f'<div class="tech-card-copy"><div class="mini-label">{label.upper()}</div>'
                f'<div class="feature-title">{title}</div><div class="feature-copy">{copy}</div></div></div>',
                unsafe_allow_html=True,
            )
    section_heading("CONTACT & FEEDBACK", "Share project feedback")
    feedback_left, feedback_right = st.columns([0.92, 1.08], gap="large", vertical_alignment="center")
    with feedback_left:
        st.markdown(
            '<div class="feedback-glass-note"><div class="mini-label">SHARE YOUR THOUGHTS</div>'
            '<h3 style="color:#173D35;margin:9px 0">Your feedback helps shape the next version.</h3>'
            '<p style="font-size:12px;line-height:1.8;color:#52645A">This is a demonstration form. '
            'It checks the fields and shows a confirmation message, but does not send or store submissions.</p>'
            '</div>', unsafe_allow_html=True,
        )
    with feedback_right:
        with st.form("project_feedback_form", clear_on_submit=False):
            name = st.text_input("Your name")
            email = st.text_input("Your email")
            message = st.text_area("Your feedback", height=130)
            submitted = st.form_submit_button("Submit feedback", use_container_width=True)
            if submitted:
                if not name.strip() or not email.strip() or not message.strip():
                    st.warning("Please complete all fields.")
                elif not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email.strip()):
                    st.warning("Please enter a valid email address.")
                else:
                    st.success("Thank you. This is a demonstration form; no message was sent or stored.")

footer()
