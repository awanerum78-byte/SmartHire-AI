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
    :root { --ink:#242321; --muted:#77736B; --line:#E5DED2; --surface:#FFFDF9; --canvas:#F3F0E9; --charcoal:#242321; --gold:#B08D57; }
    html,body,[class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background:linear-gradient(135deg,#F4F1EA 0%,#EBE6DC 48%,#F8F6F1 100%);color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(244,241,234,.94); }
    .main .block-container { max-width:1280px;padding:1.6rem 2rem 3rem; }
    h1,h2,h3,h4 { font-family:'Manrope',sans-serif;color:#292722;letter-spacing:-.55px; }
    p,label,.stMarkdown { color:#5F5B54; }
    .brand-shell { display:flex;align-items:center;gap:15px;background:linear-gradient(110deg,#292824,#403C35);border:1px solid rgba(176,141,87,.35);border-radius:18px;padding:17px 23px;margin-bottom:17px;box-shadow:0 14px 32px rgba(42,38,31,.12); }
    .brand-symbol { width:49px;height:49px;flex:0 0 49px;display:flex;align-items:center;justify-content:center;border-radius:15px;color:#292824;background:linear-gradient(135deg,#E8D9BD,#B08D57);font:800 16px 'Manrope',sans-serif; }
    .brand-name { color:#FFFDF8;font:800 25px 'Manrope',sans-serif;line-height:1.1;letter-spacing:-1px; }
    .brand-name span { color:#D6B987; }
    .brand-caption { color:#D7CCBA;font-size:9px;font-weight:800;letter-spacing:2.2px;margin-top:5px; }
    div[data-testid="stHorizontalBlock"] { gap:12px; }
    .stButton>button,.stFormSubmitButton>button { min-height:44px;border-radius:11px;border:1px solid #C8B99F;background:#FFFCF6;color:#403A31!important;font-weight:700;transition:all .18s ease;box-shadow:0 4px 12px rgba(50,43,32,.04); }
    .stButton>button p,.stFormSubmitButton>button p { color:inherit!important;font-weight:700; }
    .stButton>button:hover,.stFormSubmitButton>button:hover { background:#34322E!important;border-color:#34322E!important;color:#FFF!important; }
    .stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"] { background:linear-gradient(110deg,#A98755,#C5A675)!important;border:1px solid #A98755!important;color:#211F1B!important; }
    .eyebrow,.section-kicker,.feature-index,.panel-kicker { color:#987747;font-size:10px;font-weight:800;letter-spacing:2px; }
    .hero-title { color:#25231F;font:800 clamp(38px,4.5vw,60px)/1.08 'Manrope',sans-serif;letter-spacing:-2.5px;margin:0; }
    .hero-title span { color:#A78350; }
    .hero-copy { color:#625D54;font-size:16px;line-height:1.85;max-width:600px;margin-top:20px; }
    .hero-note { color:#8A8174;font-size:10px;line-height:1.8;letter-spacing:1px;margin-top:18px; }
    .hero-artwork { display:block;width:100%;height:430px;max-height:520px;object-fit:cover;object-position:center 35%;border-radius:20px;border:1px solid #D8CDBD;box-shadow:0 18px 44px rgba(44,38,29,.14);background:#E5DED2; }
    .section-title { color:#292722;font:800 28px 'Manrope',sans-serif;letter-spacing:-.9px;margin:0 0 18px; }
    .stat-card,.feature-card,.content-card,.workflow-card,.about-grid-card,.page-intro,.overview-panel,.input-panel,.contact-info-card { background:rgba(255,253,249,.96)!important;border:1px solid #E2D9CC!important;border-radius:17px;box-shadow:0 12px 30px rgba(48,42,32,.065)!important;color:#292722; }
    .stat-card { min-height:155px;padding:22px 24px; }
    .stat-label { color:#847A6C;font-size:10px;font-weight:800;letter-spacing:1.1px; }
    .stat-number { color:#292722;font:800 31px 'Manrope',sans-serif;margin-top:9px; }
    .stat-icon { display:inline-flex;width:36px;height:36px;align-items:center;justify-content:center;border-radius:11px;background:#F0E7D8;color:#8C6C3F;font-size:18px;margin-bottom:12px; }
    .feature-card { overflow:hidden;padding:0 0 22px;min-height:350px;display:flex;flex-direction:column; }
    .feature-card .feature-image { width:100%;height:180px;object-fit:cover;object-position:center;margin:0 0 19px; }
    .feature-card .feature-index,.feature-card h3,.feature-card p { margin-left:22px;margin-right:22px; }
    .feature-card h3,.content-card h3 { color:#302D27;font-size:17px;font-weight:800;margin-bottom:8px; }
    .feature-card p,.content-card p { color:#6D675D;font-size:13px;line-height:1.8; }
    .feature-card:hover { transform:translateY(-4px);box-shadow:0 18px 36px rgba(48,42,32,.12)!important; }
    .overview-panel { padding:28px;min-height:210px; }
    .overview-panel h2,.analyzer-hero h2,.page-feature-banner h2,.contact-hero h2 { color:#2B2924!important;font:800 clamp(24px,2.6vw,34px) 'Manrope',sans-serif;margin:0 0 10px; }
    .overview-panel p,.analyzer-hero p,.page-feature-banner p,.contact-hero p { color:#6B655B!important;line-height:1.85; }
    .overview-pills,.contact-tags { display:flex;gap:9px;flex-wrap:wrap;margin:18px 0 10px; }
    .overview-pills span,.contact-tags span { border:1px solid #D9C9AE;background:#F5EFE5;color:#725A36;border-radius:99px;padding:8px 13px;font-size:11px;font-weight:700; }
    .overview-panel small { color:#8A8174;font-size:10px; }
    .callout { background:linear-gradient(110deg,rgba(39,37,32,.94),rgba(76,67,53,.88)),url("https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1800&q=90") center/cover;border:1px solid rgba(214,185,135,.35);border-radius:19px;padding:34px;margin-top:28px; }
    .callout h2 { color:#FFFDF8!important;font-size:27px;margin-bottom:8px; }
    .callout p { color:#E7DED0!important;font-size:14px;line-height:1.8;margin:0; }
    .page-intro { padding:25px 28px;margin:12px 0 22px; }
    .page-intro h1 { color:#2B2924!important; }
    .page-intro p { color:#6B655B!important;line-height:1.8;margin:0; }
    .analyzer-hero,.page-feature-banner,.contact-hero { display:grid;grid-template-columns:1.1fr .9fr;align-items:center;gap:22px;padding:24px 28px;margin:14px 0 24px;border:1px solid #E0D6C8;border-radius:21px;background:linear-gradient(120deg,#FFFDF9,#F0E9DE);box-shadow:0 14px 34px rgba(48,42,32,.07); }
    .analyzer-hero img,.page-feature-banner img,.contact-hero img { display:block;width:100%;height:245px;object-fit:cover;object-position:center;border-radius:16px;border:1px solid #D9CDBD; }
    .input-panel { padding:22px;height:100%;min-height:280px; }
    .input-panel h3 { color:#302D27!important;margin:6px 0 8px; }
    .input-panel p { color:#756D61!important;font-size:13px;line-height:1.7; }
    [data-testid="stFileUploader"] { background:#FBF8F2!important;border:1px dashed #B9A98E!important;border-radius:14px;padding:14px; }
    [data-testid="stFileUploader"] section { background:transparent!important; }
    .stTextArea textarea,.stTextInput input { background:#FFFEFB!important;color:#292722!important;border:1px solid #D9D0C3!important;border-radius:10px!important; }
    .stTextInput input::placeholder,.stTextArea textarea::placeholder { color:#9B9387!important; }
    div[data-testid="stMetric"] { background:#FFFDF9;border:1px solid #E2D9CC;border-radius:14px;padding:17px; }
    [data-testid="stDataFrame"] { border:1px solid #E2D9CC;border-radius:12px;overflow:hidden; }
    .about-grid-card { height:100%;min-height:320px;overflow:hidden;margin-bottom:18px; }
    .about-grid-card img { display:block;width:100%;height:160px;object-fit:cover; }
    .about-grid-copy { padding:18px 20px 22px; }
    .about-grid-copy h3 { color:#302D27;margin:0 0 8px;font-size:17px; }
    .about-grid-copy p { color:#6D675D;font-size:13px;line-height:1.7;margin:0; }
    .contact-info-card { min-height:155px;height:100%;padding:20px; }
    .contact-info-card p { color:#6D675D;font-size:13px;line-height:1.8;margin:12px 0 0; }
    .footer { border-top:1px solid #DED5C8;margin-top:42px;padding:24px 0 5px;text-align:center;color:#81796E;font-size:11px;line-height:1.9; }
    .footer-brand { color:#302D27;font:800 18px 'Manrope',sans-serif; }
    .footer-brand span { color:#A78350; }
    .footer-caption { color:#7E715F;font-size:11px;margin-top:4px;letter-spacing:.7px; }
    .footer-note { color:#92897D;font-size:10px;margin-top:6px; }
    .search-shell { background:#FFFDF9;border:1px solid #E1D7C8;border-radius:15px;padding:13px 16px;margin:12px 0 15px;box-shadow:0 8px 20px rgba(48,42,32,.045); }
    .search-label { color:#8A6D43;font-size:10px;font-weight:800;letter-spacing:1.6px;margin:0 0 7px; }
    hr { border-color:#DED5C8; }
    @media(max-width:800px) { .main .block-container{padding:1rem 1rem 2rem}.brand-shell{padding:13px 15px}.hero-title{font-size:39px}.hero-artwork{height:300px}.analyzer-hero,.page-feature-banner,.contact-hero{grid-template-columns:1fr;padding:20px}.analyzer-hero img,.page-feature-banner img,.contact-hero img{height:220px}.callout{padding:24px} }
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

# Global search routes users to the page containing the requested feature.
SEARCH_DESTINATIONS = {
    "home": "Home", "overview": "Home", "dataset": "Home", "cv records": "Home",
    "categories": "Home", "tf-idf features": "Home", "resume": "Resume Analyzer",
    "upload": "Resume Analyzer", "analyzer": "Resume Analyzer", "job description": "Resume Analyzer",
    "similarity": "Resume Analyzer", "matched skills": "Resume Analyzer", "missing skills": "Resume Analyzer",
    "candidate matching": "Resume Analyzer", "about": "About", "technology": "About",
    "workflow": "About", "purpose": "About", "method": "About", "how it works": "About",
    "contact": "Contact", "feedback": "Contact", "project overview": "Contact",
}
with st.container():
    st.markdown('<div class="search-shell"><div class="search-label">QUICK FIND · PAGES & FEATURES</div>', unsafe_allow_html=True)
    with st.form("global_search_form", clear_on_submit=False):
        search_col, search_button_col = st.columns([5, 1])
        with search_col:
            search_query = st.text_input("Search SmartHire AI", placeholder="Try: upload resume, dataset, skills, workflow, contact...", label_visibility="collapsed", key="global_search_query")
        with search_button_col:
            search_submitted = st.form_submit_button("Search", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
if search_submitted:
    query = search_query.strip().lower()
    matches = [(term, page) for term, page in SEARCH_DESTINATIONS.items() if query and (query in term or term in query)]
    if matches:
        st.session_state.current_page = matches[0][1]
        st.session_state.search_notice = f"Opened {matches[0][1]} for “{search_query.strip()}”."
        st.rerun()
    elif query:
        st.info("No exact match found. Try: resume, upload, dataset, skills, about, workflow or contact.")
if st.session_state.get("search_notice"):
    st.caption(st.session_state.pop("search_notice"))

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
        f'<div class="analyzer-hero"><div><div class="eyebrow">PROFESSIONAL RESUME REVIEW</div><h2>Upload. Match. Discover.</h2><p>Compare resume content with role requirements through the connected TF-IDF model.</p></div><img src="{USER_IMAGE_RESUME}" alt="HR manager reviewing a candidate resume"></div>',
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
