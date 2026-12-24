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
HERO_IMAGE_DATA = 'professional_woman.png'
USER_IMAGE_HANDSHAKE = 'https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1600&q=85'
USER_IMAGE_WORKFLOW = 'https://images.unsplash.com/photo-1758518729908-d4220a678d81?auto=format&fit=crop&fm=jpg&q=85&w=1400'
USER_IMAGE_RESUME = 'https://images.unsplash.com/photo-1758518730380-04c8e0d57b68?auto=format&fit=crop&fm=jpg&q=85&w=1400'
# =========================================================
# DESIGN SYSTEM
# =========================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{
 --ink:#101820;--ink2:#1d2b35;--paper:#f4f0e8;--white:#fffdf8;
 --coral:#f06b4f;--coral2:#d94f39;--muted:#68747c;--line:#e2ddd3;
 --mint:#b9d7c8;--gold:#d7b77a;
}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:var(--paper);background-image:radial-gradient(circle at 92% 8%,rgba(240,107,79,.12),transparent 24%),radial-gradient(circle at 4% 42%,rgba(185,215,200,.24),transparent 25%)}
[data-testid="stHeader"]{background:rgba(244,240,232,.92)}
.main .block-container{max-width:1460px;padding:1.35rem 2.4rem 3.5rem}
h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif;color:var(--ink);letter-spacing:-.8px}
p,label,.stMarkdown{color:var(--muted)}
.brand-shell{display:flex;align-items:center;gap:15px;background:var(--ink);border:1px solid var(--ink);border-radius:4px;padding:14px 20px;margin:5px 0 15px;min-height:76px;box-shadow:0 15px 30px rgba(16,24,32,.13)}
.brand-symbol{width:46px;height:46px;display:flex;align-items:center;justify-content:center;background:var(--coral);color:white;border-radius:3px;font:700 15px 'Space Grotesk'}
.brand-name{color:#fffdf8;font:700 23px 'Space Grotesk';line-height:1.1;letter-spacing:-.8px}
.brand-name span{color:#ff8b70}
.brand-caption{color:#c5cec9;font-size:8px;font-weight:800;letter-spacing:2.2px;margin-top:5px}
div[data-testid="stHorizontalBlock"]{gap:16px}
.stButton>button,.stFormSubmitButton>button{min-height:48px;border-radius:3px!important;border:1px solid var(--ink)!important;background:transparent!important;color:var(--ink)!important;font-weight:800!important;letter-spacing:.2px;box-shadow:none!important;transition:all .2s ease}
.stButton>button p,.stFormSubmitButton>button p{color:inherit!important;font-weight:800!important}
.stButton>button:hover,.stFormSubmitButton>button:hover{background:var(--ink)!important;color:var(--white)!important;transform:translateY(-2px)}
.stButton>button[kind="primary"],.stFormSubmitButton>button[kind="primary"]{background:var(--coral)!important;border-color:var(--coral)!important;color:white!important}
.stButton>button[kind="primary"]:hover,.stFormSubmitButton>button[kind="primary"]:hover{background:var(--coral2)!important;border-color:var(--coral2)!important}
.eyebrow,.section-kicker,.feature-index,.panel-kicker{color:var(--coral2);font-size:10px;font-weight:800;letter-spacing:2.4px;text-transform:uppercase}
.hero-title{color:var(--ink);font:700 clamp(42px,5.4vw,76px)/.99 'Space Grotesk',sans-serif;letter-spacing:-4px;margin:0;max-width:780px}
.hero-title span{color:var(--coral)}
.hero-copy{color:#657078;font-size:16px;line-height:1.9;max-width:590px;margin-top:22px}
.hero-note{color:#87918f;font-size:10px;line-height:1.8;letter-spacing:1.5px;margin-top:20px}
.hero-artwork{display:block;width:100%;height:465px;max-height:520px;object-fit:contain;object-position:center bottom;border:0;border-radius:3px;box-shadow:none;background:transparent;filter:drop-shadow(0 22px 26px rgba(16,24,32,.16))}
.search-shell{background:var(--white);border:1px solid #d8d2c8;border-radius:4px;padding:13px 15px;box-shadow:0 14px 34px rgba(16,24,32,.07)}
.search-shell input,.stTextInput input,.stTextArea textarea,.stSelectbox [data-baseweb="select"]{border-radius:3px!important;border:1px solid #d7d1c7!important;background:#fffefa!important;color:var(--ink)!important}
.search-shell input:focus,.stTextInput input:focus,.stTextArea textarea:focus{border-color:var(--coral)!important;box-shadow:0 0 0 2px rgba(240,107,79,.12)!important}
.stat-card,.feature-card,.content-card,.workflow-card,.about-grid-card,.page-intro,.overview-panel,.input-panel,.contact-info-card{background:var(--white)!important;border:1px solid var(--line)!important;border-radius:4px!important;box-shadow:0 10px 28px rgba(16,24,32,.055)!important;color:var(--ink)}
.stat-card{padding:20px!important;min-height:126px;border-top:3px solid var(--coral)!important}
.stat-number{color:var(--ink);font:700 30px 'Space Grotesk'}
.feature-card{overflow:hidden;padding:0 0 22px;min-height:320px;display:flex;flex-direction:column;border-radius:4px!important}
.feature-card .feature-image{width:100%;height:174px;object-fit:cover;object-position:center;margin:0 0 18px;filter:saturate(.88) contrast(1.04)}
.feature-card .feature-index,.feature-card h3,.feature-card p{margin-left:20px;margin-right:20px}
.feature-card h3,.content-card h3{color:var(--ink);font-size:18px;font-weight:800;margin-bottom:8px}
.feature-card p,.content-card p{color:#68747c;font-size:13px;line-height:1.8}
.feature-card:hover{transform:translateY(-5px);box-shadow:0 20px 36px rgba(16,24,32,.13)!important}
.page-intro,.overview-panel,.input-panel,.content-card,.workflow-card,.about-grid-card,.contact-info-card{padding:23px!important}
.page-intro{border-left:4px solid var(--coral)!important}
.analyzer-hero,.page-feature-banner,.contact-hero{background:var(--ink);color:white;border-radius:4px;padding:30px;overflow:hidden}
.analyzer-hero h1,.page-feature-banner h1,.contact-hero h1{color:#fffdf8}
.analyzer-hero p,.page-feature-banner p,.contact-hero p{color:#d1d8d6}
.analyzer-hero img,.page-feature-banner img,.contact-hero img{width:100%;height:300px;object-fit:cover;border-radius:3px}
.callout{background:#e9e4d9;border-left:4px solid var(--coral);padding:25px}
hr{border-color:var(--line)!important}
[data-testid="stFileUploader"]{background:#fffdf8;border:1px dashed #b8b1a5;border-radius:4px;padding:14px}
[data-testid="stFileUploader"] button{background:var(--ink)!important;color:white!important;border-radius:3px!important}
.stProgress>div>div>div>div{background:var(--coral)!important}
.footer{margin-top:45px;padding:27px 8px;border-top:1px solid #d8d1c6}
.footer-brand{font:700 19px 'Space Grotesk';color:var(--ink)}
.footer-brand span{color:var(--coral)}
.footer-caption,.footer-note{font-size:11px;color:#78827f;margin-top:7px}
@media(max-width:800px){
 .main .block-container{padding:.8rem .8rem 2rem}
 .brand-shell{padding:11px 13px}
 .hero-title{font-size:42px;letter-spacing:-2px}
 .hero-artwork{height:290px}
 .analyzer-hero,.page-feature-banner,.contact-hero{grid-template-columns:1fr;padding:18px}
 .analyzer-hero img,.page-feature-banner img,.contact-hero img{height:205px}
 .stat-card{min-height:100px;padding:14px!important}
 .stat-number{font-size:24px}
}
@media(min-width:1400px){.main .block-container{max-width:1540px}}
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


def get_hero_image_uri():
    """Load the transparent brand portrait committed beside app.py."""
    from base64 import b64encode
    image_path = Path(__file__).parent / HERO_IMAGE_DATA
    if image_path.exists():
        encoded = b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    return USER_IMAGE_RESUME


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

header_cols = st.columns([1.55, 0.62, 1.05, 0.55, 0.62, 1.25, 0.82], gap="small")
with header_cols[0]:
    st.markdown(
        """<div class="brand-shell"><div class="brand-symbol">SH</div><div><div class="brand-name">SmartHire <span>AI</span></div><div class="brand-caption">CAREER INTELLIGENCE</div></div></div>""",
        unsafe_allow_html=True,
    )
if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"
def change_page(page_name):
    st.session_state.current_page = page_name
for col, page_name, key in [
    (header_cols[1], "Home", "nav_home"),
    (header_cols[2], "Resume Analyzer", "nav_analyzer"),
    (header_cols[3], "About", "nav_about"),
    (header_cols[4], "Contact", "nav_contact"),
]:
    with col:
        if st.button(page_name, key=key, use_container_width=True):
            change_page(page_name)
with header_cols[5]:
    with st.form("global_search_form", clear_on_submit=False):
        search_query = st.text_input("Search features", placeholder="Search features...", label_visibility="collapsed", key="global_search_query")
        search_submitted = st.form_submit_button("⌕", use_container_width=True)
with header_cols[6]:
    if st.button("✦ Get Started", key="header_get_started", type="primary", use_container_width=True):
        st.session_state.current_page = "Resume Analyzer"
        st.rerun()

SEARCH_DESTINATIONS = {
    "home": "Home", "overview": "Home", "dataset": "Home", "cv records": "Home",
    "categories": "Home", "tf-idf features": "Home", "resume": "Resume Analyzer",
    "upload": "Resume Analyzer", "analyzer": "Resume Analyzer", "job description": "Resume Analyzer",
    "similarity": "Resume Analyzer", "matched skills": "Resume Analyzer", "missing skills": "Resume Analyzer",
    "candidate matching": "Resume Analyzer", "about": "About", "technology": "About",
    "workflow": "About", "purpose": "About", "method": "About", "how it works": "About",
    "contact": "Contact", "feedback": "Contact", "project overview": "Contact",
}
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
        with st.form("home_hero_search_form", clear_on_submit=False):
            hero_query = st.text_input("Find a feature", placeholder="Search pages, features or tools...", label_visibility="collapsed")
            hero_search_clicked = st.form_submit_button("⌕ Search SmartHire", use_container_width=True)
        if hero_search_clicked:
            q = hero_query.strip().lower()
            target = next((page for term, page in SEARCH_DESTINATIONS.items() if q and (q in term or term in q)), None)
            if target:
                st.session_state.current_page = target
                st.rerun()
            elif q:
                st.info("Try searching for resume, upload, skills, dataset, About or Contact.")
        if st.button(
            "Get Started · Resume Analyzer",
            key="home_analyzer_button",
            type="primary",
        ):
            st.session_state.current_page = "Resume Analyzer"
            st.rerun()

    with hero_visual:
        st.markdown(
            f'<img class="hero-artwork" src="{get_hero_image_uri()}" alt="Professional SmartHire AI career consultant">',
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

    feature_columns = st.columns(4)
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
        (
            "04",
            "Platform Overview",
            "Explore the connected dataset, categories and model feature space.",
            USER_IMAGE_OFFICE,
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
