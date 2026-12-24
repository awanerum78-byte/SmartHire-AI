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
HERO_IMAGE = Path(__file__).parent / "professional_woman.png"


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
        background:
          linear-gradient(rgba(244,247,249,0.78), rgba(244,247,249,0.84)),
          url("https://images.unsplash.com/photo-1497366754035-f200968a6e72?auto=format&fit=crop&w=2000&q=90")
          center / cover fixed;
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
        background: rgba(255,255,255,.94);
        border: 1px solid rgba(220,231,237,.95);
        border-radius: 16px;
        padding: 23px;
        box-shadow: 0 10px 28px rgba(16,40,63,0.075);
        height: 100%;
    }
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
        transition: transform .22s ease, box-shadow .22s ease;
    }
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 16px 34px rgba(16,40,63,.11);
    }
    .feature-card .feature-image {
        display: block;
        width: 100%;
        height: 190px;
        object-fit: contain;
        object-position: center;
        padding: 8px;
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

    .hero-photo {
        min-height: 410px;
        width: 100%;
        border-radius: 24px;
        overflow: hidden;
        position: relative;
        background:
          linear-gradient(180deg, rgba(13,39,59,.03), rgba(13,39,59,.32)),
          url("https://images.unsplash.com/photo-1551836022-d5d88e9218df?auto=format&fit=crop&w=1100&q=90")
          center / cover;
        box-shadow: 0 22px 48px rgba(16,40,63,.16);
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
        background: linear-gradient(110deg, rgba(12,39,60,.94), rgba(24,92,105,.78)), url("https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=1800&q=85") center 44% / cover;
        border: 1px solid rgba(255,255,255,.35);
        border-radius: 18px;
        padding: 28px 30px;
        margin: 12px 0 22px;
        box-shadow: 0 12px 30px rgba(16,40,63,.13);
    }
    .page-intro h1, .page-intro .eyebrow { color: #FFFFFF !important; }
    .page-intro p { color: #E1EDF1 !important; }
    .analyzer-panel {
        border-radius: 16px;
        min-height: 112px;
        padding: 18px 20px;
        margin-bottom: 12px;
        color: #FFFFFF;
        background-position: center;
        background-size: cover;
        box-shadow: 0 9px 24px rgba(16,40,63,.11);
    }
    .analyzer-panel strong { display:block; color:#FFFFFF; font:800 17px 'Manrope',sans-serif; margin-bottom:6px; }
    .analyzer-panel span { color:#E3EEF2; font-size:12px; line-height:1.6; }
    .search-shell { background:rgba(255,255,255,.86); border:1px solid #DCE7ED; border-radius:15px; padding:12px 15px 2px; margin: 0 0 14px; }
    .workflow-image { width:100%; height:125px; object-fit:cover; border-radius:11px; margin-bottom:13px; }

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
            f"Dataset/matrix row mismatch: {len(data)} dataset rows, "
            f"{matrix.shape[0]} matrix rows. Rebuild the matrix from this exact dataset."
        )
    if matrix.shape[1] != len(vectorizer.get_feature_names_out()):
        raise ValueError(
            "TF-IDF matrix columns do not match the loaded vectorizer vocabulary."
        )
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("The TF-IDF matrix is empty.")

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


def contains_skill(text, skill):
    """Match a listed skill as a phrase/token, not as a substring."""
    pattern = rf"(?<![a-z0-9]){re.escape(skill.lower())}(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def compare_skills(resume_text, job_text):
    """Compare job-required skills against a transparent curated skill list."""
    required = [skill for skill in SKILLS if contains_skill(job_text, skill)]
    matched = [skill for skill in required if contains_skill(resume_text, skill)]
    missing = [skill for skill in required if skill not in matched]
    return matched, missing


def render_footer():
    st.markdown(
        """
        <div class="footer">
            <strong>SmartHire AI</strong> · Career Intelligence<br>
            Resume analysis and recruitment support demonstration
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
    st.session_state.pop("search_anchor", None)
    st.session_state.pop("search_label", None)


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

# Global search: routes to the relevant page and exposes a direct section link.
SEARCH_TARGETS = [
    ("resume analyzer", "Resume Analyzer", "resume-analyzer", "Resume Analyzer"),
    ("upload resume", "Resume Analyzer", "resume-upload", "Upload Resume"),
    ("job description", "Resume Analyzer", "job-description", "Job Description"),
    ("analyze resume", "Resume Analyzer", "analysis-output", "Analysis Output"),
    ("skill matching", "Resume Analyzer", "skill-review", "Skills Comparison"),
    ("missing skills", "Resume Analyzer", "skill-review", "Skills Comparison"),
    ("similar profiles", "Resume Analyzer", "similar-profiles", "Similar Dataset Profiles"),
    ("dataset", "Home", "dataset-overview", "Dataset Overview"),
    ("cv records", "Home", "dataset-overview", "Dataset Overview"),
    ("categories", "Home", "dataset-overview", "Dataset Overview"),
    ("tf-idf", "Home", "dataset-overview", "Dataset Overview"),
    ("vectorizer", "About", "workflow", "How the Analysis Works"),
    ("matrix", "About", "workflow", "How the Analysis Works"),
    ("cosine similarity", "About", "workflow", "How the Analysis Works"),
    ("preprocessing", "About", "workflow", "How the Analysis Works"),
    ("about", "About", "purpose", "Our Purpose"),
    ("technology", "About", "technology", "Technology Stack"),
    ("contact", "Contact", "contact-form", "Contact Form"),
    ("feedback", "Contact", "contact-form", "Contact Form"),
]
with st.container():
    st.markdown('<div class="search-shell">', unsafe_allow_html=True)
    with st.form("global_search_form"):
        search_col, search_btn_col = st.columns([5, 1])
        with search_col:
            search_query = st.text_input(
                "Search SmartHire AI",
                placeholder="Try: upload resume, dataset, TF-IDF, missing skills, About...",
                label_visibility="collapsed",
            )
        with search_btn_col:
            search_submitted = st.form_submit_button("Search", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

if search_submitted:
    query = search_query.strip().lower()
    matched_target = next(
        (target for target in SEARCH_TARGETS if target[0] in query), None
    )
    if matched_target:
        _, destination_page, anchor_id, section_label = matched_target
        st.session_state.current_page = destination_page
        st.session_state.search_anchor = anchor_id
        st.session_state.search_label = section_label
        st.rerun()
    elif query:
        st.info("No exact section found. Try: Resume Analyzer, Dataset, TF-IDF, Skills, About or Contact.")

selected_page = st.session_state.current_page
if st.session_state.get("search_anchor"):
    st.info(
        f"Search result: {st.session_state.get('search_label', 'Matching section')} — "
        f"[Jump to section](#{st.session_state.search_anchor})"
    )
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
            """
            <div class="hero-photo">
                <div class="hero-photo-caption">
                    <strong>People. Potential. Possibility.</strong>
                    <span>A clearer, more structured way to review career opportunities.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div id="dataset-overview"></div>'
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
        total_records = "Unavailable"
        categories = "Unavailable"
        feature_count = "Unavailable"

    stat1, stat2, stat3 = st.columns(3)
    stats = [
        (stat1, "CV RECORDS", f"{total_records:,}", "▤", "https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?auto=format&fit=crop&w=900&q=80"),
        (stat2, "CV CATEGORIES", f"{categories:,}", "◈", "https://images.unsplash.com/photo-1552664730-d307ca884978?auto=format&fit=crop&w=900&q=80"),
        (stat3, "TF-IDF FEATURES", f"{feature_count:,}", "⌘", "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=900&q=80"),
    ]

    for column, label, value, icon, image_url in stats:
        with column:
            st.markdown(
                f"""
                <div class="stat-card" style="background-image:url('{image_url}')">
                    <div class="stat-icon">{icon}</div>
                    <div class="stat-label">{label}</div>
                    <div class="stat-number">{value}</div>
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
            "https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?auto=format&fit=crop&w=900&q=85",
        ),
        (
            "02",
            "Skills Comparison",
            "Review listed skills that appear in both the resume and job requirements.",
            "https://images.unsplash.com/photo-1552664730-d307ca884978?auto=format&fit=crop&w=900&q=85",
        ),
        (
            "03",
            "Candidate Matching",
            "Explore similar dataset records using TF-IDF and cosine similarity.",
            "https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=900&q=85",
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
    st.markdown('<div id="resume-analyzer"></div>', unsafe_allow_html=True)
    render_page_intro(
        "Resume Analyzer",
        "Upload a resume and add a job description to review text "
        "similarity, listed skills and related dataset profiles.",
    )

    if not project_ready:
        st.error("Project data is currently unavailable.")
        st.code(project_error)
    else:
        upload_column, job_column = st.columns(2, gap="large")

        with upload_column:
            st.markdown('<div id="resume-upload"></div><div class="analyzer-panel" style="background-image:linear-gradient(100deg,rgba(12,39,60,.91),rgba(24,92,105,.60)),url(https://images.unsplash.com/photo-1586281380349-632531db7ed4?auto=format&fit=crop&w=900&q=80)"><strong>01 · Upload Resume</strong><span>Bring your existing CV into the analysis workflow.</span></div>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Choose a PDF, DOCX or TXT file",
                type=["pdf", "docx", "txt"],
                help="Upload a text-based resume for analysis.",
            )

        with job_column:
            st.markdown('<div id="job-description"></div><div class="analyzer-panel" style="background-image:linear-gradient(100deg,rgba(12,39,60,.91),rgba(24,92,105,.60)),url(https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?auto=format&fit=crop&w=900&q=80)"><strong>02 · Job Description</strong><span>Paste the role requirements you want to compare against.</span></div>', unsafe_allow_html=True)
            job_description = st.text_area(
                "Paste the job requirements",
                height=190,
                placeholder=(
                    "Add the role summary, required skills "
                    "and job responsibilities..."
                ),
            )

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
                                '<div id="analysis-output"></div>'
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
                                '<div id="skill-review"></div>'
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

                            st.markdown("#### Suggested learning priorities")
                            if missing:
                                st.write(
                                    "Based on the skills detected in this job description, "
                                    "consider building experience in: "
                                    + ", ".join(skill.title() for skill in missing)
                                    + "."
                                )
                            else:
                                st.info(
                                    "No gaps were detected within the platform's listed skill vocabulary. "
                                    "Review the full job description for additional role-specific requirements."
                                )

                            category_column = find_column(df, ["category"])

                            if category_column is not None and len(df) == tfidf_matrix.shape[0]:
                                st.markdown(
                                    '<div id="similar-profiles"></div>'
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
                    st.error("The analysis could not be completed. Please check that the uploaded file is readable and the job description contains text.")
                    with st.expander("Technical details"):
                        st.code(str(error))


# =========================================================
# ABOUT PAGE
# =========================================================

elif selected_page == "About":
    render_page_intro(
        "About SmartHire AI",
        "A resume analysis demonstration focused on text processing, "
        "skill comparison and candidate-profile similarity.",
    )

    about_left, about_right = st.columns(2, gap="large")

    with about_left:
        st.markdown(
            """
            <div id="purpose"></div>
            <div class="content-card">
                <img class="workflow-image" src="https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=900&q=85" alt="Professional collaboration">
                <h3>Our Purpose</h3>
                <p>
                    SmartHire AI demonstrates how resume content can be
                    compared with job requirements using natural language
                    preprocessing and machine-learning text features.
                    It is designed to support structured review, not to
                    make automated hiring decisions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with about_right:
        st.markdown(
            """
            <div id="technology"></div>
            <div class="content-card">
                <img class="workflow-image" src="https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=900&q=85" alt="Data and technology">
                <h3>Technology Stack</h3>
                <p>
                    Python · Streamlit · Pandas · Scikit-learn ·
                    TF-IDF Vectorization · Cosine Similarity ·
                    Hugging Face Hub
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div id="workflow"></div>'
        '<div class="section-kicker">THE WORKFLOW</div>'
        '<div class="section-title">How the analysis works</div>',
        unsafe_allow_html=True,
    )

    workflow_items = [
        ("01", "Upload CV", "The user selects a PDF, DOCX or TXT resume.", "https://images.unsplash.com/photo-1455390582262-044cbed4d4a6?auto=format&fit=crop&w=700&q=80"),
        ("02", "Extract Text", "Python extracts readable text from the uploaded file.", "https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?auto=format&fit=crop&w=700&q=80"),
        ("03", "Clean Text", "Text is lowercased and unnecessary characters are normalized.", "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=700&q=80"),
        ("04", "Identify Terms", "The system checks relevant words and listed skills.", "https://images.unsplash.com/photo-1552664730-d307ca884978?auto=format&fit=crop&w=700&q=80"),
        ("05", "Add Job Details", "The user pastes the internship or job description.", "https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?auto=format&fit=crop&w=700&q=80"),
        ("06", "Build Vectors", "The saved TF-IDF vectorizer transforms both texts.", "https://images.unsplash.com/photo-1516321318423-f06f85e504b3?auto=format&fit=crop&w=700&q=80"),
        ("07", "Compare Vectors", "Cosine Similarity measures the angle-based text similarity.", "https://images.unsplash.com/photo-1552664730-d307ca884978?auto=format&fit=crop&w=700&q=80"),
        ("08", "Calculate Score", "The similarity value is displayed as a percentage.", "https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?auto=format&fit=crop&w=700&q=80"),
        ("09", "Review Skill Gaps", "Matched and missing skills are shown from the listed vocabulary.", "https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=700&q=80"),
        ("10", "View Suggestions", "Missing listed skills become suggested learning priorities.", "https://images.unsplash.com/photo-1521737711867-e3b97375f902?auto=format&fit=crop&w=700&q=80"),
    ]

    for row_start in (0, 5):
        workflow = st.columns(5)
        for column, (number, title, description, image_url) in zip(
            workflow, workflow_items[row_start:row_start + 5]
        ):
            with column:
                st.markdown(
                    f"""
                    <div class="feature-card">
                        <img class="workflow-image" src="{image_url}" alt="{title} workflow">
                        <div class="feature-index">STEP {number}</div>
                        <h3>{title}</h3>
                        <p>{description}</p>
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
        """
        <div id="contact-form"></div>
        <div class="content-card">
            <h3>We value your feedback</h3>
            <p>
                Use the form below to preview a feedback submission.
                This demonstration does not send or store messages.
            </p>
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
