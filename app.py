
import streamlit as st
import pandas as pd
import joblib
import re
import io
from pathlib import Path
from pypdf import PdfReader
from docx import Document
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity

# ================= PAGE SETTINGS =================

st.set_page_config(
    page_title="SmartHire AI | Career Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

HF_REPO_ID = "ErumAwan/SmartHire-AI-Data"

# ================= PREMIUM PROFESSIONAL CSS =================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #10283F;
    --navy-light: #193B56;
    --teal: #218C89;
    --teal-dark: #176E70;
    --white: #FFFFFF;
    --muted: #718096;
    --border: #E4EAF0;
    --background: #F5F7FA;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--navy);
}

.main .block-container {
    max-width: 1320px;
    padding: 1.6rem 2rem 3rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    right: 1rem;
}

/* NAVIGATION */

.navbar {
    background: var(--white);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 19px 26px;
    margin-bottom: 25px;
    box-shadow: 0 8px 28px rgba(16,40,63,0.06);
}

.brand {
    color: var(--navy);
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -1.2px;
}

.brand span {
    color: var(--teal);
}
.brand-wrap {
    display: flex;
    align-items: center;
    gap: 13px;
}

.brand-mark {
    width: 49px;
    height: 49px;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, #10283F, #218C89);
    color: #FFFFFF;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: -1px;
    box-shadow: 0 5px 14px rgba(16,40,63,0.18);
}

.brand-tagline {
    font-size: 10px;
    letter-spacing: 2px;
    color: #718096;
    font-weight: 700;
    margin-top: 3px;
}

/* HERO */

.hero {
    min-height: 440px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 65px;
    border-radius: 23px;
    overflow: hidden;
    background:
        linear-gradient(90deg,
        rgba(9,28,46,0.96) 0%,
        rgba(14,43,65,0.84) 55%,
        rgba(14,43,65,0.36) 100%),
        url("https://images.unsplash.com/photo-1497366754035-f200968a6e72?auto=format&fit=crop&w=1900&q=90");
    background-size: cover;
    background-position: center;
    margin-bottom: 38px;
    box-shadow: 0 18px 45px rgba(16,40,63,0.15);
}

.hero h1 {
    color: white !important;
    font-size: clamp(36px, 5vw, 57px);
    font-weight: 800;
    line-height: 1.13;
    max-width: 720px;
    letter-spacing: -1.8px;
}

.hero p {
    color: #E6EEF5 !important;
    font-size: 17px;
    line-height: 1.9;
    max-width: 650px;
}

/* IMAGE BANNER */

.photo-banner {
    padding: 48px;
    min-height: 250px;
    border-radius: 21px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    background:
        linear-gradient(90deg,
        rgba(10,32,51,0.95),
        rgba(15,52,73,0.72)),
        url("https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?auto=format&fit=crop&w=1700&q=90");
    background-size: cover;
    background-position: center;
    margin: 28px 0;
    box-shadow: 0 12px 32px rgba(16,40,63,0.12);
}

.photo-banner h2 {
    color: white !important;
    font-size: 30px;
    font-weight: 750;
}

.photo-banner p {
    color: #E5EDF4 !important;
    font-size: 15px;
    line-height: 1.8;
    max-width: 700px;
}

/* SECTION HEADINGS */

.section-heading {
    color: var(--navy);
    font-size: 27px;
    font-weight: 750;
    margin: 34px 0 20px;
    letter-spacing: -0.6px;
}

/* STATISTICS */

.stat-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 27px;
    min-height: 140px;
    box-shadow: 0 7px 24px rgba(16,40,63,0.045);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.stat-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 28px rgba(16,40,63,0.09);
}

.stat-label {
    color: var(--muted);
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.3px;
}

.stat-value {
    color: var(--navy);
    font-size: 32px;
    font-weight: 800;
    margin-top: 13px;
}

/* FEATURE CARDS */

.info-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 27px;
    min-height: 185px;
    box-shadow: 0 7px 24px rgba(16,40,63,0.04);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.info-card:hover {
    transform: translateY(-4px);
    border-color: #A9D4D0;
}

.info-card h3 {
    color: var(--navy);
    font-size: 19px;
    font-weight: 700;
}

.info-card p {
    color: #68798C;
    line-height: 1.8;
    font-size: 14px;
}

/* BUTTONS */

.stButton > button,
.stFormSubmitButton > button {
    background: var(--teal);
    color: white;
    border: 1px solid var(--teal);
    border-radius: 10px;
    min-height: 45px;
    padding: 10px 23px;
    font-weight: 650;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: var(--teal-dark);
    border-color: var(--teal-dark);
    color: white;
    box-shadow: 0 6px 17px rgba(33,140,137,0.2);
}

/* INPUTS */

.stTextInput input,
.stTextArea textarea {
    border-radius: 10px;
    border: 1px solid #DCE5EC;
    background: white;
    color: var(--navy);
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--teal);
    box-shadow: 0 0 0 2px rgba(33,140,137,0.10);
}

/* FILE UPLOAD */

[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #91B8C3;
    border-radius: 15px;
    padding: 19px;
}

/* METRICS */

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 21px;
    box-shadow: 0 5px 18px rgba(16,40,63,0.04);
}

/* DATAFRAME */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 13px;
    overflow: hidden;
}

/* TEXT */

h1, h2, h3, h4 {
    color: var(--navy);
    font-weight: 750;
}

p, label {
    color: #53677C;
}

.stCaption {
    color: var(--muted);
}

/* FOOTER */

.footer {
    text-align: center;
    color: #8291A1;
    font-size: 13px;
    line-height: 1.9;
    padding: 32px 0 12px;
}

/* DIVIDERS */

hr {
    border-color: var(--border);
}

/* RESPONSIVE */

@media (max-width: 768px) {
    .main .block-container {
        padding: 1rem 1rem 2rem;
    }

    .hero {
        min-height: 350px;
        padding: 28px;
    }

    .hero h1 {
        font-size: 35px;
    }

    .photo-banner {
        padding: 28px;
    }

    .navbar {
        padding: 15px;
    }
}
/* PREMIUM BRANDING */

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1.3px;
    color: #10283F;
}

.brand span {
    color: #218C89;
}

.brand-tagline {
    font-size: 11px;
    letter-spacing: 2px;
    color: #718096;
    font-weight: 600;
    margin-top: 2px;
}

/* NAVIGATION TEXT FIX */

.stButton > button {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

.stButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background: #176E70 !important;
    color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)



# ================= LOAD PROJECT DATA =================

@st.cache_resource
def load_project():
    if "HF_TOKEN" not in st.secrets:
        raise RuntimeError("HF_TOKEN is missing from Streamlit Secrets.")

    token = st.secrets["HF_TOKEN"]

    data_file = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="SmartHire_Cleaned_Dataset.csv",
        repo_type="model",
        token=token
    )

    vectorizer_file = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="SmartHire_TFIDF_Vectorizer.pkl",
        repo_type="model",
        token=token
    )

    matrix_file = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="SmartHire_TFIDF_Matrix.pkl",
        repo_type="model",
        token=token
    )

    data = pd.read_csv(data_file)
    vectorizer = joblib.load(vectorizer_file)
    matrix = joblib.load(matrix_file)

    if len(data) != matrix.shape[0]:
        raise ValueError("Dataset and matrix size do not match.")

    return data, vectorizer, matrix

try:
    df, vectorizer, tfidf_matrix = load_project()
    project_ready = True
    project_error = None

except Exception as error:
    project_ready = False
    project_error = str(error)
    df, vectorizer, tfidf_matrix = None, None, None


# ================= HELPER FUNCTIONS =================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9+#. ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_resume(file):
    content = file.getvalue()
    filename = file.name.lower()

    if filename.endswith(".txt"):
        return content.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    if filename.endswith(".docx"):
        document = Document(io.BytesIO(content))
        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    return ""


def find_resume_column(data):
    possible = [
        "cleaned_resume",
        "resume_cleaned",
        "cleaned_text",
        "resume",
        "text"
    ]

    for column in data.columns:
        if column.lower() in possible:
            return column

    return None


SKILLS = [
    "python", "java", "javascript", "html", "css",
    "react", "node.js", "sql", "mysql", "mongodb",
    "machine learning", "data analysis", "communication",
    "project management", "excel", "c++", "git",
    "cloud computing", "artificial intelligence",
    "problem solving", "teamwork", "leadership"
]


def compare_skills(resume, job):
    resume = resume.lower()
    job = job.lower()

    required = [s for s in SKILLS if s in job]
    matched = [s for s in required if s in resume]
    missing = [s for s in required if s not in resume]

    return matched, missing


# ================= NAVBAR =================

st.markdown("""
<div class="navbar">
    <div class="brand-wrap">
        <div class="brand-mark">SH</div>
        <div>
            <div class="brand">SmartHire <span>AI</span></div>
            <div class="brand-tagline">CAREER INTELLIGENCE</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ================= PROFESSIONAL NAVIGATION =================

if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"


def change_page(page):
    st.session_state.current_page = page


nav1, nav2, nav3, nav4 = st.columns(4)

with nav1:
    st.button(
        "Home",
        key="nav_home",
        use_container_width=True,
        on_click=change_page,
        args=("Home",)
    )

with nav2:
    st.button(
        "Resume Analyzer",
        key="nav_analyzer",
        use_container_width=True,
        on_click=change_page,
        args=("Resume Analyzer",)
    )

with nav3:
    st.button(
        "About",
        key="nav_about",
        use_container_width=True,
        on_click=change_page,
        args=("About",)
    )

with nav4:
    st.button(
        "Contact",
        key="nav_contact",
        use_container_width=True,
        on_click=change_page,
        args=("Contact",)
    )

selected_page = st.session_state.current_page

st.divider()



# ================= HOME PAGE =================

if selected_page == "Home":

    hero_left, hero_right = st.columns([1.25, 0.85], gap="large")

    with hero_left:
        st.markdown("""
        <div style="padding:55px 10px 35px 5px;">
            <div style="
                color:#218C89;
                font-size:12px;
                font-weight:800;
                letter-spacing:3px;
                margin-bottom:18px;">
                CAREER INTELLIGENCE PLATFORM
            </div>

            <h1 style="
                color:#10283F;
                font-size:clamp(38px, 4.5vw, 58px);
                line-height:1.12;
                font-weight:800;
                letter-spacing:-2px;">
                Smarter Hiring.<br>
                <span style="color:#218C89;">Better Careers.</span>
            </h1>

            <p style="
                color:#62758A;
                font-size:16px;
                line-height:1.9;
                max-width:560px;
                margin-top:22px;">
                A professional resume analysis platform designed
                to evaluate CV relevance, compare skills and
                explore candidate profiles through text similarity.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Explore Resume Analyzer",
            key="home_analyzer_button",
            use_container_width=False
        ):
            st.session_state.current_page = "Resume Analyzer"
            st.rerun()

        st.markdown("""
        <p style="
            color:#8291A1;
            font-size:12px;
            margin-top:18px;">
            Resume Evaluation &nbsp; | &nbsp;
            Skills Comparison &nbsp; | &nbsp;
            Candidate Matching
        </p>
        """, unsafe_allow_html=True)

    with hero_right:
        st.markdown("""
        <div style="
            min-height:390px;
            border-radius:22px;
            background:
            linear-gradient(145deg,#E7F0F1,#DCE8ED);
            display:flex;
            align-items:center;
            justify-content:center;
            padding:25px;
            margin-top:30px;
            text-align:center;">
            <div>
                <div style="
                    font-size:70px;
                    font-weight:800;
                    letter-spacing:-5px;
                    color:#218C89;">
                    SH
                </div>
                <div style="
                    color:#10283F;
                    font-size:21px;
                    font-weight:800;">
                    SmartHire AI
                </div>
                <div style="
                    color:#718096;
                    font-size:12px;
                    letter-spacing:2px;
                    margin-top:8px;">
                    CAREER INTELLIGENCE
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Platform Overview</div>',
        unsafe_allow_html=True
    )

    if project_ready:
        total_records = len(df)
        categories = (
            df["Category"].nunique()
            if "Category" in df.columns else 0
        )
        features = tfidf_matrix.shape[1]
    else:
        total_records = 0
        categories = 0
        features = 0

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">CV Records</div>
            <div class="stat-value">{total_records:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">CV Categories</div>
            <div class="stat-value">{categories:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">TF-IDF Features</div>
            <div class="stat-value">{features:,}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Our Platform Features</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="info-card">
            <h3>Resume Evaluation</h3>
            <p>Review resume relevance against a selected job description.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="info-card">
            <h3>Skills Comparison</h3>
            <p>Identify listed skills that match job requirements and those to review.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="info-card">
            <h3>Candidate Matching</h3>
            <p>Explore similar resume records using TF-IDF and cosine similarity.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="photo-banner">
        <h2>Make Every Resume Count</h2>
        <p>Bring more structure and clarity to resume evaluation.</p>
    </div>
    """, unsafe_allow_html=True)

    if not project_ready:
        st.error("The dataset or model files could not be loaded.")
        st.code(project_error)
# ================= RESUME ANALYZER =================

elif selected_page == "Resume Analyzer":

    st.title("Resume Analyzer")

    st.write(
        "Upload your resume and enter a job description "
        "to evaluate their text similarity."
    )

    st.markdown("""
    <div class="photo-banner">
        <h2>Professional Resume Assessment</h2>
        <p>Review resume relevance, skills and similar dataset profiles.</p>
    </div>
    """, unsafe_allow_html=True)

    if not project_ready:
        st.error("Project data is not available.")
        st.code(project_error)

    else:
        left, right = st.columns(2)

        with left:
            st.subheader("Upload Resume")
            uploaded_file = st.file_uploader(
                "Select a PDF, DOCX or TXT file",
                type=["pdf", "docx", "txt"]
            )

        with right:
            st.subheader("Job Description")
            job_description = st.text_area(
                "Enter job requirements",
                height=190,
                placeholder="Paste the job description here..."
            )

        if st.button("Analyze Resume", use_container_width=True):

            if uploaded_file is None:
                st.warning("Please upload your resume.")

            elif not job_description.strip():
                st.warning("Please enter a job description.")

            else:
                try:
                    resume_text = extract_resume(uploaded_file)

                    if not resume_text.strip():
                        st.error(
                            "Could not extract readable text from this file."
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

                        score = cosine_similarity(
                            resume_vector,
                            job_vector
                        )[0][0]

                        percentage = round(float(score) * 100, 2)

                        st.divider()
                        st.subheader("Analysis Results")

                        st.metric(
                            "Text Similarity",
                            f"{percentage}%"
                        )

                        st.progress(
                            min(max(float(score), 0.0), 1.0)
                        )

                        st.caption(
                            "This score measures text similarity. "
                            "It is not a hiring probability or guarantee."
                        )

                        matched, missing = compare_skills(
                            resume_text,
                            job_description
                        )

                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("#### Matched Skills")
                            if matched:
                                for skill in matched:
                                    st.write("- " + skill.title())
                            else:
                                st.write("No listed matching skills found.")

                        with col2:
                            st.markdown("#### Skills to Review")
                            if missing:
                                for skill in missing:
                                    st.write("- " + skill.title())
                            else:
                                st.write("No missing listed skills found.")

                        resume_column = find_resume_column(df)

                        if (
                            resume_column is not None
                            and "Category" in df.columns
                        ):
                            st.divider()
                            st.subheader("Similar Dataset Profiles")

                            dataset_scores = cosine_similarity(
                                resume_vector,
                                tfidf_matrix
                            ).flatten()

                            top_indices = dataset_scores.argsort()[-5:][::-1]

                            result_data = df.iloc[top_indices][
                                ["Category"]
                            ].copy()

                            result_data["Similarity"] = [
                                round(
                                    float(dataset_scores[i]) * 100, 2
                                )
                                for i in top_indices
                            ]

                            result_data.index = range(
                                1, len(result_data) + 1
                            )

                            st.dataframe(
                                result_data,
                                use_container_width=True
                            )

                        else:
                            st.info(
                                "The dataset does not contain the expected "
                                "resume and Category columns."
                            )

                except Exception as error:
                    st.error("Analysis could not be completed.")
                    st.exception(error)


# ================= ABOUT PAGE =================

elif selected_page == "About":

    st.title("About SmartHire AI")

    st.markdown("""
    <div class="photo-banner">
        <h2>Technology for Better Recruitment</h2>
        <p>A resume analysis project built around text processing and similarity comparison.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Our Purpose")

    st.write("""
    SmartHire AI is an academic project designed to demonstrate
    how resume content can be compared with job requirements.

    The platform helps organize resume evaluation through
    text extraction, feature processing and similarity analysis.
    """)

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - Streamlit
    - Pandas
    - TF-IDF Vectorization
    - Cosine Similarity
    - Scikit-learn
    """)

    st.subheader("Analysis Process")

    st.write("""
    1. Resume text is extracted from the uploaded document.
    2. The resume and job description are cleaned.
    3. Text is converted into TF-IDF feature vectors.
    4. Cosine Similarity calculates textual similarity.
    5. Relevant skills and similar dataset records are displayed.
    """)


# ================= CONTACT PAGE =================

elif selected_page == "Contact":

    st.title("Contact SmartHire AI")

    st.markdown("""
    <div class="photo-banner">
        <h2>We Value Your Feedback</h2>
        <p>Share your thoughts about the SmartHire AI demonstration platform.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("contact_form"):

        name = st.text_input("Your Name")
        email = st.text_input("Your Email")
        message = st.text_area("Your Message")

        submitted = st.form_submit_button("Submit Feedback")

        if submitted:

            if not name.strip() or not email.strip() or not message.strip():
                st.warning("Please complete all fields.")

            elif "@" not in email or "." not in email:
                st.warning("Please enter a valid email address.")

            else:
                st.success(
                    "Thank you. Your feedback has been recorded "
                    "for this demonstration."
                )

    st.caption(
        "This demonstration form does not send emails or save submissions."
    )


# ================= FOOTER =================

st.markdown("""
<hr>
<div class="footer">
    SmartHire AI Career Intelligence<br>
    Resume Analysis and Recruitment Support Platform
</div>
""", unsafe_allow_html=True)
