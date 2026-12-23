
import streamlit as st
import pandas as pd
import joblib
import re
import io
from pathlib import Path
from pypdf import PdfReader
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity

# ================= PAGE SETTINGS =================

st.set_page_config(
    page_title="SmartHire AI | Career Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

HF_REPO_ID = "ErumAwan/SmartHire-AI-Data"
# ================= PROFESSIONAL CSS =================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F4F7FA;
    color: #193751;
}

.main .block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

.navbar {
    background: rgba(255,255,255,0.92);
    border: 1px solid #E3EAF0;
    border-radius: 14px;
    padding: 18px 25px;
    margin-bottom: 20px;
    box-shadow: 0 4px 18px rgba(20,43,67,0.05);
}

.brand {
    font-size: 27px;
    font-weight: 800;
    color: #193751;
    letter-spacing: -1px;
}

.brand span {
    color: #218C89;
}

.hero {
    min-height: 410px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 55px;
    border-radius: 22px;
    overflow: hidden;
    background:
      linear-gradient(90deg,
      rgba(17,39,62,0.94),
      rgba(17,39,62,0.68),
      rgba(17,39,62,0.30)),
      url("https://images.unsplash.com/photo-1497366754035-f200968a6e72?auto=format&fit=crop&w=1800&q=90");
    background-size: cover;
    background-position: center;
    margin-bottom: 35px;
}

.hero h1 {
    color: white !important;
    font-size: clamp(32px, 5vw, 53px);
    font-weight: 800;
    line-height: 1.15;
    max-width: 720px;
}

.hero p {
    color: #EDF4F8 !important;
    font-size: 17px;
    line-height: 1.8;
    max-width: 650px;
}

.photo-banner {
    padding: 42px;
    min-height: 245px;
    border-radius: 19px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    background:
      linear-gradient(90deg,
      rgba(18,44,68,0.92),
      rgba(18,44,68,0.55)),
      url("https://images.unsplash.com/photo-1454165804606-c3d57bc86b40?auto=format&fit=crop&w=1600&q=85");
    background-size: cover;
    background-position: center;
    margin: 25px 0;
}

.photo-banner h2 {
    color: white !important;
    font-size: 29px;
}

.photo-banner p {
    color: #E5EEF5 !important;
    font-size: 15px;
    line-height: 1.7;
}

.section-heading {
    color: #193751;
    font-size: 27px;
    font-weight: 750;
    margin: 30px 0 17px;
}

.stat-card {
    background: rgba(255,255,255,0.93);
    border: 1px solid #E2EAF0;
    border-radius: 16px;
    padding: 25px;
    min-height: 130px;
    box-shadow: 0 5px 20px rgba(20,43,67,0.05);
}

.stat-label {
    color: #758397;
    font-size: 14px;
}

.stat-value {
    color: #193751;
    font-size: 30px;
    font-weight: 800;
    margin-top: 10px;
}

.info-card {
    background: rgba(255,255,255,0.88);
    border: 1px solid #E2EAF0;
    border-radius: 16px;
    padding: 25px;
    min-height: 175px;
    box-shadow: 0 5px 18px rgba(20,43,67,0.04);
}

.info-card h3 {
    color: #193751;
    font-size: 19px;
}

.info-card p {
    color: #64748B;
    line-height: 1.7;
    font-size: 14px;
}

.stButton > button {
    background: #218C89;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 23px;
    font-weight: 650;
}

.stButton > button:hover {
    background: #176E70;
    color: white;
}

.stTextInput input, .stTextArea textarea {
    border-radius: 9px;
    border: 1px solid #DCE5EC;
}

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.85);
    border: 1px dashed #9EB9C8;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E2EAF0;
    border-radius: 13px;
    padding: 18px;
}

h1, h2, h3 {
    color: #193751;
}

.footer {
    text-align: center;
    color: #78889A;
    font-size: 13px;
    padding: 30px 0 10px;
}

hr {
    border-color: #E2EAF0;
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
    <div class="brand">SmartHire <span>AI</span></div>
</div>
""", unsafe_allow_html=True)


# ================= NAVIGATION =================

if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"

pages = ["Home", "Resume Analyzer", "About", "Contact"]

selected_page = st.radio(
    "Navigation",
    pages,
    horizontal=True,
    label_visibility="collapsed",
    key="current_page"
)

st.divider()


# ================= HOME PAGE =================

if selected_page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Smarter Hiring.<br>Better Careers.</h1>
        <p>
        A professional resume analysis platform that helps
        compare candidate profiles with job requirements,
        review relevant skills and explore resume relevance.
        </p>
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
            <p>Upload a CV and examine its relevance to a selected job description.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="info-card">
            <h3>Skills Comparison</h3>
            <p>Review relevant skills found in a resume and skills to consider developing.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="info-card">
            <h3>Candidate Matching</h3>
            <p>Compare resume text with records in the project dataset using similarity scores.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="photo-banner">
        <h2>Make Every Resume Count</h2>
        <p>Explore a more organized approach to resume evaluation.</p>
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
