# app.py
import streamlit as st
import pdfplumber
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px

# --- UI CONFIG ---
st.set_page_config(page_title=" AI Resume Analyzer", layout="wide")
st.title("AI Resume Analyzer")
st.markdown("Upload your resume(s) and paste a job description, then click **Analyze** to see detailed results.")

# --- Function: Extract text from PDF ---
def extract_text_from_pdf(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

# --- Function: Extract keywords ---
def extract_keywords(text):
    text = text.lower()
    words = re.findall(r"[a-zA-Z]{3,}", text)
    return list(set(words))

# --- Function: Keyword Match %
def keyword_match_score(resume_keywords, jd_keywords):
    if len(jd_keywords) == 0:
        return 0
    matched = set(resume_keywords).intersection(set(jd_keywords))
    return round(len(matched)/len(jd_keywords)*100, 2), list(matched), list(set(jd_keywords)-set(resume_keywords))

# --- Function: Semantic Similarity %
def semantic_similarity_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(score*100,2)

# --- Resume Upload Section ---
st.subheader("📄 Upload Resume(s)")
uploaded_files = st.file_uploader("Upload one or more resumes (PDF only)", type="pdf", accept_multiple_files=True)

# --- Job Description Section ---
st.subheader("📝 Job Description")
job_description = st.text_area("Paste the Job Description here", height=200)

# --- Threshold Settings ---
st.subheader("⚙️ Fit Threshold Settings")
excellent_threshold = st.slider("Set Excellent Fit Threshold (%)", 50, 100, 70, step=5)
good_threshold = st.slider("Set Good Fit Threshold (%)", 30, 90, 50, step=5)

# --- Run Analysis ---
if st.button("🚀 Analyze"):
    if uploaded_files and job_description.strip():
        results = []

        jd_keywords = extract_keywords(job_description)
        for resume_file in uploaded_files:
            resume_text = extract_text_from_pdf(resume_file)
            resume_keywords = extract_keywords(resume_text)

            # --- Keyword Match ---
            keyword_pct, matched_keywords, missing_keywords = keyword_match_score(resume_keywords, jd_keywords)

            # --- Semantic Similarity ---
            semantic_pct = semantic_similarity_score(resume_text, job_description)

            # --- Overall Fit Score ---
            overall_score = round((keyword_pct + semantic_pct)/2,2)

            # --- Fit Verdict ---
            if overall_score >= excellent_threshold:
                verdict = "🌟 Excellent Fit"
            elif overall_score >= good_threshold:
                verdict = "✅ Good Fit"
            else:
                verdict = "⚠️ Low Fit"

            results.append({
                "Resume": resume_file.name,
                "Keyword Match (%)": keyword_pct,
                "Semantic Similarity (%)": semantic_pct,
                "Overall Fit (%)": overall_score,
                "Verdict": verdict,
                "Matched Keywords": ", ".join(matched_keywords[:15]) + (" ..." if len(matched_keywords) > 15 else ""),
                "Missing Keywords": ", ".join(missing_keywords[:15]) + (" ..." if len(missing_keywords) > 15 else ""),
                "Resume Text": resume_text[:1500]+" ..."  # preview first 1500 chars
            })

        df = pd.DataFrame(results)

        # --- Display Profile Verdicts ---
        st.subheader("🔎 Profile Verdicts")
        for _, row in df.iterrows():
            st.write(f"**{row['Resume']}** → {row['Verdict']} (Overall Fit: {row['Overall Fit (%)']}%)")
            with st.expander(f"🔍 Preview Resume Text ({row['Resume']})"):
                st.write(row['Resume Text'])
            st.write(f"**Missing Keywords:** {row['Missing Keywords']}")

        # --- Display Results Table ---
        st.subheader("📊 Results Overview")
        display_df = df.drop(columns=['Resume Text'])
        st.dataframe(display_df, use_container_width=True)

        # --- Interactive Bar Chart ---
        st.subheader("📈 Overall Fit Score Visualization")
        fig = px.bar(
            df,
            x="Resume",
            y="Overall Fit (%)",
            color="Overall Fit (%)",
            text="Overall Fit (%)",
            color_continuous_scale="Blues",
            title="Resume vs Job Description Overall Fit Score"
        )
        fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)

        # --- Download Results ---
        st.subheader("📥 Download Results")
        csv = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV Report",
            csv,
            "resume_analysis_report.csv",
            "text/csv"
        )

        # --- Best Match ---
        best_match = df.loc[df["Overall Fit (%)"].idxmax()]
        st.success(f"🏆 Best Match: **{best_match['Resume']}** → {best_match['Verdict']} ({best_match['Overall Fit (%)']}%)")

    else:
        st.warning("⚠️ Please upload at least one resume and enter a job description before analysis.")
