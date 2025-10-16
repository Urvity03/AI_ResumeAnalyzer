# app.py
import streamlit as st
import pdfplumber
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- UI CONFIG ---
st.set_page_config(
    page_title="🎯 AI Resume Analyzer", 
    layout="wide", 
    page_icon="🎯",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #1f77b4;
        --secondary-color: #ff7f0e;
        --success-color: #2ca02c;
        --warning-color: #ff9800;
        --error-color: #d62728;
        --background-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Header styling */
    .main-header {
        background: var(--background-gradient);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    
    .main-title {
        font-size: 3.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-subtitle {
        font-size: 1.3rem;
        opacity: 0.9;
        font-weight: 300;
    }
    
    /* Card styling */
    .custom-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid #e0e0e0;
        margin-bottom: 1.5rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .custom-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #2c3e50;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid var(--primary-color);
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        border-left: 4px solid var(--primary-color);
        margin: 0.5rem 0;
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--primary-color);
        margin-bottom: 0.5rem;
    }
    
    .metric-label {
        font-size: 1rem;
        color: #6c757d;
        font-weight: 500;
    }
    
    /* Verdict styling */
    .verdict-excellent {
        background: linear-gradient(135deg, #28a745, #20c997);
        color: white;
        padding: 0.8rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        text-align: center;
        box-shadow: 0 4px 15px rgba(40, 167, 69, 0.3);
    }
    
    .verdict-good {
        background: linear-gradient(135deg, #17a2b8, #6f42c1);
        color: white;
        padding: 0.8rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        text-align: center;
        box-shadow: 0 4px 15px rgba(23, 162, 184, 0.3);
    }
    
    .verdict-low {
        background: linear-gradient(135deg, #ffc107, #fd7e14);
        color: white;
        padding: 0.8rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        text-align: center;
        box-shadow: 0 4px 15px rgba(255, 193, 7, 0.3);
    }
    
    /* Progress bar styling */
    .progress-container {
        background: #e9ecef;
        border-radius: 10px;
        padding: 4px;
        margin: 1rem 0;
    }
    
    .progress-bar {
        background: var(--background-gradient);
        height: 20px;
        border-radius: 8px;
        transition: width 0.5s ease;
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: 600;
        font-size: 0.9rem;
    }
    
    /* Button styling */
    .stButton > button {
        background: var(--background-gradient) !important;
        color: white !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 0.8rem 2rem !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0,0,0,0.3) !important;
    }
    
    /* File uploader styling */
    .uploadedFile {
        border: 2px dashed var(--primary-color) !important;
        border-radius: 10px !important;
        padding: 2rem !important;
        text-align: center !important;
        background: #f8f9fa !important;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Animation for loading */
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
    
    .loading {
        animation: pulse 1.5s infinite;
    }
</style>
""", unsafe_allow_html=True)

# Modern header
st.markdown("""
<div class="main-header">
    <div class="main-title">🎯 AI Resume Analyzer</div>
    <div class="main-subtitle">Intelligent Resume Matching with Advanced AI Analytics</div>
</div>
""", unsafe_allow_html=True)d results.")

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
   # Create sidebar for settings
with st.sidebar:
    st.markdown("""
    <div class="section-header">
        ⚙️ Analysis Settings
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🎯 Fit Thresholds")
    excellent_threshold = st.slider(
        "Excellent Fit Threshold (%)", 
        50, 100, 70, step=5,
        help="Resumes scoring above this threshold will be marked as excellent fits"
    )
    good_threshold = st.slider(
        "Good Fit Threshold (%)", 
        30, 90, 50, step=5,
        help="Resumes scoring above this threshold will be marked as good fits"
    )
    
    st.markdown("### 📊 Display Options")
    show_preview = st.checkbox("Show Resume Previews", value=True)
    show_keywords = st.checkbox("Show Keyword Analysis", value=True)
    chart_type = st.selectbox("Chart Type", ["Bar Chart", "Radar Chart", "Gauge Chart"])

# Main content area with improved layout
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("""
    <div class="custom-card">
        <div class="section-header">
            📄 Upload Resume(s)
        </div>
    """, unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Choose PDF files", 
        type="pdf", 
        accept_multiple_files=True,
        help="Upload one or more resume files in PDF format for analysis"
    )
    
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} resume(s) uploaded successfully!")
        for file in uploaded_files:
            st.markdown(f"📋 **{file.name}** ({file.size} bytes)")
    
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="custom-card">
        <div class="section-header">
            📝 Job Description
        </div>
    """, unsafe_allow_html=True)
    
    job_description = st.text_area(
        "Paste the job description here",
        height=200,
        placeholder="Enter the complete job description including required skills, qualifications, and responsibilities...",
        help="Provide a detailed job description for accurate matching"
    )
    
    if job_description:
        word_count = len(job_description.split())
        st.info(f"📊 Word count: {word_count} words")
    
    st.markdown("</div>", unsafe_allow_html=True)d Fit Threshold# Analysis button with enhanced styling
st.markdown("<br>", unsafe_allow_html=True)
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    analyze_button = st.button("🚀 Start AI Analysis", use_container_width=True)

if analyze_button:
    if uploaded_files and job_description.strip():
        # Show progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("🔍 Extracting keywords from job description...")
        progress_bar.progress(10)
        
        results = []
        jd_keywords = extract_keywords(job_description)
        
        total_files = len(uploaded_files)
        for idx, resume_file in enumerate(uploaded_files):
            status_text.text(f"📄 Processing {resume_file.name}...")
            progress_bar.progress(20 + (idx * 60 // total_files))
            
            resume_text = extract_text_from_pdf(resume_file)
            resume_keywords = extract_keywords(resume_text)

            # --- Keyword Match ---
            keyword_pct, matched_keywords, missing_keywords = keyword_match_score(resume_keywords, jd_keywords)

            # --- Semantic Similarity ---
            status_text.text(f"🧠 Calculating AI similarity for {resume_file.name}...")
            semantic_pct = semantic_similarity_score(resume_text, job_description)

            # --- Overall Fit Score ---
            overall_score = round((keyword_pct + semantic_pct)/2,2)

            # --- Fit Verdict ---
            if overall_score >= excellent_threshold:
                verdict = "🌟 Excellent Fit"
                verdict_class = "verdict-excellent"
            elif overall_score >= good_threshold:
                verdict = "✅ Good Fit"
                verdict_class = "verdict-good"
            else:
                verdict = "⚠️ Needs Improvement"
                verdict_class = "verdict-low"

            results.append({
                "Resume": resume_file.name,
                "Keyword Match (%)": keyword_pct,
                "Semantic Similarity (%)": semantic_pct,
                "Overall Fit (%)": overall_score,
                "Verdict": verdict,
                "Verdict_Class": verdict_class,
                "Matched Keywords": matched_keywords,
                "Missing Keywords": missing_keywords,
                "Resume Text": resume_text[:1500]+" ..." if len(resume_text) > 1500 else resume_text,
                "Total Keywords": len(jd_keywords),
                "Matched Count": len(matched_keywords),
                "Missing Count": len(missing_keywords)
            })
        
        progress_bar.progress(100)
        status_text.text("✅ Analysis completed successfully!")
        
        # Clear progress indicators after a short delay
        import time
        time.sleep(1)
        progress_bar.empty()
        status_text.empty()ume_text[:1500]+" ..."  # preview first        df = pd.DataFrame(results)

        # --- Summary Statistics ---
        st.markdown("""
        <div class="section-header">
            📊 Analysis Summary
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(df)}</div>
                <div class="metric-label">Resumes Analyzed</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_score = df["Overall Fit (%)"].mean()
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{avg_score:.1f}%</div>
                <div class="metric-label">Average Fit Score</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            best_score = df["Overall Fit (%)"].max()
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{best_score:.1f}%</div>
                <div class="metric-label">Best Match Score</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            excellent_count = len(df[df["Overall Fit (%)"] >= excellent_threshold])
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{excellent_count}</div>
                <div class="metric-label">Excellent Fits</div>
            </div>
            """, unsafe_allow_html=True)

        # --- Enhanced Profile Cards ---
        st.markdown("""
        <div class="section-header">
            🎯 Detailed Results
        </div>
        """, unsafe_allow_html=True)
        
        for _, row in df.iterrows():
            st.markdown(f"""
            <div class="custom-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                    <h3 style="margin: 0; color: #2c3e50;">📋 {row['Resume']}</h3>
                    <div class="{row['Verdict_Class']}">{row['Verdict']}</div>
                </div>
            """, unsafe_allow_html=True)
            
            # Progress bars for scores
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**Overall Fit Score**")
                st.markdown(f"""
                <div class="progress-container">
                    <div class="progress-bar" style="width: {row['Overall Fit (%)']}%;">
                        {row['Overall Fit (%)']}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("**Keyword Match**")
                st.markdown(f"""
                <div class="progress-container">
                    <div class="progress-bar" style="width: {row['Keyword Match (%)']}%;">
                        {row['Keyword Match (%)']}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown("**AI Similarity**")
                st.markdown(f"""
                <div class="progress-container">
                    <div class="progress-bar" style="width: {row['Semantic Similarity (%)']}%;">
                        {row['Semantic Similarity (%)']}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Keyword analysis
            if show_keywords:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**✅ Matched Keywords**")
                    if row['Matched Keywords']:
                        matched_display = ", ".join(row['Matched Keywords'][:10])
                        if len(row['Matched Keywords']) > 10:
                            matched_display += f" ... (+{len(row['Matched Keywords'])-10} more)"
                        st.success(matched_display)
                    else:
                        st.warning("No keywords matched")
                
                with col2:
                    st.markdown("**❌ Missing Keywords**")
                    if row['Missing Keywords']:
                        missing_display = ", ".join(row['Missing Keywords'][:10])
                        if len(row['Missing Keywords']) > 10:
                            missing_display += f" ... (+{len(row['Missing Keywords'])-10} more)"
                        st.error(missing_display)
                    else:
                        st.success("All keywords found!")
            
            # Resume preview
            if show_preview:
                with st.expander(f"📄 Resume Preview - {row['Resume']}"):
                    st.text_area("Resume Content", row['Resume Text'], height=200, disabled=True)
            
            st.markdown("</div>", unsafe_allow_html=True)

        # --- Enhanced Visualizations ---
        st.markdown("""
        <div class="section-header">
            📈 Visual Analytics
        </div>
        """, unsafe_allow_html=True)
        
        if chart_type == "Bar Chart":
            fig = px.bar(
                df,
                x="Resume",
                y=["Keyword Match (%)", "Semantic Similarity (%)", "Overall Fit (%)"],
                title="📊 Comprehensive Score Comparison",
                barmode='group',
                color_discrete_sequence=['#1f77b4', '#ff7f0e', '#2ca02c']
            )
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(size=12),
                title_font_size=16,
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
        
        elif chart_type == "Radar Chart":
            fig = go.Figure()
            
            for _, row in df.iterrows():
                fig.add_trace(go.Scatterpolar(
                    r=[row['Keyword Match (%)'], row['Semantic Similarity (%)'], row['Overall Fit (%)']],
                    theta=['Keyword Match', 'AI Similarity', 'Overall Fit'],
                    fill='toself',
                    name=row['Resume']
                ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )),
                showlegend=True,
                title="🎯 Multi-dimensional Analysis Radar",
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
        
        elif chart_type == "Gauge Chart":
            # Create gauge charts for each resume
            cols = st.columns(min(3, len(df)))
            for idx, (_, row) in enumerate(df.iterrows()):
                with cols[idx % 3]:
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number+delta",
                        value = row['Overall Fit (%)'],
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': row['Resume']},
                        delta = {'reference': good_threshold},
                        gauge = {
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, good_threshold], 'color': "lightgray"},
                                {'range': [good_threshold, excellent_threshold], 'color': "yellow"},
                                {'range': [excellent_threshold, 100], 'color': "green"}],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': excellent_threshold}}))
                    
                    fig.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig, use_container_width=True)')
        st.plotly_chart(fig        # --- Download and Export Section ---
        st.markdown("""
        <div class="section-header">
            📥 Export Results
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Prepare detailed CSV data
            export_df = df.copy()
            export_df['Matched Keywords'] = export_df['Matched Keywords'].apply(lambda x: ', '.join(x) if isinstance(x, list) else x)
            export_df['Missing Keywords'] = export_df['Missing Keywords'].apply(lambda x: ', '.join(x) if isinstance(x, list) else x)
            export_df = export_df.drop(columns=['Verdict_Class', 'Resume Text'])
            
            csv = export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📊 Download Detailed CSV Report",
                csv,
                f"resume_analysis_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                use_container_width=True
            )
        
        with col2:
            # Create summary report
            summary_data = {
                'Metric': ['Total Resumes', 'Average Fit Score', 'Best Match Score', 'Excellent Fits', 'Good Fits'],
                'Value': [
                    len(df),
                    f"{df['Overall Fit (%)'].mean():.1f}%",
                    f"{df['Overall Fit (%)'].max():.1f}%",
                    len(df[df["Overall Fit (%)"] >= excellent_threshold]),
                    len(df[df["Overall Fit (%)"] >= good_threshold])
                ]
            }
            summary_df = pd.DataFrame(summary_data)
            summary_csv = summary_df.to_csv(index=False).encode("utf-8")
            
            st.download_button(
                "📋 Download Summary Report",
                summary_csv,
                f"analysis_summary_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                use_container_width=True
            )

        # --- Best Match Highlight ---
        best_match = df.loc[df["Overall Fit (%)"].idxmax()]
        st.markdown(f"""
        <div class="custom-card" style="background: linear-gradient(135deg, #28a745, #20c997); color: white; text-align: center;">
            <h2 style="margin: 0; color: white;">🏆 Best Match Found!</h2>
            <h3 style="margin: 0.5rem 0; color: white;">{best_match['Resume']}</h3>
            <p style="margin: 0; font-size: 1.2rem; opacity: 0.9;">{best_match['Verdict']} with {best_match['Overall Fit (%)']}% overall fit</p>
            <div style="margin-top: 1rem; display: flex; justify-content: space-around; text-align: center;">
                <div>
                    <div style="font-size: 1.5rem; font-weight: bold;">{best_match['Keyword Match (%)']}%</div>
                    <div style="opacity: 0.8;">Keyword Match</div>
                </div>
                <div>
                    <div style="font-size: 1.5rem; font-weight: bold;">{best_match['Semantic Similarity (%)']}%</div>
                    <div style="opacity: 0.8;">AI Similarity</div>
                </div>
                <div>
                    <div style="font-size: 1.5rem; font-weight: bold;">{best_match['Matched Count']}/{best_match['Total Keywords']}</div>
                    <div style="opacity: 0.8;">Keywords Found</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="custom-card" style="text-align: center; background: linear-gradient(135deg, #ffc107, #fd7e14); color: white;">
            <h3 style="color: white; margin-bottom: 1rem;">⚠️ Ready to Analyze!</h3>
            <p style="color: white; margin: 0;">Please upload at least one resume and enter a job description to begin the AI analysis.</p>
        </div>
        """, unsafe_allow_html=True)

# --- Footer ---
st.markdown("""
<div style="margin-top: 3rem; padding: 2rem; text-align: center; background: #f8f9fa; border-radius: 10px;">
    <p style="margin: 0; color: #6c757d;">
        🤖 Powered by Advanced AI • Built with Streamlit • 
        <strong>Intelligent Resume Analysis at Your Fingertips</strong>
    </p>
</div>
""", unsafe_allow_html=True)and enter a job description before analysis.")
