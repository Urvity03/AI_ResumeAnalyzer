# utils.py
import pdfplumber
from sentence_transformers import SentenceTransformer, util

# ------------------------------
# Function 1: Extract text from PDF
# ------------------------------
def extract_text_from_pdf(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

# ------------------------------
# Function 2: Keyword-based skill extraction & match score
# ------------------------------
def skill_match_score(resume_text, job_description, skills_list):
    found_skills = [skill for skill in skills_list if skill.lower() in resume_text.lower()]
    jd_keywords = [skill for skill in skills_list if skill.lower() in job_description.lower()]
    score = (len(set(found_skills) & set(jd_keywords)) / len(jd_keywords)) * 100
    return found_skills, score

# ------------------------------
# Function 3: Semantic similarity using Sentence-BERT
# ------------------------------
def semantic_similarity(resume_text, job_description):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    resume_embedding = model.encode(resume_text, convert_to_tensor=True)
    jd_embedding = model.encode(job_description, convert_to_tensor=True)
    similarity = util.pytorch_cos_sim(resume_embedding, jd_embedding)
    return similarity.item() * 100
