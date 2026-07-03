from flask import Flask, request, jsonify
from flask_cors import CORS
import spacy
import fitz  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import docx2txt
import os
import re

app = Flask(__name__)
CORS(app)

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

# Extended skills list
SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "r", "scala", "golang",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "data analysis", "data science", "data engineering", "data visualization",
    "pandas", "numpy", "scikit-learn", "tensorflow", "keras", "pytorch",
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    "flask", "django", "fastapi", "react", "angular", "vue", "node.js",
    "docker", "kubernetes", "aws", "azure", "gcp", "git", "linux",
    "computer vision", "statistics", "hadoop", "spark", "tableau", "power bi",
    "excel", "html", "css", "rest api", "microservices", "agile", "scrum"
]

def preprocess(text):
    doc = nlp(text.lower())
    return " ".join([t.lemma_ for t in doc if not t.is_stop and t.is_alpha])

def extract_text_from_pdf(file):
    text = ""
    pdf = fitz.open(stream=file.read(), filetype="pdf")
    for page in pdf:
        text += page.get_text()
    return text

def extract_text_from_docx(file):
    return docx2txt.process(file)

def extract_skills(text):
    text_lower = text.lower()
    found = []
    for skill in SKILLS:
        if skill in text_lower:
            found.append(skill)
    return found

def extract_name(text):
    lines = text.strip().split('\n')
    for line in lines[:5]:
        line = line.strip()
        if len(line) > 2 and len(line) < 50 and not any(c.isdigit() for c in line):
            if not any(word in line.lower() for word in ['resume', 'curriculum', 'email', 'phone', 'address']):
                return line
    return "Candidate"

def extract_email(text):
    match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    return match.group(0) if match else None

def extract_education(text):
    edu_keywords = ['bachelor', 'master', 'phd', 'b.tech', 'm.tech', 'b.e', 'm.e',
                    'bsc', 'msc', 'mba', 'degree', 'university', 'college', 'institute']
    lines = text.lower().split('\n')
    edu = []
    for line in lines:
        if any(kw in line for kw in edu_keywords):
            clean = line.strip()
            if len(clean) > 5:
                edu.append(clean.title())
    return edu[:3]

def calculate_experience_years(text):
    matches = re.findall(r'(\d+)\+?\s*years?\s*(of\s*)?(experience|exp)', text.lower())
    if matches:
        return int(matches[0][0])
    return None

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'resume' not in request.files:
        return jsonify({'error': 'No resume file uploaded'}), 400

    file = request.files['resume']
    job_desc = request.form.get('job_desc', '')

    if not job_desc:
        return jsonify({'error': 'No job description provided'}), 400

    # Extract text
    filename = file.filename.lower()
    try:
        if filename.endswith('.pdf'):
            resume_text = extract_text_from_pdf(file)
        elif filename.endswith('.docx'):
            resume_text = extract_text_from_docx(file)
        elif filename.endswith('.txt'):
            resume_text = file.read().decode('utf-8')
        else:
            return jsonify({'error': 'Unsupported file format. Use PDF, DOCX, or TXT'}), 400
    except Exception as e:
        return jsonify({'error': f'Could not read file: {str(e)}'}), 400

    if not resume_text.strip():
        return jsonify({'error': 'Could not extract text from resume'}), 400

    # Process
    resume_clean = preprocess(resume_text)
    job_clean = preprocess(job_desc)

    # TF-IDF cosine similarity score
    vectorizer = TfidfVectorizer()
    try:
        vectors = vectorizer.fit_transform([resume_clean, job_clean])
        score = cosine_similarity(vectors[0], vectors[1])[0][0]
    except:
        score = 0.0

    score_pct = round(float(score) * 100, 1)

    # Skills
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_desc)
    matched = list(set(resume_skills) & set(job_skills))
    missing = list(set(job_skills) - set(resume_skills))
    extra = list(set(resume_skills) - set(job_skills))

    # Meta info
    name = extract_name(resume_text)
    email = extract_email(resume_text)
    education = extract_education(resume_text)
    exp_years = calculate_experience_years(resume_text)

    # Rating
    if score_pct >= 70:
        rating = "Excellent Match"
        rating_color = "green"
    elif score_pct >= 45:
        rating = "Good Match"
        rating_color = "yellow"
    elif score_pct >= 20:
        rating = "Partial Match"
        rating_color = "orange"
    else:
        rating = "Low Match"
        rating_color = "red"

    # Suggestions
    suggestions = []
    if missing:
        suggestions.append(f"Add these missing skills to your resume: {', '.join(missing[:5])}")
    if score_pct < 50:
        suggestions.append("Use more keywords from the job description in your resume")
    if not education:
        suggestions.append("Make sure your education section is clearly formatted")
    if exp_years is None:
        suggestions.append("Mention your years of experience clearly (e.g. '3 years of experience')")
    if score_pct >= 70:
        suggestions.append("Great match! Tailor your cover letter to highlight your matched skills")

    return jsonify({
        'score': score_pct,
        'rating': rating,
        'rating_color': rating_color,
        'name': name,
        'email': email,
        'education': education,
        'experience_years': exp_years,
        'matched_skills': matched,
        'missing_skills': missing,
        'extra_skills': extra[:10],
        'total_resume_skills': len(resume_skills),
        'suggestions': suggestions,
        'word_count': len(resume_text.split())
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'running'})

if __name__ == '__main__':
    app.run(debug=True, port=5001)
