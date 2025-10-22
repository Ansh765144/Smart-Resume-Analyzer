from textblob import TextBlob
import nltk
from nltk.tokenize import word_tokenize
nltk.download('averaged_perceptron_tagger_eng')
import os
import re
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import docx
import PyPDF2

# Optional (useful if frontend is hosted separately)
try:
    from flask_cors import CORS
except ImportError:
    CORS = None

# ------------------- Flask App Configuration -------------------
app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'docx'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

if CORS:
    CORS(app)  # Enable CORS only if the module is available


# ------------------- Helper Functions -------------------

def allowed_file(filename):
    """Check if uploaded file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text_from_resume(file_path):
    """Extract text from PDF or DOCX file."""
    text = ""
    try:
        if file_path.lower().endswith('.pdf'):
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text
        elif file_path.lower().endswith('.docx'):
            doc = docx.Document(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
    except Exception as e:
        print(f"[ERROR] Failed to extract text from {file_path}: {e}")
        return None
    return text.lower().strip()


def analyze_resume(resume_text, job_description_text=None):
    """Perform advanced AI/NLP-powered analysis of the resume."""
    
    # --- TOKENIZATION ---
    tokens = word_tokenize(resume_text)
    word_count = len(tokens)

    # --- PART-OF-SPEECH TAGGING ---
    pos_tags = nltk.pos_tag(tokens)

    # --- SKILL DETECTION (using NLP + keywords) ---
    technical_keywords = [
        'python', 'java', 'sql', 'javascript', 'react', 'node', 'c++',
        'machine learning', 'deep learning', 'data science', 'flask', 'django',
        'pandas', 'numpy', 'html', 'css', 'git', 'ai', 'excel'
    ]
    found_keywords = [kw.capitalize() for kw in technical_keywords if kw in resume_text.lower()]

    # --- IMPROVED GRAMMAR & READABILITY CHECK ---
    blob = TextBlob(resume_text)
    grammar_issues = 0
    ignore_words = {
        'python', 'sql', 'java', 'react', 'javascript', 'flask', 'django',
        'tensorflow', 'pandas', 'numpy', 'c++', 'html', 'css', 'api', 'excel'
    }

    for sentence in blob.sentences:
        for word, tag in sentence.tags:
            # Ignore proper nouns and known tech terms
            if tag not in ['NNP', 'NNPS'] and word.lower() not in ignore_words:
                corrected = str(TextBlob(word).correct())
                if corrected != word and corrected.lower() not in ignore_words:
                    grammar_issues += 1

    # Normalize grammar issues (per 100 words)
    grammar_density = grammar_issues / max(len(resume_text.split()) / 100, 1)
    if grammar_density <= 0.5:
        grammar_score = 20
    elif grammar_density <= 1.5:
        grammar_score = 15
    elif grammar_density <= 2.5:
        grammar_score = 10
    else:
        grammar_score = 5

    # --- SECTION DETECTION ---
    has_education = 'education' in resume_text
    has_experience = 'experience' in resume_text
    has_projects = 'project' in resume_text
    has_skills = 'skills' in resume_text

    # --- ATS SCORE LOGIC ---
    score = 0
    if has_education: score += 15
    if has_experience: score += 20
    if has_projects: score += 25
    if has_skills: score += 10
    score += min(len(found_keywords) * 3, 20)
    score += grammar_score
    score = min(score, 100)

    # --- POSITIVES ---
    positives = []
    if has_projects: positives.append("Projects section detected – shows hands-on experience.")
    if has_experience: positives.append("Experience section found – good professional exposure.")
    if len(found_keywords) > 5: positives.append("Strong technical skill set identified.")
    if grammar_score > 15: positives.append("Good grammatical quality and readability.")

    # --- NEGATIVES ---
    negatives = []
    if len(found_keywords) < 3:
        negatives.append("Few technical keywords detected; expand your skill list.")
    if not has_projects:
        negatives.append("Projects section missing – add practical examples.")
    if grammar_score < 15:
        negatives.append("Minor grammar or spelling inconsistencies detected; proofreading recommended.")
    if grammar_score < 10:
        negatives.append("Several grammatical or spelling issues detected.")
    if word_count < 300:
        negatives.append("Resume seems short – consider adding more detail.")

    # --- IMPROVEMENTS ---
    improvements = []
    if 'summary' not in resume_text and 'objective' not in resume_text:
        improvements.append("Add a short career summary or objective statement at the top.")
    if 'certification' not in resume_text:
        improvements.append("Include certifications to enhance credibility.")
    if 'achievements' not in resume_text:
        improvements.append("Add an achievements section to highlight your impact.")
    if 'contact' not in resume_text and 'email' not in resume_text:
        improvements.append("Ensure contact information is clearly visible.")
    if not improvements:
        improvements.append("Your resume looks very strong overall!")

    # --- RESULT ---
    return {
        'ats_score': score,
        'skills_found': found_keywords if found_keywords else ["None"],
        'positives': positives if positives else ["Good overall structure."],
        'negatives': negatives if negatives else ["No major issues detected."],
        'improvements': improvements,
        'grammar_issues': grammar_issues
    }

# ------------------- Flask Routes -------------------

@app.route('/')
def index():
    """Render main upload page."""
    return render_template('uploads.html')  # Ensure uploads.html exists in /templates


@app.route('/analyze', methods=['POST'])
def analyze():
    """Main endpoint to handle resume upload and analysis."""
    if 'resume' not in request.files:
        return jsonify({'error': 'No resume file provided.'}), 400

    file = request.files['resume']
    job_description = request.form.get('job_description', '')

    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        resume_text = extract_text_from_resume(file_path)
        os.remove(file_path)  # Clean up file after processing

        if not resume_text:
            return jsonify({'error': 'Could not extract text from the resume.'}), 500

        result = analyze_resume(resume_text, job_description)
        return jsonify(result)

    return jsonify({'error': 'Invalid file type. Please upload a PDF or DOCX.'}), 400


@app.route('/result')
def result():
    """Render the results page."""
    return render_template('result.html')


# ------------------- Run the Flask App -------------------
if __name__ == '__main__':
    app.run(debug=True)
