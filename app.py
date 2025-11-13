import streamlit as st
import pickle
import docx
import PyPDF2
import re
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import numpy as np

# ------------------ Load trained ML model ------------------
svc_model = pickle.load(open('clf.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))
le = pickle.load(open('encoder.pkl', 'rb'))

# ------------------ Load Industry Standard Dataset ------------------
standard_df = pd.read_csv('resume_standard_dataset.csv')

# ------------------ CSS / Styling (inject once) ------------------
PAGE_CSS = """
/* Import Google Font (fallback if not available) */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

:root{
  --bg: #0f1724;
  --card: #0b1220;
  --muted: #9aa4b2;
  --accent: #00b4d8;
  --accent-2: #7c3aed;
  --glass: rgba(255,255,255,0.03);
  --radius: 12px;
}

html, body, [class*="css"] {
  font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial;
}

/* Page background */
.stApp {
  background: linear-gradient(180deg, rgba(12,18,30,1) 0%, rgba(6,10,20,1) 100%);
  color: #e6eef6;
  padding-bottom: 40px;
}

/* Header */
.header {
  display: flex;
  align-items: center;
  gap: 18px;
  padding: 22px;
  border-radius: 14px;
  background: linear-gradient(90deg, rgba(124,58,237,0.12), rgba(0,180,216,0.06));
  margin-bottom: 18px;
  box-shadow: 0 6px 18px rgba(2,6,23,0.6);
}
.header h1 {
  margin: 0;
  font-weight: 700;
  font-size: 20px;
  letter-spacing: -0.2px;
}
.header p {
  margin: 0;
  color: var(--muted);
  font-size: 13px;
}

/* App grid layout */
.app-grid {
  display: grid;
  grid-template-columns: 1fr 420px;
  gap: 18px;
}
@media (max-width: 1000px) {
  .app-grid { grid-template-columns: 1fr; }
}

/* Cards */
.card {
  background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
  border-radius: var(--radius);
  padding: 18px;
  box-shadow: 0 8px 24px rgba(2,6,23,0.6);
  border: 1px solid rgba(255,255,255,0.03);
}
.card h3 { margin:0 0 8px 0; font-size:16px; }
.card p { color: var(--muted); margin:0 0 10px 0; font-size:13px; }

/* Score badge */
.score-badge {
  display:flex;
  align-items:center;
  gap:12px;
}
.score-circle {
  width:78px;
  height:78px;
  border-radius:50%;
  background: linear-gradient(135deg,var(--accent), var(--accent-2));
  display:flex;
  align-items:center;
  justify-content:center;
  font-weight:700;
  color:#04111a;
  font-size:20px;
  box-shadow: 0 6px 18px rgba(124,58,237,0.16);
}
.small-muted { color: var(--muted); font-size:13px; }

/* Keyword chips */
.chips { display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }
.chip {
  padding:6px 10px;
  background: rgba(255,255,255,0.03);
  border-radius:999px;
  font-size:12px;
  color: #dbeafe;
  border:1px solid rgba(255,255,255,0.03);
}

/* suggestions list */
.suggest-list { margin:0; padding-left:16px; color:#e6eef6; }
.suggest-list li { margin-bottom:8px; font-size:14px; color:#dbeafe; }

/* download button styler (Streamlit native style can remain) */
.download-btn { margin-top:12px; }

/* small table tweaks */
.stTable td, .stTable th { color: #e6eef6; }

/* Make file uploader look centered in card */
.uploader-wrap { display:flex; align-items:center; justify-content:center; height:100%; }


"""

st.markdown(f"<style>{PAGE_CSS}</style>", unsafe_allow_html=True)

# ------------------ Text utils ------------------
def cleanResume(txt):
    if not isinstance(txt, str):
        txt = txt.decode('utf-8', errors='ignore')
    cleanText = re.sub(r'http\S+', ' ', txt)
    cleanText = re.sub(r'RT|cc', ' ', cleanText)
    cleanText = re.sub(r'#\S+\s', ' ', cleanText)
    cleanText = re.sub(r'@\S+', ' ', cleanText)
    cleanText = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)
    cleanText = re.sub(r'\s+', ' ', cleanText)
    return cleanText.strip()

def tokenize_keep_words(text):
    text = re.sub(r'[^A-Za-z0-9\+\#\.\-]', ' ', text)  # keep some symbols used in tech names
    tokens = [t.lower() for t in text.split() if len(t) > 1]
    tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return tokens

# ------------------ File Extraction Functions ------------------
def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ''
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + '\n'
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    text = ''
    for paragraph in doc.paragraphs:
        if paragraph.text:
            text += paragraph.text + '\n'
    return text

def extract_text_from_txt(file):
    content = file.read()
    if isinstance(content, bytes):
        try:
            text = content.decode('utf-8')
        except UnicodeDecodeError:
            text = content.decode('latin-1', errors='ignore')
    else:
        text = content
    return text

def handle_file_upload(uploaded_file):
    file_extension = uploaded_file.name.split('.')[-1].lower()
    if file_extension == 'pdf':
        text = extract_text_from_pdf(uploaded_file)
    elif file_extension == 'docx':
        text = extract_text_from_docx(uploaded_file)
    elif file_extension == 'txt':
        text = extract_text_from_txt(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")
    return text

# ------------------ Prediction ------------------
def pred(input_resume):
    cleaned_text = cleanResume(input_resume)
    vectorized_text = tfidf.transform([cleaned_text]).toarray()
    predicted_category = svc_model.predict(vectorized_text)
    predicted_category_name = le.inverse_transform(predicted_category)
    return predicted_category_name[0]

# (JD extraction, similarity, scoring, suggestions functions are unchanged)
def extract_jd_keywords(jd_text, top_k=30):
    if not jd_text or jd_text.strip() == '':
        return []
    jd_text = cleanResume(jd_text)
    tokens = tokenize_keep_words(jd_text)
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    def score_token(t):
        bonus = 0
        if re.search(r'\b(python|java|sql|aws|docker|kubernetes|react|node|tensorflow|pytorch)\b', t, re.I):
            bonus += 2
        if re.search(r'[0-9\+\#\.\-]', t):
            bonus += 1
        return freq.get(t, 0) + bonus
    tokens_sorted = sorted(freq.keys(), key=lambda x: score_token(x), reverse=True)
    keywords = [t for t in tokens_sorted if len(t) > 2][:top_k]
    return keywords

def text_cosine_similarity(text_a, text_b):
    if (not text_a) or (not text_b):
        return 0.0
    try:
        vecs = tfidf.transform([cleanResume(text_a), cleanResume(text_b)])
        sim = cosine_similarity(vecs[0], vecs[1])[0][0]
        if np.isnan(sim):
            return 0.0
        return float(sim)
    except Exception:
        a = set(tokenize_keep_words(text_a))
        b = set(tokenize_keep_words(text_b))
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

def compute_resume_score(resume_text, jd_keywords=None, standard_template=None):
    text = resume_text.lower()
    features = {
        "contact_present": 1 if re.search(r'[\w\.-]+@[\w\.-]+\.\w+|\+\d{7,}|\b\d{10}\b', resume_text) else 0,
        "linkedin": 1 if "linkedin.com" in resume_text.lower() else 0,
        "github": 1 if "github.com" in resume_text.lower() else 0,
        "portfolio": 1 if re.search(r'https?://(?!linkedin|github)', resume_text.lower()) else 0,
        "summary_present": 1 if re.search(r'\b(summary|objective|profile|career summary|professional summary)\b', resume_text, re.I) else 0,
        "experience_years": min(len(re.findall(r'\b\d+\s*(?:years|yrs|year|yr)\b', resume_text.lower())), 20),
        "education_level": 3 if re.search(r'\b(master|ms|phd|doctor)\b', resume_text, re.I) else (2 if re.search(r'\b(bachelor|bsc|bs|ba|b\.sc)\b', resume_text, re.I) else 1),
        "skills_count": len(re.findall(r'\b(skill|skills|proficient in|experienced in|python|java|sql|aws|docker|kubernetes|react|node|c\+\+|c#|tensorflow|pytorch)\b', resume_text.lower())),
        "projects_count": len(re.findall(r'\bproject\b|\bprojects\b|\bdeveloped\b|\bimplemented\b|\bcreated\b', resume_text.lower())),
        "certifications_count": len(re.findall(r'\b(certified|certificate|certification)\b', resume_text.lower())),
        "achievements_count": len(re.findall(r'\b(award|awarded|achievement|recognized)\b', resume_text.lower())),
        "quantified_achievements": len(re.findall(r'\b\d+%|\b\d+\+|\b\d+\s+years\b', resume_text.lower())),
        "keywords_count": len(set(tokenize_keep_words(resume_text))),
        "formatting_ok": 1 if resume_text.count('\n') > 8 else 0,
        "spelling_errors": 0,
        "readability": 60,
        "length_words": len(resume_text.split())
    }

    weights = {
        "contact_present": 0.06,
        "linkedin": 0.04,
        "github": 0.03,
        "portfolio": 0.03,
        "summary_present": 0.06,
        "experience_years": 0.12,
        "education_level": 0.08,
        "skills_count": 0.10,
        "projects_count": 0.07,
        "certifications_count": 0.03,
        "achievements_count": 0.05,
        "quantified_achievements": 0.10,
        "keywords_count": 0.08,
        "formatting_ok": 0.05,
        "readability": 0.05,
        "length_words": 0.01
    }

    score = 0.0
    for k in ["contact_present","linkedin","github","portfolio","summary_present","formatting_ok"]:
        score += weights[k] * (1.0 if features.get(k,0) else 0.0)
    score += weights["experience_years"] * min(features["experience_years"]/10.0, 1.0)
    score += weights["education_level"] * (features["education_level"]/3.0)
    score += weights["skills_count"] * min(features["skills_count"]/15.0, 1.0)
    score += weights["projects_count"] * min(features["projects_count"]/8.0, 1.0)
    score += weights["certifications_count"] * min(features["certifications_count"]/5.0, 1.0)
    score += weights["achievements_count"] * min(features["achievements_count"]/5.0, 1.0)
    score += weights["quantified_achievements"] * min(features["quantified_achievements"]/5.0, 1.0)
    score += weights["keywords_count"] * min(features["keywords_count"]/30.0, 1.0)
    r = features.get("readability",60)
    score += weights["readability"] * max(0, 1 - abs(57 - r)/40.0)
    lw = features.get("length_words",600)
    if 400 <= lw <= 1000:
        score += weights["length_words"] * 1.0
    else:
        score += weights["length_words"] * max(0, 1 - abs(lw-700)/1000.0)

    jd_match_score = 0.0
    jd_keyword_count = 0
    if jd_keywords and len(jd_keywords) > 0:
        jd_keyword_count = len(jd_keywords)
        resume_tokens = set(tokenize_keep_words(resume_text))
        matched = [k for k in jd_keywords if k in resume_tokens]
        match_ratio = len(matched) / max(1, jd_keyword_count)
        jd_boost = 0.25 * match_ratio
        score = score * (1 - 0.25) + (score + jd_boost) * 0.25
        jd_match_score = match_ratio
    else:
        jd_match_score = None

    if standard_template is not None:
        std_skills = standard_template.get('skills_count', None)
        if std_skills and features['skills_count'] < std_skills:
            score -= 0.03

    final_pct = max(0, min(100, round(score * 100, 2)))
    return final_pct, features, jd_match_score

def suggestions_from_features(features, jd_keywords=None):
    suggestions = []
    if not features["contact_present"]:
        suggestions.append("Add your contact email and phone number at the top.")
    if not features["linkedin"]:
        suggestions.append("Add LinkedIn profile URL (if available).")
    if not features["summary_present"]:
        suggestions.append("Add a short professional summary / objective at the top (2-4 lines).")
    if features["skills_count"] < 5:
        suggestions.append("List more relevant technical and soft skills (use bullet points).")
    if features["projects_count"] < 2:
        suggestions.append("Add 2+ projects with short bullets about your role and impact.")
    if features["quantified_achievements"] == 0:
        suggestions.append("Quantify achievements (numbers/percentages) wherever possible.")
    if not features["formatting_ok"]:
        suggestions.append("Improve formatting: use bullets, shorter lines, and clear headings.")
    if features["length_words"] < 350:
        suggestions.append("Resume is short — add concrete details about responsibilities and outcomes.")
    if features["length_words"] > 1200:
        suggestions.append("Resume is long — make it concise and focus on highest-impact items.")
    return suggestions

# ------------------ Streamlit App (layout + UI) ------------------
def main():
    st.set_page_config(page_title="ResumeSage", page_icon="🪄", layout="wide")
    # header (custom HTML card)
    st.markdown("""
    
    <div class="header">
      <div style="width:48px;height:48px;border-radius:10px;background:linear-gradient(180deg,#7c3aed,#00b4d8);display:flex;align-items:center;justify-content:center;font-weight:700;color:#04111a">RA</div>
      <div>
        <h1>Smart Resume Analyzer ( ResumeSage 🪄 )</h1>
        <p class="small-muted">Paste a Job Description (optional) → Upload resume → Get a tailored score & suggestions</p>
      </div>
    </div>

    """, unsafe_allow_html=True)

    # Main grid: content area + right sidebar
    st.markdown('<div class="app-grid">', unsafe_allow_html=True)
    st.markdown("""
             <hr style="
              border: none;
             height: 10px;
             background: linear-gradient(to right, #7c3aed, #00b4d8);
            margin: 24px 0;
             border-radius: 10px;          
            ">
    """, unsafe_allow_html=True)
    # Left column content container (JD + uploader + extracted text + results)
    
    st.markdown("### 1) Paste Job Description (optional)")
    jd_input = st.text_area("Paste Job Description (optional)", height=200, placeholder="Paste the full job description here to get tailored matching & suggestions...")

    st.markdown("""
<hr style="
    border: none;
    height: 10px;
    background: linear-gradient(to right, #7c3aed, #00b4d8);
    margin: 24px 0;
      border-radius: 10px;          
">
""", unsafe_allow_html=True)

    
    st.markdown("### 2) Upload Resume")
    uploaded_file = st.file_uploader("", type=["pdf","docx","txt"], help="Upload resume (PDF, DOCX or TXT)")
    st.markdown("</div>", unsafe_allow_html=True)

    # Right column (summary cards)
    st.markdown("""
           <hr style="
            border: none;
            height: 10px;
            background: linear-gradient(to right, #7c3aed, #00b4d8);
            margin: 24px 0;
            border-radius: 10px;          
            ">
         """, unsafe_allow_html=True)
    # If uploaded show results
    if uploaded_file is not None:
        try:
            resume_text = handle_file_upload(uploaded_file)
            resume_text = cleanResume(resume_text)

            # show extracted toggle
            with st.container():
                
                if st.checkbox("Show extracted resume text"):
                    st.text_area("Resume text", resume_text, height=260)
                st.markdown("""
           <hr style="
            border: none;
            height: 10px;
            background: linear-gradient(to right, #7c3aed, #00b4d8);
            margin: 24px 0;
            border-radius: 10px;          
            ">
         """, unsafe_allow_html=True)

            # Prediction
            category = pred(resume_text)

            # layout results: two-column style inside main grid (we'll create visually)
    
            st.markdown(f"### Your Expertise: \n**{category}**")
            
            st.markdown("""
           <hr style="
            border: none;
            height: 10px;
            background: linear-gradient(to right, #7c3aed, #00b4d8);
            margin: 24px 0;
            border-radius: 10px;          
            ">
         """, unsafe_allow_html=True)

            # Extract JD keywords if provided
            jd_keywords = extract_jd_keywords(jd_input, top_k=40) if jd_input and jd_input.strip() != '' else []
            jd_resume_similarity = None
            if jd_input and jd_input.strip() != '':
                jd_resume_similarity = text_cosine_similarity(jd_input, resume_text)

            # If no JD, find standard template
            standard_template = None
            if not jd_keywords:
                candidates = standard_df[standard_df['role'].str.lower() == category.lower()]
                if len(candidates) > 0:
                    standard_template = candidates.iloc[0]
                else:
                    best = None
                    best_score = -1
                    for _, row in standard_df.iterrows():
                        s_score = len(set(tokenize_keep_words(row['role'])) & set(tokenize_keep_words(category)))
                        if s_score > best_score:
                            best_score = s_score
                            best = row
                    if best is not None:
                        standard_template = best

            # Compute score
            score, features, jd_match_ratio = compute_resume_score(resume_text, jd_keywords=jd_keywords if jd_keywords else None, standard_template=standard_template)

            # Score card (big)
            st.markdown(f"""
                <div style="flex:1">
                  <h3>Resume Quality</h3>
                  <p class="small-muted">Overall match & quality</p>
                </div>
                <div class="score-badge" style="flex:0 0 160px;">
                  <div class="score-circle">{int(round(score))}%</div>
                </div>
            """, unsafe_allow_html=True)
            st.markdown("""
           <hr style="
            border: none;
            height: 10px;
            background: linear-gradient(to right, #7c3aed, #00b4d8);
            margin: 24px 0;
            border-radius: 10px;          
            ">
         """, unsafe_allow_html=True)

            # Show JD match and keywords chips
            if jd_input and jd_input.strip() != '':
                
                st.markdown("### JD Match")
                st.markdown(f"<p class='small-muted'>Cosine similarity between JD and resume: <strong>{jd_resume_similarity:.3f}</strong></p>", unsafe_allow_html=True)
                if jd_keywords:
                    chips_html = '<div class="chips">' + ''.join([f'<div class="chip">{k}</div>' for k in jd_keywords[:30]]) + '</div>'
                    st.markdown(chips_html, unsafe_allow_html=True)
                st.markdown("""
           <hr style="
            border: none;
            height: 10px;
            background: linear-gradient(to right, #7c3aed, #00b4d8);
            margin: 24px 0;
            border-radius: 10px;          
            ">
         """, unsafe_allow_html=True)

            # Standard template comparison (if no JD)
            if not jd_keywords and standard_template is not None:
                
                st.markdown(f"### Comparing with role template: **{standard_template['role']}**")
                st.markdown(f"<p class='small-muted'>Template ideal score: <strong>{standard_template.get('ideal_score','N/A')}</strong></p>", unsafe_allow_html=True)
                st.markdown(f"- Template expected skills count: **{standard_template.get('skills_count')}**  ")
                st.markdown(f"- Template expected projects count: **{standard_template.get('projects_count')}**  ")
                st.markdown("""
           <hr style="
            border: none;
            height: 10px;
            background: linear-gradient(to right, #7c3aed, #00b4d8);
            margin: 24px 0;
            border-radius: 10px;          
            ">
         """, unsafe_allow_html=True)
                # list missing skills compared to template if available
                if 'skills' in standard_template and pd.notna(standard_template['skills']):
                    template_skills = [s.strip().lower() for s in standard_template['skills'].split(',') if s.strip()]
                    resume_tokens = set(tokenize_keep_words(resume_text))
                    missing_from_template = [s for s in template_skills if s not in resume_tokens]
                    if missing_from_template:
                        st.markdown("**Skills missing compared to template:**")
                        st.markdown(", ".join(missing_from_template[:12]))
                st.markdown("</div>", unsafe_allow_html=True)

            # Suggestions and recommendations (combined)
            tailored_suggestions = []
            if jd_keywords:
                resume_tokens = set(tokenize_keep_words(resume_text))
                missing_skills = [k for k in jd_keywords if k not in resume_tokens]
                missing_skills = missing_skills[:20]
                if missing_skills:
                    tailored_suggestions.append("Skills / keywords from job description that are missing in your resume:")
                    tailored_suggestions.append(', '.join(missing_skills))
                    tailored_suggestions.append("Suggested action: Add relevant skills, projects, or bullet points that show experience with these technologies or concepts.")
                else:
                    tailored_suggestions.append("Great — your resume already contains most JD keywords. Consider quantifying your achievements related to these skills.")
            else:
                if standard_template is not None:
                    if features['skills_count'] < standard_template.get('skills_count', 0):
                        tailored_suggestions.append(f"Add more role-relevant skills (template suggests ~{standard_template.get('skills_count')} skills).")
                    if features['projects_count'] < standard_template.get('projects_count', 0):
                        tailored_suggestions.append(f"Add more projects (template suggests ~{standard_template.get('projects_count')} projects).")

            generic_sugs = suggestions_from_features(features, jd_keywords=jd_keywords)
            
            st.markdown("### Suggestions & Recommendations")
            if tailored_suggestions:
                for item in tailored_suggestions:
                    st.markdown(f"- {item}")
            if generic_sugs:
                for item in generic_sugs:
                    st.markdown(f"- {item}")
            st.markdown("</div>", unsafe_allow_html=True)

            # Learning suggestions
            if jd_keywords:
                resume_tokens = set(tokenize_keep_words(resume_text))
                missing = [k for k in jd_keywords if k not in resume_tokens]
                learn_recommend = [m for m in missing if re.search(r'^[a-z0-9\+\#\.\-]{2,}$', m)]
                if learn_recommend:
                    st.markdown("""
           <hr style="
            border: none;
            height: 10px;
            background: linear-gradient(to right, #7c3aed, #00b4d8);
            margin: 24px 0;
            border-radius: 10px;          
            ">
         """, unsafe_allow_html=True)
                    st.markdown("### Suggested topics to learn (based on JD)")
                    st.markdown(", ".join(learn_recommend[:12]))
                    st.markdown("</div>", unsafe_allow_html=True)

            # Downloadable report
            st.markdown('<div style="margin-top:12px;">', unsafe_allow_html=True)
            report_lines = []
            report_lines.append(f"Predicted Category: {category}")
            report_lines.append(f"Score: {score}%")
            if jd_match_ratio is not None:
                report_lines.append(f"JD Match Ratio: {jd_match_ratio:.3f}")
            report_lines.append("\nFeatures:")
            for k,v in features.items():
                report_lines.append(f"{k}: {v}")
            if tailored_suggestions:
                report_lines.append("\nSuggestions:")
                report_lines += tailored_suggestions
            report_text = '\n'.join(report_lines)
            st.download_button("Download quick report", data=report_text, file_name="resume_report.txt", mime="text/plain")
            st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        # If no uploaded file yet show helpful tips in right column
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### Tips to get the best score")
        st.markdown("<ul class='suggest-list'>"
                    "<li>Paste the full job description for targeted results.</li>"
                    "<li>Include LinkedIn/GitHub/Portfolio links in your resume.</li>"
                    "<li>Quantify your achievements using numbers/percentages.</li>"
                    "<li>Keep your resume 1–2 pages (400–1000 words).</li>"
                    "</ul>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)  # end right col wrapper
    st.markdown('</div>', unsafe_allow_html=True)  # end app-grid

if __name__ == "__main__":
    main()
