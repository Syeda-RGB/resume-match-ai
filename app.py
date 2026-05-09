 
# ResumeMatch AI - Professional GenAI Resume Screening Assistant
# Built with LangChain + RAG + FAISS + Hugging Face + Gradio
#
# Free local models:
#   Embeddings : sentence-transformers/all-MiniLM-L6-v2
#   LLM        : google/flan-t5-base
#
# What is improved in this version?
# - Professional pastel UI
# - SVG icons instead of emoji/stickers
# - Mobile responsive layout
# - Output is based on the pasted Job Description
# - No fixed LLM-only keywords
# - Uses RAG for relevant resume evidence
# - Uses skill matching + local LLM for final recommendation
# =============================================================

import html
import re
from collections import Counter
from typing import Dict, List, Tuple

import gradio as gr
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# =============================================================
# Model Settings
# =============================================================

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "google/flan-t5-base"

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
print("Embedding model loaded.")

print("Loading local LLM...")
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_NAME)
model.eval()
print("Local LLM loaded.")


# =============================================================
# Broad Skill Library
# This makes the system work for different job descriptions,
# not only LLM jobs.
# =============================================================

SKILL_PATTERNS: Dict[str, List[str]] = {
    # AI / ML / LLM
    "Python": [r"\bpython\b"],
    "Machine Learning": [r"\bmachine learning\b", r"\bml\b"],
    "Deep Learning": [r"\bdeep learning\b"],
    "NLP": [r"\bnlp\b", r"\bnatural language processing\b"],
    "LLM": [r"\bllm\b", r"\blarge language model"],
    "LangChain": [r"\blangchain\b"],
    "RAG": [r"\brag\b", r"\bretrieval[- ]augmented generation\b"],
    "Prompt Engineering": [r"\bprompt engineering\b", r"\bprompting\b"],
    "Embeddings": [r"\bembedding", r"\bembeddings\b"],
    "Vector Database": [r"\bvector database\b", r"\bvector db\b", r"\bvectordb\b"],
    "FAISS": [r"\bfaiss\b"],
    "ChromaDB": [r"\bchromadb\b", r"\bchroma\b"],
    "Hugging Face": [r"\bhugging face\b", r"\bhuggingface\b", r"\btransformers\b"],
    "Gradio": [r"\bgradio\b"],
    "Streamlit": [r"\bstreamlit\b"],
    "Scikit-learn": [r"\bscikit[- ]learn\b", r"\bsklearn\b"],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],

    # Web / Software
    "HTML": [r"\bhtml\b", r"\bhtml5\b"],
    "CSS": [r"\bcss\b", r"\bcss3\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "TypeScript": [r"\btypescript\b", r"\bts\b"],
    "React": [r"\breact\b", r"\breact\.js\b", r"\breactjs\b"],
    "Next.js": [r"\bnext\.js\b", r"\bnextjs\b"],
    "Node.js": [r"\bnode\.js\b", r"\bnodejs\b"],
    "Express.js": [r"\bexpress\.js\b", r"\bexpressjs\b"],
    "Flask": [r"\bflask\b"],
    "Django": [r"\bdjango\b"],
    "FastAPI": [r"\bfastapi\b"],
    "REST API": [r"\brest api\b", r"\brestful\b", r"\bapi\b"],
    "MySQL": [r"\bmysql\b"],
    "PostgreSQL": [r"\bpostgresql\b", r"\bpostgres\b"],
    "MongoDB": [r"\bmongodb\b", r"\bmongo\b"],
    "SQL": [r"\bsql\b"],
    "Git": [r"\bgit\b"],
    "GitHub": [r"\bgithub\b"],
    "Deployment": [r"\bdeployment\b", r"\bdeploy\b", r"\bdeployed\b"],
    "Docker": [r"\bdocker\b"],
    "AWS": [r"\baws\b", r"\bamazon web services\b"],
    "Azure": [r"\bazure\b"],
    "Google Cloud": [r"\bgcp\b", r"\bgoogle cloud\b"],

    # Data / BI
    "Data Analysis": [r"\bdata analysis\b", r"\banalytics\b"],
    "Data Visualization": [r"\bdata visualization\b", r"\bvisualization\b"],
    "Power BI": [r"\bpower bi\b"],
    "Tableau": [r"\btableau\b"],
    "Excel": [r"\bexcel\b"],
    "Statistics": [r"\bstatistics\b", r"\bstats\b"],

    # Design / Product
    "UI/UX": [r"\bui/ux\b", r"\bux\b", r"\buser experience\b", r"\buser interface\b"],
    "Figma": [r"\bfigma\b"],
    "Wireframing": [r"\bwireframe", r"\bwireframing\b"],

    # Business / Soft skills
    "Communication": [r"\bcommunication\b", r"\bcommunicate\b"],
    "Teamwork": [r"\bteamwork\b", r"\bteam player\b", r"\bcollaboration\b"],
    "Problem Solving": [r"\bproblem solving\b", r"\bproblem-solving\b"],
    "Documentation": [r"\bdocumentation\b", r"\bdocumenting\b"],
    "Research": [r"\bresearch\b"],
    "Leadership": [r"\bleadership\b", r"\blead\b"],
    "Customer Service": [r"\bcustomer service\b", r"\bcustomer support\b"],
    "Sales": [r"\bsales\b"],
    "Marketing": [r"\bmarketing\b"],
    "Content Writing": [r"\bcontent writing\b", r"\bcopywriting\b"],
}


STOPWORDS = {
    "the", "and", "for", "with", "you", "your", "are", "our", "this", "that", "from",
    "will", "able", "have", "has", "should", "must", "required", "skills", "skill",
    "candidate", "intern", "internship", "job", "role", "work", "good", "basic",
    "experience", "knowledge", "understanding", "using", "based", "such", "include",
    "includes", "ability", "looking", "hiring", "strong", "plus", "preferred",
    "responsibilities", "requirements", "develop", "development", "build", "building",
    "applications", "application", "systems", "tools", "projects", "project",
}


# =============================================================
# SVG Icons - professional icons, no stickers/emojis
# =============================================================

def svg_icon(name: str) -> str:
    icons = {
        "file": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
          <path d="M14 2v6h6"/>
          <path d="M8 13h8M8 17h6"/>
        </svg>""",
        "briefcase": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <rect x="3" y="7" width="18" height="13" rx="2"/>
          <path d="M8 7V5a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
          <path d="M3 12h18"/>
        </svg>""",
        "target": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="12" r="9"/>
          <circle cx="12" cy="12" r="5"/>
          <circle cx="12" cy="12" r="1.5"/>
        </svg>""",
        "check": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M20 6 9 17l-5-5"/>
        </svg>""",
        "gap": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M12 9v4"/>
          <path d="M12 17h.01"/>
          <path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>
        </svg>""",
        "tag": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M20.6 13.4 13.4 20.6a2 2 0 0 1-2.8 0L3 13V3h10l7.6 7.6a2 2 0 0 1 0 2.8z"/>
          <circle cx="8" cy="8" r="1.5"/>
        </svg>""",
        "spark": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M13 2 3 14h8l-1 8 10-12h-8z"/>
        </svg>""",
        "chart": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M4 19V5"/>
          <path d="M4 19h16"/>
          <rect x="7" y="11" width="3" height="5" rx="1"/>
          <rect x="12" y="7" width="3" height="9" rx="1"/>
          <rect x="17" y="9" width="3" height="7" rx="1"/>
        </svg>""",
        "shield": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
          <path d="M9 12l2 2 4-4"/>
        </svg>""",
        "light": """
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M9 18h6"/>
          <path d="M10 22h4"/>
          <path d="M8.5 14.5A6 6 0 1 1 15.5 14.5c-.8.6-1.5 1.6-1.5 2.5h-4c0-.9-.7-1.9-1.5-2.5z"/>
        </svg>""",
    }
    return icons.get(name, icons["file"])


# =============================================================
# Text Processing
# =============================================================

def extract_text_from_pdf(pdf_file_path: str) -> str:
    reader = PdfReader(pdf_file_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "")
    text = text.encode("ascii", errors="ignore").decode()
    return text.strip()


def split_text_into_chunks(text: str) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=650,
        chunk_overlap=120,
        length_function=len,
    )
    return splitter.split_text(text)


def build_faiss_vector_store(chunks: List[str]) -> FAISS:
    return FAISS.from_texts(texts=chunks, embedding=embeddings)


def retrieve_relevant_chunks(vector_store: FAISS, query: str, k: int = 5) -> List[str]:
    docs = vector_store.similarity_search(query, k=k)
    return [doc.page_content for doc in docs]


def contains_pattern(text: str, patterns: List[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def extract_skills_from_text(text: str) -> List[str]:
    found = []
    for skill, patterns in SKILL_PATTERNS.items():
        if contains_pattern(text, patterns):
            found.append(skill)
    return sorted(set(found), key=lambda x: x.lower())


def extract_extra_keywords(job_description: str, limit: int = 10) -> List[str]:
    """
    Extract useful job keywords from any job description.
    This helps when the job description is not AI related.
    """
    text = job_description.lower()

    words = re.findall(r"[a-zA-Z][a-zA-Z+#.\-]{2,}", text)
    words = [
        w.strip(".,;:()[]{}").lower()
        for w in words
        if w.lower() not in STOPWORDS and len(w) > 2
    ]

    counts = Counter(words)
    keywords = []

    for word, _ in counts.most_common(40):
        if len(keywords) >= limit:
            break
        if word not in keywords:
            keywords.append(word)

    # Capitalized / acronym terms from original JD
    tech_terms = re.findall(r"\b[A-Z][A-Za-z0-9+#.]{1,}(?:\.js)?\b", job_description)
    for term in tech_terms:
        cleaned = term.strip(".,;:()[]{}")
        if cleaned.lower() not in STOPWORDS and cleaned not in keywords:
            keywords.insert(0, cleaned)
        if len(keywords) >= limit:
            break

    return keywords[:limit]


def normalize_for_search(text: str) -> str:
    return re.sub(r"[^a-z0-9+#.]+", " ", text.lower())


def keyword_exists_in_resume(keyword: str, resume_text: str) -> bool:
    if not keyword:
        return False
    norm_resume = normalize_for_search(resume_text)
    norm_keyword = normalize_for_search(keyword).strip()
    if not norm_keyword:
        return False
    return re.search(rf"\b{re.escape(norm_keyword)}\b", norm_resume) is not None


def match_required_skills(job_description: str, resume_text: str) -> Tuple[List[str], List[str], List[str]]:
    """
    Extract requirements from the job description and compare them with resume.
    Result changes according to the job description.
    """
    required_skills = extract_skills_from_text(job_description)

    # If the JD has few known skills, add generic extracted keywords
    extra_keywords = extract_extra_keywords(job_description, limit=10)
    for kw in extra_keywords:
        if kw.lower() not in [s.lower() for s in required_skills]:
            required_skills.append(kw)

    # Keep list clean and not too long
    cleaned_required = []
    seen = set()
    for item in required_skills:
        item_clean = item.strip()
        if item_clean and item_clean.lower() not in seen:
            cleaned_required.append(item_clean)
            seen.add(item_clean.lower())

    required_skills = cleaned_required[:18]

    matched = []
    missing = []

    for skill in required_skills:
        if skill in SKILL_PATTERNS:
            if contains_pattern(resume_text, SKILL_PATTERNS[skill]):
                matched.append(skill)
            else:
                missing.append(skill)
        else:
            if keyword_exists_in_resume(skill, resume_text):
                matched.append(skill)
            else:
                missing.append(skill)

    return required_skills, matched, missing


def calculate_match_score(required: List[str], matched: List[str], resume_text: str) -> int:
    if required:
        skill_score = (len(matched) / len(required)) * 85
    else:
        skill_score = 35

    resume_quality_points = 0
    quality_checks = [
        r"\bproject", r"\beducation\b", r"\bskills?\b", r"\bexperience\b",
        r"\bgithub\b", r"\bemail\b", r"\bsummary\b"
    ]
    for pattern in quality_checks:
        if re.search(pattern, resume_text, flags=re.IGNORECASE):
            resume_quality_points += 2

    score = skill_score + min(resume_quality_points, 15)
    return max(5, min(100, round(score)))


def generate_strengths(resume_text: str, matched: List[str]) -> List[str]:
    strengths = []

    if matched:
        strengths.append(f"The resume matches important job requirements such as {', '.join(matched[:5])}.")
    if re.search(r"\bproject", resume_text, flags=re.IGNORECASE):
        strengths.append("The resume includes project-based experience, which is useful for internship screening.")
    if re.search(r"\bgithub\b", resume_text, flags=re.IGNORECASE):
        strengths.append("The resume includes a GitHub profile or project link, which improves credibility.")
    if re.search(r"\bdeploy|deployed|deployment\b", resume_text, flags=re.IGNORECASE):
        strengths.append("The resume mentions deployment experience, which is valuable for practical roles.")

    if not strengths:
        strengths.append("The resume contains some relevant information, but it should present skills and projects more clearly.")

    return strengths[:4]


def generate_improvements(missing: List[str], job_description: str) -> List[str]:
    improvements = []

    if missing:
        improvements.append(f"Add or highlight these job-specific keywords if you have experience: {', '.join(missing[:6])}.")
    else:
        improvements.append("Keep the resume aligned with the exact wording of the job description.")

    improvements.extend([
        "Add measurable project details such as tools used, your role, result, and deployment link.",
        "Place the most relevant skills near the top of the resume for faster recruiter scanning.",
        "Customize the summary and project section for this specific job description.",
    ])

    if len(job_description.split()) < 25:
        improvements.insert(0, "The job description is very short, so paste a complete job description for a more accurate screening report.")

    return improvements[:5]


def safe_list(items: List[str], fallback: str = "Not clearly found") -> List[str]:
    return items if items else [fallback]


def html_escape_list(items: List[str]) -> str:
    return "".join(f"<li>{html.escape(str(item))}</li>" for item in items)


def chip_list(items: List[str], style: str = "neutral") -> str:
    safe_items = safe_list(items)
    return "".join(
        f'<span class="chip chip-{style}">{html.escape(str(item))}</span>'
        for item in safe_items
    )


def shorten(text: str, max_chars: int = 260) -> str:
    text = clean_text(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."


# =============================================================
# Local LLM Recommendation
# =============================================================

recommendation_prompt = PromptTemplate.from_template(
    """
You are a professional resume screening assistant.

Job description:
{job_description}

Matched requirements:
{matched}

Missing requirements:
{missing}

Write only a short HR-style recommendation in 3 clear lines.
Do not repeat the full resume or full job description.
Do not make a final hiring decision.
"""
)


def generate_llm_recommendation(job_description: str, matched: List[str], missing: List[str]) -> str:
    """
    Uses google/flan-t5-base directly.
    This avoids pipeline task errors and keeps the app free/local.
    """
    try:
        prompt_text = recommendation_prompt.format(
            job_description=shorten(job_description, 650),
            matched=", ".join(matched[:8]) if matched else "None clearly found",
            missing=", ".join(missing[:8]) if missing else "No major missing requirement found",
        )

        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        output = model.generate(
            **inputs,
            max_new_tokens=120,
            num_beams=3,
            do_sample=False,
            early_stopping=True,
        )

        result = tokenizer.decode(output[0], skip_special_tokens=True).strip()
        result = re.sub(r"\s+", " ", result)

        if not result or len(result) < 20:
            raise ValueError("LLM returned weak output")

        return result

    except Exception:
        if missing:
            return (
                "The candidate has some relevant experience, but the resume should be customized more closely to the job description. "
                f"The strongest improvement area is to add or highlight: {', '.join(missing[:5])}. "
                "This tool should support recruiter review, not replace human judgment."
            )
        return (
            "The candidate appears reasonably aligned with the job description based on the detected skills. "
            "The resume can be improved by adding clearer achievements, project outcomes, and role-specific keywords. "
            "This tool should support recruiter review, not replace human judgment."
        )


# =============================================================
# HTML Report
# =============================================================

def score_label(score: int) -> str:
    if score >= 80:
        return "Strong Match"
    if score >= 60:
        return "Moderate Match"
    if score >= 40:
        return "Partial Match"
    return "Low Match"


def generate_report_html(
    score: int,
    required: List[str],
    matched: List[str],
    missing: List[str],
    strengths: List[str],
    improvements: List[str],
    ats_keywords: List[str],
    evidence_chunks: List[str],
    recommendation: str,
) -> str:
    evidence_html = "".join(
        f"<div class='evidence-item'>{html.escape(shorten(chunk, 230))}</div>"
        for chunk in evidence_chunks[:3]
    )

    return f"""
    <div class="report-wrap">
      <div class="report-header">
        <div class="header-icon">{svg_icon("shield")}</div>
        <div>
          <h2>Resume Screening Report</h2>
          <p>Job-description based analysis using LangChain, RAG, FAISS, and a local Hugging Face model.</p>
        </div>
      </div>

      <div class="top-grid">
        <div class="score-card">
          <div class="card-title">{svg_icon("target")} Match Score</div>
          <div class="score-row">
            <span class="score-number">{score}</span><span class="score-total">/100</span>
          </div>
          <div class="progress-track">
            <div class="progress-fill" style="width:{score}%"></div>
          </div>
          <p class="score-label">{score_label(score)}</p>
        </div>

        <div class="summary-card">
          <div class="card-title">{svg_icon("briefcase")} HR-style Recommendation</div>
          <p>{html.escape(recommendation)}</p>
        </div>
      </div>

      <div class="grid-two">
        <div class="soft-card">
          <div class="card-title">{svg_icon("check")} Matched Requirements</div>
          <div class="chips">{chip_list(matched, "good")}</div>
        </div>

        <div class="soft-card">
          <div class="card-title">{svg_icon("gap")} Missing / Weak Requirements</div>
          <div class="chips">{chip_list(missing, "warn")}</div>
        </div>
      </div>

      <div class="soft-card">
        <div class="card-title">{svg_icon("tag")} ATS Keywords to Add</div>
        <p class="muted">These keywords are taken from the current job description and missing/weak areas.</p>
        <div class="chips">{chip_list(ats_keywords, "accent")}</div>
      </div>

      <div class="grid-two">
        <div class="soft-card">
          <div class="card-title">{svg_icon("chart")} Resume Strengths</div>
          <ul>{html_escape_list(strengths)}</ul>
        </div>

        <div class="soft-card">
          <div class="card-title">{svg_icon("light")} Resume Improvement Suggestions</div>
          <ul>{html_escape_list(improvements)}</ul>
        </div>
      </div>

      <div class="soft-card">
        <div class="card-title">{svg_icon("file")} Relevant Resume Evidence Retrieved by RAG</div>
        <p class="muted">Only small evidence snippets are shown. The full raw resume text is not printed.</p>
        <div class="evidence-list">{evidence_html}</div>
      </div>

      <div class="ethical-note">
        This tool is only an assistant. Final hiring decisions should be made by humans.
      </div>
    </div>
    """


def placeholder_html() -> str:
    return f"""
    <div class="empty-state">
      <div class="empty-icon">{svg_icon("file")}</div>
      <h3>Your screening report will appear here</h3>
      <p>Upload a resume PDF, paste any job description, and click Generate Report.</p>
    </div>
    """


def error_html(message: str) -> str:
    return f"""
    <div class="error-box">
      <div class="card-title">{svg_icon("gap")} Error</div>
      <p>{html.escape(message)}</p>
    </div>
    """


# =============================================================
# Main Pipeline
# =============================================================

def screen_resume(pdf_file_path, job_description: str) -> str:
    if not pdf_file_path:
        return error_html("Please upload a resume PDF first.")

    if not job_description or not job_description.strip():
        return error_html("Please paste a job description first.")

    try:
        raw_text = extract_text_from_pdf(pdf_file_path)

        if not raw_text.strip():
            return error_html("Could not extract text from this PDF. If it is scanned as an image, use a text-based PDF.")

        resume_text = clean_text(raw_text)
        job_description = clean_text(job_description)

        chunks = split_text_into_chunks(resume_text)
        vector_store = build_faiss_vector_store(chunks)
        evidence_chunks = retrieve_relevant_chunks(vector_store, job_description, k=5)

        required, matched, missing = match_required_skills(job_description, resume_text)
        score = calculate_match_score(required, matched, resume_text)

        strengths = generate_strengths(resume_text, matched)
        improvements = generate_improvements(missing, job_description)

        # ATS keywords must come from the current job description, not from fixed LLM terms.
        ats_keywords = missing[:8]
        if len(ats_keywords) < 5:
            for kw in required:
                if kw not in ats_keywords:
                    ats_keywords.append(kw)
                if len(ats_keywords) >= 8:
                    break

        recommendation = generate_llm_recommendation(job_description, matched, missing)

        return generate_report_html(
            score=score,
            required=required,
            matched=matched,
            missing=missing,
            strengths=strengths,
            improvements=improvements,
            ats_keywords=ats_keywords,
            evidence_chunks=evidence_chunks,
            recommendation=recommendation,
        )

    except Exception as exc:
        print("Processing error:", exc)
        return error_html(f"Something went wrong while processing the resume: {str(exc)}")


# =============================================================
# Professional Pastel Responsive UI
# =============================================================

CSS = """
:root {
  --bg: #f8fafc;
  --panel: #ffffff;
  --text: #172033;
  --muted: #64748b;
  --line: #e5e7eb;

  --blue: #5b7cfa;
  --blue-soft: #eef2ff;
  --green: #0f9f6e;
  --green-soft: #e8f8f1;
  --orange: #c46b28;
  --orange-soft: #fff3e3;
  --pink-soft: #fff1f7;
  --cyan-soft: #ecfeff;
  --shadow: 0 18px 45px rgba(15, 23, 42, 0.08);
}

body, .gradio-container {
  background:
    radial-gradient(circle at top left, #eef2ff 0, transparent 32%),
    radial-gradient(circle at top right, #fff1f7 0, transparent 30%),
    var(--bg) !important;
  color: var(--text) !important;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

.gradio-container {
  max-width: 1180px !important;
  margin: auto !important;
}

.main-shell {
  background: rgba(255,255,255,0.72);
  backdrop-filter: blur(14px);
  border: 1px solid rgba(226,232,240,0.9);
  border-radius: 28px;
  padding: 26px;
  box-shadow: var(--shadow);
  margin: 18px 0;
}

.hero {
  display: flex;
  align-items: center;
  gap: 18px;
  padding: 10px 4px 22px;
}

.logo {
  width: 54px;
  height: 54px;
  border-radius: 18px;
  background: linear-gradient(135deg, #eef2ff, #ecfeff);
  border: 1px solid #dbeafe;
  display:flex;
  align-items:center;
  justify-content:center;
  color: var(--blue);
  flex-shrink: 0;
}

.logo svg, .header-icon svg, .card-title svg, .empty-icon svg {
  width: 24px;
  height: 24px;
  fill: none;
  stroke: currentColor;
  stroke-width: 1.9;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.hero h1 {
  margin: 0;
  font-size: 30px;
  line-height: 1.1;
  color: var(--text);
  letter-spacing: -0.04em;
}

.hero p {
  margin: 8px 0 0;
  color: var(--muted);
  font-size: 15px;
}

.input-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 22px;
  padding: 18px;
  box-shadow: 0 12px 30px rgba(15, 23, 42, 0.05);
}

.gr-button-primary {
  background: linear-gradient(135deg, #5b7cfa, #7c9cff) !important;
  border: none !important;
  border-radius: 14px !important;
  box-shadow: 0 12px 24px rgba(91, 124, 250, 0.24) !important;
  font-weight: 700 !important;
}

textarea, input, .gr-text-input, .gr-file {
  border-radius: 16px !important;
}

.report-wrap {
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.report-header {
  display: flex;
  align-items: center;
  gap: 14px;
  background: linear-gradient(135deg, #ffffff, #eef2ff);
  border: 1px solid #dbeafe;
  border-radius: 24px;
  padding: 20px;
  box-shadow: var(--shadow);
}

.header-icon {
  width: 48px;
  height: 48px;
  border-radius: 16px;
  color: var(--blue);
  background: #ffffff;
  border: 1px solid #dbeafe;
  display:flex;
  align-items:center;
  justify-content:center;
  flex-shrink: 0;
}

.report-header h2 {
  margin: 0;
  font-size: 23px;
  letter-spacing: -0.03em;
  color: var(--text);
}

.report-header p {
  margin: 5px 0 0;
  color: var(--muted);
  font-size: 14px;
}

.top-grid, .grid-two {
  display: grid;
  grid-template-columns: 1fr 1.35fr;
  gap: 18px;
}

.grid-two {
  grid-template-columns: 1fr 1fr;
}

.score-card, .summary-card, .soft-card, .empty-state, .error-box {
  background: rgba(255,255,255,0.92);
  border: 1px solid var(--line);
  border-radius: 24px;
  padding: 20px;
  box-shadow: 0 14px 35px rgba(15, 23, 42, 0.06);
}

.card-title {
  display: flex;
  align-items: center;
  gap: 9px;
  font-weight: 800;
  color: var(--text);
  margin-bottom: 14px;
  font-size: 15px;
}

.card-title svg {
  color: var(--blue);
  width: 20px;
  height: 20px;
}

.score-row {
  display:flex;
  align-items: baseline;
  gap: 3px;
}

.score-number {
  font-size: 56px;
  font-weight: 900;
  line-height: 1;
  letter-spacing: -0.06em;
  color: var(--blue);
}

.score-total {
  font-size: 20px;
  color: var(--muted);
  font-weight: 700;
}

.progress-track {
  height: 11px;
  background: #e5e7eb;
  border-radius: 999px;
  overflow: hidden;
  margin-top: 14px;
}

.progress-fill {
  height: 100%;
  background: linear-gradient(90deg, #5b7cfa, #8dd7cf);
  border-radius: 999px;
}

.score-label {
  margin: 10px 0 0;
  color: var(--muted);
  font-weight: 700;
}

.summary-card p {
  margin: 0;
  color: #334155;
  line-height: 1.65;
}

.chips {
  display:flex;
  flex-wrap:wrap;
  gap: 10px;
}

.chip {
  display:inline-flex;
  align-items:center;
  padding: 8px 12px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 700;
  border: 1px solid transparent;
}

.chip-good {
  background: var(--green-soft);
  color: #057a55;
  border-color: #bbf7d0;
}

.chip-warn {
  background: var(--orange-soft);
  color: #a14913;
  border-color: #fed7aa;
}

.chip-accent {
  background: var(--blue-soft);
  color: #4257c4;
  border-color: #dbeafe;
}

.chip-neutral {
  background: #f1f5f9;
  color: #475569;
  border-color: #e2e8f0;
}

.soft-card ul {
  margin: 0;
  padding-left: 18px;
  color: #334155;
  line-height: 1.7;
}

.soft-card li {
  margin: 6px 0;
}

.muted {
  color: var(--muted);
  margin: -6px 0 12px;
  font-size: 13px;
}

.evidence-list {
  display: grid;
  gap: 10px;
}

.evidence-item {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 16px;
  padding: 12px;
  color: #475569;
  line-height: 1.55;
  font-size: 13px;
}

.ethical-note {
  background: #fff7ed;
  border: 1px solid #fed7aa;
  color: #9a3412;
  border-radius: 18px;
  padding: 14px 16px;
  font-size: 13px;
  font-weight: 650;
}

.empty-state {
  text-align:center;
  padding: 58px 22px;
  border-style: dashed;
}

.empty-icon {
  width: 58px;
  height: 58px;
  border-radius: 20px;
  background: var(--blue-soft);
  color: var(--blue);
  display:flex;
  align-items:center;
  justify-content:center;
  margin: 0 auto 16px;
}

.empty-state h3 {
  margin: 0;
  font-size: 21px;
  color: var(--text);
}

.empty-state p {
  color: var(--muted);
}

.error-box {
  border-color: #fecaca;
  background: #fff7f7;
}

@media (max-width: 900px) {
  .main-shell {
    padding: 18px;
    border-radius: 22px;
  }

  .hero {
    align-items: flex-start;
  }

  .hero h1 {
    font-size: 24px;
  }

  .top-grid, .grid-two {
    grid-template-columns: 1fr;
  }

  .report-header {
    align-items: flex-start;
  }

  .score-number {
    font-size: 44px;
  }
}

@media (max-width: 560px) {
  .main-shell {
    padding: 12px;
    margin: 8px 0;
  }

  .hero {
    flex-direction: column;
    gap: 12px;
  }

  .hero h1 {
    font-size: 22px;
  }

  .hero p {
    font-size: 13px;
  }

  .input-card, .score-card, .summary-card, .soft-card {
    border-radius: 18px;
    padding: 15px;
  }

  .report-header {
    flex-direction: column;
    border-radius: 18px;
    padding: 16px;
  }

  .chip {
    font-size: 12px;
    padding: 7px 10px;
  }
}
"""


with gr.Blocks(css=CSS, title="ResumeMatch AI") as demo:
    gr.HTML(f"""
    <div class="main-shell">
      <div class="hero">
        <div class="logo">{svg_icon("briefcase")}</div>
        <div>
          <h1>ResumeMatch AI</h1>
          <p>Professional resume screening assistant powered by LangChain, RAG, FAISS, and local Hugging Face models.</p>
        </div>
      </div>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group(elem_classes="input-card"):
                pdf_input = gr.File(
                    label="Upload Resume PDF",
                    file_types=[".pdf"],
                    type="filepath",
                )

                job_desc_input = gr.Textbox(
                    label="Paste Job Description",
                    placeholder=(
                        "Paste any job description here. Example: AI Intern, Web Developer, "
                        "Data Analyst, UI/UX Designer, Customer Support, etc."
                    ),
                    lines=13,
                )

                submit_btn = gr.Button(
                    "Generate Screening Report",
                    variant="primary",
                )

                gr.Markdown(
                    "**Tip:** The result changes according to the job description. "
                    "For best results, paste a complete job description with required skills."
                )

        with gr.Column(scale=1):
            output_box = gr.HTML(value=placeholder_html())

    submit_btn.click(
        fn=screen_resume,
        inputs=[pdf_input, job_desc_input],
        outputs=output_box,
    )


if __name__ == "__main__":
    demo.launch()


