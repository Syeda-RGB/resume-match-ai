# 🤖 ResumeMatch AI
### GenAI Resume Screening Assistant using LangChain and RAG

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.3-green)
![Gradio](https://img.shields.io/badge/Gradio-4.x-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)
![Free to Run](https://img.shields.io/badge/API-100%25%20Free-brightgreen)

---

## 📌 Overview

**ResumeMatch AI** is a beginner-friendly, completely free AI-powered resume screening assistant.  
It uses **Retrieval-Augmented Generation (RAG)** to intelligently compare a candidate's resume against a job description and produces a structured HR-style screening report — all running **locally on your machine** with no paid API keys required.

---

## ✨ Features

| Feature | Details |
|---|---|
| 📎 Upload Resume PDF | Drag & drop or browse to upload any PDF resume |
| 📝 Paste Job Description | Paste the full job posting text |
| 🔍 RAG-based Retrieval | Most relevant resume sections are fetched with FAISS |
| 🤖 Local LLM | google/flan-t5-base generates the screening report |
| 📋 Structured Report | 9-section HR-style output |
| 🌐 Gradio UI | Clean, responsive web interface |
| 💸 100% Free | No OpenAI / Gemini / paid API keys needed |
| 🔒 Private | Everything runs locally — your resume stays on your machine |

---

## 🧠 Tech Stack

| Component | Library / Tool |
|---|---|
| Language | Python 3.10+ |
| UI Framework | Gradio |
| LLM Orchestration | LangChain + LangChain-Community |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Local LLM | google/flan-t5-base (via HuggingFace Transformers) |
| Vector Database | FAISS (CPU) |
| PDF Extraction | pypdf |
| Model Backend | PyTorch (CPU) |

---

## 🔄 How RAG (Retrieval-Augmented Generation) Works

```
Resume PDF
    │
    ▼
[1] Extract Text  (pypdf)
    │
    ▼
[2] Clean & Split into Chunks  (LangChain RecursiveCharacterTextSplitter)
    │
    ▼
[3] Embed Chunks  (all-MiniLM-L6-v2  →  384-dim vectors)
    │
    ▼
[4] Store in FAISS Vector DB
    │
    │         Job Description (query)
    │               │
    ▼               ▼
[5] Similarity Search  (FAISS retrieves top-5 relevant chunks)
    │
    ▼
[6] Build Prompt  (Job Description + Retrieved Resume Context)
    │
    ▼
[7] Flan-T5-Base generates the Screening Report
    │
    ▼
[8] Display in Gradio UI
```

---

## 🤖 Models Used

### 1. Embedding Model — `sentence-transformers/all-MiniLM-L6-v2`
- **Size:** ~90 MB
- **Purpose:** Convert resume text chunks into dense numerical vectors
- **Why:** Fast, lightweight, and highly accurate for semantic search tasks

### 2. Language Model — `google/flan-t5-base`
- **Size:** ~250 MB
- **Purpose:** Generate a structured screening report given the resume context and job description
- **Why:** Small, instruction-tuned model that works well for structured text generation without a GPU

> **Total model storage: ~340 MB** — well within the 10 GB limit

---

## 📋 Screening Report Output

The AI generates a 9-section report:

1. **Candidate Match Score** — Score out of 100
2. **Matched Skills** — Skills in the resume that match the job description
3. **Missing Skills** — Skills required by the job but not found in the resume
4. **Resume Strengths** — Strong points of the candidate
5. **Resume Weaknesses** — Areas needing improvement
6. **ATS Keywords to Add** — Keywords to improve ATS (Applicant Tracking System) ranking
7. **Resume Improvement Suggestions** — Actionable tips for the candidate
8. **Final HR-style Recommendation** — Shortlist / Consider / Reject guidance
9. **Ethical Note** — Reminder that final decisions must be made by humans

---

## 🗂️ Project Structure

```
resume-match-ai/
│
├── app.py                         ← Main application (all logic + Gradio UI)
├── requirements.txt               ← Python dependencies
├── README.md                      ← This file
├── .gitignore                     ← Files to exclude from Git
│
├── sample_data/
│   └── sample_job_description.txt ← Example job description for testing
│
└── screenshots/
    └── add_screenshot_here.txt    ← Add UI screenshots here
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python **3.10 or newer**
- pip
- ~500 MB free disk space (for models, cached automatically on first run)

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/resume-match-ai.git
cd resume-match-ai
```

### Step 2 — Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ **Note:** The first run will automatically download the embedding model (~90 MB) and Flan-T5-Base (~250 MB) from Hugging Face Hub. Make sure you have an internet connection for the first run.

---

## ▶️ How to Run Locally

```bash
python app.py
```

Then open your browser and go to:

```
http://localhost:7860
```

### Using the app:
1. Upload your **Resume PDF** using the file uploader on the left
2. Paste the **Job Description** text into the text box
3. Click **🚀 Generate Screening Report**
4. Wait ~30–60 seconds for the report to appear on the right

---

## 🚀 Deploy to Hugging Face Spaces (Free Hosting)

Hugging Face Spaces lets you host Gradio apps for **free**.

### Step-by-step deployment:

**Step 1** — Go to [https://huggingface.co/spaces](https://huggingface.co/spaces) and log in (or create a free account)

**Step 2** — Click **"Create new Space"**

**Step 3** — Fill in the form:
- Name: `resume-match-ai`
- License: `MIT`
- SDK: **Gradio**
- Hardware: `CPU Basic` (free tier)
- Visibility: `Public` or `Private`

**Step 4** — Upload files:
- `app.py`
- `requirements.txt`

Or use Git to push:
```bash
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/resume-match-ai
git push space main
```

**Step 5** — Wait for the build to complete (~3–5 minutes)

**Step 6** — Click on the **"App"** tab to open your live deployed app 🎉

> ⚠️ Note: Flan-T5-Base models will be downloaded during the first Space build. Subsequent requests will use the cache.

---

## 🔧 Configuration Options

You can tweak these variables in `app.py`:

| Variable | Default | Description |
|---|---|---|
| `chunk_size` | 500 | Characters per text chunk |
| `chunk_overlap` | 100 | Overlap between chunks |
| `k` (top-k retrieval) | 5 | Number of chunks retrieved from FAISS |
| `max_new_tokens` | 512 | Max tokens the LLM generates |
| `temperature` | 0.3 | LLM randomness (0 = deterministic) |

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| PDF returns empty text | PDF may be scanned (image-based). Try a text-based PDF |
| Very slow on first run | Models are downloading — wait ~2 min |
| Out of memory | Reduce `max_new_tokens` or use a smaller batch size |
| Port 7860 in use | Change `server_port` in `demo.launch()` to e.g. `7861` |

---

## ⚖️ Ethical Note

> **"This tool is only an assistant. Final hiring decisions should be made by humans."**

ResumeMatch AI is designed to **assist** HR professionals and recruiters — not replace them. AI models can have biases and limitations. Always review AI-generated screening reports critically and ensure fair, human-led hiring practices.

---

## 🚀 Future Improvements

- [ ] Support for DOCX resume format
- [ ] Batch screening of multiple resumes
- [ ] Export report as PDF
- [ ] Side-by-side resume vs. job description view
- [ ] Use a larger LLM (e.g. Mistral-7B) on GPU for better reports
- [ ] Add a candidate ranking leaderboard for multiple resumes
- [ ] Multi-language support
- [ ] Interview question generator based on gaps

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- [LangChain](https://langchain.com/) — LLM orchestration framework
- [Hugging Face](https://huggingface.co/) — Model hosting & Transformers library
- [FAISS](https://github.com/facebookresearch/faiss) — Vector similarity search
- [Gradio](https://gradio.app/) — UI framework
- [sentence-transformers](https://www.sbert.net/) — Embedding models
- [Google Flan-T5](https://huggingface.co/google/flan-t5-base) — Open-source instruction-tuned LLM

---

*Built with ❤️ for the AI/ML community. Happy screening!*
