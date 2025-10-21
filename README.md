# AI-Powered Plagiarism Detection System

A **web-based plagiarism detection tool** built with **Python Flask** that checks text and documents for plagiarism both **locally** and **online** using AI-powered semantic similarity.

---

## 📝 Features
- Upload `.txt`, `.pdf`, or `.docx` files or paste text directly.
- AI-powered semantic comparison using **Sentence-Transformers**.
- Checks against:
  - Previously uploaded local files.
  - Online sources via web search.
- Shows **plagiarism percentage** and highlights matching sentences.
- Optimized for large documents using **caching** and **parallel processing**.

---

## 🛠️ Technologies Used
- Python 3.x
- Flask (Web framework)
- PyMuPDF & python-docx (Text extraction)
- BeautifulSoup & Requests (Web scraping)
- Sentence-Transformers, PyTorch, NumPy (AI similarity calculations)
- HTML/CSS & Jinja2 templates (Frontend)
- ThreadPoolExecutor (Parallel processing)

---

## 💻 Installation & Setup
1. Clone the repository:
```bash
git clone https://github.com/yourusername/plagiarism-detector.git
cd plagiarism-detector
