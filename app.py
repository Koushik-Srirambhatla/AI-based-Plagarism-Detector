import os
import re
import requests
from flask import Flask, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
import fitz  # PyMuPDF
import docx
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from sentence_transformers import SentenceTransformer, util
import numpy as np
import torch
from functools import lru_cache
import hashlib

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'txt', 'pdf', 'docx'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model once and reuse
model = SentenceTransformer('all-MiniLM-L6-v2')

# Cache for embeddings and extracted texts
text_cache = {}
embedding_cache = {}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@lru_cache(maxsize=128)
def extract_text_cached(filepath):
    """Cache extracted text to avoid re-processing same files"""
    return extract_text_uncached(filepath)

def extract_text_uncached(filepath):
    ext = filepath.rsplit('.', 1)[1].lower()
    if ext == 'pdf':
        text = ""
        with fitz.open(filepath) as doc:
            for page in doc:
                text += page.get_text()
        return text
    elif ext == 'docx':
        doc = docx.Document(filepath),
        return '\n'.join([para.text for para in doc.paragraphs])
    elif ext == 'txt':
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

def split_sentences(text):
    # More efficient sentence splitting
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]  # Filter very short sentences

def get_text_hash(text):
    """Generate hash for caching purposes"""
    return hashlib.md5(text.encode()).hexdigest()

def get_embeddings_cached(sentences):
    """Cache embeddings to avoid recomputing for same text"""
    text_hash = get_text_hash(' '.join(sentences))
    
    if text_hash in embedding_cache:
        return embedding_cache[text_hash]
    
    embeddings = model.encode(sentences, convert_to_tensor=True, batch_size=32)
    embedding_cache[text_hash] = embeddings
    return embeddings

def compare_texts_optimized(text1, text2, threshold=0.6):
    sents1 = split_sentences(text1)
    sents2 = split_sentences(text2)
    
    if not sents1 or not sents2:
        return []
    
    # Limit comparison for very large texts
    if len(sents1) > 100:
        sents1 = sents1[:100]
    if len(sents2) > 100:
        sents2 = sents2[:100]
    
    embeddings1 = get_embeddings_cached(sents1)
    embeddings2 = get_embeddings_cached(sents2)

    # Vectorized similarity computation
    similarity_matrix = util.cos_sim(embeddings1, embeddings2)
    
    results = []
    for i, scores in enumerate(similarity_matrix):
        max_score = torch.max(scores)
        if max_score >= threshold:
            results.append((sents1[i], round(float(max_score) * 100, 2)))
    
    return results

def search_google_snippet(query):
    # Limit query length to improve API response time
    if len(query) > 100:
        query = query[:100]
        
    params = {
        "q": query,
        "api_key": "a005a71eaa7bfa565e4f97e3c28ff6a060dbdee62c78380987017a6000b2e426",  
        "engine": "google",
        "num": "2"  # Reduced from 3 to 2 for faster processing
    }
    try:
        response = requests.get("https://serpapi.com/search", params=params, timeout=3)
        data = response.json()
        urls = [res['link'] for res in data.get("organic_results", [])[:2]]
        return urls
    except:
        return []

def extract_text_from_url(url):
    try:
        r = requests.get(url, timeout=3, headers={'User-Agent': 'Mozilla/5.0'})
        soup = BeautifulSoup(r.text, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
            
        # Get text from paragraphs, limit length
        text = ' '.join([p.get_text() for p in soup.find_all('p')])[:1000]
        return text
    except:
        return ""

def online_check_optimized(input_text, threshold=0.6):
    sents = split_sentences(input_text)
    
    # Limit number of sentences for online checking
    if len(sents) > 20:
        # Check only first 20 sentences for speed
        sents = sents[:20]
    
    results = []

    def process_sentence_batch(sentence_batch):
        batch_results = []
        for sent in sentence_batch:
            urls = search_google_snippet(sent)
            for url in urls:
                web_text = extract_text_from_url(url)
                if not web_text:
                    continue
                comparison = compare_texts_optimized(sent, web_text, threshold)
                for line, score in comparison:
                    snippet = web_text[:200]  # Reduced snippet length
                    batch_results.append((line, score, url, snippet))
        return batch_results

    # Process sentences in smaller batches
    batch_size = 3
    sentence_batches = [sents[i:i+batch_size] for i in range(0, len(sents), batch_size)]
    
    with ThreadPoolExecutor(max_workers=2) as executor:  # Reduced workers
        future_to_batch = {executor.submit(process_sentence_batch, batch): batch for batch in sentence_batches}
        
        for future in as_completed(future_to_batch):
            try:
                batch_results = future.result(timeout=10)
                results.extend(batch_results)
            except Exception as exc:
                print(f'Batch processing generated an exception: {exc}')
    
    return results

def compare_with_local_files_optimized(input_text, current_filepath):
    """Optimized local file comparison"""
    plagiarized_sentences = []
    
    for f in os.listdir(UPLOAD_FOLDER):
        other_path = os.path.join(app.config['UPLOAD_FOLDER'], f)
        if other_path != current_filepath and os.path.isfile(other_path):
            try:
                other_text = extract_text_cached(other_path)
                if other_text:  # Only compare if text was extracted successfully
                    results = compare_texts_optimized(input_text, other_text)
                    plagiarized_sentences.extend([(s, sc, f"Local File: {f}", "") for s, sc in results])
            except Exception as e:
                print(f"Error processing {f}: {e}")
                continue
    
    return plagiarized_sentences

# --- Handle file uploads ---
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            input_text = extract_text_cached(filepath)
            if not input_text:
                return render_template('index.html', error="Could not extract text from file")
            
            # Optimized local comparison
            plagiarized_sentences = compare_with_local_files_optimized(input_text, filepath)

            # Optimized online check
            online_results = online_check_optimized(input_text)
            plagiarized_sentences.extend(online_results)

            total_sentences = len(split_sentences(input_text))
            plagiarized_count = len(set([s for s, *_ in plagiarized_sentences]))
            plagiarism_percent = round((plagiarized_count / total_sentences) * 100, 2) if total_sentences > 0 else 0

            return render_template('result.html', 
                                 results=plagiarized_sentences, 
                                 filename=filename,
                                 plagiarism_percent=plagiarism_percent)
    return render_template('index.html')

# --- Handle text entered into textbox ---
@app.route('/upload_text', methods=['POST'])
def upload_text():
    user_text = request.form.get('userText')
    if user_text:
        filename = "user_input.txt"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(user_text)

        input_text = user_text  # Use directly instead of re-reading
        
        # Optimized local comparison
        plagiarized_sentences = compare_with_local_files_optimized(input_text, filepath)

        # Optimized online check
        online_results = online_check_optimized(input_text)
        plagiarized_sentences.extend(online_results)

        total_sentences = len(split_sentences(input_text))
        plagiarized_count = len(set([s for s, *_ in plagiarized_sentences]))
        plagiarism_percent = round((plagiarized_count / total_sentences) * 100, 2) if total_sentences > 0 else 0
        
        return render_template('result.html', 
                             results=plagiarized_sentences, 
                             filename=filename, 
                             plagiarism_percent=plagiarism_percent)
    
    return redirect('/')

if __name__ == '__main__':
    app.run(debug=True)