import os
import sys
import logging
from flask import Flask, render_template, request, jsonify

# Add root directory to python path for importing src
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_path not in sys.path:
    sys.path.append(root_path)

from src.predict import predict_news_article, load_prediction_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configurable debug mode via environment variable (default: False for security)
FLASK_DEBUG: bool = os.environ.get("FLASK_DEBUG", "False").lower() in ("true", "1", "yes")

# Preload model on startup to fail fast if model is missing
try:
    logger.info("Initializing ML model for Flask app...")
    load_prediction_model()
    logger.info("Model loaded successfully on app startup.")
except Exception as e:
    logger.error(f"Model could not be preloaded on startup: {e}")
    logger.info("Please make sure you train the model first by running: python src/train.py")

def extract_text_from_file(file) -> str:
    """
    Extracts plain text content from .txt, .pdf, or .docx files.
    """
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    if ext == ".txt":
        try:
            return file.read().decode("utf-8")
        except UnicodeDecodeError:
            file.seek(0)
            return file.read().decode("latin-1")
            
    elif ext == ".pdf":
        import pdfplumber
        text_pages = []
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_pages.append(text)
        if not text_pages:
            raise ValueError("No extractable text found in this PDF file.")
        return "\n".join(text_pages)
        
    elif ext == ".docx":
        import docx
        doc = docx.Document(file)
        paragraphs = [p.text for p in doc.paragraphs]
        text = "\n".join(paragraphs)
        if not text.strip():
            raise ValueError("No extractable text found in this Word Document.")
        return text
        
    else:
        raise ValueError("Unsupported file extension. Only .txt, .pdf, and .docx files are allowed.")

@app.route("/extract-text", methods=["POST"])
def extract_text():
    """
    Endpoint to upload .txt, .pdf, or .docx files and extract text content.
    """
    try:
        if "file" not in request.files:
            logger.warning("Extract text request received without file part.")
            return jsonify({"error": "No file uploaded. Please select a file."}), 400
            
        file = request.files["file"]
        if file.filename == "":
            logger.warning("Extract text request received with empty filename.")
            return jsonify({"error": "No file selected."}), 400
            
        filename = file.filename
        ext = os.path.splitext(filename)[1].lower()
        if ext not in [".txt", ".pdf", ".docx"]:
            logger.warning(f"Rejecting unsupported file format upload: {filename}")
            return jsonify({"error": "Unsupported file format. Please upload a .txt, .pdf, or .docx file."}), 400
            
        logger.info(f"Extracting text from uploaded file: {filename}")
        extracted_text = extract_text_from_file(file)
        
        return jsonify({
            "status": "success",
            "filename": filename,
            "text": extracted_text,
            "char_count": len(extracted_text),
            "word_count": len(extracted_text.split())
        })
        
    except Exception as e:
        logger.error(f"Error during file text extraction: {e}", exc_info=True)
        return jsonify({"error": f"Failed to extract text: {str(e)}"}), 500

def extract_text_from_url(url: str) -> str:
    """
    Downloads the article URL and extracts the clean body text.
    Strips advertisements, menus, navigation header/footer frames using newspaper3k.
    """
    from newspaper import Article
    import requests
    
    if not url.startswith(("http://", "https://")):
        raise ValueError("Invalid URL scheme. Must start with http:// or https://")
        
    article = Article(url, keep_article_html=False)
    article.download()
    article.parse()
    
    text = article.text
    if not text or len(text.strip()) < 50:
        logger.info("Newspaper3k extraction yielded short text. Attempting BeautifulSoup fallback...")
        headers = {
            "User-Agent": "Mozilla/5.5 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(res.text, "html.parser")
        
        for block in soup(["script", "style", "nav", "header", "footer", "aside", "form", "iframe"]):
            block.decompose()
            
        paragraphs = [p.get_text().strip() for p in soup.find_all("p") if p.get_text().strip()]
        text = "\n\n".join(paragraphs)
        
    if not text or len(text.strip()) < 50:
        raise ValueError("Could not extract any meaningful article text content from the URL.")
        
    return text

@app.route("/extract-url", methods=["POST"])
def extract_url():
    """
    Endpoint to receive a URL parameter, fetch the web page, extract the clean article text,
    and return JSON with the text content.
    """
    try:
        data = request.get_json()
        if not data or "url" not in data:
            logger.warning("Extract URL request received without valid JSON body or 'url' key.")
            return jsonify({"error": "No URL provided."}), 400
            
        url = data["url"].strip()
        if not url:
            logger.warning("Extract URL request URL parameter is empty.")
            return jsonify({"error": "URL parameter cannot be empty."}), 400
            
        logger.info(f"Extracting article text from URL: {url}")
        extracted_text = extract_text_from_url(url)
        
        return jsonify({
            "status": "success",
            "url": url,
            "text": extracted_text,
            "char_count": len(extracted_text),
            "word_count": len(extracted_text.split())
        })
        
    except Exception as e:
        logger.error(f"Error during URL text extraction: {e}", exc_info=True)
        return jsonify({"error": f"Failed to extract article text from URL: {str(e)}"}), 500

@app.route("/")
def index():
    """
    Renders the main Veritas AI web dashboard.
    """
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """
    Asynchronous API endpoint to determine text credibility.
    Expects JSON payload with 'text' field.
    """
    try:
        data = request.get_json()
        if not data or "text" not in data:
            logger.warning("Predict request received without valid JSON body or 'text' key.")
            return jsonify({"error": "No input text provided."}), 400
            
        text = data["text"]
        if not isinstance(text, str):
            logger.warning("Predict request text parameter is not a string.")
            return jsonify({"error": "Input text must be a string."}), 400
            
        # Run prediction
        result = predict_news_article(text)
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Server prediction handler error: {e}", exc_info=True)
        return jsonify({"error": f"Internal prediction failure: {str(e)}"}), 500

@app.route("/predict-batch", methods=["POST"])
def predict_batch():
    """
    Endpoint to upload a CSV of news articles, run predictions on each row,
    and return JSON containing predictions, statistics, and individual confidence levels.
    """
    try:
        if "file" not in request.files:
            logger.warning("Predict batch request received without file part.")
            return jsonify({"error": "No file uploaded. Please select a CSV file."}), 400
            
        file = request.files["file"]
        if file.filename == "":
            logger.warning("Predict batch request received with empty filename.")
            return jsonify({"error": "No file selected."}), 400
            
        filename = file.filename
        ext = os.path.splitext(filename)[1].lower()
        if ext != ".csv":
            logger.warning(f"Rejecting non-CSV file upload: {filename}")
            return jsonify({"error": "Unsupported file format. Please upload a .csv file."}), 400
            
        logger.info(f"Processing batch CSV prediction for file: {filename}")
        
        import pandas as pd
        try:
            df = pd.read_csv(file)
        except Exception as e:
            logger.error(f"Error reading uploaded CSV file: {e}")
            return jsonify({"error": f"Failed to read CSV file: {str(e)}"}), 400
            
        if "news" not in df.columns:
            logger.warning("Uploaded CSV does not contain a 'news' column.")
            return jsonify({"error": "Invalid CSV structure. The CSV must contain a header named 'news'."}), 400
            
        from src.preprocessing import clean_text
        from src.predict import load_prediction_model
        
        pipeline = load_prediction_model()
        
        articles = df["news"].fillna("").astype(str).tolist()
        results = []
        real_count = 0
        fake_count = 0
        total_confidence = 0.0
        
        cleaned_articles = [clean_text(art) for art in articles]
        cleaned_articles = [c if c.strip() else "empty article" for c in cleaned_articles]
        
        pred_labels = pipeline.predict(cleaned_articles)
        pred_probas = pipeline.predict_proba(cleaned_articles)
        
        for i, label in enumerate(pred_labels):
            confidence = float(pred_probas[i][label])
            label_name = "REAL" if label == 1 else "FAKE"
            
            if label_name == "REAL":
                real_count += 1
            else:
                fake_count += 1
            total_confidence += confidence
            
            orig_text = articles[i]
            preview = orig_text[:200] + ("..." if len(orig_text) > 200 else "")
            
            results.append({
                "original_text": orig_text,
                "preview": preview,
                "prediction": label_name,
                "confidence": confidence
            })
            
        total_articles = len(results)
        avg_confidence = total_confidence / total_articles if total_articles > 0 else 0.0
        
        return jsonify({
            "status": "success",
            "results": results,
            "stats": {
                "total": total_articles,
                "real_count": real_count,
                "fake_count": fake_count,
                "avg_confidence": avg_confidence
            }
        })
        
    except Exception as e:
        logger.error(f"Error in predict_batch route handler: {e}", exc_info=True)
        return jsonify({"error": f"Batch prediction failed: {str(e)}"}), 500

HISTORY_FILE = os.path.join(root_path, "data", "history.json")

def load_history_data():
    """Reads prediction history list from data/history.json safely."""
    try:
        if os.path.exists(HISTORY_FILE):
            import json
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        return []
    except Exception as e:
        logger.error(f"Error loading history from file: {e}")
        return []

def save_history_data(history):
    """Writes prediction history list to data/history.json safely."""
    try:
        import json
        os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=4)
        return True
    except Exception as e:
        logger.error(f"Error saving history to file: {e}")
        return False

@app.route("/api/history", methods=["GET"])
def get_history():
    """Endpoint to fetch raw prediction history items."""
    try:
        history = load_history_data()
        return jsonify(history)
    except Exception as e:
        logger.error(f"Error in GET /api/history: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/history", methods=["POST"])
def add_history():
    """Endpoint to record a prediction item to history."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No history data provided."}), 400
            
        # Verify required keys
        required_keys = ["dateTime", "prediction", "confidence", "snippet", "fullSnippet"]
        for key in required_keys:
            if key not in data:
                return jsonify({"error": f"Missing required parameter: {key}"}), 400
                
        history = load_history_data()
        history.insert(0, data)
        # Cap history at 50 records
        if len(history) > 50:
            history = history[:50]
            
        if save_history_data(history):
            return jsonify({"status": "success", "data": data})
        else:
            return jsonify({"error": "Failed to save history to file."}), 500
    except Exception as e:
        logger.error(f"Error in POST /api/history: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/history/clear", methods=["POST"])
def clear_history():
    """Endpoint to clear all stored history records."""
    try:
        if save_history_data([]):
            return jsonify({"status": "success"})
        else:
            return jsonify({"error": "Failed to clear history file."}), 500
    except Exception as e:
        logger.error(f"Error in POST /api/history/clear: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/history/analytics", methods=["GET"])
def get_analytics():
    """Endpoint to aggregate daily prediction counts for the trend line chart."""
    try:
        history = load_history_data()
        trend_map = {}
        
        # We process oldest to newest for linear order or alphabetical sorting
        # Daily format: MM/DD based on dateTime string "YYYY-MM-DD HH:MM:SS"
        for item in reversed(history):
            date_str = item.get("dateTime", "")
            if date_str:
                day_part = date_str.split(" ")[0] # YYYY-MM-DD
                parts = day_part.split("-")
                if len(parts) >= 3:
                    day_label = f"{parts[1]}/{parts[2]}" # MM/DD
                    trend_map[day_label] = trend_map.get(day_label, 0) + 1
                    
        return jsonify(trend_map)
    except Exception as e:
        logger.error(f"Error in GET /api/history/analytics: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    logger.info(f"Starting server (Debug Mode: {FLASK_DEBUG})...")
    app.run(debug=FLASK_DEBUG, host="127.0.0.1", port=5000)
