import os
import sys
import logging
import string
from typing import Dict, Any

import joblib
from sklearn.pipeline import Pipeline
import langdetect
from deep_translator import GoogleTranslator

from src.preprocessing import clean_text

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

MODEL_PATH: str = os.path.join("models", "fake_news_pipeline.joblib")
_cached_pipeline: Pipeline = None

def load_prediction_model() -> Pipeline:
    """
    Loads and caches the trained scikit-learn model pipeline from disk.
    
    Returns:
        The loaded Pipeline containing the TF-IDF Vectorizer and classifier.
    """
    global _cached_pipeline
    if _cached_pipeline is not None:
        return _cached_pipeline
        
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Trained model not found at {MODEL_PATH}")
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Please run the training script first."
        )
        
    try:
        logger.info(f"Loading pipeline from {MODEL_PATH}...")
        _cached_pipeline = joblib.load(MODEL_PATH)
        logger.info("Pipeline loaded successfully.")
        return _cached_pipeline
    except Exception as e:
        logger.error(f"Failed to load model file: {e}")
        raise RuntimeError(f"Error loading model: {e}")

def detect_language(text: str) -> str:
    """
    Detects if the input text is in Hindi (Devanagari), Hinglish, or English.
    """
    if not text or not isinstance(text, str) or not text.strip():
        return 'English'
        
    # 1. Check Devanagari script (Unicode range 0900 to 097F)
    if any('\u0900' <= char <= '\u097f' for char in text):
        return 'Hindi'
        
    # 2. Check Latin script (Hinglish vs English)
    words = set(text.lower().translate(str.maketrans("", "", string.punctuation)).split())
    
    hinglish_indicators = {
        'hai', 'he', 'se', 'ko', 'ka', 'ki', 'ke', 'aur', 'bhi', 'ne', 'ya', 'ye', 
        'yahan', 'wahan', 'tha', 'thi', 'the', 'kya', 'kyun', 'aaj', 'kal', 'par', 
        'toh', 'hi', 'ho', 'hote', 'hota', 'kar', 'karna', 'kiya', 'main', 'hum', 
        'tum', 'aap', 'mera', 'apna', 'apne', 'baare', 'me', 'ki'
    }
    
    try:
        detected = langdetect.detect(text)
    except Exception:
        detected = 'unknown'
        
    if detected == 'en':
        intersect = words.intersection(hinglish_indicators)
        if len(intersect) >= 3:
            return 'Hinglish'
        return 'English'
    elif detected == 'hi':
        return 'Hindi'
    else:
        intersect = words.intersection(hinglish_indicators)
        if len(intersect) >= 1:
            return 'Hinglish'
        return 'English'

def translate_text(text: str) -> str:
    """Translates Hindi or Hinglish text to English using GoogleTranslator."""
    return GoogleTranslator(source='auto', target='en').translate(text)

def predict_news_article(text: str) -> Dict[str, Any]:
    """
    Detects input language, translates non-English text, and performs inference on English output.
    
    Args:
        text: The raw input news text to analyze.
        
    Returns:
        A dictionary containing prediction class, confidence probability,
        document statistics, and status validations.
    """
    if not text or not isinstance(text, str) or text.strip() == "":
        return {
            "prediction": "Unknown",
            "is_real": False,
            "confidence": 0.0,
            "word_count": 0,
            "char_count": 0,
            "read_time_seconds": 0,
            "is_reliable": False,
            "warning": "No text content provided.",
            "original_text": text,
            "detected_language": "English",
            "translated_text": None
        }
        
    detected_lang = "English"
    try:
        detected_lang = detect_language(text)
    except Exception as e:
        logger.error(f"Language detection error: {e}")
        
    translated_text = None
    warning_message = None
    working_text = text
    
    if detected_lang in ("Hindi", "Hinglish"):
        try:
            logger.info(f"Detected {detected_lang} input. Performing translation to English...")
            translated_text = translate_text(text)
            if translated_text:
                working_text = translated_text
                logger.info("Translation completed successfully.")
            else:
                warning_message = "Translation returned empty content."
                logger.warning(warning_message)
        except Exception as e:
            warning_message = f"Translation failed: {str(e)}"
            logger.error(warning_message)
            working_text = text

    words = text.split()
    word_count = len(words)
    char_count = len(text)
    read_time_seconds = max(1, int(word_count / 3.3))
    
    working_words = working_text.split()
    working_word_count = len(working_words)
    
    if working_word_count < 15:
        logger.warning(f"Rejected short input text ({working_word_count} words).")
        return {
            "prediction": "Too Short",
            "is_real": False,
            "confidence": 0.0,
            "word_count": word_count,
            "char_count": char_count,
            "read_time_seconds": read_time_seconds,
            "is_reliable": False,
            "warning": warning_message or "The text is too short. Please provide at least 15 words for a reliable analysis.",
            "original_text": text,
            "detected_language": detected_lang,
            "translated_text": translated_text
        }
        
    try:
        pipeline = load_prediction_model()
        cleaned_text = clean_text(working_text)
        
        if not cleaned_text.strip():
            logger.warning("Text contains only stopwords or invalid characters.")
            return {
                "prediction": "Insufficient Content",
                "is_real": False,
                "confidence": 0.0,
                "word_count": word_count,
                "char_count": char_count,
                "read_time_seconds": read_time_seconds,
                "is_reliable": False,
                "warning": "The text does not contain enough informative words to evaluate.",
                "original_text": text,
                "detected_language": detected_lang,
                "translated_text": translated_text
            }
            
        pred_label = int(pipeline.predict([cleaned_text])[0])
        pred_proba = pipeline.predict_proba([cleaned_text])[0]
        
        confidence = float(pred_proba[pred_label])
        label_name = "Real" if pred_label == 1 else "Fake"
        
        logger.info(f"Prediction: {label_name} | Confidence: {confidence:.2%}")
        
        return {
            "prediction": label_name,
            "is_real": pred_label == 1,
            "confidence": confidence,
            "word_count": word_count,
            "char_count": char_count,
            "read_time_seconds": read_time_seconds,
            "is_reliable": True,
            "warning": warning_message,
            "original_text": text,
            "detected_language": detected_lang,
            "translated_text": translated_text
        }
        
    except Exception as e:
        logger.error(f"Inference pipeline execution error: {e}", exc_info=True)
        raise
        
if __name__ == "__main__":
    try:
        sample_real = (
            "WASHINGTON (Reuters) - The United States Senate has approved the federal budget "
            "bill to avoid a government shutdown, showing bipartisan cooperation in Congress."
        )
        print("Test Prediction:")
        print(predict_news_article(sample_real))
    except Exception as e:
        print(f"Error during test run: {e}")
