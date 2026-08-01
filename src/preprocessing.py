import re
import string
import logging
from typing import Set
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize NLTK components
_nltk_downloaded: bool = False

def download_nltk_resources() -> None:
    """
    Downloads required NLTK corpus files silently on module import or call.
    """
    global _nltk_downloaded
    if not _nltk_downloaded:
        try:
            logger.info("Checking and downloading NLTK dependencies...")
            nltk.download("stopwords", quiet=True)
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            _nltk_downloaded = True
            logger.info("NLTK dependencies verified.")
        except Exception as e:
            logger.error(f"NLTK download failed: {e}")

# Precompile regex patterns for optimized execution speed
# Targets: "WASHINGTON (Reuters) - ", "Reuters - ", "LONDON (Reuters) -" etc.
REUTERS_DATELINE_PATTERN: re.Pattern = re.compile(
    r"^\s*(?:[A-Z\s\d,]+)?\s*\((?:Reuters|REUTERS|reuters)\)\s*[-—–]\s*",
    re.IGNORECASE
)
URL_PATTERN: re.Pattern = re.compile(r"https?://\S+|www\.\S+")
HTML_PATTERN: re.Pattern = re.compile(r"<.*?>")
DIGIT_PATTERN: re.Pattern = re.compile(r"\d+")
PUNCT_TRANSLATOR: dict = str.maketrans("", "", string.punctuation)

# Ensure resources are downloaded
download_nltk_resources()

# Load stop words set
try:
    STOP_WORDS: Set[str] = set(stopwords.words("english"))
except Exception:
    download_nltk_resources()
    STOP_WORDS = set(stopwords.words("english"))

LEMMATIZER: WordNetLemmatizer = WordNetLemmatizer()

def clean_text(text: str, lemmatize: bool = True) -> str:
    """
    Cleans raw news article text using standardized NLP procedures.
    
    Processing steps:
    1. Removes publisher datelines (e.g. 'WASHINGTON (Reuters) - ')
    2. Lowercases the content
    3. Strips HTML tags and URL links
    4. Filters out digits
    5. Strips punctuation marks
    6. Tokenizes and filters English stop words
    7. Applies word lemmatization
    
    Args:
        text: The raw input string of news text.
        lemmatize: If True, reduces words to their lemma.
        
    Returns:
        The cleaned, space-separated string of tokens.
    """
    if not isinstance(text, str) or text.strip() == "":
        return ""
    
    # 1. Strip publisher attributions (specific to this dataset to prevent source bias)
    text = REUTERS_DATELINE_PATTERN.sub("", text)
    
    # 2. Lowercase text
    text = text.lower()
    
    # 3. Remove HTML elements and URL hyperlinks
    text = HTML_PATTERN.sub("", text)
    text = URL_PATTERN.sub("", text)
    
    # 4. Remove numerical values
    text = DIGIT_PATTERN.sub("", text)
    
    # 5. Remove punctuation symbols
    text = text.translate(PUNCT_TRANSLATOR)
    
    # 6. Tokenize by whitespace
    tokens = text.split()
    
    # 7. Stop words removal and optional Lemmatization
    cleaned_tokens = []
    for token in tokens:
        if token not in STOP_WORDS:
            if lemmatize:
                cleaned_tokens.append(LEMMATIZER.lemmatize(token))
            else:
                cleaned_tokens.append(token)
                
    return " ".join(cleaned_tokens)

if __name__ == "__main__":
    # Diagnostic test run
    sample_text = (
        "WASHINGTON (Reuters) - Donald Trump won the election today! "
        "Check out https://reuters.com/live-coverage for full updates."
    )
    print("Original Text:\n", sample_text)
    print("\nCleaned Text:\n", clean_text(sample_text))
