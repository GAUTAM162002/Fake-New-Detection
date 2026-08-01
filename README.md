# Veritas AI - Fake News Detector

Veritas AI is an end-to-end Machine Learning pipeline and web application designed to evaluate the credibility of news articles. Using a customized natural language processing (NLP) pipeline (TF-IDF vectorizer and a Logistic Regression classifier), it achieves **99.3% accuracy** on the raw dataset (~45,000 articles).

The project features a premium glassmorphic web dashboard that computes text statistics and displays credibility confidence meters in real-time.

---

## Folder Structure

```
Fake-New-Detection/
├── README.md                  # Project documentation (this file)
├── main.py                    # Root entry point script (checks model & launches web app)
├── requirements.txt           # Declared dependencies
├── app/                       # Flask web application
│   ├── app.py                 # Backend Flask server
│   ├── templates/
│   │   └── index.html         # Premium HTML UI layout
│   └── static/
│       ├── css/style.css      # Premium dark theme styling
│       └── js/main.js         # Frontend controller & UI dynamics
├── data/                      # Dataset folder
│   ├── raw/
│   │   ├── Fake.csv           # Raw fake news dataset
│   │   └── True.csv           # Raw true news dataset
│   └── processed/
│       └── processed_sample.csv # Cleaned dataset sample output
├── models/
│   └── fake_news_pipeline.joblib # Serialized TF-IDF + Logistic Regression pipeline
├── src/                       # Source modules
│   ├── preprocessing.py       # Text cleaning, stopword filtering, & lemmatization
│   ├── eda.py                 # Exploratory Data Analysis & descriptive stats
│   ├── train.py               # Model training, evaluation, & serialization
│   └── predict.py             # Inference pipeline & text stats calculator
└── tests/
    └── test_pipeline.py       # Preprocessing & inference unit tests
```

---

## Installation & Setup

1. **Activate Virtual Environment** (or create one if missing):
   ```bash
   # Windows
   venv\Scripts\activate
   
   # Linux/macOS
   source venv/bin/activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **NLTK Resources**:
   Required NLTK resources (`stopwords`, `wordnet`, and `omw-1.4`) will be downloaded automatically when running any script or starting the web server.

---

## Running the Project

### 1. Unified Launch (Root Entry Point)
To verify the model status and launch the web server in a single command, execute the root `main.py`:
```bash
python main.py
```
*If the trained model pipeline (`models/fake_news_pipeline.joblib`) is missing, this script will trigger the ML training pipeline automatically before starting the Flask server.*

### 2. Manual Model Training & EDA
To view descriptive statistics of the datasets:
```bash
python src/eda.py
```

To manually train and evaluate the machine learning model:
```bash
python src/train.py
```
This prints the model accuracy, precision/recall metrics, and the top 15 words predicting FAKE vs. REAL news before saving the pipeline file.

---

## Running Tests
To run the automated test suite verifying NLP text cleaning and predicting functionality:
```bash
python -m unittest tests/test_pipeline.py
```

---

## Model & ML Details

- **Preprocessing**: Lowercasing, HTML tags stripping, URL removal, digits removal, punctuation stripping, stopwords filtering, and word lemmatization using NLTK WordNet.
- **Vectorization**: TF-IDF Vectorizer with unigrams & bigrams (`ngram_range=(1, 2)`) and a max vocabulary size of `10,000` features.
- **Classification**: Logistic Regression (`C=5.0`) which separates authentic articles from misinformation by checking for institutional vocabulary indicators.
  - **Real News Indicators**: high occurrence of news agency datelines like "reuters", formal speech verbs like "said", "say", and day names.
  - **Fake News Indicators**: presence of online slang ("via", "video"), image references ("featured image", "getty image"), and high-density emotional adjectives.
