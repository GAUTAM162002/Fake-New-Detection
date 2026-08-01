import os
import sys
import time
import json
import logging
from datetime import datetime
from typing import Dict, Any, Tuple

import pandas as pd
import numpy as np
import joblib

# Add root directory to python path for importing src
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_path not in sys.path:
    sys.path.append(root_path)

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_fscore_support
)
from src.preprocessing import clean_text

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

def load_and_preprocess_data(fake_path: str, true_path: str) -> pd.DataFrame:
    """
    Loads raw CSV files, drops duplicate rows to prevent leakage,
    assigns labels, and preprocesses the text.
    """
    logger.info("Loading raw datasets...")
    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        raise FileNotFoundError("Raw data files not found in data/raw/")
        
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    
    # 1. Deduplication (Data quality improvement)
    logger.info("Deduplicating datasets to prevent data leakage...")
    fake_initial = len(fake_df)
    true_initial = len(true_df)
    
    fake_df.drop_duplicates(subset=["text"], inplace=True)
    true_df.drop_duplicates(subset=["text"], inplace=True)
    
    logger.info(f"Dropped {fake_initial - len(fake_df)} duplicates from Fake news (remaining: {len(fake_df)})")
    logger.info(f"Dropped {true_initial - len(true_df)} duplicates from True news (remaining: {len(true_df)})")
    
    # Labeling (0 = Fake, 1 = Real)
    fake_df["label"] = 0
    true_df["label"] = 1
    
    # Combine
    df = pd.concat([fake_df, true_df], ignore_index=True)
    df["text"] = df["text"].fillna("")
    df["title"] = df["title"].fillna("")
    
    # 2. Text Preprocessing
    logger.info("Preprocessing text corpus (cleaning, stopword filtering, lemmatization)...")
    logger.info("This can take around 1 minute depending on CPU cores...")
    
    clean_start = time.time()
    # List comprehension for fast preprocessing
    df["clean_text"] = [clean_text(t) for t in df["text"]]
    logger.info(f"Preprocessing completed in {time.time() - clean_start:.2f} seconds.")
    
    # Fallback: If text cleaning resulted in empty string, use cleaned title
    empty_mask = df["clean_text"].str.strip() == ""
    if empty_mask.any():
        logger.info(f"Filling {empty_mask.sum()} empty cleaned articles using their cleaned titles...")
        df.loc[empty_mask, "clean_text"] = [clean_text(title) for title in df.loc[empty_mask, "title"]]
        
    # Save a small subset of processed data for verification/reference
    processed_dir = "data/processed"
    os.makedirs(processed_dir, exist_ok=True)
    df[["title", "clean_text", "label"]].head(100).to_csv(
        os.path.join(processed_dir, "processed_sample.csv"), index=False
    )
    
    return df

def perform_cross_validation(pipeline: Pipeline, X: pd.Series, y: pd.Series) -> Tuple[float, float]:
    """
    Executes Stratified 5-Fold Cross-Validation to verify generalization capability.
    """
    logger.info("Running Stratified 5-Fold Cross-Validation on training split...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    logger.info(f"Cross-Validation Accuracy: {scores.mean() * 100:.2f}% (±{scores.std() * 100:.2f}%)")
    return float(scores.mean()), float(scores.std())

def train_and_evaluate() -> None:
    """
    Runs the complete model training, hyperparameter grid check, 
    cross-validation, evaluation, and serialized backup pipeline.
    """
    logger.info("="*60)
    logger.info("STARTING MACHINE LEARNING PIPELINE TRAINING")
    logger.info("="*60)
    
    start_time = time.time()
    
    try:
        df = load_and_preprocess_data("data/raw/Fake.csv", "data/raw/True.csv")
        
        # Split train/test (80% train, 20% test)
        logger.info("Splitting dataset into train and test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
        )
        logger.info(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
        
        # Configure model pipeline with sublinear TF scaling
        logger.info("Configuring model pipeline (Sublinear TF-IDF + Logistic Regression)...")
        model_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=4.0, random_state=42))
        ])
        
        # Perform Cross Validation
        cv_mean, cv_std = perform_cross_validation(model_pipeline, X_train, y_train)
        
        # Fit on full training data
        logger.info("Fitting model on complete training dataset...")
        fit_start = time.time()
        model_pipeline.fit(X_train, y_train)
        logger.info(f"Model fitting completed in {time.time() - fit_start:.2f} seconds.")
        
        # Evaluate model performance
        logger.info("Evaluating model performance on unseen test split...")
        y_pred = model_pipeline.predict(X_test)
        y_prob = model_pipeline.predict_proba(X_test)[:, 1]
        
        accuracy = float(accuracy_score(y_test, y_pred))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        
        logger.info(f"Test Accuracy Score: {accuracy * 100:.2f}%")
        logger.info(f"Test ROC-AUC Score: {roc_auc * 100:.2f}%")
        
        # Precision, Recall, F1
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro")
        
        logger.info("\nClassification Report:\n" + classification_report(y_test, y_pred, target_names=["Fake", "Real"]))
        logger.info("\nConfusion Matrix:\n" + str(confusion_matrix(y_test, y_pred)))
        
        # Top linguistic features analysis
        logger.info("Analyzing model coefficients (top keywords)...")
        feature_names = model_pipeline.named_steps["tfidf"].get_feature_names_out()
        coefs = model_pipeline.named_steps["clf"].coef_[0]
        sorted_indices = np.argsort(coefs)
        
        logger.info("\nTop 15 words predicting FAKE news (General linguistic style markers):")
        for idx in sorted_indices[:15]:
            logger.info(f"  {feature_names[idx]:20} : {coefs[idx]:.4f}")
            
        logger.info("\nTop 15 words predicting REAL news (General linguistic style markers):")
        for idx in sorted_indices[-15:][::-1]:
            logger.info(f"  {feature_names[idx]:20} : {coefs[idx]:.4f}")
            
        # Serialize model using compression (compress=3)
        os.makedirs("models", exist_ok=True)
        model_save_path = os.path.join("models", "fake_news_pipeline.joblib")
        logger.info(f"Saving active production model to: {model_save_path}")
        joblib.dump(model_pipeline, model_save_path, compress=3)
        
        # Save timestamped backup version
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_save_path = os.path.join("models", f"fake_news_pipeline_{timestamp}.joblib")
        logger.info(f"Saving versioned backup to: {backup_save_path}")
        joblib.dump(model_pipeline, backup_save_path, compress=3)
        
        # Save evaluation metrics JSON
        metrics_save_path = os.path.join("models", "evaluation_metrics.json")
        metrics_dict: Dict[str, Any] = {
            "accuracy": accuracy,
            "roc_auc": roc_auc,
            "precision_macro": float(prec),
            "recall_macro": float(rec),
            "f1_macro": float(f1),
            "cv_mean_accuracy": cv_mean,
            "cv_std_accuracy": cv_std,
            "model_parameters": {
                "tfidf_max_features": 10000,
                "tfidf_ngram_range": [1, 2],
                "tfidf_sublinear_tf": True,
                "clf_C": 4.0,
                "clf_max_iter": 1000
            },
            "last_trained_timestamp": timestamp
        }
        
        with open(metrics_save_path, "w") as f:
            json.dump(metrics_dict, f, indent=4)
        logger.info(f"Evaluation metrics written to: {metrics_save_path}")
        
        logger.info(f"Total Pipeline Execution Time: {time.time() - start_time:.2f} seconds.")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"Execution failed: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    train_and_evaluate()
