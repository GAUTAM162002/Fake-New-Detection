import unittest
import os
import sys
from typing import Dict, Any

# Add root directory to python path for importing src
root_path: str = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_path not in sys.path:
    sys.path.append(root_path)

from src.preprocessing import clean_text

class TestPreprocessing(unittest.TestCase):
    """
    Unit test cases for the NLP preprocessing module.
    """
    
    def test_lowercasing(self) -> None:
        self.assertEqual(clean_text("TEST"), "test")
        
    def test_url_removal(self) -> None:
        text_with_url = "Visit https://google.com for more information."
        cleaned = clean_text(text_with_url)
        self.assertNotIn("google", cleaned)
        self.assertNotIn("https", cleaned)
        self.assertIn("visit", cleaned)
        
    def test_html_tag_removal(self) -> None:
        text_with_html = "<h1>Breaking news</h1>"
        cleaned = clean_text(text_with_html)
        self.assertEqual(cleaned, "breaking news")
        
    def test_punctuation_removal(self) -> None:
        text_with_punct = "Hello, world! This is a test."
        cleaned = clean_text(text_with_punct)
        self.assertNotIn(",", cleaned)
        self.assertNotIn("!", cleaned)
        self.assertNotIn(".", cleaned)
        
    def test_stop_words_removal(self) -> None:
        text_with_stopwords = "the quick brown fox jumps over the lazy dog"
        cleaned = clean_text(text_with_stopwords, lemmatize=False)
        self.assertNotIn("the", cleaned)
        self.assertIn("quick", cleaned)
        
    def test_lemmatization(self) -> None:
        self.assertEqual(clean_text("dogs"), "dog")
        self.assertEqual(clean_text("studies"), "study")
        
    def test_reuters_dateline_stripping(self) -> None:
        """
        Verify that publisher prefixes (datelines) are successfully removed.
        """
        datelines = [
            "WASHINGTON (Reuters) - Trump won the presidency.",
            "LONDON (REUTERS) - Trump won the presidency.",
            "(Reuters) - Trump won the presidency.",
            "NEW YORK (reuters) - Trump won the presidency."
        ]
        
        for d in datelines:
            cleaned = clean_text(d)
            self.assertNotIn("reuters", cleaned)
            self.assertNotIn("washington", cleaned)
            self.assertNotIn("london", cleaned)
            self.assertNotIn("new york", cleaned)
            self.assertIn("trump", cleaned)

class TestPredictPipeline(unittest.TestCase):
    """
    Unit test cases for the model prediction and schema validation.
    """
    
    def test_predict_schema(self) -> None:
        from src.predict import predict_news_article
        model_path = os.path.join("models", "fake_news_pipeline.joblib")
        
        if not os.path.exists(model_path):
            self.skipTest("Trained model pipeline not found. Skipping prediction test.")
            
        sample_text = (
            "WASHINGTON (Reuters) - The United States Senate has approved the federal budget "
            "bill to avoid a government shutdown, showing bipartisan cooperation in Congress."
        )
        res: Dict[str, Any] = predict_news_article(sample_text)
        
        self.assertIn("prediction", res)
        self.assertIn("is_real", res)
        self.assertIn("confidence", res)
        self.assertIn("word_count", res)
        self.assertIn("char_count", res)
        self.assertIn("is_reliable", res)
        
        self.assertIsInstance(res["is_real"], bool)
        self.assertIsInstance(res["confidence"], float)
        self.assertTrue(res["is_reliable"])
        
    def test_short_input_validation(self) -> None:
        """
        Verify that inputs with less than 15 words are rejected as unreliable.
        """
        from src.predict import predict_news_article
        model_path = os.path.join("models", "fake_news_pipeline.joblib")
        
        if not os.path.exists(model_path):
            self.skipTest("Trained model pipeline not found. Skipping prediction test.")
            
        short_text = "This is a short article."
        res: Dict[str, Any] = predict_news_article(short_text)
        
        self.assertFalse(res["is_reliable"])
        self.assertEqual(res["prediction"], "Too Short")
        self.assertIsNotNone(res["warning"])

if __name__ == "__main__":
    unittest.main()
