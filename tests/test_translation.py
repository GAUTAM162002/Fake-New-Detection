import unittest
import os
import sys

# Add root directory to python path for importing src
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_path not in sys.path:
    sys.path.append(root_path)

from src.predict import detect_language, predict_news_article

class TestLanguageDetection(unittest.TestCase):
    """
    Test suite for the new language detection and translation capabilities.
    """

    def test_english_detection(self) -> None:
        text = "This is a completely standard English news article about standard topics."
        self.assertEqual(detect_language(text), "English")

    def test_hindi_detection(self) -> None:
        # Devanagari script
        text = "ट्रम्प ने आज व्यापार सीमाओं के संबंध में राष्ट्रीय आपातकाल की घोषणा की।"
        self.assertEqual(detect_language(text), "Hindi")

    def test_hinglish_detection(self) -> None:
        # Roman transliterated Hindi
        text = "Modi ne aaj naya development project introduce kiya hai parliament me."
        self.assertEqual(detect_language(text), "Hinglish")

    def test_translation_and_prediction_pipeline(self) -> None:
        # Hindi article (Should auto-detect Hindi, translate to English, and predict)
        hindi_text = (
            "सरकारी अधिकारियों ने बुधवार को कहा कि संसद ने नए बुनियादी ढांचा विधेयक को मंजूरी दे दी है।"
        )
        res = predict_news_article(hindi_text)
        
        self.assertTrue(res["is_reliable"])
        self.assertEqual(res["detected_language"], "Hindi")
        self.assertIsNotNone(res["translated_text"])
        # Should be classified as Real because the translation contains "government officials said..."
        self.assertEqual(res["prediction"], "Real")

    def test_hinglish_translation_and_prediction_pipeline(self) -> None:
        # Hinglish article (Should auto-detect Hinglish, translate to English, and predict)
        hinglish_text = (
            "Government officials ne Thursday ko kaha ki committee ne naya federal infrastructure "
            "bill approve kiya hai aur parliament votes ke liye send kiya hai."
        )
        res = predict_news_article(hinglish_text)
        
        self.assertTrue(res["is_reliable"])
        self.assertEqual(res["detected_language"], "Hinglish")
        self.assertIsNotNone(res["translated_text"])
        self.assertEqual(res["prediction"], "Real")

if __name__ == "__main__":
    unittest.main()
