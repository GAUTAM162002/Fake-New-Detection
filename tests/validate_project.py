import os
import sys
import logging
import unittest

# Add root directory to python path for relative module imports
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_path not in sys.path:
    sys.path.append(root_path)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ProjectValidator")

def validate_dependencies():
    logger.info("1. Verifying imports and dependencies...")
    dependencies = ["pandas", "numpy", "nltk", "flask", "joblib", "sklearn"]
    for dep in dependencies:
        try:
            __import__(dep)
            logger.info(f"   [PASS] Package '{dep}' imported successfully.")
        except ImportError as e:
            logger.error(f"   [FAIL] Package '{dep}' failed to import: {e}")
            return False
    return True

def validate_datasets():
    logger.info("2. Verifying dataset file locations...")
    raw_files = [
        os.path.join("data", "raw", "Fake.csv"),
        os.path.join("data", "raw", "True.csv")
    ]
    for rf in raw_files:
        if os.path.exists(rf):
            logger.info(f"   [PASS] Found raw dataset: {rf} ({os.path.getsize(rf):,} bytes)")
        else:
            logger.error(f"   [FAIL] Raw dataset missing: {rf}")
            return False
    return True

def validate_model_loading_and_prediction():
    logger.info("3. Verifying model file loading and prediction schema...")
    model_path = os.path.join("models", "fake_news_pipeline.joblib")
    
    if not os.path.exists(model_path):
        logger.error(f"   [FAIL] Serialized pipeline file missing: {model_path}")
        return False
        
    try:
        from src.predict import predict_news_article, load_prediction_model
        
        # Test pipeline load
        pipeline = load_prediction_model()
        logger.info(f"   [PASS] Loaded model pipeline: {pipeline}")
        
        # Test prediction (Real news test case)
        real_sample = (
            "The state department government officials said on Thursday that the committee has authorized the federal "
            "infrastructure bill, moving the legislation forward to the senate house for final votes."
        )
        res_real = predict_news_article(real_sample)
        
        # Test prediction (Fake news test case)
        fake_sample = (
            "Donald Trump was seen riding a flying dinosaur over New York City yesterday "
            "according to shocking reports from local conspiracy forums."
        )
        res_fake = predict_news_article(fake_sample)
        
        logger.info(f"   [PASS] Real article prediction: {res_real['prediction']} (Confidence: {res_real['confidence']:.2%})")
        logger.info(f"   [PASS] Fake article prediction: {res_fake['prediction']} (Confidence: {res_fake['confidence']:.2%})")
        
        # Test validation length threshold check
        short_sample = "Too short news."
        res_short = predict_news_article(short_sample)
        logger.info(f"   [PASS] Short validation check: Rejected={not res_short['is_reliable']} (Prediction: {res_short['prediction']})")
        
        if res_real["prediction"] == "Real" and res_fake["prediction"] == "Fake" and not res_short["is_reliable"]:
            logger.info("   [PASS] Model classification logic & validation checks work.")
            return True
        else:
            logger.error("   [FAIL] Model predictions do not match expected outcomes.")
            return False
            
    except Exception as e:
        logger.error(f"   [FAIL] Prediction failed with error: {e}", exc_info=True)
        return False

def validate_test_suite():
    logger.info("4. Running project unit test suite...")
    suite = unittest.defaultTestLoader.discover(start_dir="tests", pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=1)
    result = runner.run(suite)
    if result.wasSuccessful():
        logger.info(f"   [PASS] Ran {result.testsRun} tests successfully.")
        return True
    else:
        logger.error(f"   [FAIL] Test suite failed with {len(result.failures)} failures and {len(result.errors)} errors.")
        return False

def run_full_validation():
    logger.info("="*60)
    logger.info("VERITAS AI - FULL PROJECT VALIDATION SUITE")
    logger.info("="*60)
    
    success = True
    success &= validate_dependencies()
    success &= validate_datasets()
    success &= validate_model_loading_and_prediction()
    success &= validate_test_suite()
    
    logger.info("="*60)
    if success:
        logger.info("PROJECT IS VALIDATED AND DEPLOYMENT-READY!")
    else:
        logger.error("PROJECT HAS FAILED VALIDATION CHECKS. PLEASE AUDIT PATHS/FILES.")
    logger.info("="*60)
    
if __name__ == "__main__":
    run_full_validation()
