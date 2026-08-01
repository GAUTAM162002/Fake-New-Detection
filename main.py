import os
import sys

# Add root directory to python path for relative module imports
root_path = os.path.dirname(os.path.abspath(__file__))
if root_path not in sys.path:
    sys.path.append(root_path)

from src.train import train_and_evaluate as train_model

MODEL_PATH = os.path.join("models", "fake_news_pipeline.joblib")

def main():
    print("="*60)
    print("VERITAS AI - FAKE NEWS DETECTION ENGINE")
    print("="*60)
    
    # 1. Model existence check
    if not os.path.exists(MODEL_PATH):
        print("Pre-trained model pipeline not found. Starting training sequence...")
        train_model()
    else:
        print("Verified pre-trained model pipeline found.")

    # 2. Start Flask Web Server
    print("\nLaunching Veritas AI web server on http://127.0.0.1:5000")
    print("Press Ctrl+C to stop the server.")
    print("="*60 + "\n")
    
    from app.app import app
    flask_debug = os.environ.get("FLASK_DEBUG", "False").lower() in ("true", "1", "yes")
    # Run server (default: debug=False for security)
    app.run(debug=flask_debug, host="127.0.0.1", port=5000)

if __name__ == "__main__":
    main()
