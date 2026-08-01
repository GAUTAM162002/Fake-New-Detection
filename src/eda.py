import pandas as pd
import os

def run_eda():
    print("="*50)
    print("RUNNING EXPLORATORY DATA ANALYSIS (EDA)")
    print("="*50)
    
    fake_path = "data/raw/Fake.csv"
    true_path = "data/raw/True.csv"
    
    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        print("Error: Raw data files not found.")
        return
        
    print("Loading datasets...")
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    
    print(f"\nFake news dataset shape: {fake_df.shape}")
    print(f"True news dataset shape: {true_df.shape}")
    
    print("\nFake News Columns and Types:")
    print(fake_df.dtypes)
    
    print("\nTrue News Columns and Types:")
    print(true_df.dtypes)
    
    # Analyze subjects
    print("\nFake News Subject Distribution:")
    print(fake_df["subject"].value_counts())
    
    print("\nTrue News Subject Distribution:")
    print(true_df["subject"].value_counts())
    
    # Check for missing values
    print("\nMissing values in Fake News:")
    print(fake_df.isna().sum())
    
    print("\nMissing values in True News:")
    print(true_df.isna().sum())
    
    # Calculate text lengths
    fake_df["word_count"] = fake_df["text"].apply(lambda x: len(str(x).split()))
    true_df["word_count"] = true_df["text"].apply(lambda x: len(str(x).split()))
    
    print("\nFake News Text Word Count Summary:")
    print(fake_df["word_count"].describe())
    
    print("\nTrue News Text Word Count Summary:")
    print(true_df["word_count"].describe())
    
    # Invalid date check in Fake news
    bad_dates = fake_df[fake_df["date"].astype(str).str.contains("http", na=False)]
    print(f"\nNumber of fake news rows with invalid dates (containing URLs): {len(bad_dates)}")
    
    print("="*50)

if __name__ == "__main__":
    run_eda()
