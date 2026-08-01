from sklearn.feature_extraction.text import TfidfVectorizer

# Sample documents for demonstration
documents = [
    "I love Python",
    "I love AI",
    "Python loves AI"
]

vectorizer = TfidfVectorizer()

# Fit and transform documents
X = vectorizer.fit_transform(documents)

print("Vocabulary:")
print(vectorizer.vocabulary_)

print("\nTF-IDF Matrix:")
print(X.toarray())
