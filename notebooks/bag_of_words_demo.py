from sklearn.feature_extraction.text import CountVectorizer

# Sample documents for demonstration
documents = [
    "I love Python",
    "I love AI",
    "Python loves AI"
]

vectorizer = CountVectorizer()

# Fit and transform documents
X = vectorizer.fit_transform(documents)

print("Vocabulary:")
print(vectorizer.vocabulary_)

print("\nMatrix:")
print(X.toarray())
