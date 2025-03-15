from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

corpus = [
    "Machine learning is fun",
    "Learning about AI is cool",
    "AI and ML are related fields",
]

bow = CountVectorizer()
tfidf = TfidfVectorizer()

print("Bag of Words:\n", bow.fit_transform(corpus).toarray())
print("TF-IDF:\n", tfidf.fit_transform(corpus).toarray())
