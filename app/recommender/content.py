from sklearn.feature_extraction.text import TfidfVectorizer

def build_tfidf(texts):
    vectorizer=TfidfVectorizer(stop_words="english",ngram_range=(1,2))
    return vectorizer,vectorizer.fit_transform(texts)
