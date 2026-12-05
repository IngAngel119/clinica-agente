"""Entrena el pipeline TF-IDF + MultinomialNB usando el CSV original."""
from pathlib import Path
import re, unicodedata, argparse
import pandas as pd
import nltk
from nltk.tokenize import wordpunct_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("spanish"))
STEMMER = SnowballStemmer("spanish")

def normalize(text):
    text = str(text).lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-zñ\s]", " ", text)).strip()

def preprocess(text):
    tokens = wordpunct_tokenize(normalize(text))
    return [STEMMER.stem(t) for t in tokens if t not in STOPWORDS and len(t) > 1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="dataset_intenciones_clinica.csv")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    if not {"texto", "intencion"}.issubset(df.columns):
        raise ValueError("El CSV debe contener las columnas texto e intencion.")
    X_train, X_test, y_train, y_test = train_test_split(
        df.texto, df.intencion, test_size=.25, random_state=42, stratify=df.intencion)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(tokenizer=preprocess, token_pattern=None,
                                  lowercase=False, ngram_range=(1, 2), sublinear_tf=True)),
        ("clasificador", MultinomialNB(alpha=.5))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print(classification_report(y_test, pred, zero_division=0))
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/modelo_texto.joblib")
    print("Modelo guardado en models/modelo_texto.joblib")

if __name__ == "__main__":
    main()
