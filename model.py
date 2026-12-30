"""TF-IDF and Naive Bayes classifier for a small synthetic training dataset."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

DATASET = Path(__file__).with_name("dataset.csv")


def train():
    data = pd.read_csv(DATASET)
    X_train, X_test, y_train, y_test = train_test_split(
        data["message"], data["label"], test_size=0.25, random_state=42, stratify=data["label"]
    )
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), MultinomialNB())
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    report = classification_report(y_test, predicted, labels=["legitimate", "spam"],
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predicted, labels=["legitimate", "spam"])
    return model, report, matrix


def classify(model, message):
    if not message.strip():
        raise ValueError("Enter a message.")
    probabilities = model.predict_proba([message])[0]
    label = str(model.predict([message])[0])
    return label, {str(c): float(p) for c, p in zip(model.classes_, probabilities)}


if __name__ == "__main__":
    model, report, matrix = train()
    print(report)
    print(matrix)
    print(classify(model, "Congratulations claim your free prize now"))
