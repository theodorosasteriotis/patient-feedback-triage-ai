#!/usr/bin/env python3
# feedback_triage.py - toy text classifier for patient messages (urgent/soon/routine)
import argparse, os, csv, sys, joblib
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "feedback.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")

def load_data(path: str) -> Tuple[List[str], List[str]]:
    X, y = [], []
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            X.append(row["text"].strip())
            y.append(row["label"].strip())
    return X, y

def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000))
    ])

def cmd_train(args):
    X, y = load_data(DATA_PATH)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    pipe = build_pipeline()
    pipe.fit(Xtr, ytr)
    joblib.dump(pipe, MODEL_PATH)
    ypred = pipe.predict(Xte)
    print("Saved model to", MODEL_PATH)
    print("Accuracy:", round(accuracy_score(yte, ypred), 3))
    print(classification_report(yte, ypred))

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Training a new one...")
        cmd_train(None)

def cmd_test(args):
    X, y = load_data(DATA_PATH)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    ensure_model()
    pipe = joblib.load(MODEL_PATH)
    ypred = pipe.predict(Xte)
    print("Accuracy:", round(accuracy_score(yte, ypred), 3))
    print(classification_report(yte, ypred))

def cmd_predict(args):
    text = " ".join(args.text).strip()
    if not text:
        print("Please provide some text to classify.")
        sys.exit(1)
    ensure_model()
    pipe = joblib.load(MODEL_PATH)
    label = pipe.predict([text])[0]
    print(label)

def main():
    p = argparse.ArgumentParser(description="Patient Feedback Triage AI (toy)")
    sub = p.add_subparsers(dest="cmd", required=True)

    ptrain = sub.add_parser("train", help="Train and save model.joblib")
    ptrain.set_defaults(func=cmd_train)

    ptest = sub.add_parser("test", help="Evaluate on a holdout split")
    ptest.set_defaults(func=cmd_test)

    pp = sub.add_parser("predict", help="Predict a label for the given text")
    pp.add_argument("text", nargs="+")
    pp.set_defaults(func=cmd_predict)

    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
