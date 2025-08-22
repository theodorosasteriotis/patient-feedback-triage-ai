# Patient Feedback Triage AI (Very Simple)

A tiny educational **AI text classifier** that labels short patient messages as **urgent**, **soon**, or **routine** (e.g., “severe chest pain” → urgent).  
**Not for clinical use.** This is just a demo for GitHub.

## How it works
- Trains a small model (`TfidfVectorizer` + `LogisticRegression`) on a tiny demo dataset.
- CLI commands: `train`, `test`, and `predict "your text"`.

## Install
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

## Use
```bash
# Train (reads data/feedback.csv, writes model.joblib)
python feedback_triage.py train

# Quick test report on a holdout split
python feedback_triage.py test

# Predict
python feedback_triage.py predict "I have chest pain and shortness of breath"
# -> urgent
```

## Dataset
- `data/feedback.csv` (toy examples). You can add more rows; the model will learn from them.

## Safety
This is a **toy demo**, not medical advice. It may be wrong. For emergencies, call your local emergency number.

## License
MIT
