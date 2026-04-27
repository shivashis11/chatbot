# 🐦 Twitter Sentiment Analysis — DSBDA Mini Project

## 📋 Project Overview

A machine learning-powered web application that analyzes the sentiment of tweets 
(Positive / Negative / Neutral) using Natural Language Processing (NLP) techniques.

Built as a **DSBDA (Data Science and Big Data Analytics)** mini project with:
- Comprehensive **Exploratory Data Analysis (EDA)** with 10+ charts
- **3 ML model comparison** (Logistic Regression, Naive Bayes, SVM)
- Interactive **Streamlit dashboard** for real-time predictions

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.x |
| UI Framework | Streamlit |
| ML Library | scikit-learn |
| NLP Tools | NLTK, TF-IDF Vectorizer |
| Visualization | Matplotlib, Seaborn, WordCloud |
| Dataset | Twitter US Airline Sentiment (~14K tweets) |

---

## 📁 Project Structure

```
twitter-sentiment-analysis/
├── app.py                  # Streamlit web app (3-tab dashboard)
├── train_model.py          # Model training + EDA generation
├── preprocessing.py        # NLP text preprocessing pipeline
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── Tweets.csv              # Dataset (auto-downloaded)
├── model.pkl               # Trained model (generated)
├── vectorizer.pkl          # TF-IDF vectorizer (generated)
├── label_map.pkl           # Label encoding map (generated)
├── model_results.json      # Model comparison results (generated)
│
└── charts/                 # EDA charts (generated)
    ├── sentiment_distribution.png
    ├── airline_sentiment.png
    ├── tweet_length_distribution.png
    ├── negative_reasons.png
    ├── wordcloud_positive.png
    ├── wordcloud_negative.png
    ├── wordcloud_neutral.png
    ├── top_bigrams.png
    ├── model_comparison.png
    └── confusion_matrices.png
```

---

## 🚀 How to Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the Model (generates EDA charts + model files)
```bash
python train_model.py
```
> This will automatically download the dataset from Hugging Face if `Tweets.csv` is not present.

### Step 3: Run the Streamlit App
```bash
streamlit run app.py
```

---

## 📊 DSBDA Concepts Covered

| # | Concept | Implementation |
|---|---|---|
| 1 | Data Collection | Twitter US Airline Sentiment Dataset |
| 2 | Data Cleaning | Missing value handling, text normalization |
| 3 | EDA | 10+ charts (pie, bar, histogram, wordcloud, bigrams) |
| 4 | Text Preprocessing | Lowercase, URL/mention removal, stopwords, lemmatization |
| 5 | Feature Engineering | TF-IDF Vectorization (unigrams + bigrams) |
| 6 | Classification | Logistic Regression, Naive Bayes, Linear SVM |
| 7 | Model Evaluation | Accuracy, F1-Score, Confusion Matrix |
| 8 | Model Comparison | Side-by-side comparison of 3 algorithms |
| 9 | Visualization | Matplotlib, Seaborn, WordCloud |
| 10 | Deployment | Interactive Streamlit web dashboard |

---

## 📸 Screenshots

After running the app, you'll see:
1. **📊 EDA Dashboard** — Sentiment distribution, airline analysis, word clouds, bigrams
2. **🔍 Analyze Sentiment** — Type any text and get real-time prediction with confidence
3. **📈 Model Performance** — Accuracy comparison, confusion matrices, technical details

---

## 👤 Author

DSBDA Mini Project — Twitter Sentiment Analysis  
