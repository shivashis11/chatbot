# 🐦 Twitter Sentiment Analysis System
### DSBDA Mini Project 

---

## 📌 What is this project?

This project analyzes **tweets about US airlines** and classifies them as **Positive**, **Negative**, or **Neutral** using Machine Learning and NLP (Natural Language Processing). It takes raw tweet text, cleans it, converts it into numbers, and feeds it to ML models that predict the sentiment.

---

## ❓ Problem Statement

People tweet thousands of complaints/praises about airlines daily. Reading and categorizing all of them manually is impossible. So we built an **automated AI system** that reads any tweet and tells you whether it's positive, negative, or neutral — instantly.

---

## 🎯 Objectives

1. Build an end-to-end NLP pipeline (text → prediction)
2. Convert text to numbers using **TF-IDF**
3. Perform **EDA** (Exploratory Data Analysis) with 10+ charts
4. Train and compare **3 ML models**
5. Build an **interactive Streamlit dashboard**

---

## 📊 Dataset

| Detail | Value |
|--------|-------|
| **Name** | Twitter US Airline Sentiment |
| **Source** | Kaggle / Crowdflower |
| **Size** | ~14,640 tweets |
| **Classes** | Positive, Neutral, Negative |
| **Airlines** | United, US Airways, Delta, Southwest, American, Virgin America |

**Key columns used:**
- `text` — the actual tweet
- `airline_sentiment` — the label (positive/neutral/negative)
- `airline` — which airline
- `negativereason` — why the tweet is negative

---

## ⚙️ How It Works (Step by Step)

### Step 1: Data Loading
- Load `Tweets.csv` (or download from GitHub if missing)
- Keep only needed columns: `text`, `airline_sentiment`, `airline`, `negativereason`
- Drop rows with missing values

### Step 2: Text Preprocessing (`preprocessing.py`)
Raw tweets are messy. We clean them:

```
Original:  "@United my flight was cancelled!!! http://t.co/xyz #angry 😡"
   ↓
Step 1 - Lowercase:     "@united my flight was cancelled!!! http://t.co/xyz #angry 😡"
Step 2 - Remove URLs:   "@united my flight was cancelled!!! #angry"
Step 3 - Remove @:      "my flight was cancelled!!! angry"
Step 4 - Remove special: "my flight was cancelled angry"
Step 5 - Remove stopwords: "flight cancelled angry"
Step 6 - Lemmatize:     "flight cancel angry"
   ↓
Cleaned:  "flight cancel angry"
```

**What each step does:**
- **Lowercase** — makes everything uniform
- **Remove URLs** — links don't help sentiment
- **Remove @mentions** — usernames don't matter
- **Remove special chars** — emojis, punctuation removed
- **Stopwords removal** — remove common words like "the", "is", "a" (using NLTK)
- **Lemmatization** — convert words to base form ("running" → "run", "cancelled" → "cancel")

### Step 3: Feature Extraction (TF-IDF)
ML models can't read text — they need numbers. **TF-IDF** converts text to numbers:

- **TF** (Term Frequency) = how often a word appears in a tweet
- **IDF** (Inverse Document Frequency) = how rare/important the word is across all tweets
- **TF-IDF** = TF × IDF → important words get high scores, common words get low scores

**Settings used:**
- Max features: 5,000 (top 5000 words kept)
- N-grams: (1,2) — uses single words AND two-word phrases (bigrams)
- Max DF: 0.7 — ignore words appearing in >70% of tweets
- Min DF: 5 — ignore words appearing in <5 tweets

### Step 4: Train-Test Split
- **80%** data for training (model learns from this)
- **20%** data for testing (model is evaluated on this)
- Stratified split — keeps same ratio of positive/negative/neutral in both sets

### Step 5: Model Training (3 Models Compared)

| Model | How it works | Accuracy | F1-Score |
|-------|-------------|----------|----------|
| **Logistic Regression** | Finds a linear boundary between classes using probabilities | **77.63%** ✅ | **76.33%** |
| **Linear SVM** | Finds the best hyperplane to separate classes | 76.57% | 76.10% |
| **Naive Bayes** | Uses probability (Bayes theorem) assuming word independence | 73.70% | 69.75% |

**Winner: Logistic Regression** 🏆

### Step 6: Save Everything
- `model.pkl` — the trained Logistic Regression model
- `vectorizer.pkl` — the TF-IDF vectorizer (to convert new text to numbers)
- `label_map.pkl` — mapping: negative=0, neutral=1, positive=2
- `model_results.json` — accuracy/F1 scores for all 3 models
- `charts/` — 10 EDA visualization images

---

## 📈 EDA (Exploratory Data Analysis)

10+ charts are generated:

1. **Sentiment Distribution** (Pie + Bar) — ~63% negative, ~21% neutral, ~16% positive
2. **Airline-wise Sentiment** — United & US Airways got most negative tweets
3. **Tweet Length Distribution** — Most tweets are 50-140 characters
4. **Top Negative Reasons** — Customer service issues & late flights are #1 complaints
5. **Word Clouds** (3) — Shows most common words for each sentiment
6. **Top Bigrams** (3) — Shows common two-word phrases per sentiment
7. **Model Comparison Chart** — Bar chart comparing all 3 models
8. **Confusion Matrices** (3) — Shows correct vs wrong predictions for each model

---

## 🖥️ Streamlit Dashboard (`app.py`)

The web app has **4 tabs**:

### Tab 1: 📊 EDA Dashboard
- Shows all the charts with insights
- Sentiment distribution, airline breakdown, word clouds, bigrams

### Tab 2: 🔍 Analyze Sentiment
- User types any text in a text box
- Clicks "Analyze Sentiment"
- App preprocesses the text → vectorizes with TF-IDF → predicts using saved model
- Shows result: Positive/Negative/Neutral with confidence percentage
- Shows probability breakdown for all 3 classes

### Tab 3: 📈 Model Performance
- Comparison table of all 3 models
- Accuracy & F1-Score charts
- Confusion matrices
- Technical details (preprocessing steps, TF-IDF settings)
- List of all DSBDA concepts applied

### Tab 4: 🤖 AI Chatbot (SentiBot)
- Chat interface where you can type any text
- Bot analyzes sentiment and explains its reasoning
- Has quick-action buttons for positive/negative/neutral examples
- Built using `chatbot.py`

---

## 📁 Project File Structure

```
twitter-sentiment-analysis/
├── app.py                  ← Main Streamlit dashboard (4 tabs)
├── train_model.py          ← Train models + generate EDA charts
├── preprocessing.py        ← Text cleaning pipeline (clean_text, preprocess_text)
├── chatbot.py              ← AI chatbot for Tab 4
├── download_dataset.py     ← Script to download dataset
├── Tweets.csv              ← Dataset (14,640 tweets)
├── model.pkl               ← Saved best model (Logistic Regression)
├── vectorizer.pkl          ← Saved TF-IDF vectorizer
├── label_map.pkl           ← Label encoding map
├── model_results.json      ← Model comparison results (JSON)
├── requirements.txt        ← Python dependencies
├── DSBDA_Project_Report.html  ← Full written report
├── DSBDA_Presentation.html    ← Slide presentation
├── PROJECT_INFO.md            ← This file
└── charts/                    ← Generated EDA charts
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

```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Train models and generate charts
python train_model.py

# Step 3: Launch the dashboard
streamlit run app.py
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|-----------|---------|
| **Python 3** | Programming language |
| **Pandas** | Data loading & manipulation |
| **NumPy** | Numerical operations |
| **Scikit-learn** | ML models (LR, NB, SVM), TF-IDF, train/test split, metrics |
| **NLTK** | Stopwords, lemmatization, NLP preprocessing |
| **Matplotlib** | Charts and plots |
| **Seaborn** | Statistical visualizations |
| **WordCloud** | Word cloud generation |
| **Streamlit** | Interactive web dashboard |
| **Pickle** | Saving/loading trained models |

---

## 📚 DSBDA Concepts Covered

1. **Data Collection** — Twitter airline sentiment dataset
2. **Data Cleaning** — Handling missing values, text normalization
3. **Exploratory Data Analysis** — 10+ visualizations with insights
4. **Feature Engineering** — TF-IDF vectorization with unigrams + bigrams
5. **Classification** — Logistic Regression, Naive Bayes, Linear SVM
6. **Model Evaluation** — Accuracy, F1-Score, Confusion Matrix, Classification Report
7. **Model Comparison** — Training & comparing 3 different algorithms
8. **Visualization** — Matplotlib, Seaborn, WordCloud
9. **Deployment** — Interactive Streamlit web application

---

## 🏆 Key Results

- **Best Model:** Logistic Regression — **77.63% accuracy**, **76.33% F1-Score**
- **Dataset insight:** Negative tweets dominate (~63%) — people tweet complaints more than praises
- **Top complaint reasons:** Customer service issues, late flights, cancelled flights
- **Most complained airlines:** United, US Airways
- **Bigrams reveal:** Phrases like "customer service", "cancelled flight", "lost bag" are most common in negative tweets

---

## 🔮 Future Scope

- Use **BERT / Transformers** for better accuracy
- Integrate **live Twitter/X API** for real-time sentiment tracking
- Add **multi-language** support
- Deploy on **cloud** (AWS, Heroku, Vercel)
- Add **aspect-based sentiment** (sentiment about specific things like food, service, etc.)

---

*DSBDA Mini Project — Ajit Kolhatkar — TIB29 — Academic Year 2025-2026*
