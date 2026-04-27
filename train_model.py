"""
train_model.py — Model Training & EDA for Twitter Sentiment Analysis
DSBDA Mini Project

This script performs:
1. Dataset loading (from Hugging Face or local CSV)
2. Comprehensive Exploratory Data Analysis (EDA)
3. Text preprocessing
4. TF-IDF Vectorization
5. Training 3 models (Logistic Regression, Naive Bayes, SVM)
6. Model evaluation & comparison
7. Saving the best model, vectorizer, and EDA charts
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from preprocessing import preprocess_text, clean_text

# ============================================================
# CONFIGURATION
# ============================================================
CHARTS_DIR = "charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

# Set plot style
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
})

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================
print("=" * 60)
print("STEP 1: Loading Dataset")
print("=" * 60)

# Try loading from local CSV first, then download from GitHub
if os.path.exists("Tweets.csv"):
    print("Loading from local Tweets.csv...")
    df = pd.read_csv("Tweets.csv")
else:
    import urllib.request
    url = "https://raw.githubusercontent.com/Akashkg03/Twitter-US-Airline-Sentiment-Analysis/main/Tweets.csv"
    try:
        print(f"Downloading dataset from GitHub...")
        urllib.request.urlretrieve(url, "Tweets.csv")
        print("Dataset downloaded successfully!")
    except Exception as e:
        print(f"Download failed: {e}")
        print("Please download Tweets.csv manually from:")
        print("  https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment")
        print("Place it in this folder and re-run.")
        exit(1)
    df = pd.read_csv("Tweets.csv")

print(f"\n📊 Dataset Shape: {df.shape}")
print(f"📋 Columns: {list(df.columns)}")
print(f"\n🔍 First 5 rows:")
print(df.head())

# ============================================================
# STEP 2: DATA CLEANING & EXPLORATION
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Data Cleaning & Exploration")
print("=" * 60)

# Check for missing values
print("\n🔍 Missing Values:")
print(df.isnull().sum())

# Keep only necessary columns
cols_needed = ['airline_sentiment', 'airline', 'text']
if 'negativereason' in df.columns:
    cols_needed.append('negativereason')

df = df[cols_needed].dropna(subset=['text', 'airline_sentiment'])

print(f"\n✅ After cleaning: {df.shape[0]} rows, {df.shape[1]} columns")

# Sentiment distribution
print("\n📊 Sentiment Distribution:")
print(df['airline_sentiment'].value_counts())

# ============================================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Exploratory Data Analysis (EDA)")
print("=" * 60)

# --- Chart 1: Sentiment Distribution (Pie + Bar) ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Pie chart
colors_pie = ['#FF6B6B', '#FFA94D', '#51CF66']
sentiment_counts = df['airline_sentiment'].value_counts()
axes[0].pie(
    sentiment_counts.values,
    labels=sentiment_counts.index,
    autopct='%1.1f%%',
    colors=colors_pie,
    startangle=140,
    explode=(0.05, 0.05, 0.05),
    shadow=True,
    textprops={'fontsize': 13, 'fontweight': 'bold'}
)
axes[0].set_title('Sentiment Distribution (Pie)', fontweight='bold')

# Bar chart
colors_bar = {'negative': '#FF6B6B', 'neutral': '#FFA94D', 'positive': '#51CF66'}
bar_colors = [colors_bar[s] for s in sentiment_counts.index]
axes[1].bar(sentiment_counts.index, sentiment_counts.values, color=bar_colors, edgecolor='black')
axes[1].set_title('Sentiment Distribution (Bar)', fontweight='bold')
axes[1].set_xlabel('Sentiment')
axes[1].set_ylabel('Count')
for i, v in enumerate(sentiment_counts.values):
    axes[1].text(i, v + 100, str(v), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/sentiment_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: sentiment_distribution.png")

# --- Chart 2: Airline-wise Sentiment ---
fig, ax = plt.subplots(figsize=(14, 7))
airline_sentiment = pd.crosstab(df['airline'], df['airline_sentiment'])
airline_sentiment.plot(
    kind='bar',
    stacked=True,
    color=['#FF6B6B', '#FFA94D', '#51CF66'],
    edgecolor='black',
    ax=ax,
)
ax.set_title('Airline-wise Sentiment Distribution', fontweight='bold', fontsize=16)
ax.set_xlabel('Airline', fontsize=13)
ax.set_ylabel('Number of Tweets', fontsize=13)
ax.legend(title='Sentiment', fontsize=11)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/airline_sentiment.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: airline_sentiment.png")

# --- Chart 3: Tweet Length Distribution ---
df['tweet_length'] = df['text'].apply(len)

fig, ax = plt.subplots(figsize=(12, 6))
for sentiment, color in zip(['negative', 'neutral', 'positive'], ['#FF6B6B', '#FFA94D', '#51CF66']):
    subset = df[df['airline_sentiment'] == sentiment]
    ax.hist(subset['tweet_length'], bins=40, alpha=0.6, label=sentiment, color=color, edgecolor='black')

ax.set_title('Tweet Length Distribution by Sentiment', fontweight='bold')
ax.set_xlabel('Tweet Length (characters)')
ax.set_ylabel('Frequency')
ax.legend(title='Sentiment')
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/tweet_length_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: tweet_length_distribution.png")

# --- Chart 4: Negative Reasons ---
if 'negativereason' in df.columns:
    fig, ax = plt.subplots(figsize=(14, 7))
    neg_reasons = df[df['airline_sentiment'] == 'negative']['negativereason'].value_counts().head(10)
    colors_reasons = sns.color_palette("Reds_r", len(neg_reasons))
    bars = ax.barh(neg_reasons.index, neg_reasons.values, color=colors_reasons, edgecolor='black')
    ax.set_title('Top 10 Negative Reasons', fontweight='bold', fontsize=16)
    ax.set_xlabel('Count')
    for bar, val in zip(bars, neg_reasons.values):
        ax.text(val + 20, bar.get_y() + bar.get_height() / 2, str(val), va='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/negative_reasons.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: negative_reasons.png")

# --- Chart 5: Word Clouds ---
for sentiment, cmap in zip(['positive', 'negative', 'neutral'], ['Greens', 'Reds', 'Oranges']):
    text = ' '.join(df[df['airline_sentiment'] == sentiment]['text'].apply(clean_text))
    wc = WordCloud(
        width=800, height=400,
        background_color='white',
        colormap=cmap,
        max_words=150,
        contour_width=2,
        contour_color='steelblue'
    ).generate(text)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(f'Word Cloud — {sentiment.capitalize()} Tweets', fontweight='bold', fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{CHARTS_DIR}/wordcloud_{sentiment}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: wordcloud_{sentiment}.png")

# --- Chart 6: Top Bigrams ---
from sklearn.feature_extraction.text import CountVectorizer

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for idx, (sentiment, color) in enumerate(zip(['negative', 'neutral', 'positive'], ['#FF6B6B', '#FFA94D', '#51CF66'])):
    subset = df[df['airline_sentiment'] == sentiment]['text'].apply(clean_text)
    cv = CountVectorizer(ngram_range=(2, 2), stop_words='english', max_features=10)
    bigrams = cv.fit_transform(subset)
    bigram_freq = dict(zip(cv.get_feature_names_out(), bigrams.sum(axis=0).A1))
    sorted_bigrams = sorted(bigram_freq.items(), key=lambda x: x[1], reverse=True)

    words = [b[0] for b in sorted_bigrams]
    counts = [b[1] for b in sorted_bigrams]

    axes[idx].barh(words[::-1], counts[::-1], color=color, edgecolor='black')
    axes[idx].set_title(f'Top Bigrams — {sentiment.capitalize()}', fontweight='bold')
    axes[idx].set_xlabel('Frequency')

plt.suptitle('Top 10 Bigrams by Sentiment', fontweight='bold', fontsize=18, y=1.02)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/top_bigrams.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: top_bigrams.png")

# ============================================================
# STEP 4: TEXT PREPROCESSING
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Text Preprocessing")
print("=" * 60)

print("⏳ Applying NLP preprocessing pipeline...")
df['processed_text'] = df['text'].apply(preprocess_text)

print("✅ Preprocessing complete!")
print("\n📝 Sample preprocessed text:")
for i in range(3):
    print(f"  Original:    {df['text'].iloc[i][:80]}...")
    print(f"  Processed:   {df['processed_text'].iloc[i][:80]}...")
    print()

# ============================================================
# STEP 5: FEATURE EXTRACTION (TF-IDF)
# ============================================================
print("=" * 60)
print("STEP 5: TF-IDF Vectorization")
print("=" * 60)

X = df['processed_text']
y = df['airline_sentiment']

# Encode labels: negative=0, neutral=1, positive=2
label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
y_encoded = y.map(label_map)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"📊 Training set: {len(X_train)} samples")
print(f"📊 Testing set:  {len(X_test)} samples")

# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english',
    max_df=0.7,
    min_df=5,
    ngram_range=(1, 2)  # Unigrams + Bigrams
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f"✅ TF-IDF Matrix Shape: {X_train_vec.shape}")

# ============================================================
# STEP 6: MODEL TRAINING & COMPARISON
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Training & Comparing Models")
print("=" * 60)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    'Naive Bayes': MultinomialNB(alpha=1.0),
    'Linear SVM': LinearSVC(max_iter=2000, random_state=42),
}

results = {}
best_accuracy = 0
best_model_name = ""
best_model = None

for name, model in models.items():
    print(f"\n🔄 Training {name}...")
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    report = classification_report(y_test, y_pred, target_names=['Negative', 'Neutral', 'Positive'])
    cm = confusion_matrix(y_test, y_pred)

    results[name] = {
        'accuracy': round(acc * 100, 2),
        'f1_score': round(f1 * 100, 2),
        'confusion_matrix': cm.tolist(),
        'report': report,
    }

    print(f"  ✅ Accuracy: {acc*100:.2f}%")
    print(f"  ✅ F1 Score: {f1*100:.2f}%")
    print(f"\n  Classification Report:\n{report}")
    print(f"  Confusion Matrix:\n{cm}\n")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model_name = name
        best_model = model

print(f"\n🏆 BEST MODEL: {best_model_name} (Accuracy: {best_accuracy*100:.2f}%)")

# ============================================================
# STEP 7: EVALUATION CHARTS
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Generating Evaluation Charts")
print("=" * 60)

# --- Chart 7: Model Comparison Bar Chart ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

model_names = list(results.keys())
accuracies = [results[m]['accuracy'] for m in model_names]
f1_scores = [results[m]['f1_score'] for m in model_names]

colors_models = ['#748FFC', '#FF6B6B', '#51CF66']

# Accuracy comparison
bars1 = axes[0].bar(model_names, accuracies, color=colors_models, edgecolor='black', width=0.5)
axes[0].set_title('Model Accuracy Comparison', fontweight='bold')
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_ylim(50, 100)
for bar, val in zip(bars1, accuracies):
    axes[0].text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val}%', ha='center', fontweight='bold')

# F1 Score comparison
bars2 = axes[1].bar(model_names, f1_scores, color=colors_models, edgecolor='black', width=0.5)
axes[1].set_title('Model F1-Score Comparison', fontweight='bold')
axes[1].set_ylabel('F1 Score (%)')
axes[1].set_ylim(50, 100)
for bar, val in zip(bars2, f1_scores):
    axes[1].text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: model_comparison.png")

# --- Chart 8: Confusion Matrices for all models ---
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
labels = ['Negative', 'Neutral', 'Positive']

for idx, (name, color) in enumerate(zip(model_names, ['Reds', 'Oranges', 'Greens'])):
    cm = np.array(results[name]['confusion_matrix'])
    sns.heatmap(
        cm, annot=True, fmt='d', cmap=color,
        xticklabels=labels, yticklabels=labels,
        ax=axes[idx], linewidths=1, linecolor='black'
    )
    axes[idx].set_title(f'{name}\n(Accuracy: {results[name]["accuracy"]}%)', fontweight='bold')
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('Actual')

plt.suptitle('Confusion Matrices — All Models', fontweight='bold', fontsize=18, y=1.02)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: confusion_matrices.png")

# ============================================================
# STEP 8: SAVE MODEL & ARTIFACTS
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Saving Model & Artifacts")
print("=" * 60)

# Save best model
pickle.dump(best_model, open("model.pkl", "wb"))
print(f"✅ Saved best model ({best_model_name}) as model.pkl")

# Save vectorizer
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("✅ Saved vectorizer as vectorizer.pkl")

# Save label map
pickle.dump(label_map, open("label_map.pkl", "wb"))
print("✅ Saved label_map as label_map.pkl")

# Save results JSON for the Streamlit app
results_summary = {
    'best_model': best_model_name,
    'best_accuracy': best_accuracy * 100,
    'models': {}
}
for name in results:
    results_summary['models'][name] = {
        'accuracy': results[name]['accuracy'],
        'f1_score': results[name]['f1_score'],
        'confusion_matrix': results[name]['confusion_matrix'],
    }

with open("model_results.json", "w") as f:
    json.dump(results_summary, f, indent=2)
print("✅ Saved model_results.json")

# ============================================================
# DONE
# ============================================================
print("\n" + "=" * 60)
print("🎉 TRAINING COMPLETE!")
print("=" * 60)
print(f"""
📁 Files Generated:
   ├── model.pkl           (Best trained model: {best_model_name})
   ├── vectorizer.pkl      (TF-IDF vectorizer)
   ├── label_map.pkl       (Label encoding map)
   ├── model_results.json  (Model comparison results)
   └── charts/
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

🚀 Now run: streamlit run app.py
""")
