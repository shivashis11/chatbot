"""
preprocessing.py — Text Preprocessing Pipeline for Twitter Sentiment Analysis
DSBDA Mini Project

This module provides functions to clean and preprocess raw tweet text
for NLP-based sentiment classification.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (only once)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)


def clean_text(text):
    """
    Basic text cleaning:
    - Lowercase conversion
    - Remove URLs, mentions, hashtags symbol, special chars
    - Remove extra whitespace
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    # Remove user @ mentions
    text = re.sub(r'@\w+', '', text)
    # Remove hashtag symbol but keep the text
    text = re.sub(r'#', '', text)
    # Remove RT (retweet indicator)
    text = re.sub(r'\brt\b', '', text)
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def preprocess_text(text):
    """
    Full NLP preprocessing pipeline:
    1. Clean text (remove noise)
    2. Tokenize
    3. Remove stopwords
    4. Lemmatize tokens
    """
    text = clean_text(text)
    
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    # Tokenize
    tokens = text.split()
    
    # Remove stopwords and lemmatize
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 2
    ]
    
    return ' '.join(tokens)
