"""
app.py — Streamlit Dashboard for Twitter Sentiment Analysis
DSBDA Mini Project

Features:
  Tab 1: 📊 EDA Dashboard — Interactive visualizations from the dataset
  Tab 2: 🔍 Analyze Sentiment — Real-time tweet sentiment prediction
  Tab 3: 📈 Model Performance — Model comparison and evaluation metrics
"""

import streamlit as st
import pickle
import json
import os
import re
import time
import numpy as np
from preprocessing import preprocess_text, clean_text
from chatbot import SentimentChatBot

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Twitter Sentiment Analyzer",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS — Premium Dark Theme
# ============================================================
st.markdown("""
<style>
    /* ---- Import Google Font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ---- Global Styles ---- */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ---- Main Header ---- */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 0.5rem;
    }
    .main-header h1 {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1DA1F2, #7C3AED, #F472B6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #9CA3AF;
        font-size: 1.1rem;
        font-weight: 400;
    }

    /* ---- Metric Cards ---- */
    .metric-card {
        background: linear-gradient(135deg, #1E293B, #334155);
        border: 1px solid #475569;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 30px rgba(29, 161, 242, 0.15);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1DA1F2, #60A5FA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        color: #9CA3AF;
        font-size: 0.9rem;
        font-weight: 500;
        margin-top: 0.3rem;
    }

    /* ---- Result Cards ---- */
    .result-positive {
        background: linear-gradient(135deg, #065F46, #047857);
        border: 1px solid #10B981;
        border-radius: 16px;
        padding: 2rem;
        color: white;
        animation: slideUp 0.5s ease;
    }
    .result-negative {
        background: linear-gradient(135deg, #7F1D1D, #991B1B);
        border: 1px solid #EF4444;
        border-radius: 16px;
        padding: 2rem;
        color: white;
        animation: slideUp 0.5s ease;
    }
    .result-neutral {
        background: linear-gradient(135deg, #78350F, #92400E);
        border: 1px solid #F59E0B;
        border-radius: 16px;
        padding: 2rem;
        color: white;
        animation: slideUp 0.5s ease;
    }

    @keyframes slideUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* ---- Tab Styling ---- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
    }

    /* ---- Sidebar Styling ---- */
    .sidebar-header {
        text-align: center;
        padding: 1rem 0;
        border-bottom: 1px solid #334155;
        margin-bottom: 1rem;
    }
    .sidebar-header h2 {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1DA1F2;
    }

    /* ---- Section Headers ---- */
    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #E2E8F0;
        margin: 1.5rem 0 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #1DA1F2;
    }

    /* ---- Footer ---- */
    .footer {
        text-align: center;
        color: #6B7280;
        padding: 2rem 0 1rem;
        font-size: 0.85rem;
    }

    /* ============ AI CHATBOT STYLES ============ */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes glowPulse {
        0%, 100% { box-shadow: 0 0 15px rgba(29,161,242,0.2); }
        50% { box-shadow: 0 0 30px rgba(124,58,237,0.35); }
    }
    @keyframes typingDot {
        0%, 80%, 100% { opacity: 0.3; transform: scale(0.8); }
        40% { opacity: 1; transform: scale(1.2); }
    }
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .chat-container {
        max-width: 800px;
        margin: 0 auto;
        padding: 0.5rem;
    }
    .chat-hero {
        text-align: center;
        padding: 2rem 1rem;
        margin-bottom: 1.5rem;
        background: linear-gradient(135deg, rgba(29,161,242,0.08), rgba(124,58,237,0.08), rgba(244,114,182,0.08));
        border: 1px solid rgba(124,58,237,0.2);
        border-radius: 20px;
        animation: glowPulse 3s ease-in-out infinite;
    }
    .chat-hero h2 {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1DA1F2, #7C3AED, #F472B6);
        background-size: 200% 200%;
        animation: gradientShift 4s ease infinite;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .chat-hero p { color: #9CA3AF; font-size: 0.95rem; }

    .chat-bubble {
        animation: fadeInUp 0.4s ease;
        padding: 1rem 1.25rem;
        border-radius: 18px;
        margin-bottom: 0.75rem;
        max-width: 85%;
        line-height: 1.6;
        font-size: 0.95rem;
    }
    .chat-bubble-user {
        background: linear-gradient(135deg, #1DA1F2, #0C87D4);
        color: white;
        margin-left: auto;
        border-bottom-right-radius: 4px;
        box-shadow: 0 4px 15px rgba(29,161,242,0.25);
    }
    .chat-bubble-bot {
        background: linear-gradient(135deg, #1E293B, #2D3B4F);
        border: 1px solid #3B4C63;
        color: #E2E8F0;
        margin-right: auto;
        border-bottom-left-radius: 4px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .chat-bubble-bot h2, .chat-bubble-bot h3 {
        background: linear-gradient(135deg, #1DA1F2, #7C3AED);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-top: 0.25rem;
    }
    .chat-bubble-bot hr {
        border-color: #3B4C63;
        margin: 0.75rem 0;
    }
    .chat-bubble-bot code {
        background: rgba(29,161,242,0.1);
        color: #60A5FA;
        padding: 0.1rem 0.3rem;
        border-radius: 4px;
        font-size: 0.85rem;
    }
    .chat-bubble-bot details {
        background: rgba(0,0,0,0.15);
        border-radius: 10px;
        padding: 0.5rem 0.75rem;
        margin: 0.5rem 0;
        border: 1px solid #3B4C63;
    }
    .chat-bubble-bot summary {
        cursor: pointer;
        font-weight: 600;
        color: #93C5FD;
    }
    .chat-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
        flex-shrink: 0;
    }
    .chat-avatar-user {
        background: linear-gradient(135deg, #1DA1F2, #0C87D4);
    }
    .chat-avatar-bot {
        background: linear-gradient(135deg, #7C3AED, #A855F7);
    }
    .chat-row {
        display: flex;
        align-items: flex-start;
        gap: 0.6rem;
        margin-bottom: 0.5rem;
        animation: fadeInUp 0.4s ease;
    }
    .chat-row-user {
        flex-direction: row-reverse;
    }
    .chat-quick-btns {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        justify-content: center;
        margin: 1rem 0;
    }
    .sentiment-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 99px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
    }
    .badge-positive { background: rgba(16,185,129,0.2); border: 1px solid #10B981; color: #34D399; }
    .badge-negative { background: rgba(239,68,68,0.2); border: 1px solid #EF4444; color: #F87171; }
    .badge-neutral { background: rgba(245,158,11,0.2); border: 1px solid #F59E0B; color: #FBBF24; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD MODEL & ARTIFACTS
# ============================================================
@st.cache_resource
def load_model():
    model = pickle.load(open("model.pkl", "rb"))
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
    label_map = pickle.load(open("label_map.pkl", "rb"))
    # Reverse label map: {0: 'negative', 1: 'neutral', 2: 'positive'}
    reverse_label_map = {v: k for k, v in label_map.items()}
    return model, vectorizer, label_map, reverse_label_map

@st.cache_data
def load_results():
    with open("model_results.json", "r") as f:
        return json.load(f)

# Check if model files exist
if not os.path.exists("model.pkl"):
    st.error("⚠️ Model not found! Please run `python train_model.py` first to train the model.")
    st.stop()

model, vectorizer, label_map, reverse_label_map = load_model()
results = load_results()

# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="main-header">
    <h1>🐦 Twitter Sentiment Analyzer</h1>
    <p>AI-Powered Sentiment Analysis with NLP & Machine Learning | DSBDA Mini Project</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        <h2>🐦 Sentiment Analyzer</h2>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🧠 Model Info")
    st.info(f"**Best Model:** {results['best_model']}")
    st.info(f"**Accuracy:** {results['best_accuracy']:.2f}%")
    st.info(f"**Features:** TF-IDF (Unigrams + Bigrams)")

    st.markdown("---")
    st.markdown("### 📊 Quick Stats")
    st.metric("Models Trained", "3")
    st.metric("Feature Method", "TF-IDF")
    st.metric("Classes", "3 (Pos/Neu/Neg)")

    st.markdown("---")
    st.markdown("### 🎯 Try Examples")
    example_positive = st.button("😊 Positive Example", use_container_width=True)
    example_negative = st.button("😡 Negative Example", use_container_width=True)
    example_neutral = st.button("😐 Neutral Example", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; color:#6B7280; font-size:0.8rem;">
        Built for DSBDA Mini Project<br>
        Twitter Sentiment Analysis
    </div>
    """, unsafe_allow_html=True)

# Handle sidebar example buttons
if example_positive:
    st.session_state.sample_text = "Amazing flight experience! The crew was so friendly and helpful. Best airline ever! ✈️"
if example_negative:
    st.session_state.sample_text = "Worst airline ever! My flight was cancelled and nobody helped. Terrible customer service. Never flying again!"
if example_neutral:
    st.session_state.sample_text = "The flight from New York to Los Angeles took about 5 hours. It departed on time."

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs(["📊 EDA Dashboard", "🔍 Analyze Sentiment", "📈 Model Performance", "🤖 AI Chatbot"])

# ============================================================
# TAB 1: EDA DASHBOARD
# ============================================================
with tab1:
    st.markdown('<div class="section-header">📊 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    charts_dir = "charts"

    if not os.path.exists(charts_dir):
        st.warning("⚠️ Charts not found! Run `python train_model.py` first to generate EDA charts.")
    else:
        # --- Row 1: Sentiment Distribution ---
        st.markdown("#### 🎯 Sentiment Distribution")
        if os.path.exists(f"{charts_dir}/sentiment_distribution.png"):
            st.image(f"{charts_dir}/sentiment_distribution.png", use_container_width=True)
        st.markdown("""
        > **Insight:** The dataset is **imbalanced** — negative tweets dominate, followed by neutral 
        > and then positive. This is expected since people tend to tweet complaints more than praises.
        """)

        st.markdown("---")

        # --- Row 2: Airline Sentiment + Negative Reasons ---
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### ✈️ Airline-wise Sentiment")
            if os.path.exists(f"{charts_dir}/airline_sentiment.png"):
                st.image(f"{charts_dir}/airline_sentiment.png", use_container_width=True)
            st.markdown("> United and US Airways received the most negative tweets.")

        with col2:
            st.markdown("#### ❌ Top Negative Reasons")
            if os.path.exists(f"{charts_dir}/negative_reasons.png"):
                st.image(f"{charts_dir}/negative_reasons.png", use_container_width=True)
            st.markdown("> Customer service issues and late flights are the top complaints.")

        st.markdown("---")

        # --- Row 3: Word Clouds ---
        st.markdown("#### ☁️ Word Clouds by Sentiment")
        wc_col1, wc_col2, wc_col3 = st.columns(3)

        with wc_col1:
            st.markdown("**😡 Negative**")
            if os.path.exists(f"{charts_dir}/wordcloud_negative.png"):
                st.image(f"{charts_dir}/wordcloud_negative.png", use_container_width=True)

        with wc_col2:
            st.markdown("**😐 Neutral**")
            if os.path.exists(f"{charts_dir}/wordcloud_neutral.png"):
                st.image(f"{charts_dir}/wordcloud_neutral.png", use_container_width=True)

        with wc_col3:
            st.markdown("**😊 Positive**")
            if os.path.exists(f"{charts_dir}/wordcloud_positive.png"):
                st.image(f"{charts_dir}/wordcloud_positive.png", use_container_width=True)

        st.markdown("---")

        # --- Row 4: Tweet Length + Bigrams ---
        col3, col4 = st.columns(2)

        with col3:
            st.markdown("#### 📏 Tweet Length Distribution")
            if os.path.exists(f"{charts_dir}/tweet_length_distribution.png"):
                st.image(f"{charts_dir}/tweet_length_distribution.png", use_container_width=True)
            st.markdown("> Most tweets are between 50-140 characters (old Twitter limit).")

        with col4:
            st.markdown("#### 🔤 Top Bigrams by Sentiment")
            if os.path.exists(f"{charts_dir}/top_bigrams.png"):
                st.image(f"{charts_dir}/top_bigrams.png", use_container_width=True)
            st.markdown("> Bigrams reveal common phrases in each sentiment category.")


# ============================================================
# TAB 2: ANALYZE SENTIMENT
# ============================================================
with tab2:
    st.markdown('<div class="section-header">🔍 Real-time Sentiment Analysis</div>', unsafe_allow_html=True)
    st.markdown("Enter a tweet or any text below and the AI will predict its sentiment.")

    # --- Key Metrics ---
    met_col1, met_col2, met_col3 = st.columns(3)
    with met_col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">3</div>
            <div class="metric-label">Sentiment Classes</div>
        </div>
        """, unsafe_allow_html=True)
    with met_col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{results['best_accuracy']:.1f}%</div>
            <div class="metric-label">Model Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    with met_col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">TF-IDF</div>
            <div class="metric-label">Feature Extraction</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Input Area ---
    default_text = st.session_state.get('sample_text', '')
    user_input = st.text_area(
        "✍️ Enter text to analyze:",
        value=default_text,
        height=120,
        placeholder="Type or paste a tweet here... e.g., 'The flight was delayed by 3 hours, terrible service!'",
        key="tweet_input"
    )

    # Clear sample after using
    if 'sample_text' in st.session_state:
        del st.session_state.sample_text

    analyze_btn = st.button("🚀 Analyze Sentiment", type="primary", use_container_width=True)

    if analyze_btn and user_input.strip():
        with st.spinner("🧠 AI is analyzing your text..."):
            time.sleep(0.8)  # Brief delay for UX

            # Preprocess
            processed = preprocess_text(user_input)

            # Vectorize
            vec = vectorizer.transform([processed])

            # Predict
            prediction = model.predict(vec)[0]
            sentiment = reverse_label_map[prediction]

            # Get confidence (if model supports predict_proba)
            try:
                proba = model.predict_proba(vec)[0]
                confidence = max(proba) * 100
                all_probs = {
                    reverse_label_map[i]: round(p * 100, 2)
                    for i, p in enumerate(proba)
                }
            except AttributeError:
                # LinearSVC doesn't have predict_proba
                decision = model.decision_function(vec)[0]
                # Softmax-like normalization for display
                exp_scores = np.exp(decision - np.max(decision))
                proba = exp_scores / exp_scores.sum()
                confidence = max(proba) * 100
                all_probs = {
                    reverse_label_map[i]: round(p * 100, 2)
                    for i, p in enumerate(proba)
                }

        # --- Display Result ---
        st.markdown("<br>", unsafe_allow_html=True)

        # Sentiment emoji and class
        emoji_map = {'positive': '😊', 'negative': '😡', 'neutral': '😐'}
        color_map = {'positive': 'result-positive', 'negative': 'result-negative', 'neutral': 'result-neutral'}

        st.markdown(f"""
        <div class="{color_map[sentiment]}">
            <h2 style="margin:0; font-size:1.8rem;">
                {emoji_map[sentiment]} Sentiment: {sentiment.upper()}
            </h2>
            <p style="font-size:1.2rem; margin-top:0.5rem;">
                Confidence: <strong>{confidence:.1f}%</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Probability breakdown
        prob_col1, prob_col2, prob_col3 = st.columns(3)

        with prob_col1:
            neg_val = all_probs.get('negative', 0)
            st.metric("😡 Negative", f"{neg_val}%")
            st.progress(int(neg_val))

        with prob_col2:
            neu_val = all_probs.get('neutral', 0)
            st.metric("😐 Neutral", f"{neu_val}%")
            st.progress(int(neu_val))

        with prob_col3:
            pos_val = all_probs.get('positive', 0)
            st.metric("😊 Positive", f"{pos_val}%")
            st.progress(int(pos_val))

        # Show preprocessing details
        with st.expander("🔧 Preprocessing Details"):
            st.markdown(f"**Original Text:** {user_input}")
            st.markdown(f"**Cleaned Text:** {clean_text(user_input)}")
            st.markdown(f"**Processed Text:** {processed}")
            st.markdown(f"**Model Used:** {results['best_model']}")

    elif analyze_btn:
        st.warning("⚠️ Please enter some text to analyze!")


# ============================================================
# TAB 3: MODEL PERFORMANCE
# ============================================================
with tab3:
    st.markdown('<div class="section-header">📈 Model Training Results</div>', unsafe_allow_html=True)

    # --- Model Comparison Table ---
    st.markdown("#### 🏆 Model Comparison")

    model_data = []
    for name, data in results['models'].items():
        badge = " 🏆" if name == results['best_model'] else ""
        model_data.append({
            'Model': f"{name}{badge}",
            'Accuracy (%)': data['accuracy'],
            'F1 Score (%)': data['f1_score'],
        })

    import pandas as pd
    df_models = pd.DataFrame(model_data)
    st.dataframe(
        df_models,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(f"""
    > **Winner:** **{results['best_model']}** with **{results['best_accuracy']:.2f}%** accuracy 
    > was selected as the final model.
    """)

    st.markdown("---")

    # --- Model Comparison Chart ---
    comp_col1, comp_col2 = st.columns(2)

    with comp_col1:
        st.markdown("#### 📊 Accuracy & F1-Score Comparison")
        if os.path.exists("charts/model_comparison.png"):
            st.image("charts/model_comparison.png", use_container_width=True)

    with comp_col2:
        st.markdown("#### 🔢 Confusion Matrices")
        if os.path.exists("charts/confusion_matrices.png"):
            st.image("charts/confusion_matrices.png", use_container_width=True)

    st.markdown("---")

    # --- Technical Details ---
    st.markdown("#### ⚙️ Technical Details")

    tech_col1, tech_col2 = st.columns(2)

    with tech_col1:
        st.markdown("""
        **Data Preprocessing Pipeline:**
        1. ✅ Lowercase conversion
        2. ✅ URL removal
        3. ✅ @mention removal
        4. ✅ Special character removal
        5. ✅ Stopword removal (NLTK)
        6. ✅ Lemmatization (WordNet)
        """)

    with tech_col2:
        st.markdown("""
        **Feature Extraction:**
        - Method: **TF-IDF Vectorizer**
        - Max Features: **5,000**
        - N-grams: **Unigrams + Bigrams**
        - Max DF: **0.7** (ignore too common terms)
        - Min DF: **5** (ignore too rare terms)
        """)

    st.markdown("---")

    # --- DSBDA Concepts Used ---
    st.markdown("#### 📚 DSBDA Concepts Applied")

    concepts = {
        "Data Collection": "Twitter US Airline Sentiment Dataset (14K+ tweets)",
        "Data Cleaning": "Handling missing values, text normalization",
        "EDA": "Sentiment distribution, airline analysis, word clouds, bigrams",
        "Feature Engineering": "TF-IDF vectorization with n-grams",
        "Classification": "Logistic Regression, Naive Bayes, Linear SVM",
        "Model Evaluation": "Accuracy, F1-Score, Confusion Matrix, Classification Report",
        "Model Comparison": "Training & comparing 3 different algorithms",
        "Visualization": "Matplotlib, Seaborn, WordCloud — 10+ charts",
        "Deployment": "Interactive Streamlit web dashboard",
    }

    for concept, detail in concepts.items():
        st.markdown(f"- **{concept}:** {detail}")


# ============================================================
# TAB 4: AI CHATBOT
# ============================================================
with tab4:
    # Initialize chatbot
    bot = SentimentChatBot(model, vectorizer, label_map, reverse_label_map, results)

    # Hero section
    st.markdown("""
    <div class="chat-hero">
        <h2>🤖 SentiBot — AI Sentiment Detective</h2>
        <p>Chat with me! Drop any text and I'll decode its emotions using NLP & Machine Learning.</p>
    </div>
    """, unsafe_allow_html=True)

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        intro = bot.get_intro()
        st.session_state.chat_messages = [
            {
                "role": "bot",
                "content": (
                    f"{intro}\n\n"
                    "I can do some amazing things:\n\n"
                    "🎯 **Analyze sentiment** — just type any text!\n"
                    "📊 **Show confidence scores** with visual breakdowns\n"
                    "🧠 **Explain my reasoning** step by step\n"
                    "💡 **Share fun facts** about sentiment analysis\n\n"
                    "*Go ahead, type anything and I'll tell you how it* ***feels***! 💬"
                ),
                "sentiment": None,
            }
        ]

    # Quick action buttons
    st.markdown("<div class='chat-quick-btns'>", unsafe_allow_html=True)
    qcol1, qcol2, qcol3, qcol4 = st.columns(4)
    with qcol1:
        if st.button("😊 Try Positive", key="chat_pos", use_container_width=True):
            st.session_state.chat_inject = "I had the most wonderful flight experience ever! The crew was fantastic!"
    with qcol2:
        if st.button("😡 Try Negative", key="chat_neg", use_container_width=True):
            st.session_state.chat_inject = "This is the worst airline! My bags were lost and nobody cared!"
    with qcol3:
        if st.button("😐 Try Neutral", key="chat_neu", use_container_width=True):
            st.session_state.chat_inject = "The flight from Dallas to Chicago takes about 2.5 hours."
    with qcol4:
        if st.button("🗑️ Clear Chat", key="chat_clear", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    # Handle injected quick-action messages
    if "chat_inject" in st.session_state:
        inject_text = st.session_state.chat_inject
        del st.session_state.chat_inject
        st.session_state.chat_messages.append({"role": "user", "content": inject_text, "sentiment": None})
        response = bot.respond(inject_text)
        st.session_state.chat_messages.append({
            "role": "bot",
            "content": response["message"],
            "sentiment": response.get("sentiment"),
        })
        st.rerun()

    # Render chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_messages:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="chat-row chat-row-user">
                    <div class="chat-avatar chat-avatar-user">👤</div>
                    <div class="chat-bubble chat-bubble-user">{msg['content']}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                badge = ""
                if msg.get("sentiment"):
                    s = msg["sentiment"]
                    badge = f' <span class="sentiment-badge badge-{s}">{s.upper()}</span>'
                st.markdown(f"""
                <div class="chat-row">
                    <div class="chat-avatar chat-avatar-bot">🤖</div>
                    <div class="chat-bubble chat-bubble-bot">{badge}
                """, unsafe_allow_html=True)
                st.markdown(msg["content"])
                st.markdown("</div></div>", unsafe_allow_html=True)

    # Chat input
    user_input_chat = st.chat_input("💬 Type a tweet, message, or say 'hi'...")

    if user_input_chat:
        st.session_state.chat_messages.append({"role": "user", "content": user_input_chat, "sentiment": None})
        response = bot.respond(user_input_chat)
        st.session_state.chat_messages.append({
            "role": "bot",
            "content": response["message"],
            "sentiment": response.get("sentiment"),
        })
        st.rerun()


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("""
<div class="footer">
    🐦 Twitter Sentiment Analysis | DSBDA Mini Project<br>
    Built with Streamlit, scikit-learn, NLTK & ❤️
</div>
""", unsafe_allow_html=True)
