"""
chatbot.py — AI Sentiment Chatbot Engine
Provides intelligent conversational responses about tweet sentiment analysis.
"""

import random
import time
import numpy as np
from preprocessing import preprocess_text, clean_text


class SentimentChatBot:
    """An intelligent chatbot that analyzes sentiment and provides rich insights."""

    PERSONALITY_INTRO = [
        "Hey there! I'm **SentiBot** 🤖✨ — your AI-powered sentiment detective!",
        "Welcome! I'm **SentiBot** 🧠💬 — I can feel the vibes in any text!",
        "Hi! **SentiBot** here 🐦🔮 — ready to decode emotions in your tweets!",
    ]

    ANALYZING_PHRASES = [
        "🔬 Scanning emotional frequencies...",
        "🧠 Neural pathways activating...",
        "🔮 Reading between the lines...",
        "⚡ Processing linguistic patterns...",
        "🎭 Detecting emotional undertones...",
    ]

    POSITIVE_RESPONSES = [
        "Wow, that's radiating pure positivity! ☀️ The language here is warm, uplifting, and full of good energy.",
        "This text is glowing with positive sentiment! 🌟 I can detect appreciation, satisfaction, and joy.",
        "Sunshine alert! 🌈 This message carries strong positive emotions — happiness and gratitude shine through.",
    ]

    NEGATIVE_RESPONSES = [
        "I'm sensing some frustration here. 😔 The language patterns indicate dissatisfaction and negative sentiment.",
        "This text carries heavy negative energy. 🌧️ I can detect words associated with complaints and displeasure.",
        "Storm clouds detected! ⛈️ The emotional tone here is quite negative — frustration and disappointment are present.",
    ]

    NEUTRAL_RESPONSES = [
        "Interesting — this is quite balanced! ⚖️ The text is factual and emotionally neutral.",
        "I'm reading a calm, neutral tone here. 📊 No strong emotions either way — just pure information.",
        "This is a measured, neutral statement. 🧊 It's informative without leaning positive or negative.",
    ]

    TIPS = [
        "💡 **Did you know?** Negative tweets about airlines are 3x more common than positive ones!",
        "💡 **Fun fact:** The word 'cancelled' is the #1 trigger for negative airline sentiment.",
        "💡 **Tip:** Try comparing 'I love this airline!' vs 'I hate this airline!' to see how the model works.",
        "💡 **Insight:** Our model uses TF-IDF with bigrams — it understands phrases, not just single words!",
        "💡 **Pro tip:** Sarcasm is still one of the hardest things for AI to detect. Try it out!",
        "💡 **Stats:** Our best model achieves 77.6% accuracy across 3 sentiment classes!",
    ]

    FOLLOW_UPS = [
        "Want me to analyze another text? Just type it in! 💬",
        "Got more text to analyze? I'm all ears! 👂",
        "Drop another tweet and I'll decode its emotions! 🎯",
        "Ready for the next one! What else should I analyze? 🚀",
    ]

    GREETINGS = ["hi", "hello", "hey", "sup", "yo", "greetings", "hola", "namaste"]
    HELP_WORDS = ["help", "what can you do", "commands", "features", "how", "guide"]
    ABOUT_WORDS = ["who are you", "about", "what are you", "introduce"]

    def __init__(self, model, vectorizer, label_map, reverse_label_map, results):
        self.model = model
        self.vectorizer = vectorizer
        self.label_map = label_map
        self.reverse_label_map = reverse_label_map
        self.results = results

    def get_intro(self):
        return random.choice(self.PERSONALITY_INTRO)

    def _is_greeting(self, text):
        return any(g in text.lower().split() for g in self.GREETINGS) or text.lower().strip() in self.GREETINGS

    def _is_help(self, text):
        return any(h in text.lower() for h in self.HELP_WORDS)

    def _is_about(self, text):
        return any(a in text.lower() for a in self.ABOUT_WORDS)

    def _predict(self, text):
        processed = preprocess_text(text)
        vec = self.vectorizer.transform([processed])
        prediction = self.model.predict(vec)[0]
        sentiment = self.reverse_label_map[prediction]

        try:
            proba = self.model.predict_proba(vec)[0]
            confidence = max(proba) * 100
            all_probs = {
                self.reverse_label_map[i]: round(p * 100, 2)
                for i, p in enumerate(proba)
            }
        except AttributeError:
            decision = self.model.decision_function(vec)[0]
            exp_scores = np.exp(decision - np.max(decision))
            proba = exp_scores / exp_scores.sum()
            confidence = max(proba) * 100
            all_probs = {
                self.reverse_label_map[i]: round(p * 100, 2)
                for i, p in enumerate(proba)
            }

        return sentiment, confidence, all_probs, processed

    def respond(self, user_message):
        """Generate a rich response for the user's message."""
        text = user_message.strip()
        if not text:
            return {"type": "error", "message": "I need some text to work with! 🤔 Type a tweet or message and I'll analyze it."}

        # Greeting
        if self._is_greeting(text):
            return {
                "type": "greeting",
                "message": (
                    f"{self.get_intro()}\n\n"
                    "I can do some amazing things:\n\n"
                    "🎯 **Analyze sentiment** of any text — just type or paste it!\n"
                    "📊 **Show confidence scores** across positive, negative & neutral\n"
                    "🧠 **Explain my reasoning** with preprocessing details\n"
                    "💡 **Share cool insights** about sentiment analysis\n\n"
                    "Go ahead, type anything and I'll tell you how it *feels*! 💬"
                )
            }

        # Help
        if self._is_help(text):
            return {
                "type": "help",
                "message": (
                    "## 🛠️ What I Can Do\n\n"
                    "| Command | What Happens |\n"
                    "|---------|-------------|\n"
                    "| Type any text | I analyze its sentiment! |\n"
                    "| `hi` / `hello` | I introduce myself |\n"
                    "| `help` | You're looking at it! |\n"
                    "| `about` | Learn about my AI brain |\n\n"
                    "### 🎯 Try These:\n"
                    "- *\"This airline is absolutely amazing!\"*\n"
                    "- *\"My flight was cancelled and nobody helped\"*\n"
                    "- *\"The plane departed at 3pm from JFK\"*\n\n"
                    f"{random.choice(self.TIPS)}"
                )
            }

        # About
        if self._is_about(text):
            return {
                "type": "about",
                "message": (
                    "## 🤖 About SentiBot\n\n"
                    f"I'm powered by **{self.results['best_model']}** trained on **14,000+ airline tweets**.\n\n"
                    "**My Brain:**\n"
                    "- 🧬 **NLP Pipeline:** Tokenization → Stopword Removal → Lemmatization\n"
                    "- 📐 **Feature Extraction:** TF-IDF with Unigrams + Bigrams\n"
                    f"- 🎯 **Accuracy:** {self.results['best_accuracy']:.1f}%\n"
                    "- 🏷️ **Classes:** Positive, Neutral, Negative\n\n"
                    "I was built as part of a **DSBDA Mini Project** to demonstrate\n"
                    "real-world data science and big data analytics! 🎓"
                )
            }

        # Sentiment Analysis
        sentiment, confidence, all_probs, processed = self._predict(text)

        emoji_map = {'positive': '😊', 'negative': '😡', 'neutral': '😐'}
        bar_map = {'positive': '🟢', 'negative': '🔴', 'neutral': '🟡'}

        if sentiment == 'positive':
            flavor = random.choice(self.POSITIVE_RESPONSES)
        elif sentiment == 'negative':
            flavor = random.choice(self.NEGATIVE_RESPONSES)
        else:
            flavor = random.choice(self.NEUTRAL_RESPONSES)

        # Build visual probability bars
        def make_bar(pct):
            filled = int(pct / 5)
            return '█' * filled + '░' * (20 - filled)

        prob_display = ""
        for s in ['positive', 'neutral', 'negative']:
            p = all_probs.get(s, 0)
            prob_display += f"{emoji_map[s]} **{s.capitalize()}:** `{make_bar(p)}` **{p}%**\n"

        message = (
            f"## {emoji_map[sentiment]} Sentiment: **{sentiment.upper()}**\n"
            f"### Confidence: **{confidence:.1f}%**\n\n"
            f"{flavor}\n\n"
            f"---\n"
            f"### 📊 Probability Breakdown\n"
            f"{prob_display}\n"
            f"---\n"
            f"<details><summary>🔧 <b>Preprocessing Details</b></summary>\n\n"
            f"- **Original:** {text}\n"
            f"- **Cleaned:** {clean_text(text)}\n"
            f"- **Processed:** {processed}\n"
            f"- **Model:** {self.results['best_model']}\n\n"
            f"</details>\n\n"
            f"{random.choice(self.TIPS)}\n\n"
            f"*{random.choice(self.FOLLOW_UPS)}*"
        )

        return {
            "type": "analysis",
            "sentiment": sentiment,
            "confidence": confidence,
            "all_probs": all_probs,
            "message": message,
        }
