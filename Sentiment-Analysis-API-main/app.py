from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


app = Flask(__name__)
CORS(app)

# =========================
# Load Model & Vectorizer
# =========================
model = pickle.load(open('model.pkl', 'rb'))
ngram_vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# =========================
# Cleaning
# =========================
def clean_text(text):
    text = str(text)

    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = text.lower()
    text = re.sub(r"[^a-z\s']", '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text

# =========================
# Preprocessing
# =========================
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

stop_words.discard('not')
stop_words.discard('no')

def preprocess_text(text):
    tokens = word_tokenize(str(text))

    tokens = [
        t.lower() for t in tokens
        if t.lower() not in stop_words
        and t not in string.punctuation
        and not t.isdigit()
        and len(t) > 2
    ]

    tokens = [lemmatizer.lemmatize(t, pos='v') for t in tokens]

    return tokens

# =========================
# Home Route
# =========================
@app.route('/')
def home():
    return render_template('index.html')

# =========================
# Predict API
# =========================
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json.get('text')

    # 1. Clean
    cleaned = clean_text(data)

    # 2. Preprocess
    tokens = preprocess_text(cleaned)
    processed_str = ' '.join(tokens)

    # 3. Vectorize
    vectorized = ngram_vectorizer.transform([processed_str])

    # 4. Predict
    pred = model.predict(vectorized)[0]

    sentiment = "positive" if pred == 1 else "negative"

    return jsonify({
        "sentiment": sentiment
    })

# =========================
# Run
# =========================
if __name__ == '__main__':
    app.run(debug=True)