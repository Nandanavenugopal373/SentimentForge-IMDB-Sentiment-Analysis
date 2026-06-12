import re
import nltk
from nltk.corpus import stopwords

import streamlit as st
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download stopwords (first run only)
nltk.download('stopwords')

# Stopwords
stop_words = set(stopwords.words('english'))

# Keep important sentiment words
stop_words.discard('not')
stop_words.discard('no')
stop_words.discard('nor')

# Text cleaning function
def clean_text(text):

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Convert to lowercase
    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Split into words
    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Remove single-letter words
    words = [word for word in words if len(word) > 1]

    return " ".join(words)

# Load model
model = load_model("bilstm_model.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Streamlit UI
st.title("🎬 IMDB Sentiment Analysis")
st.write("Enter a movie review and predict whether it is Positive or Negative.")

review = st.text_area("Enter a movie review")

if st.button("Predict"):

    if review.strip() == "":
        st.warning("Please enter a review.")
    else:

        # Apply preprocessing
        cleaned_review = clean_text(review)

        # Convert text to sequence
        sequence = tokenizer.texts_to_sequences([cleaned_review])

        # Pad sequence
        padded = pad_sequences(
            sequence,
            maxlen=500,
            padding='post',
            truncating='post'
        )

        # Prediction
        prediction = model.predict(padded, verbose=0)[0][0]

        if prediction >= 0.5:
            st.success("Positive Review")
            st.write(f"Confidence Score: {prediction:.2%}")
        else:
            st.error("Negative Review")
            st.write(f"Confidence Score: {(1 - prediction):.2%}")