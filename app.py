import streamlit as st
import pickle
import re

# Load the saved model and vectorizer
model = pickle.load(open('sentiment_lr_model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

def clean_tweet(text):
    text = re.sub(r'\&\w*;', '', text)
    text = re.sub(r'@[\w]*', '', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text.lower().strip()

# UI Layout
st.title("🐦 Twitter Sentiment Analyzer")
st.write("Enter a tweet below to see if it's Positive or Negative!")

user_input = st.text_area("Your Tweet:", placeholder="Type something here...")

if st.button("Analyze"):
    if user_input:
        cleaned = clean_tweet(user_input)
        vec_input = vectorizer.transform([cleaned])
        prediction = model.predict(vec_input)[0]
        prob = model.predict_proba(vec_input).max()
        
        if prediction == "Positive":
            st.success(f"Result: {prediction} (Confidence: {prob*100:.2f}%)")
        else:
            st.error(f"Result: {prediction} (Confidence: {prob*100:.2f}%)")
    else:
        st.warning("Please enter some text first.")
