import streamlit as st
import joblib
import re

# Load trained model and TF-IDF vectorizer
model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf.pkl")

st.title("Fake News Detection System")
st.write("Enter news content to check whether it is Fake or Real")

news_text = st.text_area("News Text")

if st.button("Check News"):
    if news_text.strip() == "":
        st.warning("Please enter some text")
    else:
        news_text = news_text.lower()
        news_text = re.sub('[^a-zA-Z]', ' ', news_text)

        news_vector = tfidf.transform([news_text])
        prediction = model.predict(news_vector)

        if prediction[0] == 1:
            st.success("✅ Real News")
        else:
            st.error("❌ Fake News")
