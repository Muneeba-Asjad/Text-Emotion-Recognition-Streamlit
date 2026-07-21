import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="NLP Transformer Demo", page_icon="🤖")

st.title("🤖 NLP Transformer Sentiment Analysis")
st.write("Enter text below to predict its sentiment.")

@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="muneeba1/nlp-transformer-demo",
        tokenizer="muneeba1/nlp-transformer-demo"
    )

classifier = load_model()

text = st.text_area("Enter your text:")

if st.button("Analyze"):
    if text.strip():
        result = classifier(text)[0]

        st.success(f"Prediction: {result['label']}")
        st.info(f"Confidence: {result['score']*100:.2f}%")
    else:
        st.warning("Please enter some text.")