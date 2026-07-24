import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from audiorecorder import audiorecorder
import speech_recognition as sr

# -----------------------------------
# Page Config
# -----------------------------------
st.set_page_config(
    page_title="Emotion Recognition AI",
    page_icon="🎭",
    layout="centered"
)

st.title("🎭 Text & Voice Emotion Recognition")
st.write("Enter text or record your voice to detect emotion.")

# -----------------------------------
# Hugging Face Model
# -----------------------------------
MODEL_PATH = "muneeba1/text_emotion_model"

# -----------------------------------
# Load Model
# -----------------------------------
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# -----------------------------------
# Voice to Text
# -----------------------------------
def voice_to_text():

    audio = audiorecorder(
        "🎤 Start Recording",
        "⏹ Stop Recording"
    )

    if len(audio) > 0:

        audio.export("voice.wav", format="wav")

        recognizer = sr.Recognizer()

        with sr.AudioFile("voice.wav") as source:
            audio_data = recognizer.record(source)

        try:
            text = recognizer.recognize_google(audio_data)
            return text

        except Exception:
            st.error("Could not recognize voice.")
            return ""

    return ""

# -----------------------------------
# Predict Emotion
# -----------------------------------
def predict_emotion(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=1).item()

    labels = {
        0: "Sadness 😢",
        1: "Joy 😊",
        2: "Love ❤️",
        3: "Anger 😡",
        4: "Fear 😨",
        5: "Surprise 😲",
        6: "Neutral 😐",
        7: "Disgust 🤢",
        8: "Excitement 🤩"
    }

    return labels.get(prediction, "Unknown Emotion")

# -----------------------------------
# Input Selection
# -----------------------------------
choice = st.radio(
    "Choose Input",
    [
        "⌨️ Text Input",
        "🎤 Voice Input"
    ]
)

text = ""

if choice == "⌨️ Text Input":

    text = st.text_area(
        "Enter your text"
    )

else:

    voice = voice_to_text()

    if voice:
        st.success("Converted Text")
        st.write(voice)
        text = voice

# -----------------------------------
# Analyze Button
# -----------------------------------
if st.button("🔍 Analyze Emotion"):

    if text.strip():

        emotion = predict_emotion(text)

        st.success(f"Detected Emotion: {emotion}")

    else:

        st.warning("Please enter text or record your voice.")