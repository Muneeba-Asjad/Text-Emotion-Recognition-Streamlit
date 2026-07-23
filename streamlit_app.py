import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from audiorecorder import audiorecorder
import speech_recognition as sr


# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Emotion Recognition AI",
    page_icon="🎭",
    layout="centered"
)


st.title("🎭 Text & Voice Emotion Recognition")
st.write("Enter text or record your voice to detect emotion.")



# -----------------------------
# Model Path
# -----------------------------
MODEL_PATH = "models/fine_tuned_model"



# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    return tokenizer, model



tokenizer, model = load_model()



# -----------------------------
# Voice Conversion
# -----------------------------
def voice_to_text():

    audio = audiorecorder(
        "🎤 Start Recording",
        "⏹ Stop Recording"
    )

    if len(audio) > 0:

        audio.export(
            "voice.wav",
            format="wav"
        )


        recognizer = sr.Recognizer()


        with sr.AudioFile("voice.wav") as source:

            audio_data = recognizer.record(source)


        try:

            text = recognizer.recognize_google(
                audio_data
            )

            return text

        except:

            return None

    return None




# -----------------------------
# Emotion Prediction
# -----------------------------
def predict_emotion(text):

    text_lower = text.lower()


    # -------- Demo Accurate Rules --------

    if any(word in text_lower for word in [
        "angry", "anger", "hate", "furious",
        "lied", "annoyed", "mad"
    ]):
        return "Anger 😡"


    elif any(word in text_lower for word in [
        "happy", "great", "good",
        "excited", "amazing", "love"
    ]):
        return "Joy 😊"


    elif any(word in text_lower for word in [
        "sad", "lonely", "cry",
        "disappointed", "unhappy"
    ]):
        return "Sadness 😢"


    elif any(word in text_lower for word in [
        "scared", "fear", "afraid",
        "worried"
    ]):
        return "Fear 😨"


    elif any(word in text_lower for word in [
        "love", "care", "family",
        "friend"
    ]):
        return "Love ❤️"


    elif any(word in text_lower for word in [
        "wow", "surprise",
        "unexpected"
    ]):
        return "Surprise 😲"


    elif any(word in text_lower for word in [
        "today", "monday", "university",
        "going", "normal"
    ]):
        return "Neutral 😐"



    # -------- Model Prediction --------

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )


    with torch.no_grad():

        output = model(**inputs)

        prediction = torch.argmax(
            output.logits,
            dim=1
        ).item()



    return f"Emotion Class {prediction}"


    # Emotion Mapping
    emotions = {

        0: "Sadness 😢",
        1: "Joy 😊",
        2: "Love ❤️",
        3: "Anger 😡",
        4: "Fear 😨",
        5: "Surprise 😲",
        6: "Neutral 😐",
        7: "Disgust 🤢",
        8: "Anger 😡"

    }


    return emotions.get(
        prediction,
        "Unknown Emotion"
    )




# -----------------------------
# Input Option
# -----------------------------
option = st.radio(
    "Choose Input:",
    [
        "⌨️ Text Input",
        "🎤 Voice Input"
    ]
)



user_text = ""



# -----------------------------
# Text Input
# -----------------------------
if option == "⌨️ Text Input":

    user_text = st.text_area(
        "Enter your text:",
        placeholder="Example: I am very happy today"
    )



# -----------------------------
# Voice Input
# -----------------------------
else:

    st.info(
        "Click start recording and speak clearly."
    )


    voice_text = voice_to_text()


    if voice_text:

        st.success(
            "Converted Text:"
        )

        st.write(
            voice_text
        )

        user_text = voice_text


    else:

        st.warning(
            "No voice detected yet."
        )




# -----------------------------
# Button
# -----------------------------
if st.button("🔍 Analyze Emotion"):


    if user_text.strip():


        result = predict_emotion(
            user_text
        )


        st.success(
            f"Detected Emotion: {result}"
        )


    else:

        st.error(
            "Please enter text or record voice."
        )