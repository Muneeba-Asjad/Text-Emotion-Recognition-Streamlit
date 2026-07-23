import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from audiorecorder import audiorecorder
import speech_recognition as sr


st.set_page_config(
    page_title="Emotion Recognition AI",
    page_icon="🎭"
)


st.title("🎭 Text & Voice Emotion Recognition")
st.write("Enter text or record your voice to detect emotion.")


# -----------------------------
# MODEL PATH
# -----------------------------
# Apne Hugging Face model repo ka naam yahan likhna hai
MODEL_PATH = "Muneeba-Asjad/text-emotion-model"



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
# Voice to Text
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

        r = sr.Recognizer()


        with sr.AudioFile("voice.wav") as source:

            audio_data = r.record(source)


        try:
            return r.recognize_google(audio_data)

        except:
            return None

    return None



# -----------------------------
# Prediction
# -----------------------------
def predict_emotion(text):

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


    return labels.get(
        prediction,
        "Unknown Emotion"
    )



# -----------------------------
# Input
# -----------------------------
choice = st.radio(
    "Choose Input:",
    [
        "⌨️ Text Input",
        "🎤 Voice Input"
    ]
)


text = ""


if choice == "⌨️ Text Input":

    text = st.text_area(
        "Enter your text:"
    )


else:

    voice = voice_to_text()

    if voice:

        st.success("Converted Text:")
        st.write(voice)

        text = voice



# -----------------------------
# Button
# -----------------------------
if st.button("🔍 Analyze Emotion"):

    if text.strip():

        result = predict_emotion(text)

        st.success(
            f"Detected Emotion: {result}"
        )

    else:

        st.error(
            "Please enter text or record voice."
        )