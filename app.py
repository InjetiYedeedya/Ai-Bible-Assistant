# =====================================================
# 📖 Telugu Bible AI Assistant
# Designed & Developed by Yedeedya Injeti
# =====================================================

import streamlit as st
import numpy as np
import faiss
import pickle
import torch
import os
import re
import asyncio
import edge_tts
import google.generativeai as genai

from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------
st.set_page_config(page_title="Telugu Bible AI", page_icon="📖", layout="wide")

st.title("📖 Telugu Bible AI Assistant")
st.markdown("Designed & Developed by **Yedeedya Injeti**")
st.divider()

# -----------------------------------------------------
# LOAD ENV
# -----------------------------------------------------
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# -----------------------------------------------------
# LOAD FAISS INDEX + EMBEDDINGS
# -----------------------------------------------------
@st.cache_resource
def load_rag():
    index = faiss.read_index("index.faiss")

    with open("metadata.pkl", "rb") as f:
        chunks = pickle.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    embedding_model = SentenceTransformer(
        "intfloat/multilingual-e5-large",
        device=device
    )

    return index, chunks, embedding_model


index, chunks, embedding_model = load_rag()

# -----------------------------------------------------
# SESSION MEMORY
# -----------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -----------------------------------------------------
# CLASSIFIER
# -----------------------------------------------------
def classify_question(query):
    if ":" in query:
        return "verse"
    if any(word in query for word in ["ఎవరు", "జీవిత", "చరిత్ర", "కథ"]):
        return "person"
    return "concept"

# -----------------------------------------------------
# RETRIEVE CONTEXT
# -----------------------------------------------------
def retrieve_context(query, top_k=15):

    q_type = classify_question(query)

    # Direct match
    if q_type == "verse":
        matches = [c for c in chunks if query in c]
        if matches:
            return "\n".join(matches[:top_k])

    # Person match
    if q_type == "person":
        keyword = query[:4]
        matches = [c for c in chunks if keyword in c]
        if matches:
            return "\n".join(matches[:top_k])

    # Semantic search
    query_embedding = embedding_model.encode([query])
    distances, indices = index.search(np.array(query_embedding), top_k)

    return "\n".join([chunks[i] for i in indices[0]])

# -----------------------------------------------------
# GEMINI MODEL
# -----------------------------------------------------
model = genai.GenerativeModel("gemini-2.5-flash")

def chat_with_rag(question):

    # Identity override
    if any(x in question.lower() for x in [
        "who designed you",
        "who developed you",
        "who created you"
    ]):
        return "నన్ను డేటా సైంటిస్ట్ యెదీద్యా ఇంజేటి రూపకల్పన చేసి అభివృద్ధి చేశారు."

    context = retrieve_context(question)

    prompt = f"""
మీరు ఒక తెలుగు బైబిల్ పండితుడు.

క్రింది బైబిల్ సందర్భం ఆధారంగా సమాధానం ఇవ్వండి.
సందర్భంలో లేకపోతే మీ బైబిల్ జ్ఞానాన్ని ఉపయోగించండి.
సాధ్యమైనప్పుడు అధ్యాయం:వచనం సూచించండి.
సమాధానం పూర్తిగా తెలుగులో ఇవ్వండి.

బైబిల్ సందర్భం:
{context}

ప్రశ్న:
{question}

సమాధానం:
"""

    response = model.generate_content(
        prompt,
        generation_config={"temperature": 0.3}
    )

    return response.text

# -----------------------------------------------------
# YOUR VOICE CODE (FIXED SAFE VERSION)
# -----------------------------------------------------
# -----------------------------------------------------
# TEXT TO SPEECH (TTS) - USING GOOGLE TTS (STABLE)
# -----------------------------------------------------
from gtts import gTTS
import tempfile
import os

# -----------------------------------------------------
# TEXT TO SPEECH (TTS) - EDGE TTS (MOHAN VOICE)
# -----------------------------------------------------
import edge_tts
import asyncio
import re

def convert_verses_for_tts(text):
    # Converts "3:16" to "3వ అధ్యాయం 16వ వచనం"
    pattern = r'(\d+):(\d+)'
    replacement = r'\1వ అధ్యాయం \2వ వచనం'
    return re.sub(pattern, replacement, text)

def text_to_speech(text, filename="output.mp3", rate="+20%"):
    # ముందుగా వచనాలను (verses) చదవడానికి వీలుగా మార్చడం
    text = convert_verses_for_tts(text)

    async def _run():
        communicate = edge_tts.Communicate(
            text,
            voice="te-IN-MohanNeural",
            rate=rate
        )
        await communicate.save(filename)

    try:
        # Streamlit లో asyncio ఎర్రర్స్ రాకుండా ఉండటానికి ఈ try-except వాడుతున్నాం
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
        loop.run_until_complete(_run())
        return filename

    except Exception as e:
        st.error("వాయిస్ జనరేషన్ విఫలమైంది (Voice generation failed).")
        st.error(str(e))
        return None

# -----------------------------------------------------
# CHAT UI
# -----------------------------------------------------
for role, message in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(message)

user_input = st.chat_input("మీ ప్రశ్నను ఇక్కడ టైప్ చేయండి...")

if user_input:

    with st.chat_message("user"):
        st.write(user_input)

    answer = chat_with_rag(user_input)

    st.session_state.chat_history.append(("user", user_input))
    st.session_state.chat_history.append(("assistant", answer))

    with st.chat_message("assistant"):
        st.write(answer)

        audio_file = text_to_speech(answer)

        if audio_file:
            st.audio(audio_file)