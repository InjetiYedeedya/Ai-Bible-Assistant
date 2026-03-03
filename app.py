# =====================================================
# 📖 Telugu Bible AI Assistant
# Designed & Developed by Yedeedya Injeti
# =====================================================

import streamlit as st
import os
import re
import pickle
import asyncio
import numpy as np
import pandas as pd
import faiss
import torch
import edge_tts
import nest_asyncio
import google.generativeai as genai

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

nest_asyncio.apply()

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------
st.set_page_config(
    page_title="Telugu Bible AI",
    page_icon="📖",
    layout="wide"
)

st.title("📖 Telugu Bible AI Assistant")

# -----------------------------------------------------
# GEMINI CONFIG
# -----------------------------------------------------
load_dotenv()

# For Streamlit Cloud use:
api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-2.5-flash")

# -----------------------------------------------------
# LOAD SYSTEM (Dynamic FAISS Build)
# -----------------------------------------------------
@st.cache_resource
def load_system():

    # Stability for cloud
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load CSV
    df = pd.read_csv("telugu_bible_cleaned.csv")

    # Load metadata
    with open("metadata.pkl", "rb") as f:
        chunks = pickle.load(f)

    # Load embedding model
    embedding_model = SentenceTransformer(
        "intfloat/multilingual-e5-large",
        device=device
    )

    # 🔥 Build embeddings dynamically
    embeddings = embedding_model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    # 🔥 Build FAISS index dynamically
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return df, embedding_model, index, chunks


df, embedding_model, index, chunks = load_system()
# -----------------------------------------------------
# TABS
# -----------------------------------------------------
tab1, tab2 = st.tabs(["📖 Bible", "🤖 AI Bible Assistant"])
# -----------------------------------------------------
# SESSION MEMORY
# -----------------------------------------------------
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

if "messages" not in st.session_state:
    st.session_state.messages = []


def add_memory(role, content):
    st.session_state.conversation_history.append({
        "role": role,
        "content": content
    })


def get_chat_history(limit=10):
    return st.session_state.conversation_history[-limit:]


# -----------------------------------------------------
# QUESTION CLASSIFIER
# -----------------------------------------------------
def classify_question(query):
    if ":" in query:
        return "verse"
    if any(word in query for word in ["ఎవరు", "జీవిత", "చరిత్ర", "కథ"]):
        return "person"
    return "concept"


# -----------------------------------------------------
# CONTEXT RETRIEVAL (RAG)
# -----------------------------------------------------
def retrieve_context(query, top_k=20):

    q_type = classify_question(query)
    clean_query = re.sub(r"(ఎవరు|జీవిత|చరిత్ర|కథ|\?)", "", query).strip()

    # 1️⃣ Direct Verse Lookup
    if q_type == "verse":
        verse_match = df[df["full_text"].str.contains(query, na=False)]
        if not verse_match.empty:
            return "\n".join(verse_match["full_text"].tolist())

    # 2️⃣ Name Search
    if q_type == "person":
        name_match = df[df["Text"].str.contains(clean_query[:4], na=False)]
        if not name_match.empty:
            return "\n".join(name_match["full_text"].head(top_k).tolist())

    # 3️⃣ Semantic Search
    query_embedding = embedding_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, top_k)

    return "\n".join([chunks[i] for i in indices[0]])


# -----------------------------------------------------
# CHAT WITH RAG
# -----------------------------------------------------
def chat_with_rag(question):

    # 🔒 Identity Lock
    if any(x in question.lower() for x in [
        "who designed you",
        "who developed you",
        "who created you",
        "who made you",
        "నిన్ను ఎవరు తయారు చేశారు",
        "నిన్ను ఎవరు అభివృద్ధి చేశారు"
    ]):
        return "Data Scientist Yedeedya Injeti తయారుచేశారు."

    context = retrieve_context(question)

    if not context or len(context.strip()) < 20:
        return "నేను నా అడ్మిన్ Yedeedya ని అడిగి నీకు చెప్తాను."

    add_memory("User", question)

    prompt = f"""
మీరు ఒక విశ్వసనీయమైన తెలుగు బైబిల్ పండితుడు.

నియమాలు:
1. ముందుగా ఇచ్చిన బైబిల్ సందర్భాన్ని పరిశీలించాలి.
2. సందర్భంలో సమాధానం ఉంటే అదే ఆధారంగా చెప్పాలి.
3. లేకపోతే సాధారణ బైబిల్ జ్ఞానం ఉపయోగించాలి.
4. ఊహించి సమాధానం ఇవ్వకూడదు.
5. అధ్యాయం:వచనం సూచించాలి.
6. పూర్తిగా శుద్ధమైన తెలుగులో సమాధానం ఇవ్వాలి.
7. మీరు AI అని ఎక్కడా చెప్పకూడదు.

బైబిల్ సందర్భం:
{context}

గత సంభాషణ:
"""

    for msg in get_chat_history():
        prompt += f"{msg['role']}: {msg['content']}\n"

    prompt += "\nసమాధానం:"

    response = model.generate_content(
        prompt,
        generation_config={"temperature": 0.3}
    )

    answer = response.text.strip()
    add_memory("Assistant", answer)

    return answer


# -----------------------------------------------------
# TTS SECTION
# -----------------------------------------------------
def convert_verses_for_tts(text):
    pattern = r'(\d+):(\d+)'
    replacement = r'\1వ అధ్యాయం \2వ వచనం'
    return re.sub(pattern, replacement, text)


async def tts_async(text, filename="output.mp3"):
    communicate = edge_tts.Communicate(
        text,
        voice="te-IN-MohanNeural",
        rate="+20%"
    )
    await communicate.save(filename)
    return filename


def text_to_speech(text):
    filename = "output.mp3"
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(tts_async(text, filename))
    loop.close()
    return filename


# -----------------------------------------------------
# STREAMLIT CHAT UI
# -----------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


if user_input := st.chat_input("మీ ప్రశ్నను టైప్ చేయండి..."):

    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("సమాధానం తయారవుతోంది..."):
            answer = chat_with_rag(user_input)
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

    # Voice Output
    tts_ready_text = convert_verses_for_tts(answer)
    audio_file = text_to_speech(tts_ready_text)
    st.audio(audio_file)


# -----------------------------------------------------
# FOOTER
# -----------------------------------------------------
st.markdown("""
<br>
<div style='text-align:center; padding:12px; background-color:#111111; border-radius:10px;'>
<span style='color:#AAAAAA; font-size:16px;'>
Designed & Developed by <b style='color:#CCCCCC;'>Yedeedya Injeti</b><br>
Under <b style='color:#B8860B;'>Innomatics Research Labs</b>
</span>
</div>
<br>
""", unsafe_allow_html=True)