import pandas as pd
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# Load Excel
df = pd.read_excelr("H:\4. Projects_envs\7. Ai_bible Assistent\te_irv.xlsx", header=4)

df["Text"] = df["Text"].astype(str).str.replace("¶", "", regex=False)

df["full_text"] = (
    df["Book Name"].astype(str) + " " +
    df["Chapter"].astype(str) + ":" +
    df["Verse"].astype(str) + " - " +
    df["Text"]
)

chunks = df["full_text"].tolist()

# Load model
model = SentenceTransformer("intfloat/multilingual-e5-large")

# Create embeddings
embeddings = model.encode(chunks, convert_to_numpy=True)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save FAISS index
faiss.write_index(index, "index.faiss")

# Save metadata
with open("metadata.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("FAISS index + metadata saved successfully!")