import os
import requests
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

load_dotenv()

api_key = os.environ.get("GEMINI_API_KEY")
url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"

print("Loading PDF...")
reader = PdfReader("AI - teacher base paper.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text()
print(f"PDF loaded! Total characters: {len(text)}")

def split_into_chunks(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

chunks = split_into_chunks(text)
print(f"Split into {len(chunks)} chunks!")

print("Creating embeddings...")
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(chunks)
print("Embeddings created!")

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))
print("Vector database ready!")

def ask_pdf(question):
    question_embedding = model.encode([question])
    distances, indices = index.search(np.array(question_embedding), k=3)
    
    relevant_chunks = ""
    for i in indices[0]:
        relevant_chunks += chunks[i] + "\n\n"
    
    prompt = f"""You are a helpful assistant. Answer the question based on the context below.
    
Context from PDF:
{relevant_chunks}

Question: {question}

Answer based only on the context provided:"""
    
    data = {
        "contents": [{"parts": [{"text": prompt}]}]
    }
    
    response = requests.post(url, json=data)
    result = response.json()
    
    if "candidates" in result:
        return result["candidates"][0]["content"]["parts"][0]["text"]
    else:
        return "Error: " + str(result)

print("\n🤖 PDF Q&A Bot Ready!")
print("Ask questions about your PDF!")
print("Type 'quit' to exit\n")

while True:
    question = input("You: ")
    if question == "quit":
        break
    answer = ask_pdf(question)
    print("Bot:", answer)
    print()