import streamlit as st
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

st.set_page_config(
    page_title="PDF Q&A Bot",
    page_icon="📚",
    layout="centered"
)

st.markdown("""
<style>
* { font-family: 'DM Sans', sans-serif !important; }
.stApp { background-color: #0d0d0f; }
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.stChatMessage {
    background: #141416 !important;
    border: 1px solid #2a2a2e !important;
    border-radius: 12px !important;
    margin-bottom: 8px !important;
}
.stChatInput input {
    background: #141416 !important;
    border: 1px solid #2a2a2e !important;
    border-radius: 12px !important;
    color: #f0f0f0 !important;
}
.stButton button {
    background: #141416 !important;
    border: 1px solid #7c6af7 !important;
    color: #a89ef5 !important;
    border-radius: 10px !important;
    width: 100% !important;
}
hr { border-color: #2a2a2e !important; }

/* Hide avatars */
[data-testid="stChatMessageAvatarAssistant"] {display: none !important;}
[data-testid="stChatMessageAvatarUser"] {display: none !important;}
.stChatMessage > div:first-child {display: none !important;}
[class*="avatar"] {display: none !important;}
[class*="Avatar"] {display: none !important;}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div style="text-align:center;padding:20px 0 10px">
    <div style="font-size:2.5rem;font-weight:800;
    background:linear-gradient(135deg,#7c6af7,#4fc3f7);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent">
        📚 PDF Q&A Bot
    </div>
    <div style="color:#888;font-size:0.9rem;margin-top:4px">
        Upload any PDF and ask questions about it!
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()

# Upload button on main page
uploaded_file = st.file_uploader(
    "📄 Upload your PDF here",
    type="pdf"
)

if uploaded_file:
    with st.spinner("Processing your PDF..."):
        reader = PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text()

        def split_chunks(text, size=500):
            words = text.split()
            chunks = []
            for i in range(0, len(words), size):
                chunks.append(" ".join(words[i:i+size]))
            return chunks

        chunks = split_chunks(text)
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(chunks)
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings))

        st.session_state.chunks = chunks
        st.session_state.index = index
        st.session_state.model = model

    st.success(f"✅ PDF processed! {len(chunks)} chunks ready. Ask your questions!")
    st.divider()

    # Quick questions
    st.markdown("**Quick Questions:**")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("What is the main objective?"):
            st.session_state.quick = "What is the main objective?"
    with col2:
        if st.button("What technologies are used?"):
            st.session_state.quick = "What technologies are used?"
    col3, col4 = st.columns(2)
    with col3:
        if st.button("What is the conclusion?"):
            st.session_state.quick = "What is the conclusion?"
    with col4:
        if st.button("What is the total cost?"):
            st.session_state.quick = "What is the total cost?"

    st.divider()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.session_state.pop("quick", None) or st.chat_input("Ask anything about your PDF...")

    if prompt and "chunks" in st.session_state:
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.spinner("Searching PDF..."):
                q_embed = st.session_state.model.encode([prompt])
                distances, indices = st.session_state.index.search(
                    np.array(q_embed), k=3
                )
                relevant = ""
                for i in indices[0]:
                    relevant += st.session_state.chunks[i] + "\n\n"

                ai_prompt = f"""Answer the question based on this context from the PDF.

Context:
{relevant}

Question: {prompt}

Answer clearly:"""

                data = {"contents": [{"parts": [{"text": ai_prompt}]}]}
                response = requests.post(url, json=data)
                result = response.json()

                if "candidates" in result:
                    answer = result["candidates"][0]["content"]["parts"][0]["text"]
                else:
                    answer = "Rate limit reached. Please wait a minute and try again!"

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
        st.rerun()

else:
    st.markdown("""
    <div style="text-align:center;padding:40px;color:#888">
        <div style="font-size:4rem">📄</div>
        <div style="font-size:1.2rem;margin-top:10px">Upload a PDF to get started!</div>
        <div style="font-size:0.9rem;margin-top:5px;color:#555">
            Ask any question and AI will find the answer from your document
        </div>
    </div>
    """, unsafe_allow_html=True)