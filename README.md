# 📚 PDF Q&A Bot — RAG System

![Python](https://img.shields.io/badge/Python-3.10-blue)
![RAG](https://img.shields.io/badge/AI-RAG%20System-purple)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS-yellow)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

## 🚀 Live Demo
👉 **[Try it here](https://pdf-app-bot-fodxdwzuzndkmts8gxnsom.streamlit.app)**

## 📌 About
PDF Q&A Bot is a Retrieval Augmented Generation (RAG) system that lets you upload any PDF and ask questions about it. The AI finds the most relevant sections and answers accurately from your document.

## ✨ Features
- 📄 Upload any PDF document
- 🔍 Semantic search using FAISS vector database
- 🧠 Accurate answers using Google Gemini API
- ⚡ Fast retrieval using Sentence Transformers
- 🎨 Clean dark UI with quick question buttons

## 🔄 How RAG Works
1. LOAD — Read PDF document
2. CHUNK — Split into small pieces
3. EMBED — Convert to vectors
4. SEARCH — Find relevant chunks
5. ANSWER — Generate accurate response

## 🛠️ Tech Stack
| Technology | Purpose |
|-----------|---------|
| Python | Backend logic |
| FAISS | Vector database |
| Sentence Transformers | Text embeddings |
| Google Gemini API | Answer generation |
| Streamlit | Web interface |

## 📦 Installation
git clone https://github.com/Arun93444/pdf-qa-bot
cd pdf-qa-bot
pip install -r requirements.txt

## ⚙️ Setup
Create a .env file:
GEMINI_API_KEY=your-key-here

## 🚀 Run
streamlit run app.py

## 👨‍💻 Built By
**Arun Prasath M** — AI & Data Science Engineer
- LinkedIn: linkedin.com/in/arun-prasath-7366b2265
- GitHub: github.com/Arun93444
