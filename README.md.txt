# 🤖 Local RAG CRM Assistant

A Retrieval-Augmented Generation (RAG) system built to query CRM project requirements and sales workflows.

## 🌟 Overview
This project is part of the **Agentic AI Bootcamp**. It uses a local knowledge base (text files) to provide context-aware answers using OpenAI and FAISS.

## 🛠️ Tech Stack
- **Language:** Python
- **Vector Database:** FAISS
- **Embeddings:** Sentence-Transformers
- **LLM:** OpenAI GPT-4o-mini

## 📂 Structure
- `rag_app.py`: The core engine.
- `data/`: Folder containing the project's knowledge base.
- `requirements.txt`: List of Python libraries needed.

## 🚀 Quick Start
1. Install requirements: `pip install -r requirements.txt`
2. Add your OpenAI API Key in `rag_app.py`.
3. Run the app: `python rag_app.py`