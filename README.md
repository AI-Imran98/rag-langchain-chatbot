# RAG Chatbot with LangChain & Groq

A simple RAG chatbot that answers questions from your own documents.

## Tech Stack
- LangChain
- Groq (Llama 3.1)
- ChromaDB
- Python

## How to Run
1. Clone the repo
2. Create venv: python3 -m venv venv
3. Activate: source venv/bin/activate
4. Install: pip install -r requirements.txt
5. Add GROQ_API_KEY in .env file
6. Run: python3 03_rag_interactive.py

## Features
- Load any text document
- Ask questions in natural language
- Answers only from document context
- Says "I don't have that information" when unsure
