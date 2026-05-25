# 📚 Local RAG Assistant

A Local Retrieval-Augmented Generation (RAG) Assistant built using LangChain, Ollama, ChromaDB, and Streamlit.

This project allows users to ask questions from PDF documents using a local Large Language Model (LLM).

---

## 🚀 Features

- PDF Question Answering
- Local LLM using Ollama
- Vector Search using ChromaDB
- HuggingFace Embeddings
- Streamlit User Interface
- Semantic Search Retrieval
- Fully Offline Processing

---

## 🛠️ Tech Stack

- Python
- LangChain
- Ollama
- ChromaDB
- Streamlit
- HuggingFace Embeddings

---

## 📂 Project Structure

```bash
RAG-Assistant-Project/
│
├── app.py
├── document_processor.py
├── requirements.txt
├── README.md
├── chroma_db/
└── data/
    └── sample.pdf
```

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone <repository-url>
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Environment

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Install Ollama

Download Ollama from:

https://ollama.com

Pull model:

```bash
ollama pull llama3.2:1b
```

---

## ▶️ Run Document Processing

```bash
python document_processor.py
```

---

## ▶️ Run Streamlit App

```bash
python -m streamlit run app.py
```

---

## 💡 Example Questions

- What are the technical skills?
- Summarize the profile
- What projects are mentioned?
- What is the educational background?

---

## 📸 Output

The application retrieves relevant content from uploaded PDFs and generates answers using a local LLM.

---

## 👨‍💻 Author

Kamma Pradeep