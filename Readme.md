# PDF Question-Answering with Mistral

This Python project allows you to ask questions about the content of a PDF document. It uses **Mistral AI** for OCR, embeddings, and context-based question answering, combined with **FAISS** for fast vector similarity search.

---

## Features

- Perform **OCR** on a PDF to extract text.
- Split large text into **chunks** for better processing.
- Generate **vector embeddings** for each chunk using Mistral.
- Store embeddings in **FAISS** for fast similarity search.
- Ask questions in English, and get answers **based solely on the PDF content**.
- Supports context-aware responses without relying on external knowledge.

---

## Requirements

- Python 3.10+  
- Mistral API Key  

### Python packages

```bash
pip install mistralai faiss-cpu numpy
