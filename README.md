# Learn RAG (Retrieval-Augmented Generation)

A hands-on, module-by-module guide to understanding and building RAG systems.

## What is RAG?

RAG combines **retrieval** (finding relevant documents) with **generation** (using an LLM to answer questions). Instead of relying solely on an LLM's training data, RAG lets you ground responses in your own documents — reducing hallucinations and keeping answers up to date.

## Learning Path

| Module | Topic | What You'll Learn |
|--------|-------|-------------------|
| 01 | [RAG Fundamentals](./01_fundamentals/) | Core concepts, architecture, and a minimal RAG example |
| 02 | [Document Loading & Chunking](./02_chunking/) | How to load documents and split them into effective chunks |
| 03 | [Embeddings & Vector Stores](./03_embeddings/) | How text becomes vectors and how similarity search works |
| 04 | [Full RAG Pipeline](./04_full_pipeline/) | End-to-end RAG system you can query with your own documents |

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Prerequisites

- Python 3.10+
- Basic Python knowledge
- Curiosity about LLMs and search
