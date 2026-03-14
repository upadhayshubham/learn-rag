# Module 4: Full RAG Pipeline

## Putting It All Together

This module combines everything from the previous modules into a complete RAG system:

```
Documents → Chunking → Embeddings → Vector Store → Retrieval → LLM → Answer
```

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌────────────┐
│  Documents  │────>│   Chunker    │────>│  Embedder  │
│  (text)     │     │ (split text) │     │ (vectorize)│
└─────────────┘     └──────────────┘     └─────┬──────┘
                                               │
                                               v
┌─────────────┐     ┌──────────────┐     ┌────────────┐
│   Answer    │<────│  Generator   │<────│  Retriever │
│             │     │  (LLM/sim)   │     │  (search)  │
└─────────────┘     └──────────────┘     └────────────┘
```

## What This Example Does

1. Loads sample documents about Python and AI
2. Chunks them with recursive splitting
3. Embeds and stores in ChromaDB (or falls back to TF-IDF)
4. Answers questions by retrieving context first
5. Shows you exactly what was retrieved and how the answer was formed

## Run

```bash
pip install -r ../requirements.txt
python rag_pipeline.py
```
