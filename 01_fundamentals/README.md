# Module 1: RAG Fundamentals

## The Problem RAG Solves

LLMs are powerful but have two key limitations:
1. **Knowledge cutoff** — they only know what was in their training data
2. **Hallucination** — they can confidently generate incorrect information

RAG solves both by **retrieving relevant context** from your own data before generating an answer.

## How RAG Works (3 Steps)

```
┌──────────┐     ┌──────────────┐     ┌──────────────┐
│  Query   │────>│   Retrieve   │────>│   Generate   │
│          │     │  (find docs) │     │ (LLM answer) │
└──────────┘     └──────────────┘     └──────────────┘
```

1. **Query** — The user asks a question
2. **Retrieve** — Find the most relevant documents/chunks from your knowledge base
3. **Generate** — Pass the question + retrieved context to an LLM to generate a grounded answer

## Key Concepts

### Embeddings
Text converted into numerical vectors (lists of numbers). Similar texts have similar vectors.

### Vector Store
A database optimized for storing and searching vectors by similarity (e.g., ChromaDB, FAISS, Pinecone).

### Chunking
Splitting large documents into smaller pieces so the retriever can find the most relevant section, not the whole document.

### Similarity Search
Finding vectors closest to the query vector — this is how we "retrieve" relevant documents.

## Run the Example

```bash
python basic_rag.py
```

This example builds a tiny RAG system using only Python (no API keys needed) to demonstrate the core loop.
