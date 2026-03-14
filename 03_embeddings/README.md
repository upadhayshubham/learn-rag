# Module 3: Embeddings & Vector Stores

## What Are Embeddings?

Embeddings convert text into **dense numerical vectors** (lists of floats) such that semantically similar texts have similar vectors.

```
"king" → [0.2, 0.8, -0.1, 0.5, ...]   (768+ dimensions)
"queen" → [0.3, 0.7, -0.1, 0.6, ...]   (very similar!)
"car"  → [-0.5, 0.1, 0.9, -0.3, ...]   (very different)
```

## Why Embeddings Matter for RAG

Keyword search fails when the query uses different words than the document.
Embedding-based search understands **meaning**:

- Query: "How do I fix a bug?" matches "debugging techniques" even though no words overlap

## Popular Embedding Models

| Model | Dimensions | Speed | Quality |
|-------|-----------|-------|---------|
| all-MiniLM-L6-v2 | 384 | Fast | Good |
| all-mpnet-base-v2 | 768 | Medium | Better |
| text-embedding-3-small (OpenAI) | 1536 | API call | Great |

## Vector Stores

A vector store indexes embeddings for fast similarity search:

- **ChromaDB** — Simple, local, great for learning (used here)
- **FAISS** — Facebook's library, very fast, no server needed
- **Pinecone** — Managed cloud service
- **Weaviate** — Open-source, feature-rich

## Similarity Metrics

- **Cosine similarity** — Angle between vectors (most common)
- **Euclidean distance** — Straight-line distance
- **Dot product** — Fast, works when vectors are normalized

## Run the Example

```bash
pip install -r ../requirements.txt
python embeddings_demo.py
```

Note: First run downloads the embedding model (~80MB).
