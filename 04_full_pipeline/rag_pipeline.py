"""
Module 4: Complete RAG pipeline.

Brings together chunking, embeddings, retrieval, and generation
into one cohesive system. Works with or without ML dependencies.

Usage:
    python rag_pipeline.py
    python rag_pipeline.py --query "What is RAG?"
"""

import argparse
import math
import os
from collections import Counter
from pathlib import Path

# Try to import ML dependencies
try:
    from sentence_transformers import SentenceTransformer
    import chromadb

    USE_NEURAL = True
except ImportError:
    USE_NEURAL = False


# ============================================================
# 1. DOCUMENT LOADING
# ============================================================

def load_documents(docs_dir: str) -> list[dict]:
    """Load all .txt files from a directory."""
    docs = []
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        print(f"  Warning: {docs_dir} not found, using built-in docs")
        return []

    for filepath in sorted(docs_path.glob("*.txt")):
        text = filepath.read_text(encoding="utf-8")
        docs.append({
            "source": filepath.name,
            "text": text.strip(),
        })
    return docs


# ============================================================
# 2. CHUNKING (recursive character splitting)
# ============================================================

def chunk_document(text: str, source: str, chunk_size: int = 400,
                   chunk_overlap: int = 80) -> list[dict]:
    """Split a document into overlapping chunks."""
    separators = ["\n\n", "\n", ". ", " "]
    chunks = _recursive_split(text, chunk_size, separators)

    # Add overlap
    result = []
    for i, chunk in enumerate(chunks):
        if i > 0 and chunk_overlap > 0:
            overlap = chunks[i - 1][-chunk_overlap:]
            chunk = overlap + " " + chunk

        result.append({
            "text": chunk.strip(),
            "source": source,
            "chunk_index": i,
        })

    return result


def _recursive_split(text: str, max_size: int, separators: list[str]) -> list[str]:
    """Recursively split text on natural boundaries."""
    if len(text) <= max_size:
        return [text] if text.strip() else []

    for sep in separators:
        if sep in text:
            parts = text.split(sep)
            chunks = []
            current = ""
            for part in parts:
                candidate = current + sep + part if current else part
                if len(candidate) <= max_size:
                    current = candidate
                else:
                    if current.strip():
                        chunks.append(current.strip())
                    current = part
            if current.strip():
                chunks.append(current.strip())
            return chunks

    # Hard split as last resort
    return [text[i:i + max_size].strip()
            for i in range(0, len(text), max_size)
            if text[i:i + max_size].strip()]


# ============================================================
# 3. EMBEDDING + VECTOR STORE
# ============================================================

class NeuralVectorStore:
    """Vector store using sentence-transformers + ChromaDB."""

    def __init__(self):
        print("  Loading embedding model...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.Client()
        self.collection = self.client.create_collection("rag_pipeline")

    def add(self, chunks: list[dict]):
        texts = [c["text"] for c in chunks]
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source": c["source"], "index": c["chunk_index"]} for c in chunks]
        embeddings = self.model.encode(texts).tolist()
        self.collection.add(
            documents=texts, ids=ids, metadatas=metadatas, embeddings=embeddings
        )

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_emb = self.model.encode([query]).tolist()
        results = self.collection.query(
            query_embeddings=query_emb, n_results=top_k
        )
        return [
            {"text": doc, "score": 1 - dist, "source": meta["source"]}
            for doc, dist, meta in zip(
                results["documents"][0],
                results["distances"][0],
                results["metadatas"][0],
            )
        ]


class TFIDFVectorStore:
    """Fallback vector store using TF-IDF (no dependencies)."""

    def __init__(self):
        self.chunks = []
        self.vectors = []
        self.vocabulary = []
        self.idf = {}

    def add(self, chunks: list[dict]):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        # Build vocabulary
        all_words = set()
        for text in texts:
            all_words.update(text.lower().split())
        self.vocabulary = sorted(all_words)
        # Compute IDF
        n = len(texts)
        for word in self.vocabulary:
            doc_count = sum(1 for t in texts if word in t.lower().split())
            self.idf[word] = math.log((n + 1) / (doc_count + 1)) + 1
        # Compute vectors
        self.vectors = [self._embed(t) for t in texts]

    def _embed(self, text: str) -> list[float]:
        words = text.lower().split()
        tf = Counter(words)
        total = len(words)
        return [tf.get(w, 0) / total * self.idf.get(w, 0) for w in self.vocabulary]

    def _cosine(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        qvec = self._embed(query)
        scored = [
            {"text": c["text"], "score": self._cosine(qvec, v), "source": c["source"]}
            for c, v in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


# ============================================================
# 4. RAG PIPELINE
# ============================================================

class RAGPipeline:
    """Complete RAG pipeline: load → chunk → embed → retrieve → answer."""

    def __init__(self, docs_dir: str = None):
        # Load documents
        if docs_dir is None:
            docs_dir = os.path.join(os.path.dirname(__file__), "sample_docs")
        raw_docs = load_documents(docs_dir)

        if not raw_docs:
            # Built-in fallback
            raw_docs = [
                {"source": "builtin", "text": (
                    "RAG stands for Retrieval-Augmented Generation. It enhances "
                    "LLMs by retrieving relevant documents before generating answers."
                )},
            ]

        # Chunk documents
        print("  Chunking documents...")
        self.all_chunks = []
        for doc in raw_docs:
            chunks = chunk_document(doc["text"], doc["source"])
            self.all_chunks.extend(chunks)
        print(f"  Created {len(self.all_chunks)} chunks from {len(raw_docs)} documents")

        # Build vector store
        if USE_NEURAL:
            print("  Using neural embeddings (sentence-transformers + ChromaDB)")
            self.store = NeuralVectorStore()
        else:
            print("  Using TF-IDF embeddings (install sentence-transformers for better results)")
            self.store = TFIDFVectorStore()

        self.store.add(self.all_chunks)
        print("  Pipeline ready!\n")

    def query(self, question: str, top_k: int = 3) -> dict:
        """Answer a question using RAG."""
        # Retrieve
        results = self.store.search(question, top_k=top_k)

        # Build context
        context = "\n\n".join(
            f"[Source: {r['source']}] {r['text']}" for r in results
        )

        # Generate (simulated — replace with actual LLM call in production)
        answer = self._generate(question, context, results)

        return {
            "question": question,
            "answer": answer,
            "sources": results,
        }

    def _generate(self, question: str, context: str, sources: list[dict]) -> str:
        """
        Simulate LLM generation.

        In production, replace this with an actual LLM call:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                messages=[{
                    "role": "user",
                    "content": f"Context:\\n{context}\\n\\nQuestion: {question}"
                }]
            )
        """
        top_source = sources[0] if sources else None
        if top_source and top_source["score"] > 0.1:
            return (
                f"Based on the retrieved documents, here is what I found:\n"
                f"\n"
                f"{top_source['text']}\n"
                f"\n"
                f"(Source: {top_source['source']}, relevance: {top_source['score']:.3f})"
            )
        return "I couldn't find relevant information to answer this question."


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline Demo")
    parser.add_argument("--query", type=str, help="Ask a specific question")
    args = parser.parse_args()

    print("=" * 60)
    print("  Module 4: Full RAG Pipeline")
    print("=" * 60)
    print()

    pipeline = RAGPipeline()

    if args.query:
        queries = [args.query]
    else:
        queries = [
            "What is RAG and how does it work?",
            "Who created Python?",
            "What are the benefits of RAG?",
            "How do virtual environments work in Python?",
            "What is chunking and why does it matter?",
        ]

    for question in queries:
        print(f"{'─' * 60}")
        print(f"  Q: {question}")
        result = pipeline.query(question)
        print(f"\n  A: {result['answer']}")
        print(f"\n  Retrieved {len(result['sources'])} chunks:")
        for i, src in enumerate(result["sources"], 1):
            preview = src["text"][:80].replace("\n", " ")
            print(f"    {i}. [score={src['score']:.3f}] {preview}...")
        print()

    print("=" * 60)
    print("Congratulations! You've built a complete RAG pipeline.")
    print()
    print("Next steps to make this production-ready:")
    print("  1. Replace the simulated generator with a real LLM")
    print("  2. Add more documents to the knowledge base")
    print("  3. Experiment with chunk sizes and overlap")
    print("  4. Try different embedding models")
    print("  5. Add a web interface (Streamlit/Gradio)")
    print("=" * 60)


if __name__ == "__main__":
    main()
