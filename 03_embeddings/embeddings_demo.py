"""
Module 3: Embeddings and vector stores.

Demonstrates:
  1. Creating real embeddings with sentence-transformers
  2. Storing them in ChromaDB
  3. Performing similarity search
  4. Comparing results with keyword search

Requires: pip install sentence-transformers chromadb
"""

try:
    from sentence_transformers import SentenceTransformer
    import chromadb

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

import math


# === Documents to index ===

documents = [
    {"id": "doc1", "text": "Python is a high-level programming language known for its readability and versatility."},
    {"id": "doc2", "text": "Machine learning models learn patterns from data to make predictions."},
    {"id": "doc3", "text": "RAG retrieves relevant documents before generating an answer with an LLM."},
    {"id": "doc4", "text": "Vector databases enable fast similarity search over high-dimensional embeddings."},
    {"id": "doc5", "text": "Neural networks are composed of layers of interconnected nodes that transform data."},
    {"id": "doc6", "text": "The transformer architecture uses self-attention to process sequences in parallel."},
    {"id": "doc7", "text": "Debugging is the process of finding and fixing errors in computer programs."},
    {"id": "doc8", "text": "APIs allow different software applications to communicate with each other."},
]


# === Fallback: Simple cosine similarity without dependencies ===

def simple_embed(text: str) -> list[float]:
    """Bag-of-words embedding fallback (same as Module 1)."""
    words = text.lower().split()
    vocab = sorted(set(words))
    return [words.count(w) / len(words) for w in vocab]


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def fallback_demo():
    """Run with basic bag-of-words when dependencies aren't installed."""
    print("\n  [Running in fallback mode — install dependencies for full demo]")
    print("  pip install sentence-transformers chromadb\n")

    queries = [
        "How does retrieval-augmented generation work?",
        "Tell me about fixing bugs in code",
    ]

    all_words = set()
    for doc in documents:
        all_words.update(doc["text"].lower().split())
    vocab = sorted(all_words)

    def embed(text):
        words = text.lower().split()
        return [words.count(w) / len(words) for w in vocab]

    doc_vecs = [(doc, embed(doc["text"])) for doc in documents]

    for query in queries:
        print(f"  Query: {query}")
        qvec = embed(query)
        scored = [(doc["id"], doc["text"], cosine_sim(qvec, dvec))
                  for doc, dvec in doc_vecs]
        scored.sort(key=lambda x: x[2], reverse=True)
        for rank, (did, text, score) in enumerate(scored[:3], 1):
            print(f"    {rank}. [{score:.3f}] {text[:70]}...")
        print()


def full_demo():
    """Run with real embeddings and ChromaDB."""
    print("\n  Loading embedding model (first run downloads ~80MB)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Create ChromaDB in-memory collection
    client = chromadb.Client()
    collection = client.create_collection(
        name="learn_rag_demo",
        metadata={"hf_model": "all-MiniLM-L6-v2"},
    )

    # Index documents
    print("  Indexing documents...")
    texts = [doc["text"] for doc in documents]
    ids = [doc["id"] for doc in documents]
    embeddings = model.encode(texts).tolist()

    collection.add(documents=texts, ids=ids, embeddings=embeddings)
    print(f"  Indexed {len(documents)} documents ({len(embeddings[0])} dimensions)\n")

    # Queries — notice these use different words than the documents!
    queries = [
        "How does retrieval-augmented generation work?",
        "Tell me about fixing bugs in code",
        "What are neural nets?",
        "How do programs talk to each other?",
    ]

    for query in queries:
        print(f"  Query: \"{query}\"")
        query_embedding = model.encode([query]).tolist()
        results = collection.query(query_embeddings=query_embedding, n_results=3)

        for rank, (doc, dist) in enumerate(
            zip(results["documents"][0], results["distances"][0]), 1
        ):
            similarity = 1 - dist  # ChromaDB returns distance, not similarity
            print(f"    {rank}. [sim={similarity:.3f}] {doc[:70]}...")
        print()


def main():
    print("=" * 60)
    print("  Module 3: Embeddings & Vector Store Demo")
    print("=" * 60)

    if HAS_DEPS:
        full_demo()
    else:
        fallback_demo()

    print("=" * 60)
    print("Key takeaway: Semantic embeddings find relevant documents")
    print("even when query words don't match document words.")
    print("This is the superpower that makes RAG work.")
    print("=" * 60)


if __name__ == "__main__":
    main()
