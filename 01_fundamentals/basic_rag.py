"""
Module 1: A minimal RAG system from scratch (no external APIs needed).

This demonstrates the core RAG loop:
  1. Build a knowledge base of text chunks
  2. Convert them to simple vector representations
  3. Retrieve the most relevant chunk for a query
  4. Generate an answer using the retrieved context

We use a naive bag-of-words approach for embeddings here to keep it
dependency-free. Module 3 upgrades to real embeddings.
"""

import math
from collections import Counter


# === Step 1: Our "knowledge base" ===
# In a real system these come from documents, PDFs, web pages, etc.

knowledge_base = [
    "Python was created by Guido van Rossum and first released in 1991. "
    "It emphasizes code readability with its use of significant indentation.",

    "RAG stands for Retrieval-Augmented Generation. It combines information "
    "retrieval with text generation to produce grounded, accurate answers.",

    "Vector databases store data as high-dimensional vectors. They enable "
    "fast similarity search, which is essential for RAG systems.",

    "Chunking is the process of splitting large documents into smaller pieces. "
    "Good chunking strategies preserve semantic meaning within each chunk.",

    "The transformer architecture, introduced in the 2017 paper 'Attention Is "
    "All You Need', is the foundation of modern LLMs like GPT and Claude.",
]


# === Step 2: A simple embedding function (bag-of-words TF-IDF) ===

def tokenize(text: str) -> list[str]:
    """Lowercase and split text into word tokens."""
    return text.lower().split()


def build_vocabulary(documents: list[str]) -> list[str]:
    """Build a sorted vocabulary from all documents."""
    vocab = set()
    for doc in documents:
        vocab.update(tokenize(doc))
    return sorted(vocab)


def compute_tf(tokens: list[str]) -> dict[str, float]:
    """Compute term frequency for a list of tokens."""
    counts = Counter(tokens)
    total = len(tokens)
    return {word: count / total for word, count in counts.items()}


def compute_idf(documents: list[str], vocabulary: list[str]) -> dict[str, float]:
    """Compute inverse document frequency for each word in the vocabulary."""
    n = len(documents)
    idf = {}
    for word in vocabulary:
        doc_count = sum(1 for doc in documents if word in tokenize(doc))
        idf[word] = math.log((n + 1) / (doc_count + 1)) + 1  # smoothed IDF
    return idf


def embed(text: str, vocabulary: list[str], idf: dict[str, float]) -> list[float]:
    """Convert text to a TF-IDF vector."""
    tokens = tokenize(text)
    tf = compute_tf(tokens)
    return [tf.get(word, 0.0) * idf.get(word, 0.0) for word in vocabulary]


# === Step 3: Similarity search ===

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve(query: str, documents: list[str], doc_vectors: list[list[float]],
             vocabulary: list[str], idf: dict[str, float], top_k: int = 1) -> list[tuple[str, float]]:
    """Find the top_k most relevant documents for a query."""
    query_vec = embed(query, vocabulary, idf)
    scores = [(doc, cosine_similarity(query_vec, doc_vec))
              for doc, doc_vec in zip(documents, doc_vectors)]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


# === Step 4: Generate answer (simulated — no LLM API needed) ===

def generate_answer(query: str, context: str) -> str:
    """
    In a real RAG system, you'd pass query + context to an LLM.
    Here we simulate it to show the pattern.
    """
    return (
        f"Question: {query}\n"
        f"Retrieved Context: {context}\n"
        f"Answer: Based on the retrieved context, here is what I found — "
        f'"{context}"'
    )


# === Putting it all together ===

def main():
    print("=" * 60)
    print("  Module 1: Basic RAG System (Bag-of-Words)")
    print("=" * 60)

    # Build index
    print("\n1. Building vocabulary and document vectors...")
    vocabulary = build_vocabulary(knowledge_base)
    idf = compute_idf(knowledge_base, vocabulary)
    doc_vectors = [embed(doc, vocabulary, idf) for doc in knowledge_base]
    print(f"   Vocabulary size: {len(vocabulary)} words")
    print(f"   Documents indexed: {len(knowledge_base)}")

    # Run queries
    queries = [
        "What is RAG?",
        "Who created Python?",
        "How do vector databases work?",
    ]

    for query in queries:
        print(f"\n{'─' * 50}")
        print(f"Query: {query}")
        results = retrieve(query, knowledge_base, doc_vectors, vocabulary, idf, top_k=2)

        print(f"\nTop retrieved chunks:")
        for i, (doc, score) in enumerate(results, 1):
            print(f"  {i}. [score={score:.3f}] {doc[:80]}...")

        # Generate answer from top result
        best_doc, best_score = results[0]
        answer = generate_answer(query, best_doc)
        print(f"\nGenerated answer:\n  {answer}")

    print(f"\n{'=' * 60}")
    print("Key takeaway: Even this simple system can find relevant")
    print("documents! Real RAG uses neural embeddings (Module 3)")
    print("and actual LLMs for generation (Module 4).")
    print("=" * 60)


if __name__ == "__main__":
    main()
