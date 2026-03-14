"""
Module 2: Document chunking strategies.

Demonstrates three approaches to splitting text:
  1. Fixed-size chunking
  2. Recursive character splitting (with overlap)
  3. Sentence-based chunking

No external dependencies required.
"""

SAMPLE_DOCUMENT = """
Retrieval-Augmented Generation (RAG) is a technique that enhances Large Language Models
by providing them with relevant external knowledge. Instead of relying solely on the
information learned during training, RAG systems retrieve pertinent documents from a
knowledge base and use them to generate more accurate and up-to-date responses.

The RAG architecture consists of two main components: a retriever and a generator. The
retriever is responsible for finding relevant documents from a large corpus, typically
using dense vector representations and similarity search. The generator, usually a large
language model, takes both the original query and the retrieved documents as input to
produce a well-informed response.

One of the key advantages of RAG is that it allows the language model to access
information beyond its training data. This is particularly useful for domain-specific
applications, where the model needs to reference proprietary or frequently updated
documents. By grounding the generation in retrieved evidence, RAG significantly reduces
the problem of hallucination.

Effective chunking is crucial for RAG performance. If chunks are too large, the retriever
may return irrelevant content along with relevant passages. If chunks are too small, they
may lack sufficient context for the generator to produce a coherent answer. Finding the
right balance depends on the nature of the documents and the types of questions users
will ask.

Common chunking strategies include fixed-size splitting, recursive character splitting,
and semantic chunking. Fixed-size splitting divides text at regular intervals. Recursive
splitting tries natural boundaries like paragraphs and sentences first. Semantic chunking
uses embeddings to group related sentences together, producing the most meaningful chunks
at the cost of additional computation.
""".strip()


# === Strategy 1: Fixed-Size Chunking ===

def fixed_size_chunks(text: str, chunk_size: int = 200) -> list[str]:
    """Split text into fixed-size chunks (by character count)."""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size].strip())
    return [c for c in chunks if c]


# === Strategy 2: Recursive Character Splitting ===

def recursive_split(text: str, chunk_size: int = 300, chunk_overlap: int = 50,
                    separators: list[str] | None = None) -> list[str]:
    """
    Split text recursively, trying larger separators first.
    This mimics LangChain's RecursiveCharacterTextSplitter.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    # Try each separator in order
    for sep in separators:
        if sep in text:
            parts = text.split(sep)
            chunks = []
            current = ""

            for part in parts:
                candidate = current + sep + part if current else part
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current.strip())
                    current = part

            if current:
                chunks.append(current.strip())

            # Add overlap between chunks
            if chunk_overlap > 0 and len(chunks) > 1:
                overlapped = [chunks[0]]
                for i in range(1, len(chunks)):
                    prev_end = chunks[i - 1][-chunk_overlap:]
                    overlapped.append(prev_end + " " + chunks[i])
                chunks = overlapped

            return [c for c in chunks if c]

    # Fallback to fixed-size
    return fixed_size_chunks(text, chunk_size)


# === Strategy 3: Sentence-Based Chunking ===

def sentence_chunks(text: str, sentences_per_chunk: int = 3,
                    overlap_sentences: int = 1) -> list[str]:
    """Split text into chunks of N sentences with overlap."""
    # Simple sentence splitting (handles '. ' boundaries)
    raw_sentences = []
    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        # Split on sentence-ending punctuation followed by space
        parts = paragraph.replace(". ", ".|").split("|")
        raw_sentences.extend(p.strip() for p in parts if p.strip())

    chunks = []
    step = max(1, sentences_per_chunk - overlap_sentences)
    for i in range(0, len(raw_sentences), step):
        chunk = " ".join(raw_sentences[i:i + sentences_per_chunk])
        if chunk:
            chunks.append(chunk)

    return chunks


# === Demo ===

def print_chunks(label: str, chunks: list[str]):
    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"  {len(chunks)} chunks produced")
    print(f"{'─' * 60}")
    for i, chunk in enumerate(chunks, 1):
        print(f"\n  Chunk {i} ({len(chunk)} chars):")
        # Show first 120 chars
        preview = chunk[:120] + "..." if len(chunk) > 120 else chunk
        for line in preview.split("\n"):
            print(f"    {line}")


def main():
    print("=" * 60)
    print("  Module 2: Chunking Strategies Compared")
    print("=" * 60)
    print(f"\n  Original document: {len(SAMPLE_DOCUMENT)} characters")

    # Strategy 1
    chunks1 = fixed_size_chunks(SAMPLE_DOCUMENT, chunk_size=300)
    print_chunks("Strategy 1: Fixed-Size (300 chars)", chunks1)

    # Strategy 2
    chunks2 = recursive_split(SAMPLE_DOCUMENT, chunk_size=400, chunk_overlap=50)
    print_chunks("Strategy 2: Recursive Split (400 chars, 50 overlap)", chunks2)

    # Strategy 3
    chunks3 = sentence_chunks(SAMPLE_DOCUMENT, sentences_per_chunk=3, overlap_sentences=1)
    print_chunks("Strategy 3: Sentence-Based (3 sentences, 1 overlap)", chunks3)

    print(f"\n{'=' * 60}")
    print("Key takeaway: Recursive splitting preserves natural")
    print("boundaries while controlling chunk size. It's the most")
    print("widely used strategy in production RAG systems.")
    print("=" * 60)


if __name__ == "__main__":
    main()
