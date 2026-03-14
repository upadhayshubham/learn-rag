# Module 2: Document Loading & Chunking

## Why Chunking Matters

LLMs have limited context windows, and vector search works best on focused pieces of text. Chunking splits large documents into smaller, meaningful segments.

## Chunking Strategies

### 1. Fixed-Size Chunking
Split every N characters/tokens. Simple but can break mid-sentence.

### 2. Recursive Character Splitting
Try to split on natural boundaries (paragraphs → sentences → words) with overlap.
This is the **most commonly used** strategy.

### 3. Semantic Chunking
Split based on meaning — keep related sentences together. More expensive but higher quality.

## Key Parameters

- **chunk_size** — Maximum size of each chunk (in characters or tokens)
- **chunk_overlap** — How many characters/tokens overlap between consecutive chunks (prevents losing context at boundaries)

## The Trade-off

| Small Chunks | Large Chunks |
|--------------|-------------|
| More precise retrieval | More context per chunk |
| May lose surrounding context | Harder to pinpoint relevant section |
| More chunks to store/search | Fewer chunks, faster search |

**Rule of thumb**: Start with 500-1000 characters and 100-200 overlap, then tune.

## Run the Example

```bash
python chunking_demo.py
```
