"""Episode 1: RAG with minimal code, no frameworks.

Five steps: load the documents, cut them into chunks, turn each chunk into numbers (embeddings),
find the chunks closest to the question, and ask Claude to answer from those chunks only.

Run:  python rag.py "How many days of leave do I get?"
"""
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS = Path(__file__).resolve().parents[2] / "corpus"
CHUNK_SIZE = 500      # characters per chunk: deliberately simple (episode 7 does better)
TOP_K = 5             # how many chunks we hand to the model
MODEL = "claude-opus-5-5"

# The embedding model runs on your own laptop, free. It turns text into 384 numbers.
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")


# Step 1: ingestion. Read every document in the corpus folder.
def load_documents():
    docs = []
    for path in sorted(CORPUS.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if text.startswith("---"):                 # drop the settings block at the top
            text = text.split("---", 2)[2]
        docs.append({"doc": path.stem, "text": text.strip()})
    return docs


# Step 2: chunking. Cut each document into pieces of CHUNK_SIZE characters.
def chunk(docs):
    chunks = []
    for d in docs:
        for start in range(0, len(d["text"]), CHUNK_SIZE):
            chunks.append({"doc": d["doc"], "text": d["text"][start:start + CHUNK_SIZE]})
    return chunks


# Step 3: embedding. Every chunk gets its "meaning address": a list of numbers.
def build_index():
    chunks = chunk(load_documents())
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, np.asarray(vectors)


# Step 4: retrieval. Compare the question's numbers with every chunk's numbers.
def search(question, chunks, vectors, k=TOP_K):
    q = embedder.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ q                            # cosine similarity: 1 = same meaning
    best = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


# Step 5: generation. Give Claude the question plus the chunks, and ask for an answer with sources.
def ask(question, found):
    import anthropic                                # needs ANTHROPIC_API_KEY (or `ant auth login`)

    context = "\n\n".join(f"[{i + 1}] (from {c['doc']})\n{c['text']}" for i, c in enumerate(found))
    prompt = (
        "Answer the question using only the sources below. "
        "Cite the sources you used like [1]. "
        "If the sources do not contain the answer, say you don't know.\n\n"
        f"Sources:\n{context}\n\nQuestion: {question}"
    )
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=2000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                        # if one model declines, another one answers
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        return "(the model declined to answer)"
    return "".join(b.text for b in response.content if b.type == "text")


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How many days of leave do I get?"
    chunks, vectors = build_index()
    print(f"{len(chunks)} chunks from the GradVec documents.\n")
    found = search(question, chunks, vectors)
    for i, c in enumerate(found, 1):
        print(f"[{i}] {c['score']:.2f}  {c['doc']}: {c['text'][:70]!r}")
    print("\n" + ask(question, found))
