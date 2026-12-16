"""Episode 2: getting the data in properly.

Same five steps as episode 1. Only step 1 (collecting the documents) changes, plus one filter in step 4:
- Four documents now arrive the way they do in a real company: as PDFs (corpus/pdf/).
- Tables are read as tables, not as one cell per line.
- The header and footer printed on every page are removed.
- Every document keeps its labels (metadata): title, department, version, date, and who may read it.
- Search only looks at documents the person asking is allowed to see, and skips replaced versions.

Run:  python rag.py "What is the hotel limit in a Tier-2 city?"
      RAG_INGEST=naive python rag.py ...    (the simple way of reading PDFs, for comparison)
"""
import os
import re
import sys
import unicodedata
from pathlib import Path

import fitz  # PyMuPDF: reads PDFs
import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS = Path(__file__).resolve().parents[2] / "corpus"
CHUNK_SIZE = 500      # characters per chunk: still simple (episode 7 does better)
TOP_K = 5
MODEL = "claude-opus-5-5"
NAIVE = os.environ.get("RAG_INGEST") == "naive"

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")


# ---------- Step 1: ingestion ----------

def read_labels(text):
    """The settings block at the top of a text file: keep it this time."""
    labels = {}
    if text.startswith("---"):
        _, block, text = text.split("---", 2)
        for line in block.strip().splitlines():
            key, value = line.split(":", 1)
            labels[key.strip()] = value.strip()
    return labels, text.strip()


def pdf_labels(pdf):
    """In a PDF, the labels live in the file's properties."""
    labels = {"title": pdf.metadata["title"], "department": pdf.metadata["subject"]}
    for pair in pdf.metadata["keywords"].split(";"):
        if "=" in pair:
            key, value = pair.split("=", 1)
            labels[key.strip()] = value.strip()
    return labels


def table_to_text(table):
    """A table becomes rows that keep their header, like '| Meals, per day | ₹1,500 | ₹1,000 |'."""
    def cell_text(cell):                                      # a cell that wrapped onto two lines
        return re.sub(r"-\n", "-", cell or "").replace("\n", " ").strip()
    rows = [[cell_text(cell) for cell in row] for row in table.extract()]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def read_pdf_properly(pdf):
    margin = 0.09 * pdf[0].rect.height                       # header and footer zone, top and bottom
    pages = []
    for page in pdf:
        tables = list(page.find_tables())
        pieces = [(t.bbox[1], table_to_text(t)) for t in tables]
        for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
            if y1 < margin or y0 > page.rect.height - margin:
                continue                                      # header or footer: skip
            if any(fitz.Rect(t.bbox).intersects((x0, y0, x1, y1)) for t in tables):
                continue                                      # already read as part of a table
            text = " ".join(text.replace("•", "-").split())   # join the broken lines of a paragraph
            pieces.append((y0, text))
        pages.append([text for _, text in sorted(pieces)])
    # A sentence cut by a page break: glue the last piece of a page to the first piece of the next.
    blocks = []
    for page in pages:
        if blocks and page and not re.search(r"[.:!?|]$", blocks[-1]):
            blocks[-1] += " " + page.pop(0)
        blocks += page
    return unicodedata.normalize("NFKC", "\n\n".join(blocks))  # "ﬂ" -> "fl"


def read_pdf_simply(pdf):
    """What most first tries do: take all the text, page by page."""
    return "\n".join(page.get_text() for page in pdf)


def load_documents():
    docs = []
    for path in sorted(CORPUS.glob("*.md")):
        pdf_path = CORPUS / "pdf" / f"{path.stem}.pdf"
        if pdf_path.exists():                                 # the company sends this one as a PDF
            pdf = fitz.open(pdf_path)
            text = read_pdf_simply(pdf) if NAIVE else read_pdf_properly(pdf)
            labels = {} if NAIVE else pdf_labels(pdf)
        else:
            labels, text = read_labels(path.read_text(encoding="utf-8"))
            if NAIVE:
                labels = {}                                   # episode 1 threw the labels away
        docs.append({"doc": path.stem, "text": text, "labels": labels})
    return docs


# ---------- Step 2: chunking (same as episode 1) ----------

def chunk(docs):
    chunks = []
    for d in docs:
        for start in range(0, len(d["text"]), CHUNK_SIZE):
            chunks.append({"doc": d["doc"], "labels": d["labels"],
                           "text": d["text"][start:start + CHUNK_SIZE]})
    return chunks


# ---------- Step 3: embedding (same as episode 1) ----------

def build_index():
    chunks = chunk(load_documents())
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, np.asarray(vectors)


# ---------- Step 4: retrieval, now with a filter BEFORE the search ----------

def allowed(c, user_access):
    labels = c["labels"]
    if labels.get("access") not in user_access:
        return False                                          # not for this person, or no label: locked
    if "superseded_by" in labels:
        return False                                          # an old version that was replaced
    return True


def search(question, chunks, vectors, k=TOP_K, user_access=("all",)):
    q = embedder.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ q
    if not NAIVE:
        keep = np.array([allowed(c, user_access) for c in chunks])
        scores = np.where(keep, scores, -np.inf)              # locked pieces can never come back
    best = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


# ---------- Step 5: generation (same as episode 1, plus the title and version of each source) ----------

def ask(question, found):
    import anthropic

    def source(c):
        l = c["labels"]
        return f"{c['doc']}, {l['title']}, version {l['version']}" if "title" in l else c["doc"]

    context = "\n\n".join(f"[{i + 1}] (from {source(c)})\n{c['text']}" for i, c in enumerate(found))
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
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        return "(the model declined to answer)"
    return "".join(b.text for b in response.content if b.type == "text")


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is the hotel limit per night in a Tier-2 city?"
    chunks, vectors = build_index()
    print(f"{len(chunks)} chunks from the GradVec documents ({'simple' if NAIVE else 'proper'} PDF reading).\n")
    found = search(question, chunks, vectors)
    for i, c in enumerate(found, 1):
        print(f"[{i}] {c['score']:.2f}  {c['doc']}: {c['text'][:70]!r}")
    if "--answer" in sys.argv or os.environ.get("ANTHROPIC_API_KEY"):
        print("\n" + ask(question, found))
