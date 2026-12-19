"""Episode 4: the same pipeline as episode 3, now graded.

Nothing in the search changes. Two things are added for the scoreboard:
- ask() also records how long the answer took and how many tokens it used (LAST_USAGE), so every
  question gets a time and a cost.
- judge.py, next to this file, is the teacher: a second Claude call that grades every answer.

Run:  python rag.py "What is the hotel limit in a Tier-2 city?" --answer
      cd .. && python scoreboard.py ep04 --answers      (50 answers + 50 grades)
"""
import hashlib
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import chromadb
import fitz  # PyMuPDF: reads PDFs
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
CORPUS = Path(os.environ.get("RAG_CORPUS", HERE.parents[1] / "corpus"))
DB = Path(os.environ.get("RAG_DB", HERE / "db"))
CHUNK_SIZE = 500      # characters per chunk: still simple (episode 7 does better)
TOP_K = 5
MODEL = "claude-opus-5-5"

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


def source_files():
    """Every document and the file it comes from: the PDF if the company sends one, else the text file."""
    files = {}
    for path in sorted(CORPUS.glob("*.md")):
        pdf_path = CORPUS / "pdf" / f"{path.stem}.pdf"
        files[path.stem] = pdf_path if pdf_path.exists() else path
    return files


def read_document(doc, path):
    if path.suffix == ".pdf":
        pdf = fitz.open(path)
        return {"doc": doc, "text": read_pdf_properly(pdf), "labels": pdf_labels(pdf)}
    labels, text = read_labels(path.read_text(encoding="utf-8"))
    return {"doc": doc, "text": text, "labels": labels}


# ---------- Step 2: chunking (same as episode 1) ----------

def chunk(docs):
    chunks = []
    for d in docs:
        for start in range(0, len(d["text"]), CHUNK_SIZE):
            chunks.append({"doc": d["doc"], "labels": d["labels"],
                           "text": d["text"][start:start + CHUNK_SIZE]})
    return chunks




# ---------- Step 3: embedding, now SAVED in a vector database ----------

def fingerprint(path):
    """A short code made from the file's bytes. Same bytes, same code. Change one letter, new code."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def open_db():
    client = chromadb.PersistentClient(path=str(DB))
    return client.get_or_create_collection("gradvec", metadata={"hnsw:space": "cosine"})


def sync(collection):
    """Make the database match the documents folder. Only new or changed files are read and embedded."""
    files = source_files()
    saved = {m["doc"]: m["fingerprint"] for m in collection.get(include=["metadatas"])["metadatas"]}
    report = {"new": [], "changed": [], "deleted": [], "unchanged": 0, "pieces_embedded": 0}

    for doc in sorted(saved.keys() - files.keys()):          # the file is gone: delete its pieces
        collection.delete(where={"doc": doc})
        report["deleted"].append(doc)

    for doc, path in files.items():
        fp = fingerprint(path)
        if saved.get(doc) == fp:
            report["unchanged"] += 1                          # same file as last time: nothing to do
            continue
        if doc in saved:
            collection.delete(where={"doc": doc})             # old pieces of a changed file
        report["changed" if doc in saved else "new"].append(doc)
        d = read_document(doc, path)
        pieces = chunk([d])
        labels = d["labels"]
        collection.add(
            ids=[f"{doc}#{i}" for i in range(len(pieces))],
            embeddings=embedder.encode([p["text"] for p in pieces], normalize_embeddings=True),
            documents=[p["text"] for p in pieces],
            metadatas=[{"doc": doc, "fingerprint": fp,
                        "access": labels.get("access", "none"),      # no label: locked
                        "superseded": "superseded_by" in labels,      # an old version that was replaced
                        "title": labels.get("title", doc),
                        "version": str(labels.get("version", "?"))} for _ in pieces],
        )
        report["pieces_embedded"] += len(pieces)
    return report


def build_index():
    """Open the database and bring it up to date. Returns (all pieces, the collection) for the scoreboard."""
    collection = open_db()
    sync(collection)
    stored = collection.get(include=["metadatas"])
    return stored["ids"], collection


# ---------- Step 4: retrieval, the filter now runs inside the database ----------

def search(question, chunks, collection, k=TOP_K, user_access=("all",)):
    q = embedder.encode([question], normalize_embeddings=True)[0]
    result = collection.query(
        query_embeddings=[q], n_results=k,
        where={"$and": [{"access": {"$in": list(user_access)}}, {"superseded": False}]},
        include=["documents", "metadatas", "distances"],
    )
    return [{"doc": m["doc"], "labels": {"title": m["title"], "version": m["version"], "access": m["access"]},
             "text": text, "score": 1 - dist}                # cosine distance -> similarity
            for text, m, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])]


# ---------- Step 5: generation (same as episode 2) ----------

LAST_USAGE = {}   # tokens and seconds of the last answer, read by the scoreboard

def sources_text(found):
    """The five pieces exactly as the AI sees them. The teacher gets this same text (episode 4 fix)."""
    def source(c):
        l = c["labels"]
        return f"{c['doc']}, {l['title']}, version {l['version']}"

    return "\n\n".join(f"[{i + 1}] (from {source(c)})\n{c['text']}" for i, c in enumerate(found))


def ask(question, found):
    import anthropic

    context = sources_text(found)
    prompt = (
        "Answer the question using only the sources below. "
        "Cite the sources you used like [1]. "
        "If the sources do not contain the answer, say you don't know.\n\n"
        f"Sources:\n{context}\n\nQuestion: {question}"
    )
    client = anthropic.Anthropic()
    t0 = time.time()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=2000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    LAST_USAGE.update(input=response.usage.input_tokens, output=response.usage.output_tokens,
                      seconds=round(time.time() - t0, 2))
    if response.stop_reason == "refusal":
        return "(the model declined to answer)"
    return "".join(b.text for b in response.content if b.type == "text")


if __name__ == "__main__":
    question = " ".join(a for a in sys.argv[1:] if not a.startswith("--")) \
        or "What is the hotel limit per night in a Tier-2 city?"
    t0 = time.time()
    collection = open_db()
    report = sync(collection)
    print(f"Database: {collection.count()} pieces. New files: {len(report['new'])}, "
          f"changed: {len(report['changed'])}, deleted: {len(report['deleted'])}, "
          f"unchanged: {report['unchanged']}. Pieces embedded now: {report['pieces_embedded']} "
          f"({time.time() - t0:.1f} s).\n")
    found = search(question, None, collection)
    for i, c in enumerate(found, 1):
        print(f"[{i}] {c['score']:.2f}  {c['doc']}: {c['text'][:70]!r}")
    if "--answer" in sys.argv or os.environ.get("ANTHROPIC_API_KEY"):
        print("\n" + ask(question, found))
