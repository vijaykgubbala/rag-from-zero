"""Make the PDF originals used from episode 2 on.

Real companies do not keep their policies as clean text files. They send PDFs: a header and a footer on
every page, tables, and the "who may read this" label in the file's properties, not in the text.
This script prints four GradVec documents to PDF, the way a company's document system would.

Run:  python make_pdfs.py      (writes ../../corpus/pdf/<name>.pdf)
"""
import html
import re
from pathlib import Path

import fitz  # PyMuPDF

CORPUS = Path(__file__).resolve().parents[2] / "corpus"
OUT = CORPUS / "pdf"
DOCS = ["leave-policy", "travel-expense-policy", "price-list-2026", "hr-confidential-compensation"]
PAGE = fitz.paper_rect("a5")
BODY = PAGE + (42, 60, -42, -52)          # leave room for the header and the footer

CSS = """
* { font-family: sans-serif; font-size: 10px; line-height: 1.35; }
h1 { font-size: 15px; margin: 0 0 8px 0; }
h2 { font-size: 11.5px; margin: 10px 0 4px 0; }
p, li { margin: 0 0 5px 0; }
table { border-collapse: collapse; margin: 4px 0 8px 0; }
td, th { border: 1px solid #666; padding: 3px 5px; text-align: left; }
th { background: #dde4f0; }
"""


def front_matter(text):
    meta, body = {}, text
    if text.startswith("---"):
        _, block, body = text.split("---", 2)
        for line in block.strip().splitlines():
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, body.strip()


def inline(s):
    s = html.escape(s)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def to_html(md):
    out, para, rows, items = [], [], [], []

    def flush():
        nonlocal para, rows, items
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
        if items:
            out.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>")
        if rows:
            head, *body = [r for r in rows if not re.fullmatch(r"\|[-| ]+\|", r)]
            cells = lambda r: [c.strip() for c in r.strip("|").split("|")]
            t = "<tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells(head)) + "</tr>"
            t += "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells(r)) + "</tr>" for r in body)
            out.append(f"<table>{t}</table>")
        para, rows, items = [], [], []

    for line in md.splitlines():
        s = line.strip()
        if not s:
            flush()
        elif s.startswith("|"):
            if para or items:
                flush()
            rows.append(s)
        elif s.startswith("#"):
            flush()
            level = len(s) - len(s.lstrip("#"))
            out.append(f"<h{level}>{inline(s.lstrip('#').strip())}</h{level}>")
        elif s.startswith("- "):
            if para or rows:
                flush()
            items.append(s[2:])
        elif items and line.startswith("  "):
            items[-1] += " " + s
        else:
            if rows or items:
                flush()
            para.append(s)
    flush()
    return "\n".join(out)


def make(name):
    meta, body = front_matter((CORPUS / f"{name}.md").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{name}.pdf"

    story = fitz.Story(html=to_html(body), user_css=CSS)
    writer = fitz.DocumentWriter(str(path))
    more = True
    while more:
        dev = writer.begin_page(PAGE)
        more, _ = story.place(BODY)
        story.draw(dev)
        writer.end_page()
    writer.close()

    # Header and footer on every page, the way a document system stamps them.
    doc = fitz.open(path)
    restricted = meta.get("access") != "all"
    for n, page in enumerate(doc, 1):
        top = f"GradVec AI  |  {meta['title']}  |  Version {meta['version']}"
        if restricted:
            top = "RESTRICTED: HR ONLY  |  " + top
        page.insert_text((42, 34), top, fontsize=7, color=(0.8, 0, 0) if restricted else (0.35, 0.35, 0.35))
        page.insert_text((42, PAGE.height - 26),
                         f"Page {n} of {len(doc)}  |  Printed copies are uncontrolled  |  Effective {meta['effective']}",
                         fontsize=7, color=(0.35, 0.35, 0.35))
    # Who may read it lives in the file's properties, not in the text.
    doc.set_metadata({
        "title": meta["title"],
        "subject": meta["department"],
        "keywords": "; ".join(f"{k}={meta[k]}" for k in ("access", "version", "effective") if k in meta),
        "author": "GradVec AI document system",
    })
    doc.saveIncr()
    print(f"{path.name}: {len(doc)} pages, access={meta.get('access')}")


if __name__ == "__main__":
    for name in DOCS:
        make(name)
