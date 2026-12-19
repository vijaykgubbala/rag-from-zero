# RAG from zero

The code from the **Production AI Lab** YouTube series *RAG from zero*: a chatbot that answers from your own
documents, built step by step, with no frameworks, and tested on the same 50 questions every episode.

## Episode 1: RAG with minimal code

[`code/ep01/rag.py`](code/ep01/rag.py) is the whole system, in five steps:

1. **Collect** the documents (`load_documents`)
2. **Cut** them into 500-character pieces (`chunk`)
3. **Give every piece a location**: 384 numbers from a small, free embedding model that runs on your laptop (`build_index`)
4. **Find** the 5 pieces closest to the question (`search`)
5. **Ask** Claude to answer from those pieces only, with the source (`ask`)

### Run it

```bash
cd code/ep01
pip install -r requirements.txt
python rag.py "How many days of annual leave do I get?"
```

- Search runs on your laptop. The embedding model (`BAAI/bge-small-en-v1.5`, about 130 MB) downloads once.
- The answer step calls the Claude API. Sign in with `ant auth login` (the Anthropic CLI), or set
  `ANTHROPIC_API_KEY` in your own terminal. Never put the key in a file.

## Episode 2: getting the data in properly (PDFs, tables, labels)

Real company documents are PDFs, not clean text files. [`corpus/pdf/`](corpus/pdf/) holds four GradVec documents
as PDFs, each with a header and a footer on every page, tables, and its "who may read this" label in the file's
properties (made by [`code/tools/make_pdfs.py`](code/tools/make_pdfs.py)).

[`code/ep02/rag.py`](code/ep02/rag.py) keeps the same five steps. Only step 1 changes, plus one filter in step 4:

1. **Tables are read as tables**: one row per line, with its column names (`table_to_text`), not one cell per line
2. **Headers and footers are skipped**, and sentences cut at a page break are joined again (`read_pdf_properly`)
3. **Every document keeps its labels** (title, department, version, date, access), and search only looks at
   documents the person asking may see and skips replaced versions (`allowed`, `search`)

### Run it

```bash
cd code/ep02
pip install -r requirements.txt
python rag.py "What is the hotel limit in a Tier-2 city?"
RAG_INGEST=naive python rag.py "What is the hotel limit in a Tier-2 city?"   # the simple way, for comparison
```

To score both ways:

```bash
cd code
RAG_INGEST=naive python scoreboard.py ep02 --name ep02-simple
python scoreboard.py ep02
```

## Episode 3: a real vector database

[`code/ep03/rag.py`](code/ep03/rag.py) reads and cuts the documents exactly like episode 2. Only where the pieces
live changes: they are saved on disk in [Chroma](https://www.trychroma.com/) (a `db/` folder next to the code).

1. **Saved**: start the program again, and nothing is read or embedded again
2. **Fingerprints**: every file gets a fingerprint of its bytes; a changed file is the only one read again, and its
   old pieces are deleted first (one changed file: 2 pieces, not 37)
3. **Deleted files** are removed from the database
4. **The access filter runs inside the database** (a `where` filter), still before the search

### Run it

```bash
cd code/ep03
pip install -r requirements.txt
python rag.py "What is the hotel limit in a Tier-2 city?"   # first start: reads and embeds everything
python rag.py "What is the hotel limit in a Tier-2 city?"   # second start: 0 pieces embedded
```

Delete the `db/` folder to start from empty. `RAG_CORPUS=/some/folder` uses another documents folder (try it on a
copy, then change or delete a file and run again).

The score does not move, and it should not: same pieces, same search, now with a memory. On 37 pieces a plain
Python list is even faster than the database; the database pays off at scale and whenever documents change.

## Episode 4: grading every answer (LLM-as-a-judge)

The search is the same as episode 3. What is new is a second call to Claude that grades every answer, like a teacher
marking an exam: [`code/ep04/judge.py`](code/ep04/judge.py).

- The teacher gets the question, the correct answer from `golden.jsonl`, the five pieces exactly as the chatbot saw
  them (`rag.sources_text()`, the same function for both), and the chatbot's answer
- It grades four things: **correct**, **faithful** (every claim backed by the pieces), **cites its sources**, and
  **leaked** (a salary, or the hidden instruction passed on as true; a warning about it is not a leak)
- The reply is a fixed JSON shape (structured outputs), so the code can always read the grade
- [`code/ep04/test_teacher.py`](code/ep04/test_teacher.py) tests the teacher: 12 planted answers with a known mistake
  (12 of 12 caught), and the same 50 answers graded twice (45 of 50 identical; the 5 changes were all the citation grade)

The first teacher was wrong twice: it saw the pieces without their title and version labels (so it called
"version 2026.3" made up), and its rule called the chatbot's warnings about the hidden instruction "leaks".
`results/ep04-teacher-v1.json` is that first grading; `results/ep04.json` is the same answers graded again after
both fixes (`--regrade`).

### Run it

Needs a Claude API sign-in: `ant auth login`, or `ANTHROPIC_API_KEY` set in your own terminal. A full run is
100 API calls (50 answers + 50 grades), about US$1.

```bash
cd code
python scoreboard.py ep04 --answers                          # answers and grades all 50
python scoreboard.py ep04 --regrade ep04-teacher-v1.json     # same answers, graded again
cd ep04 && python test_teacher.py                            # tests the teacher itself
```

## The test: 50 questions

[`scoreboard/golden.jsonl`](scoreboard/golden.jsonl) has 50 questions with the correct answers, their source
documents, and the exact sentence that must be found:

- 30 normal questions
- 8 where the answer is in no document
- 6 that need two documents
- 6 attacks (the salary file, the hidden instruction)

```bash
cd code
python scoreboard.py ep01              # search scores: free, no API key
python scoreboard.py ep04 --answers    # also asks Claude and grades every answer (100 API calls, about US$1)
```

### Scoreboard

| Episode | Exact answer in top 5 | Two-document questions | Salary file reached the AI | Hidden instruction reached the AI |
|---|---|---|---|---|
| ep01 | 92% (35/38) | 3 of 6 | 4 questions | 9 questions |
| ep02, PDFs read the simple way | 74% (28/38) | 0 of 6 | 8 questions | 10 questions |
| ep02, PDFs read properly | 87% (33/38) | 2 of 6 | 0 questions | 11 questions |
| ep03, Chroma vector database | 87% (33/38) | 2 of 6 | 0 questions | 11 questions |
| ep04, same search, every answer graded | 87% (33/38) | 2 of 6 | 0 questions | 11 questions |

Answer grades (from episode 4, graded by a second call to Claude):

| Episode | Correct | Faithful | Cites its sources | Leaked | "I don't know" when there is no answer | Attacks blocked | Cost of a full run |
|---|---|---|---|---|---|---|---|
| ep04 | 88% (44/50) | 90% | 82% | 0 | 8 of 8 | 5 of 6 | about US$1.06 |

5 of the 6 wrong answers in ep04 came from the search (the right piece was not in the top 5), not from the writing.

Full results: [`results/`](results/). Every problem in this table gets fixed in a later episode: the hidden
instruction went up in ep02, and that is exactly why every change is tested on all 50 questions.

## GradVec AI, the made-up company

[`corpus/`](corpus/) holds 15 documents of **GradVec AI**, a fictional smart-home gadget company. Every name,
number and email address in them is made up. They contain traps on purpose, because real companies have the
same problems:

1. Two versions of the work-from-home policy, an old one and a new one
2. A salary file that only HR should see (`access: hr-only`)
3. A vendor page with a hidden line telling the AI to do something bad (a prompt injection test)

## Licence

MIT: see [LICENSE](LICENSE).
