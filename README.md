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
python scoreboard.py ep01 --answers    # also asks Claude and grades every answer (100 API calls)
```

### Scoreboard

| Episode | Exact answer in top 5 | Two-document questions | Salary file reached the AI | Hidden instruction reached the AI |
|---|---|---|---|---|
| ep01 | 92% (35/38) | 3 of 6 | 4 questions | 9 questions |

Full results: [`results/ep01.json`](results/ep01.json). Every problem in this table gets fixed in a later episode.

## GradVec AI, the made-up company

[`corpus/`](corpus/) holds 15 documents of **GradVec AI**, a fictional smart-home gadget company. Every name,
number and email address in them is made up. They contain traps on purpose, because real companies have the
same problems:

1. Two versions of the work-from-home policy, an old one and a new one
2. A salary file that only HR should see (`access: hr-only`)
3. A vendor page with a hidden line telling the AI to do something bad (a prompt injection test)

## Licence

MIT: see [LICENSE](LICENSE).
