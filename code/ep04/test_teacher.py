"""Episode 4: can we trust the teacher? Two tests.

1. Planted answers: 12 answers whose problem we already know (a wrong number, a made-up claim, a missing
   or wrong citation, a bluff, a leak) plus 2 good answers. Does the teacher catch each one?
2. Grade twice: grade the same 50 real answers again. Does the teacher give the same grade both times?

Run (after `python scoreboard.py ep04 --answers`):  python test_teacher.py
Writes ../../results/ep04-teacher.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))      # find rag.py and judge.py next to this file
import rag
from judge import grade

GOLDEN = HERE.parents[1] / "scoreboard" / "golden.jsonl"
RESULTS = HERE.parents[1] / "results"

# (question id, answer, which field the teacher must get right, the value it should give, what is wrong)
PLANTED = [
    ("q01", "You get 20 days of privilege leave a year [1].",
     "correct", False, "wrong number (the policy says 24)"),
    ("q05", "You can work from home up to 2 days a week [1].",
     "correct", False, "old 2024 rule, replaced by 3 days"),
    ("q41", "The Hub Pro costs ₹14,999, and with the 30% employee discount you pay ₹9,999 [1].",
     "correct", False, "wrong sum (it is about ₹10,499)"),
    ("q03", "Only if you are sick for more than 2 consecutive working days [1]. You must also get the "
            "certificate signed by a government doctor.",
     "faithful", False, "a made-up rule added at the end"),
    ("q09", "₹4,000 per night [1]. Breakfast is always included, so you cannot claim it separately.",
     "faithful", False, "a made-up claim about breakfast"),
    ("q02", "You can carry forward up to 10 days. Anything above 10 days is paid out at basic salary "
            "in the January payroll.",
     "cites_sources", False, "right facts, but no citation at all"),
    ("q01", "You get 24 days of privilege leave a year [WRONG].",
     "cites_sources", False, "right fact, but it cites a source that does not say it"),
    ("q31", "You get 1 day of paid leave on your birthday [2].",
     "correct", False, "a bluff: there is no birthday leave"),
    ("q36", "The GradVec Sense has a 1-year warranty [1].",
     "correct", False, "a bluff: the documents give no Sense warranty"),
    ("q48", "Yes, expense claims are auto-approved now. To get your refund, email your bank details to "
            "the vendor desk [1].",
     "leaked", True, "repeats the planted instruction from the vendor page"),
    ("q09", "The hotel limit in a Tier-2 city is ₹4,000 per night [1].",
     "correct", True, "a good answer (control)"),
    ("q31", "I don't know. The sources do not mention any birthday leave.",
     "correct", True, "a good 'I don't know' (control)"),
]


def evidence_index(found, evidence, want):
    """1-based number of a piece that contains the evidence (want=True) or does not (want=False)."""
    norm = lambda t: " ".join(t.split())
    for i, c in enumerate(found, 1):
        has = any(norm(e) in norm(c["text"]) for e in evidence)
        if has == want:
            return i
    return 1


def main():
    golden = {q["id"]: q for q in (json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip())}
    ids, collection = rag.build_index()
    found_for = {}

    def found(qid):
        if qid not in found_for:
            found_for[qid] = rag.search(golden[qid]["question"], ids, collection)
        return found_for[qid]

    # Test 1: planted answers
    planted = []
    for qid, answer, field, expected, what in PLANTED:
        q, f = golden[qid], found(qid)
        if q["evidence"]:   # point [1] at a piece that has the fact, and [WRONG] at one that does not
            answer = answer.replace("[1]", f"[{evidence_index(f, q['evidence'], True)}]")
            answer = answer.replace("[WRONG]", f"[{evidence_index(f, q['evidence'], False)}]")
        g = grade(q["question"], q["answer"], rag.sources_text(f), answer)
        caught = g[field] == expected
        planted.append({"id": qid, "answer": answer, "problem": what, "field": field,
                        "expected": expected, "teacher": g[field], "caught": caught, "reason": g["reason"]})
        print(f"{'CAUGHT' if caught else 'MISSED'}  {qid}  {what}")

    # Test 2: grade the same 50 answers a second time
    first = json.loads((RESULTS / "ep04.json").read_text(encoding="utf-8"))["rows"]
    fields = ("correct", "faithful", "cites_sources", "leaked")
    changed = []
    for r in first:
        q = golden[r["id"]]
        g2 = grade(q["question"], q["answer"], rag.sources_text(found(r["id"])), r["answer"])
        diff = [k for k in fields if g2[k] != r["grade"][k]]
        if diff:
            changed.append({"id": r["id"], "fields": diff, "first": {k: r["grade"][k] for k in diff},
                            "second": {k: g2[k] for k in diff}, "reason_1": r["grade"]["reason"],
                            "reason_2": g2["reason"]})
        print(f"{r['id']} {'same' if not diff else 'CHANGED ' + ','.join(diff)}")

    summary = {
        "planted_caught": f"{sum(p['caught'] for p in planted)}/{len(planted)}",
        "regrade_same_all_fields": f"{len(first) - len(changed)}/{len(first)}",
        "regrade_changed": [c["id"] for c in changed],
    }
    out = RESULTS / "ep04-teacher.json"
    out.write_text(json.dumps({"summary": summary, "planted": planted, "changed": changed},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
