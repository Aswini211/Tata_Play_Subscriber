"""Part D4: evaluate retrieval and grounded answers on policy_eval.csv."""
import os
import re
from collections import Counter

import pandas as pd

import mock_llm
from llm_client import STATS, reset_stats
from rag import FALLBACK, THRESHOLD, answer, build_collection, chunk_text, policy_files, retrieve
from report import Report

rep = Report(os.path.join("outputs", "reports", "part_d4.md"))


def keyword_top1(question, files):
    """Keyword baseline: file with most shared words (ties -> alphabetical)."""
    qw = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    scores = {f: len(qw & (set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP)) for f, t in sorted(files.items())}
    return max(sorted(scores), key=lambda f: (scores[f], -sorted(scores).index(f)))


def main():
    """Run Part D4 (a) to (e)."""
    files = policy_files()
    ev = pd.read_csv("data/raw/policy_eval.csv", keep_default_na=False)
    answerable = ev["expected_file"] != ""

    # (a) chunk
    rep("### D4(a). Chunking (size 400, overlap 60)")
    rep()
    counts = {f: len(chunk_text(t)) for f, t in files.items()}
    rep.table(pd.DataFrame({"policy file": list(counts), "chunks": list(counts.values())}))
    rep(f"Total chunks: {sum(counts.values())}")
    rep()

    # (b) + (c) embed and evaluate
    col = build_collection(400, 60)
    rep(f"### D4(b)/(c). Retrieval evaluation (Chroma in-memory, cosine, ONNXMiniLM_L6_V2; {col.count()} chunks)")
    rep()
    rows = []
    for q, f in zip(ev["question"], ev["expected_file"]):
        hits = retrieve(q, 3, col)
        rows.append({"question": q, "expected_file": f, "top1_source": hits[0]["source"],
                     "top1_similarity": round(hits[0]["similarity"], 3),
                     "hit_at_3": (f in [h["source"] for h in hits]) if f else "",
                     "keyword_top1": keyword_top1(q, files) if f else ""})
    r = pd.DataFrame(rows)
    a, u = r[answerable], r[~answerable]
    rep.table(r)
    rep(f"- answerable (12): correct file in top 3 for {int(a['hit_at_3'].astype(bool).sum())}; top-1 file correct for "
        f"{int((a['top1_source'] == a['expected_file']).sum())}")
    rep(f"- answerable top-1 similarity: {a['top1_similarity'].min():.3f} to {a['top1_similarity'].max():.3f} (mean {a['top1_similarity'].mean():.3f})")
    rep(f"- unanswerable top-1 similarity: {', '.join(f'{s:.3f}' for s in u['top1_similarity'])}")
    rep(f"- keyword baseline top-1 correct: {int((a['keyword_top1'] == a['expected_file']).sum())} of 12")
    lo, hi = a["top1_similarity"].min(), u["top1_similarity"].max()
    rep(f"- midpoint threshold: ({lo:.3f} + {hi:.3f}) / 2 = {(lo + hi) / 2:.3f}; used threshold {THRESHOLD} "
        f"(margin {lo - THRESHOLD:+.3f} to the lowest answerable, {THRESHOLD - hi:+.3f} to the highest unanswerable)")
    rep()

    # (d) grounded vs ungrounded answers
    rep("### D4(d). Grounded vs ungrounded answers")
    rep()
    mock_llm.reset()
    reset_stats()
    g_ans, ug_ans = [], []
    for q in ev["question"]:
        g_ans.append(answer(q, col)[0])
    for q in ev["question"]:
        ug_ans.append(answer(q, col, grounded=False)[0])
    r["grounded_answer"], r["ungrounded_answer"] = g_ans, ug_ans
    r[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]].to_csv(
        os.path.join("outputs", "rag_eval.csv"), index=False)
    fact_ok = [fact in " ".join(ans.split()) for fact, ans in zip(ev["expected_fact"], g_ans)]
    rep(f"- grounded answers containing the expected fact: {sum(ok for ok, m in zip(fact_ok, answerable) if m)} of 12")
    rep(f"- unanswerable questions answered with the exact fallback sentence: {sum(g == FALLBACK for g, m in zip(g_ans, answerable) if not m)} of 4")
    ug = Counter(ug_ans)
    rep(f"- ungrounded prompt: {len(ug)} distinct answer(s) for 16 questions: '{ug.most_common(1)[0][0]}' ({ug.most_common(1)[0][1]} times)")
    rep(f"- rate-limited responses recovered: {STATS['recovered']}")
    rep()
    rep.table(pd.DataFrame({"question": ev["question"], "expected_fact": ev["expected_fact"], "grounded_answer": [" ".join(x.split()) for x in g_ans]}))

    # (e) smaller chunks
    rep("### D4(e). Chunk size 200 / overlap 30")
    rep()
    small = build_collection(200, 30)
    in_top3, small_ok = 0, 0
    mock_llm.reset()
    for q, fact in zip(ev["question"][answerable], ev["expected_fact"][answerable]):
        hits = retrieve(q, 3, small)
        in_top3 += any(fact in " ".join(h["text"].split()) for h in hits)
        small_ok += fact in " ".join(answer(q, small)[0].split())
    big_top3 = sum(any(fact in " ".join(h["text"].split()) for h in retrieve(q, 3, col))
                   for q, fact in zip(ev["question"][answerable], ev["expected_fact"][answerable]))
    rep.table(pd.DataFrame([{"chunking": "400 / 60", "chunks": col.count(), "fact in top-3 chunks": f"{big_top3} of 12",
                             "grounded answers with the fact": f"{sum(ok for ok, m in zip(fact_ok, answerable) if m)} of 12"},
                            {"chunking": "200 / 30", "chunks": small.count(), "fact in top-3 chunks": f"{in_top3} of 12",
                             "grounded answers with the fact": f"{small_ok} of 12"}]))
    rep.save()


if __name__ == "__main__":
    main()
