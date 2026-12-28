"""Reproduce frozen same-corpus challenge metrics from explicit review labels.

No model or API is called. Answer judgments are AI-assisted, not independent
human adjudications. Gold citations measure exact page-ID match, not entailment.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import random
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/extensions/challenge"
BENCH = ROOT / "data/benchmark/challenge_set.json"
VARIANTS = ("original_D_full_page", "original_D_auto_region",
            "scoped_full_page", "scoped_auto_region")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired(a, b, groups, name):
    wins = sum(y > x for x, y in zip(a, b))
    losses = sum(y < x for x, y in zip(a, b))
    d = wins + losses
    p = min(1, 2 * sum(math.comb(d, k) for k in range(min(wins, losses) + 1)) / 2**d)
    rng = random.Random(42)
    strata = [[i for i, g in enumerate(groups) if g == c] for c in sorted(set(groups))]
    diffs = [y - x for x, y in zip(a, b)]
    boot = sorted(sum(diffs[rng.choice(s)] for s in strata for _ in s) / len(a)
                  for _ in range(10000))
    return dict(comparison=name, n=len(a), gains=wins, losses=losses,
                delta=sum(diffs)/len(a), ci_low=boot[249], ci_high=boot[9749],
                exact_mcnemar_p=p)


def main():
    manifest = read(BENCH.with_name("challenge_manifest.json"))
    protocol = read(OUT / "challenge_protocol.json")
    assert digest(BENCH) == manifest["benchmark_sha256"] == protocol["challenge_sha256"]
    lock = read(OUT / "review_manifest.json")
    for rel, sha in lock["sha256"].items():
        assert digest(ROOT / rel) == sha, f"Modified reviewed input: {rel}"
    qs = read(BENCH)
    qmap = {q["id"]: q for q in qs}
    assert Counter(q["category"] for q in qs) == dict(text=8, table=8, diagram=8, unanswerable=8)
    rows = read(OUT / "challenge_answers.json")
    with (OUT / "answer_review.csv").open(encoding="utf-8", newline="") as f:
        reviews = {(r["variant"], r["id"]): r for r in csv.DictReader(f)}
    assert len(rows) == len(reviews) == 128
    assert {(r["variant"], r["id"]) for r in rows} == set(reviews)
    scored = {}
    per_question = []
    for r in rows:
        key = (r["variant"], r["id"])
        q, review = qmap[r["id"]], reviews[key]
        assert r["query"] == q["query"] and r["category"] == q["category"]
        accepted = r["parse_status"] == "OK" and str(r["answer"]).strip().upper() != "NOT_FOUND"
        correct = int(review["answer_correct"])
        if not q["answerable"]:
            assert correct == int(not accepted)
        gold_retrieved = bool(set(r["page_ids"]) & set(q["gold_page_ids"]))
        gold_cited = accepted and r["page_id"] in q["gold_page_ids"]
        valid_cited = accepted and r["page_id"] in r["page_ids"]
        grounded_correct = correct and gold_cited
        scored[key] = dict(variant=r["variant"], id=q["id"], category=q["category"],
            answerable=q["answerable"], answer_correct=correct, accepted=int(accepted),
            gold_retrieved=int(gold_retrieved), gold_page_cited=int(gold_cited),
            retrieved_page_cited=int(valid_cited), correct_gold_cited=int(grounded_correct),
            crop_selected=int(r["automatically_selected_region"] is not None),
            error_type=review["error_type"], note=review["note"])
        per_question.append(scored[key])
    table("per_question_metrics.csv", per_question)
    summary = []
    by_cat = []
    errors = []
    for v in VARIANTS:
        rs = [scored[v, q["id"]] for q in qs]
        ans = [r for r in rs if r["answerable"]]
        unans = [r for r in rs if not r["answerable"]]
        nacc = sum(r["accepted"] for r in rs)
        nc = sum(r["answer_correct"] for r in ans)
        nr = sum(r["answer_correct"] for r in unans)
        summary.append(dict(variant=v, answerable_n=len(ans), answer_correct=nc,
            answer_accuracy=nc/len(ans), unanswerable_n=len(unans),
            correct_rejections=nr, unanswerable_rejection_rate=nr/len(unans),
            task_correct=nc+nr, task_accuracy=(nc+nr)/len(rs),
            accepted=nacc, coverage=nacc/len(rs), selective_risk=(nacc-nc)/nacc if nacc else None,
            gold_page_cited=sum(r["gold_page_cited"] for r in ans),
            citation_accuracy_all_answerable=sum(r["gold_page_cited"] for r in ans)/len(ans),
            correct_gold_cited=sum(r["correct_gold_cited"] for r in ans),
            correct_and_gold_cited_rate=sum(r["correct_gold_cited"] for r in ans)/len(ans),
            invalid_page_id_among_accepted=sum(r["accepted"] and not r["retrieved_page_cited"] for r in rs),
            crop_selected=sum(r["crop_selected"] for r in rs)))
        for cat in ("text", "table", "diagram", "unanswerable"):
            sub = [r for r in rs if r["category"] == cat]
            c = sum(r["answer_correct"] for r in sub)
            by_cat.append(dict(variant=v, category=cat, n=len(sub), correct=c, accuracy=c/len(sub)))
        errors.extend(dict(variant=v, error_type=k, count=n)
                      for k, n in sorted(Counter(r["error_type"] for r in rs).items()))
    table("answer_metrics.csv", summary)
    table("answer_metrics_by_category.csv", by_cat)
    table("error_taxonomy.csv", errors)
    rankings = {}
    for name in ("A_dense", "BM25_only", "B_hybrid", "C_reranked"):
        rankings[name] = read(ROOT / f"results/predictions/retrieval_{name}_challenge.json")
    for row in read(OUT / "original_D_rankings.json") + read(OUT / "extension_rankings.json"):
        rankings.setdefault(row["variant"], []).append(row)
    retrieval = []
    hits = {}
    for name, rs in rankings.items():
        assert len(rs) == 32 and len({r["id"] for r in rs}) == 32
        rank = {}
        for r in rs:
            q = qmap[r["id"]]
            assert r["query"] == q["query"]
            pages = r["ranked_pages"]
            assert len({p["page_id"] for p in pages}) == len(pages)
            assert [p["rank"] for p in pages] == list(range(1, len(pages)+1))
            rank[q["id"]] = next((p["rank"] for p in pages if p["page_id"] in q["gold_page_ids"]), None)
            assert rank[q["id"]] == r["first_relevant_rank"]
        hits[name] = rank
        for cat in ("overall", "text", "table", "diagram"):
            subset = [rank[q["id"]] for q in qs if q["answerable"] and (cat=="overall" or q["category"]==cat)]
            m = dict(variant=name, category=cat, n=len(subset))
            for k in (1, 3, 20):
                n = sum(x is not None and x <= k for x in subset)
                m[f"hits_at_{k}"] = n
                m[f"recall_at_{k}"] = n / len(subset)
            retrieval.append(m)
    table("retrieval_metrics.csv", retrieval)
    ay = [q for q in qs if q["answerable"]]
    pairs = [paired([int(hits["original_D"][q["id"]] in (1,2,3)) for q in ay],
                    [int(hits["component_scoped_fusion"][q["id"]] in (1,2,3)) for q in ay],
                    [q["category"] for q in ay], "original D vs scoped: R@3")]
    for field, keys in (("answer_accuracy", ay), ("task_accuracy", qs), ("gold_cited_correct", ay)):
        key = "correct_gold_cited" if field == "gold_cited_correct" else "answer_correct"
        pairs.append(paired([scored["original_D_full_page",q["id"]][key] for q in keys],
                            [scored["scoped_auto_region",q["id"]][key] for q in keys],
                            [q["category"] for q in keys], f"original full vs scoped auto: {field}"))
    pairs.append(paired([scored["scoped_full_page",q["id"]]["answer_correct"] for q in ay],
                        [scored["scoped_auto_region",q["id"]]["answer_correct"] for q in ay],
                        [q["category"] for q in ay], "scoped full vs scoped auto: answer accuracy"))
    table("paired_comparisons.csv", pairs)
    print("CHALLENGE EVALUATION: PASS (128 predictions; reviewed labels fixed)")
    for s in summary:
        print(s["variant"], f"answer {s['answer_correct']}/24; task {s['task_correct']}/32; rejection {s['correct_rejections']}/8")
    for p in pairs:
        print(p["comparison"], f"delta {p['delta']:+.3f}; exact p={p['exact_mcnemar_p']:.3f}")


if __name__ == "__main__":
    main()
