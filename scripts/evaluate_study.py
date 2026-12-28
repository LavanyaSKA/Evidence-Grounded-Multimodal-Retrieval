"""Reproduce held-out retrieval, answer, citation and selective prediction analyses.

No model inference. Reference review is an explicit, auditable input, not a hidden
LLM judge. Numeric reviews use reference tolerances; partial semantic responses
are failures in primary metrics, and can be credited in a sensitivity analysis.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ("A_dense", "B_hybrid", "C_reranked", "D_text_diagnostic", "D_multimodal")
RETRIEVAL = ("A_dense", "B_hybrid", "C_reranked", "D_multimodal")
CATEGORIES = ("overall", "text", "table", "diagram")
TABLES = ROOT / "results/tables/final"
PLOTS = ROOT / "results/plots/final"
SEED = 42
N_BOOTSTRAP = 10000
LABELS = {"A_dense":"A Dense","B_hybrid":"B Hybrid","C_reranked":"C Reranked",
          "D_text_diagnostic":"D-text","D_multimodal":"D Multimodal"}


def read_json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8-sig"))


def digest(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def write_table(name, rows):
    pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False)


def normalized(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    s = s.replace("\u00ad", "").replace("−", "-").replace("–", "-")
    # Whitespace-only differences from PDF extraction do not change a quote.
    return re.sub(r"\s+", "", s)


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    l, t, r, bot = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, r-l) * max(0, bot-t)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def validate_inputs():
    benchmark = read_json("data/benchmark/benchmark_manifest.json")
    protocol = read_json("configs/heldout_protocol.json")
    assert benchmark["benchmark_version"] == protocol["benchmark_version"] == 2
    for name, expected in benchmark["files"].items():
        assert digest(f"data/benchmark/{name}") == expected, name
    for rel, expected in protocol["input_sha256"].items():
        assert digest(rel) == expected, rel
    answer_cfg = read_json("configs/answer_generation_config.json")
    assert digest("scripts/run_grounded_answers.py") == answer_cfg["script_sha256"]
    assert digest("data/processed/page_records.jsonl") == answer_cfg["page_records_sha256"]
    assert protocol["answer_evidence_page_count"] == answer_cfg["top_k"] == 3
    path = ROOT / "data/processed/page_records.jsonl"
    pages = {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            p = json.loads(line)
            assert p["page_id"] not in pages
            pages[p["page_id"]] = p
    assert len(pages) == 239
    print("[PASS] Benchmark hashes, frozen protocol, model script and page record hash")
    return protocol, pages


def load_review():
    df = pd.read_csv(ROOT / "data/benchmark/answer_review.csv", keep_default_na=False)
    assert not df.duplicated(["split","id","config"]).any()
    return {(r["split"],r["id"],r["config"]):r for r in df.to_dict("records")}


def assess_answer(q, p, review):
    if p["parse_status"] != "OK":
        return "invalid", False, False
    if p["answer"] == "NOT_FOUND":
        return "abstained", not q["answerable"], not q["answerable"]
    if not q["answerable"]:
        return "unsupported", False, False
    key = (q["split"], q["id"], p["config"])
    r = review[key]
    assert r["answer"] == p["answer"] and r["reference"] == q["ground_truth_answer"], key
    verdict = r["verdict"]
    if q["grading"]["type"] == "numeric":
        val = float(r["numeric_value_in_gold_units"])
        expected = q["grading"]["expected_value"]
        tolerance = q["grading"]["absolute_tolerance"]
        assert math.isfinite(val)
        numeric_correct = abs(val - expected) <= tolerance + 1e-9
        assert numeric_correct == (verdict == "correct"), key
    return verdict, verdict == "correct", verdict in {"correct","partial"}


def primary_error(q, p, verdict, rank, cited, gold, quote_match):
    if verdict == "invalid":
        return "malformed_output"
    if not q["answerable"]:
        if verdict == "abstained":
            return "success"
        if cited and cited["doc_id"] != q["target_doc_id"]:
            return "entity_code_mismatch"
        return "unsupported_answer"
    if verdict == "correct":
        if not gold:
            return "citation_mismatch_despite_correct_answer"
        return "success"
    if rank is None or rank > 3:
        return "candidate_pool_miss" if rank is None else "top3_retrieval_miss"
    if verdict == "abstained":
        return "false_abstention_with_gold_page"
    if cited and cited["doc_id"] != q["target_doc_id"]:
        return "entity_code_mismatch"
    if verdict == "partial":
        return "incomplete_answer"
    if q["category"] == "table":
        return "table_value_or_condition_error"
    if q["category"] == "diagram":
        return "visual_interpretation_error" if p["image_mode"] else "diagram_text_only_error"
    return "incorrect_or_unsupported_reasoning"


def load_and_score(protocol, pages, review):
    rows, retrieval_rows, used = [], [], set()
    tau = protocol["abstention"]["chosen"]["threshold"]
    for split in ("dev","eval"):
        qs = read_json(f"data/benchmark/{split}_set.json")
        assert len(qs) == (12 if split == "dev" else 40)
        identities = [(q["id"],q["query"]) for q in qs]
        ranks = {}
        for config in RETRIEVAL:
            pred = read_json(f"results/predictions/retrieval_{config}_{split}.json")
            assert [(r["id"],r["query"]) for r in pred] == identities
            ranks[config] = pred
            for q, r in zip(qs,pred):
                assert q["gold_page_ids"] == r["gold_page_ids"] and q["answerable"] == r["answerable"]
                ids = [x["page_id"] for x in r["ranked_pages"]]
                assert len(ids) == len(set(ids)) == 20 and all(i in pages for i in ids)
                assert [x["rank"] for x in r["ranked_pages"]] == list(range(1,21))
                gold = set(q["gold_page_ids"])
                rank = next((i for i,v in enumerate(ids,1) if v in gold), None)
                assert rank == r["first_relevant_rank"]
                retrieval_rows.append({"split":split,"config":config,"id":q["id"],
                    "category":q["category"],"answerable":q["answerable"],"gold_rank":rank,
                    **{f"hit_at_{k}":int(rank is not None and rank <= k) for k in (1,3,5,10,20)},
                    "rr_at_10":1/rank if rank and rank<=10 else 0.0,
                    "latency_ms":r["latency_ms"]})
        for c,d in zip(ranks["C_reranked"],ranks["D_multimodal"]):
            assert {r["page_id"] for r in c["ranked_pages"]} == {r["page_id"] for r in d["ranked_pages"]}
            assert math.isclose(c["top_score"],max(r["cross_encoder_logit"] for r in c["ranked_pages"]))
        for config in CONFIGS:
            source = "D_multimodal" if config == "D_text_diagnostic" else config
            answers = read_json(f"results/answers/answers_{config}_{split}.json")
            assert [(r["id"],r["query"]) for r in answers] == identities
            for q,p,r,c in zip(qs,answers,ranks[source],ranks["C_reranked"]):
                assert p["config"] == config and p["split"] == split and p["image_mode"] == (config=="D_multimodal")
                assert p["page_ids"] == [x["page_id"] for x in r["ranked_pages"][:3]]
                rank = r["first_relevant_rank"]
                verdict, correct, lenient = assess_answer(q,p,review)
                if q["answerable"] and verdict in {"correct","partial","incorrect"}:
                    used.add((split,q["id"],config))
                emitted = p["parse_status"]=="OK" and p["answer"]!="NOT_FOUND"
                abstained = p["parse_status"]=="OK" and p["answer"]=="NOT_FOUND"
                cite_valid = p["page_id"] in p["page_ids"]
                assert cite_valid == p["citation_in_retrieved_pages"]
                cited = pages.get(p["page_id"]) if cite_valid else None
                gold = emitted and cite_valid and p["page_id"] in q["gold_page_ids"]
                quote = p["evidence_quote"]
                # "null", "NOT_FOUND" and extremely short strings are not evidence quotes.
                quote_present = bool(isinstance(quote,str) and len(normalized(quote))>=5
                    and quote.strip().lower() not in {"null","none","not_found"})
                quote_match = bool(emitted and cited and quote_present and
                    normalized(quote) in normalized(cited["text"]))
                score = float(c["top_score"])
                gated = score >= tau
                accepted = gated and emitted
                gated_abstain = not gated or abstained
                region = q["gold_region_norm"]
                bbox = p["bbox_norm"]
                eligible_region = bool(region and config=="D_multimodal")
                iou = box_iou(region,bbox) if eligible_region and gold and bbox else 0.0
                row = {
                    "split":split,"config":config,"id":q["id"],"category":q["category"],
                    "answerable":q["answerable"],"query":q["query"],
                    "reference":q["ground_truth_answer"],"answer":p["answer"],
                    "verdict":verdict,"correct":int(correct),"lenient_correct":int(lenient),
                    "emitted_answer":int(emitted),"explicit_abstention":int(abstained),
                    "invalid_output":int(verdict=="invalid"),
                    "answerability_decision_correct":int((q["answerable"] and emitted) or (not q["answerable"] and abstained)),
                    "gold_rank":rank,"top3_hit":int(rank is not None and rank<=3),
                    "retrieved_pages":json.dumps(p["page_ids"]),"cited_page":p["page_id"],
                    "gold_pages":json.dumps(q["gold_page_ids"]),
                    "citation_in_pool":int(emitted and cite_valid),"gold_page_citation":int(gold),
                    "correct_and_gold_cited":int(correct and gold and q["answerable"]),
                    "quote_present":int(quote_present and emitted),"quote_matches_cited_page":int(quote_match),
                    "correct_cited_quote_matched":int(correct and gold and quote_match and q["answerable"]),
                    "evidence_quote":quote,"evidence_region":p["evidence_region"],
                    "bbox_norm":json.dumps(bbox),"gold_region_norm":json.dumps(region),
                    "region_eligible":int(eligible_region),"bbox_iou":iou if eligible_region else None,
                    "bbox_full_page":int(bbox==[0,0,1,1]),
                    "cross_encoder_logit":score,"gate_pass":int(gated),
                    "gated_emit":int(accepted),"gated_abstain":int(gated_abstain),
                    "gated_system_correct":int((accepted and correct and q["answerable"]) or
                                               (gated_abstain and not q["answerable"])),
                    "primary_error":primary_error(q,p,verdict,rank,cited,gold,quote_match),
                    "cache_reused":int(p["cache_reused"]),
                    "generation_latency_ms":p["generation_latency_ms"],
                    "text_truncated":int(bool(p["truncated_page_ids"])),
                }
                rows.append(row)
    assert used == set(review), (len(used),len(review))
    assert len(rows)==260
    return pd.DataFrame(rows),pd.DataFrame(retrieval_rows)


def safe_ratio(n,d):
    return n/d if d else float("nan")


def wilson(success,n):
    if n==0: return (float("nan"),float("nan"))
    z=1.95996398454; p=success/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den; half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,center-half),min(1,center+half)


def summary_answers(df):
    records=[]
    for (sp,c), g in df.groupby(["split","config"],sort=False):
        for category in CATEGORIES:
            a=g[g.answerable]
            if category!="overall": a=a[a.category==category]
            n=len(a); correct=int(a.correct.sum()); ci=wilson(correct,n)
            records.append({"split":sp,"config":c,"category":category,"n_answerable":n,
                "answer_correct":correct,"answer_accuracy":safe_ratio(correct,n),
                "ci95_low":ci[0],"ci95_high":ci[1],"lenient_accuracy":a.lenient_correct.mean(),
                "citation_accuracy_all_answerable":a.gold_page_citation.mean(),
                "citation_accuracy_given_answer":safe_ratio(a.gold_page_citation.sum(),a.emitted_answer.sum()),
                "correct_and_gold_cited":a.correct_and_gold_cited.mean(),
                "correct_cited_quote_matched":a.correct_cited_quote_matched.mean(),
                "quote_match_given_quote":safe_ratio(a.quote_matches_cited_page.sum(),a.quote_present.sum()),
                "answer_coverage":a.emitted_answer.mean(),
                "false_abstention_rate":a.explicit_abstention.mean(),
                "accuracy_given_gold_in_top3":safe_ratio(a.loc[a.top3_hit==1,"correct"].sum(),a.top3_hit.sum()),
                "invalid":int(a.invalid_output.sum())})
    return pd.DataFrame(records)


def summary_abstention(df):
    records=[]
    for (sp,c),g in df.groupby(["split","config"],sort=False):
        a=g[g.answerable]; u=g[~g.answerable]
        for mode in (["prompt_only","frozen_gate_plus_prompt"] if c in {"C_reranked","D_multimodal"} else ["prompt_only"]):
            gate=mode!="prompt_only"
            emit="gated_emit" if gate else "emitted_answer"
            abstain="gated_abstain" if gate else "explicit_abstention"
            correct_dec=int(a[emit].sum()+u[abstain].sum())
            n_accepted=int(g[emit].sum()); correct_accepted=int(g.loc[(g[emit]==1)&g.answerable,"correct"].sum())
            records.append({"split":sp,"config":c,"mode":mode,"n":len(g),
                "accepted":n_accepted,"correctly_rejected_unanswerable":int(u[abstain].sum()),
                "accepted_answerable":int(a[emit].sum()),"coverage":n_accepted/len(g),
                "answerability_accuracy":correct_dec/len(g),
                "balanced_answerability_accuracy":0.5*(a[emit].mean()+u[abstain].mean()),
                "unanswerable_rejection_rate":u[abstain].mean(),
                "answerable_acceptance_rate":a[emit].mean(),
                "selective_answer_risk":1-safe_ratio(correct_accepted,n_accepted),
                "overall_task_accuracy":g.gated_system_correct.mean() if gate else g.correct.mean(),
                "invalid_outputs":int(g.invalid_output.sum())})
    return pd.DataFrame(records)


def curves(df,tau):
    risk=[]; pr=[]; gate=[]
    for sp,g in df[df.config=="C_reranked"].groupby("split",sort=False):
        s=g.cross_encoder_logit.to_numpy()
        # One point per distinct score plus endpoints. No threshold is selected on eval.
        ts=sorted(set(s),reverse=True)
        ts=[max(ts)+1.0]+ts+[min(ts)-1.0,tau]
        for t in sorted(set(ts),reverse=True):
            selected=s>=t
            y=g.answerable.to_numpy(bool)
            tp=int((selected&y).sum()); fp=int((selected&~y).sum()); tn=int((~selected&~y).sum())
            pr.append({"split":sp,"threshold":t,"precision":safe_ratio(tp,tp+fp),
                "recall":tp/y.sum(),"coverage":selected.mean(),"frozen_threshold":t==tau})
            gate.append({"split":sp,"threshold":t,"coverage":selected.mean(),
                "answerability_accuracy":(tp+tn)/len(g),
                "balanced_accuracy":0.5*(tp/y.sum()+tn/(~y).sum()),
                "answerable_acceptance":tp/y.sum(),"unanswerable_rejection":tn/(~y).sum(),
                "frozen_threshold":t==tau})
            for c in ("C_reranked","D_multimodal"):
                h=df[(df.split==sp)&(df.config==c)]
                accepted=(h.cross_encoder_logit>=t)&(h.emitted_answer==1)
                n=int(accepted.sum())
                correct=int(h.loc[accepted&h.answerable,"correct"].sum())
                risk.append({"split":sp,"config":c,"threshold":t,"accepted":n,
                    "coverage":n/len(h),"risk":1-safe_ratio(correct,n),
                    "frozen_threshold":t==tau})
    return pd.DataFrame(risk),pd.DataFrame(pr),pd.DataFrame(gate)


def paired_test(a,b):
    d=np.asarray(b,dtype=float)-np.asarray(a,dtype=float)
    rng=np.random.default_rng(SEED)
    samples=d[rng.integers(0,len(d),size=(N_BOOTSTRAP,len(d)))].mean(axis=1)
    lo,hi=np.quantile(samples,[.025,.975])
    win=int((d>0).sum()); loss=int((d<0).sum()); discordant=win+loss
    p=min(1.0,2*sum(math.comb(discordant,i) for i in range(min(win,loss)+1))/2**discordant)
    return {"n":len(d),"delta":d.mean(),"bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi,
            "improved":win,"regressed":loss,"mcnemar_exact_p":p}


def statistics(df,retrieval):
    records=[]
    for metric,source,pairs in [
        ("hit_at_1",retrieval,[("A_dense","B_hybrid"),("B_hybrid","C_reranked"),("C_reranked","D_multimodal")]),
        ("hit_at_3",retrieval,[("A_dense","B_hybrid"),("B_hybrid","C_reranked"),("C_reranked","D_multimodal"),("A_dense","D_multimodal")]),
        ("correct",df,[("A_dense","B_hybrid"),("B_hybrid","C_reranked"),
                       ("C_reranked","D_text_diagnostic"),("D_text_diagnostic","D_multimodal"),
                       ("C_reranked","D_multimodal"),("A_dense","D_multimodal")]),
        ("correct_and_gold_cited",df,[("A_dense","D_multimodal"),("C_reranked","D_multimodal")])
    ]:
        evals=source[(source.split=="eval")&source.answerable]
        for c1,c2 in pairs:
            a=evals[evals.config==c1].set_index("id")[metric]
            b=evals[evals.config==c2].set_index("id")[metric].reindex(a.index)
            assert not b.isna().any() and len(a)==30
            records.append({"metric":metric,"from_config":c1,"to_config":c2,**paired_test(a,b)})
    return pd.DataFrame(records)


def plot_metrics(ret,ans,abst,risk,pr,df,tau):
    plt.rcParams.update({"figure.dpi":120,"axes.spines.top":False,"axes.spines.right":False,
                       "font.size":10})
    configs=list(RETRIEVAL)
    ra=ret[(ret.split=="eval") & ret.answerable]
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for ax,k in zip(axes,[1,3]):
        x=np.arange(3); width=.18
        for i,c in enumerate(configs):
            v=[ra[(ra.config==c)&(ra.category==kcat)][f"hit_at_{k}"].mean() for kcat in CATEGORIES[1:]]
            ax.bar(x+(i-1.5)*width,np.asarray(v)*100,width,label=LABELS[c])
        ax.set_xticks(x,CATEGORIES[1:]); ax.set_ylim(0,105);ax.set_ylabel("Percent")
        ax.set_title(f"Recall@{k} by question category")
    axes[1].legend(fontsize=8,loc="upper right");fig.tight_layout()
    fig.savefig(PLOTS/"retrieval_ablation.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    a=ans[(ans.split=="eval")&(ans.category=="overall")].set_index("config").loc[list(CONFIGS)]
    x=np.arange(len(a))
    axes[0].bar(x,a.answer_accuracy*100,color="#2676a8",label="Strict answer accuracy")
    axes[0].scatter(x,a.lenient_accuracy*100,color="#e09534",marker="D",label="All partial answers credited")
    axes[0].errorbar(x,a.answer_accuracy*100,
         yerr=np.maximum(0,np.vstack([a.answer_accuracy-a.ci95_low,a.ci95_high-a.answer_accuracy]))*100,
         fmt="none",ecolor="#333333",capsize=3)
    axes[0].set_title("Answer accuracy (n=30; 95% Wilson intervals)")
    axes[1].bar(x,a.citation_accuracy_all_answerable*100,color="#648bb0",label="Gold-page citation")
    axes[1].bar(x,a.correct_and_gold_cited*100,color="#2c8b61",label="Correct + gold-page citation")
    axes[1].set_title("Citation quality (all 30 answerable queries)")
    for ax in axes:
        ax.set_xticks(x,[LABELS[c] for c in a.index],rotation=22,ha="right");ax.set_ylabel("Percent")
        ax.set_ylim(0,105);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(PLOTS/"answer_citation_accuracy.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for c in ("C_reranked","D_multimodal"):
        r=risk[(risk.split=="eval")&(risk.config==c)].dropna(subset=["risk"]).sort_values("coverage")
        axes[0].step(r.coverage,r.risk,where="post",label=LABELS[c])
        mark=r[r.frozen_threshold]
        axes[0].scatter(mark.coverage,mark.risk,s=55,zorder=3,marker="D")
    axes[0].set(title="Held-out selective risk vs coverage",xlabel="Fraction of all 40 queries answered",ylabel="Error fraction among emitted answers",xlim=(0,1),ylim=(0,1.04))
    axes[0].legend()
    for sp in ("dev","eval"):
        p=pr[(pr.split==sp)].dropna(subset=["precision"]).sort_values("recall")
        axes[1].step(p.recall,p.precision,where="post",label=sp)
        mark=p[p.frozen_threshold];axes[1].scatter(mark.recall,mark.precision,marker="D",s=55)
    axes[1].set(title="Reranker answerability precision–recall",xlabel="Answerable recall",ylabel="Answerable precision",xlim=(0,1.03),ylim=(0,1.04))
    axes[1].legend();fig.tight_layout();fig.savefig(PLOTS/"selective_prediction.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    g=df[(df.split=="eval")&(df.config=="C_reranked")]
    for label,sub,color in [("Answerable",g[g.answerable],"#2676a8"),("Unanswerable",g[~g.answerable],"#e09534")]:
        ax.scatter(sub.cross_encoder_logit,np.full(len(sub),1 if label=="Answerable" else 0)+np.linspace(-.08,.08,len(sub)),alpha=.7,label=label,color=color)
    ax.axvline(tau,ls="--",color="#444",label="Frozen dev threshold")
    ax.set(xlabel="Maximum raw cross-encoder logit",yticks=[0,1],yticklabels=["Unanswerable","Answerable"],title="Held-out logit overlap")
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(PLOTS/"logit_overlap.png",dpi=180);plt.close(fig)
    errors=df[(df.split=="eval")&(df.primary_error!="success")]
    counts=pd.crosstab(errors.primary_error,errors.config).reindex(columns=list(CONFIGS),fill_value=0)
    fig,ax=plt.subplots(figsize=(10,6.5));counts.rename(columns=LABELS).plot.barh(ax=ax)
    ax.set_xlabel("Number of questions");ax.set_title("Primary error taxonomy — held-out queries");ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(PLOTS/"error_taxonomy.png",dpi=180);plt.close(fig)


def evidence_overlays(df,pages):
    from PIL import Image
    from matplotlib.patches import Rectangle
    for id in ["E-D03","E-D05","E-D06","E-D07","E-B01"]:
        r=df[(df.split=="eval")&(df.config=="D_multimodal")&(df.id==id)].iloc[0]
        gold=json.loads(r.gold_pages)[0]
        predicted=r.cited_page if r.cited_page in pages else json.loads(r.retrieved_pages)[0]
        ids=(gold,predicted)
        paths=[ROOT/pages[p]["image_path"] for p in ids]
        if not all(p.is_file() for p in paths):
            print(f"[SKIP] {id}: original page PNGs not available; run locally to render overlays")
            continue
        fig,axs=plt.subplots(1,2,figsize=(11,7))
        for ax,p,path,box,label,color in zip(axs,ids,paths,
            [json.loads(r.gold_region_norm),json.loads(r.bbox_norm) if predicted==r.cited_page else None],
            ["Gold evidence","Model citation" if predicted==r.cited_page else "Top retrieved page (no usable citation)"],["#00a15c","#dd4124"]):
            im=Image.open(path).convert("RGB")
            ax.imshow(im);ax.axis("off");ax.set_title(f"{label}\n{p}",fontsize=10)
            if box:
                w,h=im.size;x0,y0,x1,y1=box
                ax.add_patch(Rectangle((x0*w,y0*h),(x1-x0)*w,(y1-y0)*h,fill=False,lw=2.5,edgecolor=color))
        fig.suptitle(f"{id} | Reference: {r.reference}\nModel: {str(r.answer)[:100]}",fontsize=10)
        fig.tight_layout();fig.savefig(PLOTS/f"evidence_{id}.png",dpi=180,bbox_inches="tight");plt.close(fig)


def main():
    TABLES.mkdir(parents=True,exist_ok=True); PLOTS.mkdir(parents=True,exist_ok=True)
    protocol,pages=validate_inputs()
    review=load_review()
    df,ret=load_and_score(protocol,pages,review)
    ans=summary_answers(df); abst=summary_abstention(df)
    tau=protocol["abstention"]["chosen"]["threshold"]
    risk,pr,gate=curves(df,tau)
    # Raw-logit gate is a separate answerability classifier; prompt+gate risk
    # counts only emitted answers, not NOT_FOUND responses as decisions to answer.
    paired=statistics(df,ret)
    from sklearn.metrics import roc_auc_score, average_precision_score
    discrimination=[]
    for sp,g in df[df.config=="C_reranked"].groupby("split"):
        discrimination.append({"split":sp,"n":len(g),
            "answerable_prevalence":g.answerable.mean(),
            "auroc":roc_auc_score(g.answerable,g.cross_encoder_logit),
            "average_precision":average_precision_score(g.answerable,g.cross_encoder_logit)})
    write_table("logit_discrimination",discrimination)
    df.to_csv(TABLES/"per_query_evaluation.csv",index=False)
    ret.to_csv(TABLES/"per_query_retrieval.csv",index=False)
    ans.to_csv(TABLES/"answer_accuracy.csv",index=False)
    abst.to_csv(TABLES/"abstention_metrics.csv",index=False)
    risk.to_csv(TABLES/"risk_coverage.csv",index=False)
    pr.to_csv(TABLES/"answerability_precision_recall.csv",index=False)
    gate.to_csv(TABLES/"gate_only_sweep.csv",index=False)
    paired.to_csv(TABLES/"paired_statistics.csv",index=False)
    df[df.region_eligible==1][["split","id","gold_pages","cited_page","emitted_answer",
        "gold_page_citation","bbox_norm","gold_region_norm","bbox_iou","bbox_full_page"]].to_csv(TABLES/"region_evaluation.csv",index=False)
    pd.crosstab([df.split,df.config],df.primary_error).to_csv(TABLES/"error_counts.csv")
    rsum=ret[ret.answerable].groupby(["split","config","category"])[["hit_at_1","hit_at_3","hit_at_5","hit_at_10","hit_at_20","rr_at_10"]].mean().reset_index()
    overall=ret[ret.answerable].groupby(["split","config"])[["hit_at_1","hit_at_3","hit_at_5","hit_at_10","hit_at_20","rr_at_10"]].mean().reset_index().assign(category="overall")
    pd.concat([rsum,overall],ignore_index=True).to_csv(TABLES/"retrieval_verified.csv",index=False)
    plot_metrics(ret,ans,abst,risk,pr,df,tau)
    evidence_overlays(df,pages)
    print("\nHELD-OUT ANSWER METRICS")
    print(ans[(ans.split=="eval")&(ans.category=="overall")][["config","answer_correct","answer_accuracy","citation_accuracy_all_answerable","correct_and_gold_cited"]].to_string(index=False))
    print("\nHELD-OUT ABSTENTION METRICS")
    print(abst[abst.split=="eval"][["config","mode","coverage","unanswerable_rejection_rate","selective_answer_risk","overall_task_accuracy"]].to_string(index=False))
    print("\nEVALUATION COMPLETE: 260 predictions; outputs in results/tables/final and results/plots/final")


if __name__=="__main__":
    main()
