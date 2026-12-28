"""Run unchanged A/B/C retrieval on the fresh locked challenge; export to Colab."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from src.dense_retrieval import build_or_load_dense_index
from src.hybrid_retrieval import SparseRetriever,HybridRetriever
from src.reranker import load_cross_encoder,CrossEncoderRetriever

def read(rel):return json.loads((ROOT/rel).read_text(encoding="utf-8-sig"))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    bm=read("data/benchmark/challenge_manifest.json")
    qpath=ROOT/"data/benchmark/challenge_set.json"
    if digest(qpath)!=bm["benchmark_sha256"]:raise RuntimeError("Challenge reference changed; review before inference")
    qs=read("data/benchmark/challenge_set.json")
    assert len(qs)==32 and len({q["id"] for q in qs})==32
    expected=read("configs/heldout_protocol.json")["settings"]
    dense,man=build_or_load_dense_index()
    if man["index_sha256"]!=expected["retrieval_config"]["dense_index_hash"] or man["model_revision"]!=expected["retrieval_config"]["model_revision"]:
        raise RuntimeError("Original dense index or model differs")
    sparse=SparseRetriever(dense.chunks)
    hybrid=HybridRetriever(dense,sparse)
    model,ce=load_cross_encoder()
    if ce["model_revision"]!=expected["reranker_config"]["model_revision"]:raise RuntimeError("Reranker revision mismatch")
    cross=CrossEncoderRetriever(hybrid,dense.chunks,model)
    files=["data/benchmark/challenge_set.json","data/benchmark/challenge_manifest.json"]
    out=ROOT/"results/predictions";out.mkdir(parents=True,exist_ok=True)
    for name,retriever in [("A_dense",dense),("BM25_only",sparse),("B_hybrid",hybrid),("C_reranked",cross)]:
        pred=[]
        for q in qs:
            # Ranking sees query only.
            ranked=retriever.rank_pages(q["query"],limit=20)
            rank=next((p["rank"] for p in ranked if p["page_id"] in q["gold_page_ids"]),None)
            pred.append({"id":q["id"],"query":q["query"],"category":q["category"],
                "answerable":q["answerable"],"gold_page_ids":q["gold_page_ids"],
                "ranked_pages":ranked,"first_relevant_rank":rank,
                "top_score":ranked[0]["score"] if ranked else None})
        rel=f"results/predictions/retrieval_{name}_challenge.json"
        (ROOT/rel).write_text(json.dumps(pred,ensure_ascii=False,indent=2),encoding="utf-8")
        files.append(rel)
        ans=[r for r in pred if r["answerable"]]
        print(name,"R@1",sum(r["first_relevant_rank"]==1 for r in ans)/len(ans),
            "R@3",sum(r["first_relevant_rank"] is not None and r["first_relevant_rank"]<=3 for r in ans)/len(ans))
    files.append("scripts/run_challenge_colab.py")
    output=ROOT/"artifacts/challenge_colab_bundle.zip";output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED) as z:
        for rel in files:z.write(ROOT/rel,rel)
        z.writestr("challenge_transfer_manifest.json",json.dumps({rel:digest(ROOT/rel) for rel in files},indent=2))
    print(f"CHALLENGE LOCAL COMPLETE: {output}")
if __name__=="__main__":main()
