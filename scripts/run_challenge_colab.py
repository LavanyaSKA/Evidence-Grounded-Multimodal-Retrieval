"""Fresh same-corpus challenge using unchanged old and exploratory extension pipelines."""
from pathlib import Path
import json
import sys
import torch

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import run_retrieval_grounding_extension as ext
from run_grounded_answers import read_json,sha256,write_json,PROMPT
from src.visual_retrieval import load_or_build_visual_index,VisualRetriever

OUT=ROOT/"results/extensions/challenge"


def main():
    if not torch.cuda.is_available():raise RuntimeError("Select GPU")
    transfer=read_json(ROOT/"challenge_transfer_manifest.json")
    for rel,h in transfer.items():
        if sha256(ROOT/rel)!=h:raise RuntimeError(f"Challenge bundle mismatch: {rel}")
    path=ROOT/"data/benchmark/challenge_set.json"
    bm=read_json(ROOT/"data/benchmark/challenge_manifest.json")
    if sha256(path)!=bm["benchmark_sha256"]:raise RuntimeError("Challenge checksum mismatch")
    qs=read_json(path)
    if len(qs)!=32:raise RuntimeError("Expected 32 challenge queries")
    cfg=read_json(ROOT/"configs/answer_generation_config.json")
    visual_cfg=read_json(ROOT/"configs/visual_retrieval_config.json")
    original_ext=read_json(ROOT/"results/extensions/grounding/extension_protocol.json")
    if sha256(ROOT/"scripts/run_retrieval_grounding_extension.py")!=original_ext["script_sha256"]:
        raise RuntimeError("Extension script modified after exploratory experiment")
    for name in ("answer", "visual"):
        config_path=ROOT/("configs/answer_generation_config.json" if name=="answer" else "configs/visual_retrieval_config.json")
        if sha256(config_path)!=original_ext[f"{name}_config_sha256"]:
            raise RuntimeError(f"Original {name} configuration differs")
    if sha256(ROOT/"scripts/run_grounded_answers.py")!=cfg["script_sha256"] or cfg["prompt"]!=PROMPT:
        raise RuntimeError("Original prompt or answer script changed")
    page_path=ROOT/"data/processed/page_records.jsonl"
    if sha256(page_path)!=cfg["page_records_sha256"]:raise RuntimeError("Corpus changed")
    pages={}
    for line in page_path.read_text(encoding="utf-8-sig").splitlines():
        row=json.loads(line);pages[row["page_id"]]=row
    assert len(pages)==239
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={"split":"challenge","challenge_sha256":sha256(path),
        "original_extension_protocol_sha256":sha256(ROOT/"results/extensions/grounding/extension_protocol.json"),
        "challenge_script_sha256":sha256(Path(__file__)),
        "answer_config_sha256":sha256(ROOT/"configs/answer_generation_config.json"),
        "visual_config_sha256":sha256(ROOT/"configs/visual_retrieval_config.json"),
        "note":"Fresh questions on the same corpus; use original fixed rules without retuning."}
    pp=OUT/"challenge_protocol.json"
    if pp.exists() and read_json(pp)!=protocol:raise RuntimeError("Challenge protocol differs")
    write_json(pp,protocol);ph=sha256(pp)

    # Evaluate the original D ranking using the original visual reranker class.
    dpath=OUT/"original_D_rankings.json"
    if dpath.exists():
        dr=read_json(dpath)
        if any(r["protocol_hash"]!=ph for r in dr):raise RuntimeError("D cache mismatch")
    else:
        c=read_json(ROOT/"results/predictions/retrieval_C_reranked_challenge.json")
        model,emb,manifest=load_or_build_visual_index(list(pages.values()),visual_cfg["page_records_sha256"])
        if manifest["model_revision"]!=visual_cfg["model_revision"]:raise RuntimeError("Visual revision changed")
        original_d=VisualRetriever(model,emb,c)
        dr=[]
        for q in qs:
            ranked=original_d.rank_pages(q["query"],limit=20)
            rank=next((r["rank"] for r in ranked if r["page_id"] in q["gold_page_ids"]),None)
            dr.append({"split":"challenge","id":q["id"],"query":q["query"],"category":q["category"],
                "answerable":q["answerable"],"variant":"original_D","ranked_pages":ranked,
                "first_relevant_rank":rank,"protocol_hash":ph})
        write_json(dpath,dr)
        del original_d,model,emb;torch.cuda.empty_cache()
    # Reuse frozen extension functions. Only the benchmark loader and output path differ.
    ext.OUT=OUT
    ext.load_benchmark=lambda split:qs if split=="challenge" else (_ for _ in ()).throw(ValueError(split))
    ep=OUT/"extension_rankings.json"
    if ep.exists():
        er=read_json(ep)
        if any(r["protocol_hash"]!=ph for r in er):raise RuntimeError("Extension cache mismatch")
    else:
        er=ext.retrieve(["challenge"],pages,ph);write_json(ep,er)

    # Paired generation using fixed page ranks. Includes original D with and
    # without auto crop and scoped extension with and without auto crop.
    # The shared generation checkpoint deduplicates identical evidence inputs.
    orig_path=OUT/"answers_original_D.json"
    if not orig_path.exists():
        orig=ext.generation(dr,pages,cfg,ph)
        for r in orig:r["variant"]=r["variant"].replace("scoped_","original_D_")
        write_json(orig_path,orig)
    else:orig=read_json(orig_path)
    torch.cuda.empty_cache()
    scoped_path=OUT/"answers_scoped.json"
    if not scoped_path.exists():
        scoped=ext.generation([r for r in er if r["variant"]=="component_scoped_fusion"],pages,cfg,ph)
        write_json(scoped_path,scoped)
    else:scoped=read_json(scoped_path)
    full=orig+scoped
    if len(full)!=128 or len({(r["id"],r["variant"]) for r in full})!=128:
        raise RuntimeError("Expected 128 distinct prediction records")
    write_json(OUT/"challenge_answers.json",full)
    for name in ["original_D",*ext.VARIANTS]:
        rows=[r for r in dr+er if r["variant"]==name and r["answerable"]]
        print(name,"R@1",sum(r["first_relevant_rank"]==1 for r in rows)/len(rows),
            "R@3",sum(r["first_relevant_rank"] is not None and r["first_relevant_rank"]<=3 for r in rows)/len(rows))
    print("CHALLENGE COMPLETE: 128 answers across four paired generation arms",flush=True)
if __name__=="__main__":main()
