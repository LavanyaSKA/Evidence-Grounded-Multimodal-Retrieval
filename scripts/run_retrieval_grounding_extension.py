"""Exploratory extension: global visual retrieval, component scope, and automatic crops.

New files only, under results/extensions/grounding. Existing eval questions have
already been inspected; results on them are exploratory, not a fresh test.
The query, source-page content and predicted ranks are the only model inputs.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from run_grounded_answers import PROMPT, parse_response, read_json, sha256, write_json

K=60
DEPTH=20
TOP=3
OUT=ROOT/"results/extensions/grounding"
VARIANTS=("global_visual_only","global_visual_fusion","component_scoped_fusion")
STOP=set("component figure the a an of at on for from in is are which what when how much does do during approximately typical according to shown plot graph histogram waveform value drawing vs versus response directly across package component".split())
FIGURE_HINT=re.compile(r"\b(figure|diagram|plot|graph|histogram|waveform|top.view|pin configuration|block diagram)\b",re.I)
FIGURE_CAPTION=re.compile(r"\bFigure\s+(\d+)\s*[.:]?\s*(.*)",re.I|re.S)
COMPONENT=re.compile(r"^Component:\s*([A-Z][A-Z0-9-]*)\s*\.",re.I)


def tokens(s):
    return set(re.findall(r"[a-z0-9]+",s.lower()))-STOP


def component(query):
    m=COMPONENT.match(query)
    return m.group(1).upper() if m else None


def figure_candidates(page):
    """Figure layout heuristic; no reference regions, categories or answers."""
    caps=[]
    for block in page["blocks"]:
        match=FIGURE_CAPTION.search(block["text"])
        if not match: continue
        # Exclude prose references in running paragraphs and match printed captions.
        if len(block["text"])>260 or "see Figure" in block["text"][:match.start()+10]:
            continue
        if match.start()>0 and "\n" not in block["text"][:match.start()]:
            continue
        x0,y0,x1,y1=block["bbox_norm"]
        if not 0.10<y0<0.95: continue
        caps.append(dict(number=int(match.group(1)),caption=match.group(2).strip(),
                         bbox=[x0,y0,x1,y1],cx=(x0+x1)/2))
    caps.sort(key=lambda p:(p["bbox"][1],p["cx"]))
    # Multiple captions on both sides of the page indicate a two-column plot grid.
    grid=any(c["cx"]<.44 for c in caps) and any(c["cx"]>.56 for c in caps)
    found=[]
    for c in caps:
        x0,y0,x1,y1=c["bbox"]
        heading=""
        h_y=None
        for b in page["blocks"]:
            t=b["text"].strip()
            b0,b1,b2,b3=b["bbox_norm"]
            if re.search(r"FUNCTIONAL BLOCK DIAGRAM|PIN CONFIGURATION",t,re.I) and 0<y0-b1<.3:
                if h_y is None or b1>h_y: heading=t;h_y=b1
        if grid and (c["cx"]<.44 or c["cx"]>.56):
            side=c["cx"]<.5
            same=[a for a in caps if (a["cx"]<.5)==side and a["bbox"][3]<y0-.02]
            prev=max((a["bbox"][3] for a in same),default=.095)
            box=[.04 if side else .50,max(.075,prev+.008),.50 if side else .97,min(.97,y1+.017)]
        elif heading and "FUNCTIONAL BLOCK" in heading.upper():
            box=[.075,max(.08,h_y-.012),.94,min(.97,y1+.02)]
        else:
            # A single centered figure or pin diagram, with generous margins.
            box=[.08,max(.08,y0-.33),.93,min(.97,y1+.025)]
        if (box[2]-box[0])*(box[3]-box[1])<.025: continue
        found.append({"figure_number":c["number"],"caption":(heading+" "+c["caption"]).strip(),
                      "bbox_norm":box,"anchor_bbox_norm":c["bbox"]})
    return found


def choose_region(query, ranked_ids, pages):
    if not FIGURE_HINT.search(query):
        return None
    q=tokens(query)
    part=component(query)
    if part: q.discard(part.lower())
    requested=re.search(r"\bFigure\s+(\d+)\b",query,re.I)
    best=None
    for rank,pid in enumerate(ranked_ids,1):
        for r in figure_candidates(pages[pid]):
            terms=tokens(r["caption"])
            shared=q&terms
            match=bool(requested and int(requested.group(1))==r["figure_number"])
            if not match and len(shared)<2: continue
            score=len(shared)+ (6 if match else 0)+len(shared)/max(1,len(terms))-.10*(rank-1)
            item={**r,"page_id":pid,"score":score,"shared_terms":sorted(shared),"rank":rank}
            if best is None or (score,-rank)> (best["score"],-best["rank"]):best=item
    return best


def rank_fusion(visual,cross_ids,allowed=None):
    """RRF over global visual top-20 and C's top-20; absent contribution zero."""
    vs=[(pid,s) for pid,s in visual if allowed is None or pid in allowed]
    cs=[pid for pid in cross_ids if allowed is None or pid in allowed]
    vr={pid:i for i,(pid,_) in enumerate(vs[:DEPTH],1)}
    cr={pid:i for i,pid in enumerate(cs[:DEPTH],1)}
    score=dict(vs)
    fused=[]
    for pid in vr.keys()|cr.keys():
        f=(1/(K+vr[pid]) if pid in vr else 0)+(1/(K+cr[pid]) if pid in cr else 0)
        fused.append({"page_id":pid,"score":f,"visual_maxsim":score[pid],
                      "visual_rank":vr.get(pid),"cross_rank":cr.get(pid)})
    fused.sort(key=lambda p:(-p["score"],p["visual_rank"] or 10**6,p["page_id"]))
    return [{**p,"rank":i} for i,p in enumerate(fused[:DEPTH],1)]


def load_benchmark(split):
    path=ROOT/f"data/benchmark/{split}_set.json"
    manifest=read_json(ROOT/"data/benchmark/benchmark_manifest.json")
    if sha256(path)!=manifest["files"][path.name]:
        raise RuntimeError("Benchmark checksum mismatch")
    return read_json(path)


def retrieve(splits,pages,protocol_hash):
    import torch
    from src.visual_retrieval import load_or_build_visual_index
    vis_cfg=read_json(ROOT/"configs/visual_retrieval_config.json")
    model,emb,manifest=load_or_build_visual_index(list(pages.values()),vis_cfg["page_records_sha256"])
    if manifest["model_revision"]!=vis_cfg["model_revision"]:
        raise RuntimeError("Visual retriever revision differs")
    ids=sorted(pages)
    output=[]
    for split in splits:
        qs=load_benchmark(split)
        c=read_json(ROOT/f"results/predictions/retrieval_C_reranked_{split}.json")
        if [(x["id"],x["query"]) for x in c]!=[(x["id"],x["query"]) for x in qs]:
            raise RuntimeError("C predictions do not match benchmark")
        for q,pred in zip(qs,c):
            start=time.perf_counter()
            with torch.inference_mode():
                query=model.encode_query([q["query"]],show_progress_bar=False,convert_to_numpy=False)[0]
                query=torch.as_tensor(query).detach().cpu().float()
                scores=[]
                for start_index in range(0,len(ids),16):
                    batch=ids[start_index:start_index+16]
                    docs=[emb[p].float() for p in batch]
                    sc=model.similarity([query],docs).detach().cpu().reshape(-1).tolist()
                    if len(sc)!=len(batch) or not all(math.isfinite(s) for s in sc):
                        raise RuntimeError("Invalid visual score batch")
                    scores.extend(zip(batch,sc))
            scores.sort(key=lambda x:(-x[1],x[0]))
            cross=[r["page_id"] for r in pred["ranked_pages"]]
            part=component(q["query"])
            allowed={pid for pid,p in pages.items() if p["doc_id"]==part} if part else None
            variants={
               "global_visual_only":[{"page_id":pid,"score":float(s),"rank":i} for i,(pid,s) in enumerate(scores[:DEPTH],1)],
               "global_visual_fusion":rank_fusion(scores,cross),
               "component_scoped_fusion":rank_fusion(scores,cross,allowed),
            }
            for name,ranked in variants.items():
                # Gold is only referenced after ranking for diagnostic metrics.
                rank=next((r["rank"] for r in ranked if r["page_id"] in q["gold_page_ids"]),None)
                output.append({"split":split,"id":q["id"],"query":q["query"],"category":q["category"],
                    "answerable":q["answerable"],"variant":name,"ranked_pages":ranked,
                    "first_relevant_rank":rank,"candidate_scope":part if name=="component_scoped_fusion" else None,
                    "protocol_hash":protocol_hash,"query_processing_ms":(time.perf_counter()-start)*1000})
            print(f"[GLOBAL {split}] {q['id']} rank: visual={output[-3]['first_relevant_rank']} fusion={output[-2]['first_relevant_rank']} scoped={output[-1]['first_relevant_rank']}",flush=True)
    del model,emb
    torch.cuda.empty_cache()
    return output


def generation(tasks,pages,cfg,protocol_hash):
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    if cfg["transformers_version"]!=transformers.__version__ or cfg["torch_version"]!=str(torch.__version__):
        raise RuntimeError("Original environment version differs")
    torch.manual_seed(cfg["seed"]);torch.cuda.manual_seed_all(cfg["seed"])
    proc=AutoProcessor.from_pretrained(cfg["model_id"],revision=cfg["model_revision"],
        min_pixels=cfg["min_pixels"],max_pixels=cfg["max_pixels"])
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(cfg["model_id"],
        revision=cfg["model_revision"],torch_dtype=torch.float16,device_map={"":0},
        attn_implementation="sdpa").eval()
    cache_path=OUT/"generation_checkpoint.jsonl"
    cache={}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            r=json.loads(line)
            if r["protocol_hash"]!=protocol_hash:raise RuntimeError("Checkpoint differs")
            cache[r["key"]]=r["result"]
    results=[]
    for i,task in enumerate(tasks,1):
        ids=[x["page_id"] for x in task["ranked_pages"][:TOP]]
        # Two paired configurations: same ranking and texts; only image crop differs.
        chosen=choose_region(task["query"],ids,pages)
        for variant in ("scoped_full_page","scoped_auto_region"):
            selection=chosen if variant=="scoped_auto_region" else None
            key=hashlib.sha256(json.dumps([task["query"],ids,selection],sort_keys=True).encode()).hexdigest()
            if not ids:
                result={"answer":"NOT_FOUND","page_id":None,"parse_status":"OK","evidence_quote":None,
                        "evidence_region":None,"bbox_norm":None,"citation_in_retrieved_pages":False,
                        "raw_output":None,"deterministic_gate":"component_absent_from_corpus"}
            elif key in cache:
                result=cache[key]
            else:
                content=[{"type":"text","text":PROMPT+"\nQuestion: "+task["query"]}]
                images=[]
                for pid in ids:
                    page=pages[pid]
                    content.append({"type":"text","text":f"\n--- EVIDENCE PAGE {pid} ---\n"+page["text"][:cfg["max_page_chars"]]})
                    with Image.open(ROOT/page["image_path"]) as im:
                        im=im.convert("RGB")
                        if selection and selection["page_id"]==pid:
                            x0,y0,x1,y1=selection["bbox_norm"];w,h=im.size
                            im=im.crop((math.floor(x0*w),math.floor(y0*h),math.ceil(x1*w),math.ceil(y1*h)))
                        images.append(im)
                    content.append({"type":"image"})
                chat=proc.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True)
                inp=proc(text=[chat],images=images,padding=True,return_tensors="pt").to("cuda:0")
                with torch.inference_mode():
                    out=model.generate(**inp,max_new_tokens=cfg["max_new_tokens"],do_sample=False,num_beams=1)
                raw=proc.batch_decode(out[:,inp.input_ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
                result={**parse_response(raw,ids,True),"raw_output":raw,"deterministic_gate":None}
                with cache_path.open("a",encoding="utf-8") as f:
                    f.write(json.dumps({"protocol_hash":protocol_hash,"key":key,"result":result},ensure_ascii=False)+"\n")
                    f.flush();os.fsync(f.fileno())
                cache[key]=result
            record={"split":task["split"],"id":task["id"],"query":task["query"],
                    "category":task["category"],"variant":variant,"page_ids":ids,
                    "automatically_selected_region":selection,**result}
            results.append(record)
            print(f"[ANSWER {i}/{len(tasks)}] {variant} {task['id']} | {str(result['answer'])[:100]} "
                f"{'[crop]' if selection else ''}",flush=True)
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","eval","both"],default="both")
    p.add_argument("--retrieval-only",action="store_true")
    args=p.parse_args()
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("GPU runtime required")
    cfg=read_json(ROOT/"configs/answer_generation_config.json")
    path=ROOT/"data/processed/page_records.jsonl"
    if sha256(path)!=cfg["page_records_sha256"] or sha256(ROOT/"scripts/run_grounded_answers.py")!=cfg["script_sha256"]:
        raise RuntimeError("Original input checksum differs")
    pages={}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        r=json.loads(line);pages[r["page_id"]]=r
    OUT.mkdir(parents=True,exist_ok=True)
    splits=["dev","eval"] if args.split=="both" else [args.split]
    protocol={"phase":"exploratory_extension_existing_benchmark","script_sha256":sha256(Path(__file__)),
        "answer_config_sha256":sha256(ROOT/"configs/answer_generation_config.json"),
        "visual_config_sha256":sha256(ROOT/"configs/visual_retrieval_config.json"),
        "rrf_k":K,"candidate_depth":DEPTH,"top_k":TOP,
        "global_visual":"MaxSim over all 239 pages; use top 20 for RRF",
        "component_scope":"exact explicit query part number; absent component yields deterministic rejection",
        "region_selector":"caption-token overlap plus figure number, layout crop, at most one image crop; no gold inputs",
        "warning":"existing dev/eval results examined; not new held-out evidence"}
    cfg_path=OUT/"extension_protocol.json"
    if cfg_path.exists() and read_json(cfg_path)!=protocol:raise RuntimeError("Locked extension protocol changed")
    write_json(cfg_path,protocol)
    ph=sha256(cfg_path)
    ret_path=OUT/f"retrieval_{args.split}.json"
    if ret_path.exists():
        ret=read_json(ret_path)
        if any(r["protocol_hash"]!=ph for r in ret):raise RuntimeError("Retrieval protocol mismatch")
    else:
        ret=retrieve(splits,pages,ph);write_json(ret_path,ret)
    rows=[]
    for sp in splits:
        for v in VARIANTS:
            for cat in ["overall","text","table","diagram"]:
                rs=[r for r in ret if r["split"]==sp and r["variant"]==v and r["answerable"] and (cat=="overall" or r["category"]==cat)]
                row={"split":sp,"variant":v,"category":cat,"n":len(rs)}
                for k in (1,3,20):row[f"recall_at_{k}"]=sum(r["first_relevant_rank"] is not None and r["first_relevant_rank"]<=k for r in rs)/len(rs)
                rows.append(row)
                print(row,flush=True)
    with (OUT/f"retrieval_metrics_{args.split}.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if not args.retrieval_only:
        tasks=[r for r in ret if r["variant"]=="component_scoped_fusion"]
        results=generation(tasks,pages,cfg,ph)
        write_json(OUT/f"answers_{args.split}.json",results)
        print(f"EXTENSION COMPLETE: {len(results)} answer records",flush=True)

if __name__=="__main__":
    main()
