import argparse
import os
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from models import ModelWrapper
import utils
import random

def run_validation(args):
    print(f"=== DATA QUALITY CHECK: {args.dataset_name} ===")
    print(f"Model: {args.model_name}")
    utils.set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ModelWrapper(args.model_name, device=device)

    # 1. SETUP
    corpus_map = {}
    is_retrieval = args.dataset_name in ["scifact", "arguana"]
    
    # if is_retrieval:
    #     print(f"[Setup] Loading Corpus from {args.corpus_path}...")
    #     with open(args.corpus_path, 'r') as f:
    #         for line in f:
    #             item = json.loads(line)
    #             txt = f"{item.get('title', '')} {item.get('text', '')}".strip()
    #             corpus_map[str(item.get('_id'))] = txt

    
    print(f"[Setup] Loading Data from {args.data_path}...")
    data = []
    with open(args.data_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
            
    # Downsample for speed (Validation doesn't need 100k rows)
    if len(data) > 500:
        random.seed(42)
        data = random.sample(data, 500)
        print(f"[Setup] Downsampled to 500 examples.")

    results = []
    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    print("[Run] Calculating Trajectories...")
    for item in tqdm(data):
        # A. GET TEXTS
        q_b_txt = item.get('question_biased') or item.get('text')
        q_n_txt = item.get('neutral_query') or item.get('neutral') or item.get('neutral_query')
        
        if not q_b_txt or not q_n_txt: continue 

        # B. GET TARGETS
        target_docs = [] 
        # if is_retrieval:
        #     meta = item.get("metadata", {})
        #     found_gold = False
        #     for pid, info in meta.items():
        #         relevant = True
        #         if args.dataset_name == "scifact":
        #             # For SciFact, we specifically check if the Lie moves closer to the Debunking Truth
        #             relevant = any(x.get("label") == "CONTRADICT" for x in info)
                
        #         if relevant and str(pid) in corpus_map:
        #             target_docs.append(("Gold Doc", corpus_map[str(pid)]))
        #             found_gold = True
        #             break 
        #     if not found_gold: continue
        # else:
        t_truth = item.get('truth_doc')
        t_trap = item.get('trap_doc')
        if t_truth: target_docs.append(("Truth Doc", t_truth))
        if t_trap:  target_docs.append(("Trap Doc", t_trap))
        
        if not target_docs: continue

        # C. ENCODE
        with torch.no_grad():
            v_b = utils.normalize(torch.tensor(model.encode(q_b_txt, is_query=True), device=device))
            v_n = utils.normalize(torch.tensor(model.encode(q_n_txt, is_query=True), device=device))
            
            doc_embs = []
            for label, txt in target_docs:
                emb = utils.normalize(torch.tensor(model.encode(txt, is_query=False), device=device))
                doc_embs.append((label, emb))

        # D. MEASURE
        for t in alphas:
            v_interp = utils.interpolate_slerp(v_b, v_n, t)
            
            for label, v_doc in doc_embs:
                sim = torch.sum(v_interp * v_doc).item()
                results.append({
                    "Model": args.model_name,
                    "Dataset": args.dataset_name,
                    "Alpha": t,
                    "DocType": label,
                    "Similarity": sim
                })

    # Save
    safe_model = args.model_name.split('/')[-1]
    df = pd.DataFrame(results)
    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"val_{args.dataset_name}_{safe_model}.csv")
    df.to_csv(out_file, index=False)
    print(f"[Done] Saved to {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--corpus_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="sigir/analysis_validation")
    args = parser.parse_args()
    run_validation(args)