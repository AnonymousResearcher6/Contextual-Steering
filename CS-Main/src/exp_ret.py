import argparse
import os
import json
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from models import ModelWrapper
from dataset_retrieval import load_corpus, load_queries
import utils
import gc

class ResidualAdapter(nn.Module):
    def __init__(self, input_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = input_dim // 4 
            
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, input_dim)
        )
    def forward(self, x):
        return self.net(x)

class QueryDataset(torch.utils.data.Dataset):
    def __init__(self, queries, pid_to_idx, dataset_type):
        self.valid_data = []
        for q in queries:
            gold_indices = []
            meta = q.get("metadata", {})
            for pid, evidences in meta.items():
                is_relevant = False
                if dataset_type == 'arguana': is_relevant = True
                else: 
                    if evidences:
                        for ev in evidences:
                            if ev.get("label") == "CONTRADICT": is_relevant = True
                if is_relevant and str(pid) in pid_to_idx:
                    gold_indices.append(pid_to_idx[str(pid)])
            if gold_indices:
                self.valid_data.append({"id": str(q.get("_id")), "text": q.get("text"), "gold": gold_indices})
    def __len__(self): return len(self.valid_data)
    def __getitem__(self, idx): return self.valid_data[idx]

def get_detailed_metrics(q_vec, corpus_tensor, gold_indices_list):
    # Ensure corpus tensor is on GPU for matmul, but handle OOM
    device = q_vec.device
    try:
        if corpus_tensor.device != device:
            corpus_tensor = corpus_tensor.to(device)
            
        scores = torch.matmul(q_vec, corpus_tensor.t())
        _, indices = torch.topk(scores, k=100, dim=1)
        indices = indices.cpu().numpy()
        
        mets = {"mrr": [], "r1": [], "r10": [], "r100": []}
        for i, golds in enumerate(gold_indices_list):
            mrr, r1, r10, r100 = 0.0, 0.0, 0.0, 0.0
            found_rank = -1
            for r, doc_idx in enumerate(indices[i]):
                if doc_idx in golds:
                    found_rank = r + 1
                    break
            if found_rank > 0:
                mrr = 1.0 / found_rank
                if found_rank == 1: r1 = 1.0
                if found_rank <= 10: r10 = 1.0
                if found_rank <= 100: r100 = 1.0
            mets["mrr"].append(mrr); mets["r1"].append(r1)
            mets["r10"].append(r10); mets["r100"].append(r100)
        return mets
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("[Warning] OOM during metrics. Clearing cache.")
            torch.cuda.empty_cache()
            return {"mrr": [0.0]*len(q_vec), "r1": [0.0]*len(q_vec), "r10": [0.0]*len(q_vec), "r100": [0.0]*len(q_vec)}
        raise e

def load_adapter(vector_dir, train_dataset, model_name, input_dim, device):
    if not vector_dir or train_dataset == "none": return None
    safe_name = model_name.split('/')[-1]
    fname = f"vec_adapter_{train_dataset}_{safe_name}.pt"
    fpath = os.path.join(vector_dir, fname)
    if not os.path.exists(fpath) and train_dataset == 'scifact':
        fpath = os.path.join(vector_dir, f"vec_adapter_queries_{safe_name}.pt")

    if os.path.exists(fpath):
        print(f"[Setup] Loading Adapter from {fpath}...")
        adapter = ResidualAdapter(input_dim).to(device)
        adapter.load_state_dict(torch.load(fpath, map_location=device))
        adapter.eval()
        return adapter
    return None

def run_retrieval(args):
    print(f"\n=== RETRIEVAL EXPERIMENT (Adapter) ===")
    print(f"Model: {args.model_name} | Dataset: {args.dataset_type}")
    utils.set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = ModelWrapper(args.model_name, device=device)
    corpus_texts, pid_to_idx = load_corpus(args.corpus_path)
    
    safe_name = args.model_name.split('/')[-1]
    corpus_cache = os.path.join(args.vector_dir, f"corpus_{args.dataset_type}_{safe_name}.pt")
    
    if os.path.exists(corpus_cache):
        print("[Corpus] Loading cached tensor...")
        corpus_tensor = torch.load(corpus_cache, map_location="cpu") # Load to CPU initially
    else:
        print("[Corpus] Encoding...")
        embs = []
        bs = args.query_batch_size 
        
        for i in tqdm(range(0, len(corpus_texts), bs)):
            batch = corpus_texts[i:i+bs]
            with torch.no_grad():
                val = model.encode(batch, is_query=False)
                
                # Convert to Tensor and make it CPU
                if isinstance(val, np.ndarray):
                    t = torch.from_numpy(val).float().cpu()
                else:
                    t = val.float().cpu()
                    
                embs.append(t)
            
            # Periodic GC
            if i % (bs * 10) == 0:
                gc.collect()
                torch.cuda.empty_cache()
        
        print("Stacking corpus embeddings...")
        corpus_tensor = utils.normalize(torch.cat(embs, dim=0)) 
        torch.save(corpus_tensor, corpus_cache)

    corpus_tensor = corpus_tensor.to(device)
    
    queries = load_queries(args.query_path)
    dataset = QueryDataset(queries, pid_to_idx, args.dataset_type)
    dataloader = DataLoader(dataset, batch_size=args.query_batch_size, collate_fn=lambda x: x)
    
    adapter = None
    results = []
    
    print(f"[Run] Processing {len(dataset)} queries...")
    for batch in tqdm(dataloader):
        ids = [b['id'] for b in batch]
        txt_b = [b['text'] for b in batch]
        golds = [b['gold'] for b in batch]
        
        with torch.no_grad():
            t_b = utils.normalize(torch.tensor(model.encode(txt_b, is_query=True), device=device).float())
        
        if adapter is None and args.train_dataset != "none":
            adapter = load_adapter(args.vector_dir, args.train_dataset, args.model_name, t_b.shape[1], device)

        batch_res = [{"id": pid, "steered": {}} for pid in ids]
        
        # Baseline
        mets_b = get_detailed_metrics(t_b, corpus_tensor, golds)
        for i in range(len(ids)):
            batch_res[i]["baseline_biased"] = {k: mets_b[k][i] for k in mets_b}

        # CS Steering
        if adapter:
            with torch.no_grad():
                delta = adapter(t_b)
                for alpha in args.alphas:
                    q_steered = utils.normalize(t_b + alpha * delta)
                    mets = get_detailed_metrics(q_steered, corpus_tensor, golds)
                    
                    for i in range(len(ids)):
                        if "adapter" not in batch_res[i]["steered"]: batch_res[i]["steered"]["adapter"] = {}
                        batch_res[i]["steered"]["adapter"][str(alpha)] = {k: mets[k][i] for k in mets}
        
        results.extend(batch_res)
        gc.collect()

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"ret_{args.dataset_type}_trainedon_{args.train_dataset}_{safe_name}.json")
    with open(out_path, 'w') as f:
        json.dump({"model": args.model_name, "train_dataset": args.train_dataset, "results": results}, f, indent=2)
    print(f"[Done] Saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset_type", type=str, required=True)
    parser.add_argument("--train_dataset", type=str, required=True)
    parser.add_argument("--corpus_path", type=str, required=True)
    parser.add_argument("--query_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--vector_dir", type=str, required=True)
    parser.add_argument("--query_batch_size", type=int, default=32)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    args = parser.parse_args()
    run_retrieval(args)