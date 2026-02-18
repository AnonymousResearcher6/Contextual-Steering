import argparse
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from models import ModelWrapper
import utils
import scipy.linalg

def load_pairs(filepath):
    pairs = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                d = json.loads(line)
                q_b = d.get('question_biased') or d.get('text')
                q_n = d.get('neutral_query') or d.get('neutral')
                if q_b and q_n:
                    pairs.append({'biased': q_b, 'neutral': q_n})
            except: continue
    return pairs

def train_leace(X_b, X_n):
    print("   -> Calculating LEACE...")
    X_all = np.vstack([X_b, X_n])
    mu = np.mean(X_all, axis=0)
    X_centered = X_all - mu
    
    n, d = X_centered.shape
    cov = (X_centered.T @ X_centered) / (n - 1)
    cov = cov + 1e-4 * np.eye(d)
    
    # We want direction representing bias
    # V = (Biased - Neutral)
    mu_diff = np.mean(X_b, axis=0) - np.mean(X_n, axis=0)
    v_leace = scipy.linalg.solve(cov, mu_diff, assume_a='pos')
    return v_leace

def train_optimization(X_b, X_n, method_name, device, steps=1000):
    """
    Optimizes vector v such that Steer(Biased, v) ~ Neutral.
    """
    print(f"   -> Optimizing {method_name}...")
    t_b = torch.tensor(X_b, device=device, dtype=torch.float32)
    t_n = torch.tensor(X_n, device=device, dtype=torch.float32)
    
    # Initialize v as the mean difference (better starting point than random)
    v_init = (t_b - t_n).mean(dim=0, keepdim=True)
    v_init = utils.normalize(v_init)
    
    v = nn.Parameter(v_init.clone())
    optimizer = optim.Adam([v], lr=0.05)
    
    for i in range(steps):
        optimizer.zero_grad()
        # We want: Steer(Biased, v) == Neutral
        if 'linear' in method_name:
            steered = utils.steer_linear(t_b, v, alpha=1.0)
        elif 'slerp' in method_name:
            steered = utils.steer_slerp(t_b, v, alpha=1.0)
        elif 'tsr' in method_name:
            steered = utils.steer_tsr(t_b, v, alpha=1.0)
            
        # Loss: Maximize cosine similarity to Neutral
        loss = 1.0 - torch.nn.functional.cosine_similarity(steered, t_n).mean()
    
        loss.backward()
        optimizer.step()
        
    return v.detach().cpu().numpy().squeeze()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    utils.set_seed(42)
    pairs = load_pairs(args.train_path) 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ModelWrapper(args.model_name, device=device)
    
    print(f"[Train] Encoding {len(pairs)} pairs...")
    b_embs, n_embs = [], []
    for i in tqdm(range(0, len(pairs), args.batch_size)):
        batch = pairs[i:i+args.batch_size]
        with torch.no_grad():
            b_emb = model.encode([p['biased'] for p in batch], is_query=True)
            n_emb = model.encode([p['neutral'] for p in batch], is_query=True)
            b_embs.append(utils.normalize(torch.tensor(b_emb)).cpu().numpy())
            n_embs.append(utils.normalize(torch.tensor(n_emb)).cpu().numpy())
    
    X_b = np.vstack(b_embs)
    X_n = np.vstack(n_embs)
    
    vectors = {}
    
    # Baselines
    vectors['LEACE'] = train_leace(X_b, X_n)
    vectors['Opt-SLERP'] = train_optimization(X_b, X_n, 'slerp', device)
    vectors['Opt-TSR'] = train_optimization(X_b, X_n, 'tsr', device)

    os.makedirs(args.output_dir, exist_ok=True)
    safe_model = args.model_name.split('/')[-1]
    dset_name = os.path.basename(args.train_path).split('_')[0]
    if "queries" in dset_name: dset_name = "scifact" 

    for name, vec in vectors.items():
        # normalize before save
        vec = vec / (np.linalg.norm(vec) + 1e-10)
        fname = f"vec_{name}_{dset_name}_{safe_model}.pt"
        torch.save(torch.tensor(vec), os.path.join(args.output_dir, fname))
        
    print(f"[Done] Saved vectors to {args.output_dir}")

if __name__ == "__main__":
    main()