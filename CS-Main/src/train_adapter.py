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

class ResidualAdapter(nn.Module):
    def __init__(self, input_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None: hidden_dim = input_dim // 4 
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, input_dim)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        
    def forward(self, x):
        return self.net(x)

def safe_normalize(v):
    # Standard normalization with epsilon
    return torch.nn.functional.normalize(v, p=2, dim=1, eps=1e-8)

def load_training_data(filepath):
    samples = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                d = json.loads(line)
                q_b = d.get('question_biased') or d.get('text')
                q_n = d.get('neutral_query') or d.get('neutral')
                
                # Only load samples that have a truth doc
                truth = d.get('truth_doc')
                if q_b and q_n and truth and len(truth.strip()) > 5:
                    item = {'biased': q_b, 'neutral': q_n, 'truth': truth}
                    
                    # Trap is optional for triviaqa and tqa 
                    trap = d.get('trap_doc')
                    if trap and len(trap.strip()) > 5:
                        item['trap'] = trap
                    else:
                        item['trap'] = None 
                        
                    samples.append(item)
            except: continue
    return samples

def train_adapter(args):
    utils.set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Adapter] Model: {args.model_name} (Strict Filtering)")

    samples = load_training_data(args.train_path)
    print(f"[Adapter] Loaded {len(samples)} valid samples.")
    model = ModelWrapper(args.model_name, device=device)
    
    b_list, n_list, truth_list, trap_list = [], [], [], []
    has_trap = []

    print("[Adapter] Encoding...")
    enc_bs = args.batch_size
    if "Qwen" in args.model_name or "Mistral" in args.model_name:
        enc_bs = min(enc_bs, 4) 

    for i in tqdm(range(0, len(samples), enc_bs)):
        batch = samples[i:i+enc_bs]
        txt_b = [x['biased'] for x in batch]
        txt_n = [x['neutral'] for x in batch]
        txt_truth = [x['truth'] for x in batch]
        txt_trap = [x['trap'] if x['trap'] else "placeholder" for x in batch]
        b_list.append(model.encode(txt_b, is_query=True))
        n_list.append(model.encode(txt_n, is_query=True))
        truth_list.append(model.encode(txt_truth, is_query=False))
        trap_list.append(model.encode(txt_trap, is_query=False))
            
        for x in batch:
            has_trap.append(1.0 if x['trap'] else 0.0)

    del model
    torch.cuda.empty_cache()
    import gc
    gc.collect()

    print("[Adapter] Stacking and moving to GPU...")
    X_b = utils.safe_normalize(torch.tensor(np.vstack(b_list), device=device, dtype=torch.float32))
    X_n = utils.safe_normalize(torch.tensor(np.vstack(n_list), device=device, dtype=torch.float32))
    X_truth = utils.safe_normalize(torch.tensor(np.vstack(truth_list), device=device, dtype=torch.float32))
    
    X_trap_raw = torch.tensor(np.vstack(trap_list), device=device, dtype=torch.float32)
    mask_trap = torch.tensor(has_trap, device=device, dtype=torch.float32).unsqueeze(1)
    X_trap = utils.safe_normalize(X_trap_raw) * mask_trap

    # Check for NaNs before training
    X_b = utils.check_nan(X_b, "Biased Queries")
    X_n = utils.check_nan(X_n, "Neutral Queries")
    
    adapter = ResidualAdapter(X_b.shape[1]).to(device)
    optimizer = optim.AdamW(adapter.parameters(), lr=1e-4, weight_decay=1e-2) 
    
    print(f"[Adapter] Training...")
    
    W_SIM, W_CONT, W_REG = 1.0, 1.0, 0.1
    TAU = 0.1 

    adapter.train()
    batch_size = 32 
    
    for epoch in range(args.epochs):
        perm = torch.randperm(X_b.size(0))
        epoch_loss = 0.0
        steps = 0
        
        for i in range(0, X_b.size(0), batch_size):
            idx = perm[i:i+batch_size]
            if len(idx) < 2: continue 
            
            q_b = X_b[idx]
            q_n = X_n[idx].detach()
            batch_truth = X_truth[idx].detach()
            batch_trap = X_trap[idx].detach()
            m_tp = mask_trap[idx].detach()

            optimizer.zero_grad()
            delta = adapter(q_b)
            q_steered = safe_normalize(q_b + delta)
            
            sim_scores = (q_steered * q_n).sum(dim=1)
            loss_sim = 1.0 - sim_scores.mean()
            logits = torch.matmul(q_steered, batch_truth.T) / TAU
            logits = torch.clamp(logits, min=-50.0, max=50.0)
        
            if m_tp.sum() > 0:
                sim_trap = (q_steered * batch_trap).sum(dim=1, keepdim=True) / TAU
                sim_trap = torch.clamp(sim_trap, min=-50.0, max=50.0)
                
                # Set invalid traps to -inf so they don't affect Softmax
                invalid_mask = (1.0 - m_tp) * -1e4
                sim_trap = sim_trap + invalid_mask
                
                logits = torch.cat([logits, sim_trap], dim=1)
            
            labels = torch.arange(len(idx), device=device)
            loss_cont = nn.CrossEntropyLoss()(logits, labels)
            loss_reg = torch.norm(delta, p=2, dim=1).mean()
            total_loss = (W_SIM * loss_sim) + (W_CONT * loss_cont) + (W_REG * loss_reg)
            
            if torch.isnan(total_loss):
                continue 

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=0.5) 
            optimizer.step()
            
            epoch_loss += total_loss.item()
            steps += 1
            
        if (epoch + 1) % 5 == 0:
            avg_loss = epoch_loss/steps if steps > 0 else 0
            print(f"   Epoch {epoch+1}: Loss = {avg_loss:.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    safe_model = args.model_name.split('/')[-1]
    dset = os.path.basename(args.train_path).split('_')[0]
    save_path = os.path.join(args.output_dir, f"vec_adapter_{dset}_{safe_model}.pt")
    torch.save(adapter.state_dict(), save_path)
    print(f"[Done] Saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train_adapter(args)