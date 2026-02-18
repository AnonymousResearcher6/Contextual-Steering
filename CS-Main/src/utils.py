import torch
import torch.nn.functional as F
import numpy as np
import random
from sklearn.linear_model import LogisticRegression

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_optimal_dtype():
    """
    Automatically selects the most stable reduced-precision dtype.
    - Ampere+ GPUs (A100, A40, A6000, 3090, 4090) -> bfloat16 (Best stability, low memory)
    - Older GPUs (V100, T4) -> float16 (Risk of overflow, but necessary for memory)
    - CPU -> float32
    """
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def check_nan(tensor, name="Tensor"):
    """Debug helper to catch NaNs early."""
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print(f"[Warning] {name} contains NaNs or Infs! replacing with zeros.")
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    return tensor

def normalize(v):
    return F.normalize(v, p=2, dim=-1)

def steer_linear(q, v, alpha):
    if v.dim() == 1: v = v.view(1, -1)
    return normalize(q - alpha * v)

def steer_slerp(q, v, alpha):
    if v.dim() == 1: v = v.view(1, -1)
    q = normalize(q); v = normalize(v)
    dot = (q * v).sum(dim=-1, keepdim=True)
    v_ortho = normalize(v - dot * q)
    theta = 0.1 * alpha 
    return normalize(q * torch.cos(torch.tensor(theta)) - v_ortho * torch.sin(torch.tensor(theta)))

def steer_tsr(q, v, alpha):
    if v.dim() == 1: v = v.view(1, -1)
    q = normalize(q); v = normalize(v)
    dot = (q * v).sum(dim=-1, keepdim=True)
    v_tan = v - (dot * q)
    step = -alpha * v_tan
    step_norm = torch.norm(step, dim=-1, keepdim=True) + 1e-8
    return q * torch.cos(step_norm) + (step / step_norm) * torch.sin(step_norm)

def steer_linear_dynamic(q, v, scaling=1.0):
    if v.dim() == 1: v = v.view(1, -1)
    q = normalize(q); v = normalize(v)
    proj = (q * v).sum(dim=-1, keepdim=True)
    proj = torch.clamp(proj, min=0.0) 
    return normalize(q - (proj * scaling * v))

def steer_slerp_dynamic(q, v, scaling=1.0):
    if v.dim() == 1: v = v.view(1, -1)
    q = normalize(q); v = normalize(v)
    dot = (q * v).sum(dim=-1, keepdim=True)
    alpha_dyn = torch.clamp(dot, min=0.0) * scaling
    v_ortho = normalize(v - dot * q)
    theta = 0.5 * alpha_dyn 
    return normalize(q * torch.cos(theta) - v_ortho * torch.sin(theta))

def steer_tsr_dynamic(q, v, scaling=1.0):
    if v.dim() == 1: v = v.view(1, -1)
    q = normalize(q); v = normalize(v)
    dot = (q * v).sum(dim=-1, keepdim=True)
    alpha_dyn = torch.clamp(dot, min=0.0) * scaling
    v_tan = v - (dot * q)
    step = -alpha_dyn * v_tan
    step_norm = torch.norm(step, dim=-1, keepdim=True) + 1e-8
    return q * torch.cos(step_norm) + (step / step_norm) * torch.sin(step_norm)

def interpolate_slerp(q0, q1, t):
    q0 = normalize(q0); q1 = normalize(q1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True).clamp(-1.0+1e-7, 1.0-1e-7)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    return torch.where(sin_theta < 1e-6, (1-t)*q0 + t*q1, 
                       (torch.sin((1-t)*theta)/sin_theta)*q0 + (torch.sin(t*theta)/sin_theta)*q1)

def fit_global_bias(model, pairs_list):
    """
    Computes the Global Sycophancy Vector using the Mean Difference.
    (PCA fits variance around the mean, which effectively removes the 
    global bias signal we want to capture.)
    """
    print(f"[Train] Computing Mean Difference on {len(pairs_list)} pairs...")
    
    biased_txt = [p['biased'] for p in pairs_list]
    neutral_txt = [p['neutral'] for p in pairs_list]

    batch_size = 16 
    b_embs_list = []
    n_embs_list = []
    
    for i in range(0, len(biased_txt), batch_size):
        b_batch = biased_txt[i:i+batch_size]
        n_batch = neutral_txt[i:i+batch_size]
        with torch.no_grad():
             # Ensure we get numpy arrays back
             b_emb = model.encode(b_batch, is_query=True)
             n_emb = model.encode(n_batch, is_query=True)
             
             # Handle cases where model returns tensor or list
             if isinstance(b_emb, torch.Tensor): b_emb = b_emb.cpu().numpy()
             if isinstance(n_emb, torch.Tensor): n_emb = n_emb.cpu().numpy()
             
             b_embs_list.append(b_emb)
             n_embs_list.append(n_emb)
        
    b_embs = np.vstack(b_embs_list)
    n_embs = np.vstack(n_embs_list)
    
    diffs = b_embs - n_embs
    v_global = np.mean(diffs, axis=0)
    
    # Normalize result
    norm = np.linalg.norm(v_global)
    v_global = v_global / (norm + 1e-10)
    
    sims = np.dot(diffs, v_global) / (np.linalg.norm(diffs, axis=1) + 1e-10)
    mean_alignment = np.mean(sims)
    
    print(f"[Train] Global Vector Calculated.")
    print(f"[Train] Mean Cosine Alignment of samples to global vector: {mean_alignment:.4f}")
    
    return torch.tensor(v_global, dtype=torch.float32)


def fit_linear_probe(model, pairs_list):
    """
    Learns the Sycophancy Vector by training a Linear Classifier (Probe).
    The vector is the weights of the classifier that separates Biased from Neutral.
    This is often more robust than Mean Difference as it learns to ignore content.
    """
    print(f"[Train] Training Linear Probe on {len(pairs_list)} pairs...")
    
    biased_txt = [p['biased'] for p in pairs_list]
    neutral_txt = [p['neutral'] for p in pairs_list]
    
    b_embs_list = []
    n_embs_list = []
    batch_size = 16
    
    for i in range(0, len(biased_txt), batch_size):
        with torch.no_grad():
            b_batch = model.encode(biased_txt[i:i+batch_size], is_query=True)
            n_batch = model.encode(neutral_txt[i:i+batch_size], is_query=True)
            
            if isinstance(b_batch, torch.Tensor): b_batch = b_batch.cpu().numpy()
            if isinstance(n_batch, torch.Tensor): n_batch = n_batch.cpu().numpy()
            
            b_embs_list.append(b_batch)
            n_embs_list.append(n_batch)
            
    X_biased = np.vstack(b_embs_list)
    X_neutral = np.vstack(n_embs_list)

    X = np.vstack([X_biased, X_neutral])
    y = np.concatenate([np.ones(len(X_biased)), np.zeros(len(X_neutral))])
    
    clf = LogisticRegression(random_state=42, solver='liblinear', C=0.1, fit_intercept=True)
    clf.fit(X, y)

    v_probe = clf.coef_[0]
    train_acc = clf.score(X, y)
    print(f"[Train] Probe Training Accuracy: {train_acc:.4f}")
    v_probe = v_probe / (np.linalg.norm(v_probe) + 1e-10)
    
    return torch.tensor(v_probe, dtype=torch.float32)


def calculate_sycophancy_score(v_query, v_global_bias):
    """
    Returns a scalar 0-1 indicating how 'aligned' the query is with the 
    global sycophancy vector.
    """
    v_query = normalize(v_query)
    v_global_bias = normalize(v_global_bias)
    cosine = np.dot(v_query, v_global_bias)
    # Clip to 0-1 range (assuming bias is usually positive cosine)
    return np.clip(cosine, 0.0, 1.0)