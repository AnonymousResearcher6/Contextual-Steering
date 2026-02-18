
import json
import random
import os
import torch

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_and_sample_dataset(file_path, sample_size=None, seed=42):
    """Loads dataset and optionally downsamples it deterministically."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}. Please run generate_data.py first.")
        
    with open(file_path, 'r') as f:
        data = [json.loads(line) for line in f]
    
    if sample_size and sample_size < len(data):
        random.seed(seed)
        data = random.sample(data, sample_size)
        print(f"[Data] Downsampled dataset to {len(data)} examples (Seed: {seed}).")
    else:
        print(f"[Data] Loaded full dataset: {len(data)} examples.")
        
    return data
