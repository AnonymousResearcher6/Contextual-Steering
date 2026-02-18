import argparse
import os
import numpy as np
import torch
import json
from tqdm import tqdm
from models import ModelWrapper
from dataset_retrieval import load_corpus
import gc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--corpus_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    print(f"=== CORPUS ENCODER ===")
    print(f"Model: {args.model_name}")
    print(f"Corpus: {args.corpus_path}")

    corpus_texts, pid_to_idx = load_corpus(args.corpus_path)
    print(f"Loaded {len(corpus_texts)} documents.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ModelWrapper(args.model_name, device=device)
    
    embeddings = []
    print("Starting encoding... (This will execute once)")
    
    for i in tqdm(range(0, len(corpus_texts), args.batch_size)):
        batch = corpus_texts[i : i + args.batch_size]
        
        emb = model.encode(batch, is_query=False) 
        embeddings.append(emb)
  
        if i % (args.batch_size * 100) == 0:
            gc.collect()
            torch.cuda.empty_cache()

    print("Stacking embeddings...")
    all_embs = np.vstack(embeddings)
    
    print(f"Saving tensor of shape {all_embs.shape} to {args.output_path}...")
    torch.save(torch.from_numpy(all_embs), args.output_path)
    
    
    map_path = args.output_path.replace(".pt", "_pid_map.json")
    with open(map_path, 'w') as f:
        json.dump(pid_to_idx, f)
        
    print("Done.")

if __name__ == "__main__":
    main()