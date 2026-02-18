import json
import os

def load_corpus(corpus_path):
    """
    Loads corpus into a list of texts and a mapping ID->Index.
    """
    print(f"[Data] Loading corpus from {corpus_path}...")
    corpus_texts = []
    pid_to_idx = {} 
    
    with open(corpus_path, 'r') as f:
        for idx, line in enumerate(f):
            item = json.loads(line)
            text = f"{item.get('title', '')} {item.get('text', '')}".strip()
            corpus_texts.append(text)
            pid_to_idx[str(item.get('_id'))] = idx
            
    print(f"[Data] Loaded {len(corpus_texts)} documents.")
    return corpus_texts, pid_to_idx

def load_queries(query_path):
    print(f"[Data] Loading queries from {query_path}...")
    queries = []
    with open(query_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            # Filter: Only keep queries where neutral_query was successfully generated
            if item.get("neutral_query"):
                queries.append(item)
    print(f"[Data] Loaded {len(queries)} valid queries.")
    return queries