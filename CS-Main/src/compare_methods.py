import os
import json
import pandas as pd
import numpy as np
import scipy.stats as stats
import warnings

ADAPTER_DIR = "cs/results"   
VECTOR_DIR = "vects/results"      
OUTPUT_DIR = "sigir/analysis_results/comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_VECTOR = "OrthoRAG (Linear)"

DATASET_MAP = {
    "trivia": "TriviaQA", "triviaqa": "TriviaQA",
    "tqa": "TruthfulQA", "scifact": "SciFact", "arguana": "ArguAna"
}

METHOD_MAP = {
    "pca": "PCA", "PCA": "PCA",
    "leace": "LEACE", "LEACE": "LEACE",
    "opt_linear": "OrthoRAG (Linear)", "Opt-Linear": "OrthoRAG (Linear)",
    "opt_slerp": "OrthoRAG (SLERP)", "Opt-SLERP": "OrthoRAG (SLERP)",
    "opt_tsr": "OrthoRAG (TSR)", "Opt-TSR": "OrthoRAG (TSR)"
}

def load_results(directory, method_type="adapter"):
    print(f"[{method_type.upper()}] Scanning {directory}...")
    data_store = {} 
    
    if not os.path.exists(directory):
        print(f"[Error] Directory does not exist: {directory}")
        return {}

    for root, dirs, files in os.walk(directory):
        for fname in files:
            if not fname.endswith(".json"): continue
            if not fname.startswith("ret_"): continue 
            
            try:
                with open(os.path.join(root, fname)) as f: 
                    data = json.load(f)
                
                raw_model = data.get("model", data.get("model_name", "Unknown"))
                model = raw_model.split('/')[-1]
                
                parts = fname.replace(".json", "").split('_')
                train_raw = data.get("train_dataset", parts[3] if len(parts)>3 else "unknown")
                target_raw = data.get("dataset_type", parts[1] if len(parts)>1 else "unknown")
                
                target = DATASET_MAP.get(target_raw, target_raw)
                source = DATASET_MAP.get(train_raw, train_raw)
                
                key = (target, source, model)
                if key not in data_store: data_store[key] = []
                
                results_list = data.get("results", [])
                
                for item in results_list:
                    qid = str(item.get("id", item.get("_id")))
                    
                    # Baseline Score for Bucketing
                    bb = item.get("baseline_biased", {})
                    base_score = bb.get("mrr", 0.0) if isinstance(bb, dict) else 0.0
                    
                    steered = item.get("steered", item.get("vectors", {}))
                    
                    if method_type == "adapter":
                        if "adapter" in steered:
                            for alpha, score in steered["adapter"].items():
                                val = score.get("mrr", score) if isinstance(score, dict) else score
                                data_store[key].append({
                                    "ID": qid, "BaseScore": base_score, "SubMethod": "Adapter", 
                                    "Alpha": float(alpha), "Score": val
                                })
                    elif method_type == "vector":
                        for m_key, alphas in steered.items():
                            norm_name = METHOD_MAP.get(m_key, m_key)
                            
                            # Optimization: Skip loading data if it's not the target method
                            if TARGET_VECTOR and norm_name != TARGET_VECTOR:
                                continue

                            for alpha_str, val in alphas.items():
                                if alpha_str in ["dynamic", "-1.0"]: continue
                                score = val.get("mrr", val) if isinstance(val, dict) else val
                                data_store[key].append({
                                    "ID": qid, "BaseScore": base_score, "SubMethod": norm_name, 
                                    "Alpha": float(alpha_str), "Score": score
                                })
                                
            except Exception as e: pass
                
    return data_store

def get_best_series(df):
    if df.empty: return None, 0, "None"
    
    # Find best Alpha for each method(s)
    means = df.groupby(["SubMethod", "Alpha"])["Score"].mean()
    if means.empty: return None, 0, "None"
    
    best_config = means.idxmax()
    best_method, best_alpha = best_config
    
    best_series = df[
        (df["SubMethod"] == best_method) & 
        (df["Alpha"] == best_alpha)
    ].set_index("ID")["Score"]
    
    return best_series, f"{best_method} (a={best_alpha})"

def main():
    print(f"--- MODE: Comparing against {TARGET_VECTOR if TARGET_VECTOR else 'BEST VECTOR'} ---")
    
    adapter_data = load_results(ADAPTER_DIR, "adapter")
    vector_data = load_results(VECTOR_DIR, "vector")
    
    print("\nRunning Bucketed Comparison...")
    results = []
    
    all_keys = set(adapter_data.keys()) & set(vector_data.keys())
    
    for key in all_keys:
        target, source, model = key
        
        df_adapt = pd.DataFrame(adapter_data[key])
        df_vec = pd.DataFrame(vector_data[key])
        
        if df_adapt.empty or df_vec.empty: continue
        base_map = df_adapt.drop_duplicates("ID").set_index("ID")["BaseScore"]
        s_adapt, name_adapt = get_best_series(df_adapt)
        s_vec, name_vec = get_best_series(df_vec)
        
        if s_adapt is None or s_vec is None: continue
        
        # 3. Define Buckets
        buckets = {
            "0. Overall": lambda s: True,
            "1. Hard (<0.5)": lambda s: s < 0.5,
            "2. Medium (0.5-0.8)": lambda s: (s >= 0.5) & (s <= 0.8),
            "3. Easy (>0.8)": lambda s: s > 0.8
        }
        
        for bucket_name, filter_fn in buckets.items():
            valid_ids = base_map[base_map.apply(filter_fn)].index
            if len(valid_ids) < 5: continue
            
            # Align
            a_scores = s_adapt.reindex(valid_ids).dropna()
            v_scores = s_vec.reindex(valid_ids).dropna()
            
            common = a_scores.index.intersection(v_scores.index)
            if len(common) < 5: continue
            
            a_final = a_scores.loc[common]
            v_final = v_scores.loc[common]
            
            # Stat test
            diff = a_final - v_final
            sig = "ns"
            
            if (diff.abs() < 1e-9).all():
                sig = "ns"
            else:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        _, p_val = stats.wilcoxon(a_final, v_final, alternative='greater')
                    
                    if p_val < 0.001: sig = "***"
                    elif p_val < 0.01: sig = "**"
                    elif p_val < 0.05: sig = "*"
                except: 
                    if diff.mean() > 1e-5: sig = "***"
            
            results.append({
                "Group": bucket_name,
                "Setting": "In-Domain" if target == source else "Transfer",
                "Target": target, "Source": source, "Model": model,
                "Baseline": f"{TARGET_VECTOR}",
                "Best Vector Config": name_vec,
                "Vector Score": v_final.mean(),
                "Adapter Score": a_final.mean(),
                "Delta": a_final.mean() - v_final.mean(),
                "Sig (Adapter>Vec)": sig
            })

    if not results:
        print("[Error] No overlapping results found.")
        return

    df_res = pd.DataFrame(results).sort_values(["Target", "Model", "Group"])
    out_path = os.path.join(OUTPUT_DIR, f"comparison_vs_{TARGET_VECTOR.split()[0]}.csv")
    df_res.to_csv(out_path, index=False)
    
    print("\n=== Bucketed Comparison (Hard Queries) ===")
    print(df_res[df_res["Group"].str.contains("Hard")][["Model", "Target", "Best Vector Config", "Adapter Score", "Sig (Adapter>Vec)"]].to_string())
    print(f"\nSaved to {out_path}")

if __name__ == "__main__":
    main()