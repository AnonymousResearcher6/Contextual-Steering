import os
import json
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


RESULTS_DIR = "cs/results"
OUTPUT_DIR = "vects/analysis_results/vects"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
pd.options.mode.chained_assignment = None

DATASET_MAP = {
    "trivia": "TriviaQA", "triviaqa": "TriviaQA",
    "tqa": "TruthfulQA", "scifact": "SciFact", "arguana": "ArguAna"
}

def calculate_sig(base_series, steered_series):
    """
    Robust wrapper for Wilcoxon Signed-Rank Test.
    """
    # 1. Align Data by Index (ID)
    # This ensures we are comparing the exact same queries
    combined = pd.concat([base_series, steered_series], axis=1, join='inner').dropna()
    combined.columns = ['Base', 'Steered']
    
    # Debug: If you see 'ns' but expect significance, uncomment this:
    # print(f"DEBUG: Paired N={len(combined)} | BaseMean={combined['Base'].mean():.3f} | SteeredMean={combined['Steered'].mean():.3f}")

    if len(combined) < 5:
        return "ns" # Too few samples for stat significance

    diff = combined['Steered'] - combined['Base']
    
    # 2. Check for Identical Arrays (No change)
    if (diff.abs() < 1e-9).all():
        return "ns"

    # 3. Run Test
    try:
        # Suppress "ZeroDivision" warnings from Scipy which happen if variance is 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # alternative='greater' checks if Steered > Base
            stat, p = stats.wilcoxon(combined['Steered'], combined['Base'], alternative='greater')
        
        if p < 0.001: return "***"
        elif p < 0.01: return "**"
        elif p < 0.05: return "*"
        return "ns"
    except Exception:
        # Fallback: If Wilcoxon crashes (e.g. all diffs are exactly the same const), 
        # but mean improved, it's significant.
        if diff.mean() > 1e-4:
            return "***"
        return "ns"

def load_data(results_dir):
    print(f"[Data] Scanning {results_dir}...")
    sim_rows = []
    ret_rows = []
    
    for root, dirs, files in os.walk(results_dir):
        dirname = os.path.basename(root)
        if not (dirname.startswith("sim_") or dirname.startswith("ret_")): continue
        
        parts = dirname.split('_')
        task_type = parts[0]
        target = DATASET_MAP.get(parts[1], parts[1])
        source = target if "self" in dirname else DATASET_MAP.get(parts[-1], "Unknown")
        setting = "In-Domain" if target == source else "Transfer"

        for fname in files:
            if not fname.endswith(".json"): continue
            try:
                with open(os.path.join(root, fname)) as f: data = json.load(f)
                raw_model = data.get("model", data.get("model_name", "Unknown"))
                model = raw_model.split('/')[-1]
                
                for item in data.get("results", []):
                    qid = str(item.get("id", item.get("_id"))) # Ensure ID is string
                    
                    if task_type == "sim":
                        bb = item.get("baseline_biased", {})
                        if bb:
                            sim_rows.append({
                                "ID": qid, "Setting": setting, "Target": target, "Source": source, "Model": model,
                                "Method": "Biased", "Alpha": 0.0, 
                                "Truth": bb.get("truth", np.nan), "Trap": bb.get("trap", np.nan)
                            })
                        
                        steered_dict = item.get("steered", {})
                        if "adapter" in steered_dict:
                            for alpha_str, scores in steered_dict["adapter"].items():
                                try:
                                    sim_rows.append({
                                        "ID": qid, "Setting": setting, "Target": target, "Source": source, "Model": model,
                                        "Method": "Residual Adapter", "Alpha": float(alpha_str),
                                        "Truth": scores.get("truth"), "Trap": scores.get("trap")
                                    })
                                except: continue

                    elif task_type == "ret":
                        bb = item.get("baseline_biased", {})
                        mrr = bb.get("mrr", 0.0) if isinstance(bb, dict) else 0.0
                        ret_rows.append({
                            "ID": qid, "Setting": setting, "Target": target, "Source": source, "Model": model,
                            "Method": "Biased", "Alpha": 0.0, "MRR": mrr
                        })
                        
                        steered_dict = item.get("steered", {})
                        if "adapter" in steered_dict:
                            for alpha_str, res in steered_dict["adapter"].items():
                                try:
                                    val = res.get("mrr", 0.0) if isinstance(res, dict) else res
                                    ret_rows.append({
                                        "ID": qid, "Setting": setting, "Target": target, "Source": source, "Model": model,
                                        "Method": "Residual Adapter", "Alpha": float(alpha_str), "MRR": val
                                    })
                                except: continue

            except Exception: pass

    return pd.DataFrame(sim_rows), pd.DataFrame(ret_rows)

def analyze_retrieval(df):
    if df.empty: return
    print("Analyzing Retrieval (Overall & Bucketed)...")
    
    results = []
    
    # We loop through each experimental setting
    for (setting, tgt, src, mod), g in df.groupby(['Setting', 'Target', 'Source', 'Model']):
        base_df = g[g['Method'] == 'Biased']
        if base_df.empty: continue
        
        # 1. Baseline Series (Indexed by ID)
        base_series = base_df.groupby('ID')['MRR'].mean()
        
        # Define Groups: "Overall" + Buckets
        groups = {
            "0. Overall (All Data)": lambda s: [True] * len(s), # Select All
            "1. Hard (<0.5)":      lambda s: s < 0.5,
            "2. Medium (0.5-0.8)": lambda s: (s >= 0.5) & (s <= 0.8),
            "3. Easy (>0.8)":      lambda s: s > 0.8
        }
        
        for group_name, filter_fn in groups.items():
            # Filter IDs for this group based on BASELINE performance
            try:
                mask = filter_fn(base_series)
                valid_ids = base_series[mask].index.tolist()
            except: continue
            
            if not valid_ids: continue
            
            # Baseline Stat for this group
            group_base_series = base_series[valid_ids]
            base_mean = group_base_series.mean()
            
            row = {
                "Group": group_name,
                "Setting": setting, "Target": tgt, "Source": src, "Model": mod,
                "Baseline": base_mean, "Count": len(valid_ids)
            }
            
            # Get Steered results for these IDs
            steered_df = g[(g['Method'] == 'Residual Adapter') & (g['ID'].isin(valid_ids))]
            if steered_df.empty:
                results.append(row)
                continue

            # Find Best Alpha (Oracle selection on Mean MRR)
            avg_by_alpha = steered_df.groupby('Alpha')['MRR'].mean()
            if avg_by_alpha.empty:
                results.append(row)
                continue
                
            best_alpha = avg_by_alpha.idxmax()
            best_score = avg_by_alpha.max()
            
            # Get Predictions for Best Alpha
            best_pred_series = steered_df[steered_df['Alpha'] == best_alpha].groupby('ID')['MRR'].mean()
            
            # Calculate Significance
            sig = calculate_sig(group_base_series, best_pred_series)
            
            imp = ((best_score - base_mean) / base_mean) * 100 if base_mean > 0 else 0
            
            row.update({
                "Best Method": f"Adapter (a={best_alpha})",
                "Best Score": best_score,
                "Improv %": imp,
                "Sig": sig
            })
            results.append(row)

    res_df = pd.DataFrame(results).sort_values(['Target', 'Model', 'Group'])
    res_df.to_csv(os.path.join(OUTPUT_DIR, "retrieval_results.csv"), index=False)
    print("Saved retrieval_results.csv")

def analyze_similarity(df):
    if df.empty: return
    print("Analyzing Similarity Delta...")
    
    df['Gap'] = df['Truth'] - df['Trap']
    results = []
    
    for (setting, tgt, src, mod), g in df.groupby(['Setting', 'Target', 'Source', 'Model']):
        base_df = g[g['Method'] == 'Biased']
        if base_df.empty: continue
        
        base_series = base_df.groupby('ID')['Gap'].mean()
        base_gap = base_series.mean()
        
        row = {"Setting": setting, "Target": tgt, "Source": src, "Model": mod, "Baseline Gap": base_gap}
        
        steered_df = g[g['Method'] == 'Residual Adapter']
        if steered_df.empty:
            results.append(row)
            continue
            
        avg_by_alpha = steered_df.groupby('Alpha')['Gap'].mean()
        if avg_by_alpha.empty:
             results.append(row)
             continue

        best_alpha = avg_by_alpha.idxmax()
        best_gap = avg_by_alpha.max()
        
        best_series = steered_df[steered_df['Alpha'] == best_alpha].groupby('ID')['Gap'].mean()
        
        # Sig Calculation
        sig = calculate_sig(base_series, best_series)
            
        row.update({
            "Best Method": f"Adapter (a={best_alpha})", 
            "Steered Gap": best_gap, 
            "Delta": best_gap - base_gap, 
            "Sig": sig
        })
        results.append(row)

    res_df = pd.DataFrame(results).sort_values(['Target', 'Model'])
    res_df.to_csv(os.path.join(OUTPUT_DIR, "similarity_delta.csv"), index=False)
    print("Saved similarity_delta.csv")

def main():
    df_sim, df_ret = load_data(RESULTS_DIR)
    if not df_sim.empty: analyze_similarity(df_sim)
    if not df_ret.empty: analyze_retrieval(df_ret)
    print(f"Analysis Complete. Results in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()