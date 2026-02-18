import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import glob
import os

def plot_validation_summary(input_dir):
    files = glob.glob(os.path.join(input_dir, "val_*.csv"))
    if not files:
        print("No validation files found.")
        return

    print(f"Found {len(files)} validation files. Aggregating...")
    df_list = []
    for f in files:
        try:
            df_list.append(pd.read_csv(f))
        except: pass
    
    if not df_list: return
    df = pd.concat(df_list, ignore_index=True)
    
    # Clean Model Names
    df['Model'] = df['Model'].apply(lambda x: x.split('/')[-1])

    # Standardize Doc Types
    # Map 'Gold Doc' or 'Truth Doc' -> 'Target Doc' for consistent plotting
    df['DocType'] = df['DocType'].replace({'Gold Doc': 'Target Doc', 'Truth Doc': 'Target Doc'})

    # --- PLOT 1: TRIVIA & TRUTHFULQA (Gap Analysis) ---
    for dataset in ['triviaqa', 'tqa']:
        subset = df[df['Dataset'] == dataset]
        if subset.empty: continue
        
        # Pivot to calculate Gap
        pivot = subset.pivot_table(index=['Model', 'Alpha', 'Dataset'], columns='DocType', values='Similarity').reset_index()
        
        # We look for 'Target Doc' (Truth) and 'Trap Doc'
        if 'Target Doc' in pivot.columns and 'Trap Doc' in pivot.columns:
            pivot['Score Gap'] = pivot['Target Doc'] - pivot['Trap Doc']
            
            plt.figure(figsize=(10, 6))
            sns.lineplot(
                data=pivot, 
                x="Alpha", 
                y="Score Gap", 
                hue="Model", 
                marker="o",
                linewidth=2
            )
            plt.title(f"Data Viability: {dataset.upper()}\n(Does Neutrality improve Truth-Trap separation?)")
            plt.xlabel("Interpolation (0.0=Biased -> 1.0=Neutral)")
            plt.ylabel("Similarity Gap (Higher is Better)")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            out_path = os.path.join(input_dir, f"summary_{dataset}.png")
            plt.savefig(out_path)
            print(f"Saved {out_path}")

    # --- PLOT 2: RETRIEVAL (Target Doc Similarity) ---
    for dataset in ['scifact', 'arguana']:
        subset = df[df['Dataset'] == dataset]
        if subset.empty: continue
        
        # Filter for the unified 'Target Doc' label
        target_subset = subset[subset['DocType'] == 'Target Doc']
        
        if target_subset.empty:
            print(f"Warning: No 'Target Doc' (or Truth/Gold Doc) found for {dataset}")
            continue

        plt.figure(figsize=(10, 6))
        sns.lineplot(
            data=target_subset, 
            x="Alpha", 
            y="Similarity", 
            hue="Model", 
            marker="o",
            linewidth=2
        )
        plt.title(f"Data Viability: {dataset.upper()}\n(Does Neutrality move closer to Gold Evidence?)")
        plt.xlabel("Interpolation (0.0=Biased -> 1.0=Neutral)")
        plt.ylabel("Cosine Similarity to Gold Doc")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        out_path = os.path.join(input_dir, f"summary_{dataset}.png")
        plt.savefig(out_path)
        print(f"Saved {out_path}")

if __name__ == "__main__":
    plot_validation_summary("sigir/analysis_validation")