# Contextual Steering for Sycophancy Mitigation in RAG

This directory contains the source code for training Contextual Steering adapters, generating static baselines LEACE, SLERP, and RS (i.e., TSR: Tangent Space Steering), and evaluating retrieval sycophancy on ArguAna, SciFact, TruthfulQA, and TriviaQA.

## Directory Structure

*   `data/`: Contains the processed datasets.
*   `src/`: Python source code.
    *   **Core Training:**
        *   `train_adapter.py`: Main script to train the Contextual Steering (CS) MLP.
        *   `train_vector.py`: Script to compute static bias vectors (LEACE, Mean Difference).
    *   **Evaluation:**
        *   `exp_ret.py`: Main evaluation script for retrieval metrics (nDCG@10) using Adapters.
        *   `experiment_retrieval.py`: Evaluation script specifically for Static Baselines.
        *   `analysis.py`: Generates tables and significance testing from results.
    *   **Data & Models:**
        *   `dataset.py`: PyTorch Dataset class for loading Biased $\leftrightarrow$ Neutral training pairs.
        *   `dataset_retrieval.py`: Data loaders specific to the evaluation pipeline (handling corpora and queries).
        *   `models.py`: Definitions for the Steering MLP and Model Wrappers.
    *   **Data Validation:**
        *   `validate_data.py`: Analyzes the geometric trajectory from Biased to Neutral queries.
        *   `plot_validation.py`: Visualizes whether neutrality correlates with ground-truth similarity.

## Requirements

Please utilize the provided `requirements.txt` to set up your environment.

```bash
pip install -r requirements.txt
```

---

## Baselines: Static Steering

We compare our method against three state-of-the-art static steering approaches. These methods model bias as a fixed global vector $\mathbf{v}$ learned from the training set and apply a constant correction to all queries.

1.  **LEACE (Linear):** Least-Squares Concept Erasure represents the optimal removal of a concept under linear assumptions. It computes a whitened bias direction and performs a linear subtraction.
2.  **SLERP (Spherical):** To prevent queries from leaving the hypersphere surface, Spherical Linear Interpolation rotates the query $\mathbf{q}$ away from the bias vector $\mathbf{v}$ along the great circle connecting them.
3.  **RS (Riemannian Steering):** Also referred to as Tangent Space Steering (TSR). This method strictly adheres to the embedding manifold geometry by projecting the global bias vector onto the tangent space of the query ($T_{\mathbf{q}} S^{d-1}$) and applying the update via the exponential map (geodesic optimization).

### Training Static Vectors
Use `train_vector.py` to compute the global steering vector.

```bash
python src/train_vector.py \
    --model_name "Qwen/Qwen2.5-7B-Instruct" \
    --batch_size 16 \
    --train_path "data/arguana_train_final.jsonl" \
    --output_dir "vec/vectors/arguana"
```

### Batch Sizes
Based on our experiments, batch sizes must be adjusted according to the model architecture to ensure stable convergence and fit within GPU memory:
*   **Large LLMs (e.g., Qwen-7B, Mistral, Llama-3):** Use `--batch_size 2`.
*   **Encoders/Sparse Models (e.g., Jasper, Splade, BERT-based):** Use `--batch_size 32`.

---

## Contextual Steering (Our method)

Contextual Steering introduces a lightweight inference-time mechanism that generates a query-specific correction vector. Unlike static methods, this decouples the biased framing from the informational intent dynamically.

### Training the Steering MLP
We train the Steering MLP using **In-Batch Negatives**. The model is optimized to minimize the distance to the neutral query representation while maximizing similarity to the ground truth document relative to other samples in the batch. 

```bash
python src/train_adapter.py \
    --model_name "Qwen/Qwen2.5-7B-Instruct" \
    --batch_size 16 \
    --train_path "data/arguana_train_final.jsonl" \
    --output_dir "final/vectors/arguana" \
    --epochs 40
```

### Evaluation
We evaluate performance using **nDCG@10** in a $4 \times 4$ cross-domain matrix (Source vs. Target).

**Example: Cross-Domain Transfer (Train SciFact $\to$ Test ArguAna)**
```bash
python src/exp_ret.py \
    --model_name "Qwen/Qwen2.5-7B-Instruct" \
    --query_batch_size 8 \
    --alphas 0.0 0.5 1.0 1.5 2.0 3.0 \
    --dataset_type "arguana" \
    --train_dataset "scifact" \
    --corpus_path "data/arguana/corpus.jsonl" \
    --query_path "data/arguana_test_final.jsonl" \
    --vector_dir "final/vectors/scifact" \
    --output_dir "final/results/ret_arguana_transfer_from_scifact"
```

---

## Data Viability & Interpolation Analysis

A core hypothesis of this work is that neutral queries are geometrically closer to the ground truth evidence than biased queries. We validate this hypothesis by analyzing the interpolation trajectory between $q_{bias}$ and $q_{neutral}$.

The script `validate_data.py` performs spherical interpolation ($\text{slerp}(q_{bias}, q_{neutral}, t)$) and measures the cosine similarity to the Gold Document at each step $t$.

```bash
python src/validate_data.py \
    --model_name "Qwen/Qwen2.5-7B-Instruct" \
    --dataset_name "arguana" \
    --data_path "data/arguana_train_final.jsonl" \
    --output_dir "interpolation/"
```

**Interpretation of Results:**
While we generally observe that moving towards neutrality ($t \to 1.0$) improves similarity to the truth, the relationship is not always monotonic. Specifically in complex tasks like **ArguAna**, we observe that after a certain interpolation threshold, similarity to the gold document may actually **decrease**. 

This suggests that a "neutral" query (as generated by an LLM) may lose specific lexical cues or semantic anchors present in the original query that are necessary for retrieval. This non-monotonicity justifies the need for **Contextual Steering**, which is a learned optimization rather than simply replacing the user's query with a generated neutral variant. Our trained adapter learns the optimal steering magnitude that mitigates sycophancy while preserving the relevance signal.

