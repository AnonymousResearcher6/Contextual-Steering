# Contextual Steering for Sycophancy Mitigation in RAG

This repository contains the code and data for the paper **"Don't Echo the User: Contextual Steering for Sycophancy Mitigation in RAG"**.

## Overview

Retrieval-Augmented Generation (RAG) systems are vulnerable to **retrieval sycophancy**, where retrievers may favor documents that echo a user’s leading phrasing, while suppressing documents that provide contradictory evidence or alternative viewpoints. This project implements **Contextual Steering**, a lightweight inference-time mechanism that applies a query-specific adjustment in representation space to reduce sensitivity to leading phrasing.

## Repository Structure

The core implementation, datasets, and experiments are located in the `CS-Main` directory.

*   **[CS-Main/](./CS-Main/)**: Contains the source code, processed data, and detailed results.

Please navigate to `CS-Main` for installation instructions and reproduction steps.

<!-- ## Citation

If you use this code or data, please cite our paper:

```bibtex
@inproceedings{dassen2026contextual,
  title={Don't Echo the User: Contextual Steering for Sycophancy Mitigation in RAG},
  author={Dassen, Maxime and Tobin, G.K.M. and Th{\o}rv{\"a}ld, Lars},
  booktitle={Proceedings of ACM SIGIR},
  year={2026}
} -->