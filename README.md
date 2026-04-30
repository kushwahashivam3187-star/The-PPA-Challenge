# 🏆 The PPA Challenge — Protein Perturbation Analysis

Welcome to the **PPA Challenge**! This is a community-driven project to build the most robust Graph Neural Network for classifying protein structures.

The goal is simple: Train a GNN on biological protein graphs and keep it accurate even when the input data gets corrupted with noise.

---

## 📈 The Current Record

To win a spot on the leaderboard, you need to beat our current baseline performance. The "Judge" is waiting for your submission!

- **Current Best F1 (Perturbed):** 0.6100
- **Current Robustness Gap:** 0.1200

### 🥇 [Check the Full Live Leaderboard Here](leaderboard/leaderboard.md)

---

## 🧐 What is this project?

When a GNN is trained on clean protein data, small real-world measurement errors can completely break its predictions. We are building an intelligent classifier that:

1. **Classifies Proteins:** Decides if a protein is an enzyme or not based on its graph structure.
2. **Handles Noise:** Stays accurate even when node features are shifted or corrupted.
3. **Stays Robust:** Minimises the drop in performance between clean and noisy inputs.

---

## 📊 Dataset: PROTEINS

| Property | Value |
|----------|-------|
| Total Graphs | 1,113 |
| Nodes | Secondary Structure Elements (SSEs) |
| Edges | Sequence / spatial proximity links |
| Task | Binary classification |
| Classes | Enzyme (1) vs Non-enzyme (0) |
| Node Features | 3 continuous features |

---

## ⚙️ Perturbation Details

Your model is trained on **clean** data but evaluated on **two test sets**:

| Setting | Description |
|---------|-------------|
| **Ideal** | Clean, unmodified node features |
| **Perturbed** | Features shifted by +0.3 and Gaussian noise (σ=0.05) added |

---

## 🎮 How to Join the Challenge

You don't need to be a senior engineer to participate! If you know basic Python and want to practice your GNN skills, follow these steps:

1. **Fork this project** to your own GitHub account.
2. **Improve the GIN model** inside the `baseline_code/baseline.py` file.
3. **Submit a Pull Request** to merge your changes.

As soon as you submit, our automated "Judge" will train your model, evaluate it, and update your rank on the leaderboard!

---

## 📂 Project Navigation

- 📜 **[CONTRIBUTING.md](CONTRIBUTING.md)**: Read this first to learn the rules of the game.
- 🏆 **[Leaderboard](leaderboard/leaderboard.md)**: See who is currently leading the pack.
- 🛠️ **Tests**: Use `test_run.py` to check your model locally before submitting.

---

## 📋 Evaluation Metrics

| Metric | Description | Weight |
|--------|-------------|--------|
| **F1 Score (Ideal)** | Macro F1 on clean test graphs | Secondary |
| **F1 Score (Perturbed)** | Macro F1 on noisy test graphs | **Primary** |
| **Robustness Gap** | F1_ideal − F1_perturbed (lower = better) | Tie-breaker |

---

## Team Members

- Sahil : Roll Number XXXXXXXX
- Member 2 : Roll Number XXXXXXXX
- Member 3 : Roll Number XXXXXXXX

---

*"Creating more than Consuming" — Let's build a better protein classifier together!*
