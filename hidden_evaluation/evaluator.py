"""
Hidden Evaluator — DO NOT MODIFY
===================================
This file is run by GitHub Actions to score participant submissions.
Students do not need to read or touch this file.

It:
  1. Calls train_and_predict() from baseline_code/baseline.py
  2. Computes F1 scores against the true hidden test labels
  3. Calculates Robustness Gap
  4. Updates leaderboard/leaderboard.md
  5. Re-generates README.md with the updated leaderboard
"""

import sys
import os
import time

# Allow imports from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from baseline_code.baseline import train_and_predict
from leaderboard.update_leaderboard import update_leaderboard
from sklearn.metrics import f1_score
from torch_geometric.datasets import TUDataset
from sklearn.model_selection import train_test_split

SEED = 42


def get_true_labels():
    """
    Re-create the exact same 70/30 stratified split used in baseline.py
    and return the true labels for the test set.
    """
    dataset = TUDataset(root="/tmp/ppa_cache", name="PROTEINS", use_node_attr=True)
    labels  = [data.y.item() for data in dataset]
    indices = list(range(len(dataset)))
    _, test_idx = train_test_split(
        indices, test_size=0.30, random_state=SEED, stratify=labels
    )
    true_labels = [labels[i] for i in test_idx]
    return true_labels, test_idx


def evaluate(username: str, pr_number: str):
    print(f"\n{'='*60}")
    print(f" PPA Challenge Evaluator")
    print(f" Participant : {username}")
    print(f" PR          : #{pr_number}")
    print(f"{'='*60}\n")

    # ── Get true labels ──────────────────────────────────────────────
    true_labels, test_idx = get_true_labels()

    # ── Run participant's model ──────────────────────────────────────
    print("Running participant model...\n")
    start = time.time()
    try:
        results = train_and_predict()
    except Exception as e:
        print(f"ERROR: Model raised an exception:\n{e}")
        sys.exit(1)
    runtime = time.time() - start

    # ── Validate output format ───────────────────────────────────────
    required_keys = {"ideal_preds", "perturbed_preds", "test_indices"}
    if not required_keys.issubset(results.keys()):
        print(f"ERROR: train_and_predict() must return a dict with keys: {required_keys}")
        sys.exit(1)

    ideal_preds     = results["ideal_preds"]
    perturbed_preds = results["perturbed_preds"]

    if len(ideal_preds) != len(true_labels):
        print(f"ERROR: Expected {len(true_labels)} predictions, got {len(ideal_preds)}")
        sys.exit(1)

    # ── Score ────────────────────────────────────────────────────────
    ideal_f1     = f1_score(true_labels, ideal_preds,     average="macro", zero_division=0)
    perturbed_f1 = f1_score(true_labels, perturbed_preds, average="macro", zero_division=0)
    gap          = round(ideal_f1 - perturbed_f1, 4)

    print(f"\n{'─'*40}")
    print(f"  F1 Score (Ideal)     : {ideal_f1:.4f}")
    print(f"  F1 Score (Perturbed) : {perturbed_f1:.4f}")
    print(f"  Robustness Gap       : {gap:.4f}")
    print(f"  Runtime              : {runtime:.2f}s")
    print(f"{'─'*40}\n")

    # ── Update leaderboard ───────────────────────────────────────────
    update_leaderboard(
        username=username,
        pr_number=pr_number,
        ideal_f1=round(ideal_f1, 4),
        perturbed_f1=round(perturbed_f1, 4),
        gap=gap,
        runtime=round(runtime, 2),
    )

    print("Leaderboard updated successfully.")
    return ideal_f1, perturbed_f1, gap


if __name__ == "__main__":
    # Called by GitHub Actions with env vars
    username  = os.environ.get("PR_USERNAME", "Unknown")
    pr_number = os.environ.get("PR_NUMBER",   "0")
    evaluate(username, pr_number)
