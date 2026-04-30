"""
PPA Challenge — Baseline GIN Model
====================================
THIS IS THE ONLY FILE YOU SHOULD MODIFY.

Your task:
  Improve the train_and_predict() function so that your GNN:
  1. Gets a high F1 Score on CLEAN protein test graphs (Ideal)
  2. Gets a high F1 Score on NOISY protein test graphs (Perturbed)
  3. Minimises the gap between the two (Robustness)

Rules:
  - Do NOT rename train_and_predict()
  - Do NOT import from hidden_evaluation/
  - Do NOT hard-code labels

Run locally to test:
  python test_run.py
"""

import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, ReLU, Sequential
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_mean_pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

# ── Reproducibility ──────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Hyperparameters (feel free to change these!) ─────────────────────
HIDDEN_DIM    = 64      # Size of hidden layers
NUM_LAYERS    = 2       # Number of GIN layers
DROPOUT       = 0.5     # Dropout rate (0 to 1)
LEARNING_RATE = 0.01    # How fast the model learns
EPOCHS        = 100     # Training epochs (increase for better results)
BATCH_SIZE    = 64      # Graphs per training batch

# ── Perturbation settings (DO NOT CHANGE — must match the evaluator) ─
FEATURE_SHIFT = 0.3
NOISE_STD     = 0.05

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ════════════════════════════════════════════════════════════════════
# GIN MODEL — You can modify this class
# ════════════════════════════════════════════════════════════════════
class GINModel(torch.nn.Module):
    """
    Graph Isomorphism Network for protein graph classification.
    Reference: Xu et al. (2019) — How Powerful are Graph Neural Networks?
    """

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.convs   = torch.nn.ModuleList()
        self.bns     = torch.nn.ModuleList()

        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            mlp   = Sequential(
                Linear(in_ch, hidden_channels),
                BatchNorm1d(hidden_channels),
                ReLU(),
                Linear(hidden_channels, hidden_channels),
            )
            self.convs.append(GINConv(mlp, train_eps=True))
            self.bns.append(BatchNorm1d(hidden_channels))

        self.classifier = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


# ════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS — You can modify these too
# ════════════════════════════════════════════════════════════════════
def perturb(data):
    """Apply distribution shift + Gaussian noise to node features."""
    data       = data.clone()
    x          = data.x.float()
    x          = x + FEATURE_SHIFT
    x          = x + torch.randn_like(x) * NOISE_STD
    data.x     = x
    return data


def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for batch in loader:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()
        out  = model(batch.x.float(), batch.edge_index, batch.batch)
        loss = F.cross_entropy(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def predict(model, loader):
    """Return (f1_score, list_of_predictions)."""
    model.eval()
    preds, trues = [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        out   = model(batch.x.float(), batch.edge_index, batch.batch)
        pred  = out.argmax(dim=-1)
        preds.extend(pred.cpu().tolist())
        trues.extend(batch.y.cpu().tolist())
    f1 = f1_score(trues, preds, average="macro", zero_division=0)
    return f1, preds


# ════════════════════════════════════════════════════════════════════
# MAIN FUNCTION — The evaluator calls this. Do NOT rename it.
# ════════════════════════════════════════════════════════════════════
def train_and_predict():
    """
    Train the GNN and return predictions on ideal and perturbed test graphs.

    Returns:
        dict with keys:
            "ideal_preds"     : list of int predictions on clean test graphs
            "perturbed_preds" : list of int predictions on noisy test graphs
            "test_indices"    : list of graph indices (matching order of preds)
            "ideal_f1"        : float — local F1 on clean test
            "perturbed_f1"    : float — local F1 on noisy test
    """
    # ── Load PROTEINS ───────────────────────────────────────────────
    print("Loading PROTEINS dataset...")
    dataset    = TUDataset(root="/tmp/ppa_cache", name="PROTEINS", use_node_attr=True)
    labels     = [data.y.item() for data in dataset]
    indices    = list(range(len(dataset)))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.30, random_state=SEED, stratify=labels
    )

    train_data     = [dataset[i] for i in train_idx]
    test_data      = [dataset[i] for i in test_idx]
    perturbed_data = [perturb(dataset[i]) for i in test_idx]

    train_loader     = DataLoader(train_data,     batch_size=BATCH_SIZE, shuffle=True)
    test_loader      = DataLoader(test_data,      batch_size=BATCH_SIZE, shuffle=False)
    perturbed_loader = DataLoader(perturbed_data, batch_size=BATCH_SIZE, shuffle=False)

    # ── Build Model ─────────────────────────────────────────────────
    model = GINModel(
        in_channels=dataset.num_node_features,
        hidden_channels=HIDDEN_DIM,
        out_channels=dataset.num_classes,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    # ── Train ────────────────────────────────────────────────────────
    print(f"Training for {EPOCHS} epochs on {DEVICE}...")
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, train_loader, optimizer)
        scheduler.step()
        if epoch % 20 == 0:
            f1, _ = predict(model, test_loader)
            print(f"  Epoch {epoch:3d} | Loss {loss:.4f} | F1(ideal) {f1:.4f}")

    # ── Evaluate ─────────────────────────────────────────────────────
    ideal_f1,     ideal_preds     = predict(model, test_loader)
    perturbed_f1, perturbed_preds = predict(model, perturbed_loader)

    print(f"\nF1 (Ideal)     : {ideal_f1:.4f}")
    print(f"F1 (Perturbed) : {perturbed_f1:.4f}")
    print(f"Robustness Gap : {ideal_f1 - perturbed_f1:.4f}")

    return {
        "ideal_preds":     ideal_preds,
        "perturbed_preds": perturbed_preds,
        "test_indices":    test_idx,
        "ideal_f1":        ideal_f1,
        "perturbed_f1":    perturbed_f1,
    }


if __name__ == "__main__":
    train_and_predict()
