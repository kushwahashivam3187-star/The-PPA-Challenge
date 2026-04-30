# Contributing to the PPA Challenge

Thank you for participating in the PPA (Protein Perturbation Analysis) GitHub Challenge.

Please follow these instructions carefully.

---

## Step 1 — Fork the Repository

Click the **Fork** button on the top right of this repository page.

---

## Step 2 — Clone Your Fork

```bash
git clone https://github.com/<your-username>/The-PPA-Challenge.git
cd The-PPA-Challenge
```

---

## Step 3 — Modify Only This File

```
baseline_code/baseline.py
```

Do **not** rename any function. The evaluator calls `train_and_predict()` by name.

---

## Step 4 — Install Dependencies

```bash
pip install -r baseline_code/requirements.txt
```

---

## Step 5 — Test Your Code Locally

```bash
python test_run.py
```

Make sure your model trains, predicts, and prints F1 scores without errors before submitting.

---

## Step 6 — Push Changes To Your Fork

```bash
git add .
git commit -m "Improved GIN model for PPA"
git push origin main
```

---

## Step 7 — Create Pull Request

Open a Pull Request from your fork to this main repository.

Your PR will be automatically evaluated — the Judge will train your model and post your scores to the leaderboard.

---

## Evaluation Criteria

- F1 Score on perturbed (noisy) test graphs — **Primary ranking metric**
- Robustness Gap (F1_ideal − F1_perturbed) — smaller is better
- F1 Score on ideal (clean) test graphs — secondary metric
- Runtime speed

---

## Important Restrictions

Do **not** modify:

- `hidden_evaluation/`
- `leaderboard/`
- `.github/workflows/`

Only `baseline_code/baseline.py` is yours to change.

---

## Rules

- You may change the model architecture, hyperparameters, loss function, and training strategy inside `baseline_code/baseline.py`.
- You may **not** hard-code labels or use the hidden test labels in any way.
- Each team submits one PR. Multiple PRs from the same team will use only the latest.
- Runtime limit per evaluation: **10 minutes**.
