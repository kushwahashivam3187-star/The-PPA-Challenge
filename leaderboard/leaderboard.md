# 🏆 PPA Challenge — Live Leaderboard

> Rankings update automatically every time a Pull Request is evaluated.  
> **Primary metric:** F1 Score (Perturbed) — higher is better.

---

## 🥇 Current Standings

| Rank | 👤 Participant | 🔗 PR | 🎯 F1 (Ideal) | ⚡ F1 (Perturbed) | 📉 Gap | ⏱️ Runtime |
|------|----------------|-------|----------------|-------------------|--------|------------|
| 🥇 1 | Baseline-GIN | [#0](https://github.com) | 0.7300 | 0.6100 | 0.1200 | 48.20s |

---

## 📊 Scoring Rules

- **F1 Score (Perturbed)** is the primary ranking metric — higher = better rank.
- **Robustness Gap** = F1_ideal − F1_perturbed. Smaller = more robust model.
- Tie on perturbed F1 → lower gap wins. Still tied → most recent submission wins.

---

## 🎮 Want to appear here?

1. Fork the repo
2. Improve `baseline_code/baseline.py`
3. Open a Pull Request

The Judge will automatically evaluate your model and add your row here!

---

*Last updated: automatically by GitHub Actions*
