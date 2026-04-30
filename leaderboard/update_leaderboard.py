"""
Leaderboard Updater
=====================
Called by the evaluator to add/update a participant's row in leaderboard.md.
Also called by test_run.py for local testing.
"""

import os
import re
from datetime import datetime, timezone

LEADERBOARD_PATH = os.path.join(os.path.dirname(__file__), "leaderboard.md")

MEDALS = {1: "🥇", 2: "🥈", 3: "🥉"}
HEADER = (
    "| Rank | 👤 Participant | 🔗 PR | 🎯 F1 (Ideal) | ⚡ F1 (Perturbed) | 📉 Gap | ⏱️ Runtime |\n"
    "|------|----------------|-------|----------------|-------------------|--------|------------|\n"
)


def _parse_rows(content: str) -> list[dict]:
    """Extract existing rows from the leaderboard table."""
    rows = []
    in_table = False
    for line in content.splitlines():
        if line.startswith("| Rank"):
            in_table = True
            continue
        if in_table and line.startswith("|---"):
            continue
        if in_table and line.startswith("|"):
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cols) >= 7:
                rows.append({
                    "username":     cols[1].strip(),
                    "pr":           cols[2].strip(),
                    "ideal_f1":     float(re.search(r"[\d.]+", cols[3]).group()),
                    "perturbed_f1": float(re.search(r"[\d.]+", cols[4]).group()),
                    "gap":          float(re.search(r"[\d.]+", cols[5]).group()),
                    "runtime":      cols[6].strip(),
                })
        elif in_table and not line.startswith("|"):
            in_table = False
    return rows


def _row_to_md(rank: int, row: dict) -> str:
    medal = MEDALS.get(rank, str(rank))
    return (
        f"| {medal} {rank} | {row['username']} | {row['pr']} | "
        f"{row['ideal_f1']:.4f} | {row['perturbed_f1']:.4f} | "
        f"{row['gap']:.4f} | {row['runtime']} |\n"
    )


def update_leaderboard(
    username: str,
    pr_number: str,
    ideal_f1: float,
    perturbed_f1: float,
    gap: float,
    runtime: float,
):
    """Add or update a participant's row and re-rank the leaderboard."""
    pr_link = f"[#{pr_number}](https://github.com)"

    with open(LEADERBOARD_PATH, "r") as f:
        content = f.read()

    rows = _parse_rows(content)

    # Remove any existing entry for this participant
    rows = [r for r in rows if r["username"] != username]

    # Add new entry
    rows.append({
        "username":     username,
        "pr":           pr_link,
        "ideal_f1":     ideal_f1,
        "perturbed_f1": perturbed_f1,
        "gap":          gap,
        "runtime":      f"{runtime}s",
    })

    # Sort: perturbed_f1 desc, gap asc
    rows.sort(key=lambda r: (-r["perturbed_f1"], r["gap"]))

    # Rebuild table
    table = HEADER
    for rank, row in enumerate(rows, start=1):
        table += _row_to_md(rank, row)

    # Update best scores in header section
    best_perturbed = rows[0]["perturbed_f1"] if rows else 0.0
    best_gap       = rows[0]["gap"]          if rows else 0.0

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    new_content = f"""# 🏆 PPA Challenge — Live Leaderboard

> Rankings update automatically every time a Pull Request is evaluated.  
> **Primary metric:** F1 Score (Perturbed) — higher is better.

---

## 🥇 Current Standings

{table}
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

*Last updated: {timestamp} by GitHub Actions*
"""

    with open(LEADERBOARD_PATH, "w") as f:
        f.write(new_content)

    print(f"Leaderboard updated — {username} ranked with F1(perturbed)={perturbed_f1:.4f}")
