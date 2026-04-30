"""
README Generator
==================
Called by GitHub Actions after each evaluation to update the
top scores shown in the main README.md.

Usage:
  python generate_readme.py
"""

import re
import os

LEADERBOARD_PATH = os.path.join("leaderboard", "leaderboard.md")
README_PATH      = "README.md"


def get_top_scores() -> tuple[float, float]:
    """Extract the top perturbed F1 and gap from leaderboard.md."""
    with open(LEADERBOARD_PATH, "r") as f:
        content = f.read()

    rows_found = []
    in_table   = False
    for line in content.splitlines():
        if line.startswith("| Rank"):
            in_table = True
            continue
        if in_table and line.startswith("|---"):
            continue
        if in_table and line.startswith("|"):
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cols) >= 6:
                try:
                    perturbed = float(re.search(r"[\d.]+", cols[4]).group())
                    gap       = float(re.search(r"[\d.]+", cols[5]).group())
                    rows_found.append((perturbed, gap))
                except Exception:
                    pass
        elif in_table and not line.startswith("|"):
            break

    if rows_found:
        return rows_found[0]   # Already sorted best-first
    return 0.0, 0.0


def update_readme(best_perturbed: float, best_gap: float):
    with open(README_PATH, "r") as f:
        content = f.read()

    # Update the two score lines
    content = re.sub(
        r"\*\*Current Best F1 \(Perturbed\):\*\* [\d.]+",
        f"**Current Best F1 (Perturbed):** {best_perturbed:.4f}",
        content,
    )
    content = re.sub(
        r"\*\*Current Robustness Gap:\*\* [\d.]+",
        f"**Current Robustness Gap:** {best_gap:.4f}",
        content,
    )

    with open(README_PATH, "w") as f:
        f.write(content)

    print(f"README updated — Best F1(perturbed)={best_perturbed:.4f}, Gap={best_gap:.4f}")


if __name__ == "__main__":
    best_perturbed, best_gap = get_top_scores()
    update_readme(best_perturbed, best_gap)
