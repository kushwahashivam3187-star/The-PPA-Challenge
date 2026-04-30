from baseline_code.baseline import train_and_predict
from leaderboard.update_leaderboard import update_leaderboard
import time

# 1. Run the model
print("Running PPA baseline model...")
start_time = time.time()
results    = train_and_predict()
end_time   = time.time()

# 2. Display results in terminal
ideal_f1     = results["ideal_f1"]
perturbed_f1 = results["perturbed_f1"]
gap          = round(ideal_f1 - perturbed_f1, 4)
runtime      = round(end_time - start_time, 2)

print(f"\n{'─'*40}")
print(f"  F1 Score (Ideal)     : {ideal_f1:.4f}")
print(f"  F1 Score (Perturbed) : {perturbed_f1:.4f}")
print(f"  Robustness Gap       : {gap:.4f}")
print(f"  Runtime              : {runtime:.2f}s")
print(f"{'─'*40}\n")

# 3. Update local leaderboard
if results["ideal_preds"]:
    print(f"Predictions generated. Updating local leaderboard...")

    update_leaderboard(
        username="Local-Test-User",
        pr_number="TEST",
        ideal_f1=round(ideal_f1, 4),
        perturbed_f1=round(perturbed_f1, 4),
        gap=gap,
        runtime=runtime,
    )

    print("Done! Check leaderboard/leaderboard.md to see the change.")
else:
    print("No predictions returned. Leaderboard not updated.")
