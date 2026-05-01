"""Merge 3 separate H2 result files into one h2_scale_results.json."""
import json, os

files = [
    "outputs/h2_5k_results.json",
    "outputs/h2_10k_results.json",
    "outputs/h2_20k_results.json",
]

merged = []
for f in files:
    if not os.path.exists(f):
        print(f"MISSING: {f} — run that job first!")
        continue
    with open(f) as fp:
        merged.extend(json.load(fp))

merged.sort(key=lambda x: x["n_pairs"])

with open("outputs/h2_scale_results.json", "w") as fp:
    json.dump(merged, fp, indent=2)

print("Merged results:")
print(f"{'Pairs':>8}  {'F1':>8}  {'Accuracy':>10}")
for r in merged:
    print(f"{r['n_pairs']:>8}  {r['f1']*100:>7.2f}%  {r['accuracy']*100:>9.2f}%")
print("\nSaved to outputs/h2_scale_results.json")
