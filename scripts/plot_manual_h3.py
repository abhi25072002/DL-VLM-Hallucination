import csv
import os
import matplotlib.pyplot as plt
import numpy as np

def main():
    csv_path = "outputs/exhaustive_50_review.csv"
    out_path = "outputs/figures/h3_fp_fn_manual.png"
    
    # Initialize error counts
    counts = {
        "vanilla": {"FP": 0, "FN": 0, "CORRECT": 0},
        "ct_dpo": {"FP": 0, "FN": 0, "CORRECT": 0}
    }
    
    # Read the graded CSV
    print(f"Reading human-verified grades from {csv_path}...")
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Safely grab the columns and clean the text (uppercase, strip spaces)
            v_grade = row.get("Vanilla_Grade (FP/FN/Correct)", "").strip().upper()
            c_grade = row.get("CT_DPO_Grade (FP/FN/Correct)", "").strip().upper()
            
            if v_grade in counts["vanilla"]:
                counts["vanilla"][v_grade] += 1
            if c_grade in counts["ct_dpo"]:
                counts["ct_dpo"][c_grade] += 1

    print("\n--- Human Verified Error Counts ---")
    print(f"Vanilla LLaVA  -> FP: {counts['vanilla']['FP']}, FN: {counts['vanilla']['FN']}")
    print(f"CT-DPO (Ours)  -> FP: {counts['ct_dpo']['FP']}, FN: {counts['ct_dpo']['FN']}\n")
    
    models = ["Vanilla LLaVA", "CT-DPO (Ours)"]
    fp_counts = [counts["vanilla"]["FP"], counts["ct_dpo"]["FP"]]
    fn_counts = [counts["vanilla"]["FN"], counts["ct_dpo"]["FN"]]
    
    # Calculate FP/FN Ratios
    ratios = []
    for fp, fn in zip(fp_counts, fn_counts):
        # Prevent division by zero if FN happens to be 0
        ratio = fp / fn if fn > 0 else float(fp)
        ratios.append(ratio)
        
    # --- Plotting ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    x = np.arange(len(models))
    w = 0.5
    
    # Panel 1: Stacked Bar Chart
    ax1.bar(x, fp_counts, w, label="False Positives (hallucinations)", color="#DD8452", alpha=0.87)
    ax1.bar(x, fn_counts, w, bottom=fp_counts, label="False Negatives (misses)", color="#4C72B0", alpha=0.87)
    ax1.set_xlabel("Model", fontsize=12)
    ax1.set_ylabel("Error Count (out of 50 samples)", fontsize=12)
    ax1.set_title("H3 (Human-Verified): Error Type Distribution", fontsize=13, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=0, fontsize=11)
    ax1.legend(fontsize=11)
    
    # Panel 2: FP/FN Ratio Chart
    # Colors: Vanilla blue, CT-DPO red (matching the original project aesthetic)
    bars = ax2.bar(x, ratios, color=["#4C72B0", "#C44E52"], alpha=0.87, edgecolor="black", linewidth=0.6)
    ax2.axhline(y=1.0, color="gray", linestyle="--", lw=1.5, label="FP = FN (Ideal Shift)")
    ax2.set_xlabel("Model", fontsize=12)
    ax2.set_ylabel("FP / FN Ratio", fontsize=12)
    ax2.set_title("H3 (Human-Verified): FP/FN Ratio", fontsize=13, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=0, fontsize=11)
    ax2.legend(fontsize=11)
    
    # Add numbers to the top of the bars
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + (max(ratios)*0.02), f"{h:.2f}",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")
                 
    # Save the figure
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Success! Human-verified chart saved to {out_path}")

if __name__ == "__main__":
    main()