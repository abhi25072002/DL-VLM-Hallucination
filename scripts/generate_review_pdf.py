import json
import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
import textwrap

def generate_pdf(json_path="outputs/h3_manual_review.json", out_path="outputs/figures/h3_review_document.pdf"):
    print(f"Reading {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print("Generating PDF... this may take a minute.")
    with PdfPages(out_path) as pdf:
        for model, cases in data.items():
            for error_type in ["fp_cases", "fn_cases"]:
                for case in cases.get(error_type, []):
                    img_path = case.get("image_path")
                    if not img_path or not os.path.exists(img_path):
                        continue

                    # Create a figure
                    fig, ax = plt.subplots(figsize=(8, 8))
                    img = mpimg.imread(img_path)
                    ax.imshow(img)
                    ax.axis('off')

                    # Format the title and response text
                    title_color = 'darkred' if case['error_type'] == 'FP' else 'darkblue'
                    title = f"Model: {model.upper()} | Error: {case['error_type']} | Target: {case['queried_object']}"
                    
                    wrapped_response = textwrap.fill(case['model_response'], width=75)
                    desc = f"Model Response:\n{wrapped_response}"

                    # Add text to the figure
                    ax.set_title(title, fontsize=14, fontweight='bold', color=title_color, pad=15)
                    fig.text(0.5, 0.02, desc, ha='center', fontsize=11, 
                             bbox=dict(facecolor='#f0f0f0', alpha=0.9, edgecolor='black', boxstyle='round,pad=0.8'))

                    # Save page and close figure to save memory
                    pdf.savefig(fig, bbox_inches='tight')
                    plt.close(fig)
                    
    print(f"Success! Review document saved to {out_path}")

if __name__ == "__main__":
    generate_pdf()