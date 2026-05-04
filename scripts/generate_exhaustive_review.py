import json
import os
import csv
import gc
import torch
import textwrap
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from transformers import AutoProcessor, LlavaForConditionalGeneration
from peft import PeftModel
from PIL import Image

def get_questions(path="data/pope/coco_pope_adversarial.json", n=50):
    with open(path, 'r') as f:
        data = [json.loads(line) for line in f]
    return data[:n]

def main():
    os.makedirs("outputs/figures", exist_ok=True)
    questions = get_questions()
    
    print("Initializing processor...")
    processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
    
    # --- Vanilla Model Inference ---
    print("Loading Vanilla Model...")
    vanilla_model = LlavaForConditionalGeneration.from_pretrained(
        "llava-hf/llava-1.5-7b-hf",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    print("Evaluating 50 samples on Vanilla...")
    vanilla_responses = []
    for q in questions:
        img_path = os.path.join("data/coco/val2014", q['image'])
        raw_img = Image.open(img_path).convert("RGB")
        prompt = f"USER: <image>\n{q['text']}\nASSISTANT:"
        inputs = processor(text=prompt, images=raw_img, return_tensors='pt').to("cuda", torch.float16)
        with torch.no_grad():
            out = vanilla_model.generate(**inputs, max_new_tokens=30)
        answer = processor.decode(out[0], skip_special_tokens=True).split("ASSISTANT:")[-1].strip()
        vanilla_responses.append(answer)
        
    # Free up GPU memory before loading the next model
    del vanilla_model
    gc.collect()
    torch.cuda.empty_cache()

    # --- CT-DPO Model Inference ---
    print("Loading CT-DPO Model...")
    base_model = LlavaForConditionalGeneration.from_pretrained(
        "llava-hf/llava-1.5-7b-hf",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    ct_dpo_model = PeftModel.from_pretrained(base_model, "checkpoints/ct_dpo/final")
    
    print("Evaluating 50 samples on CT-DPO...")
    ct_dpo_responses = []
    for q in questions:
        img_path = os.path.join("data/coco/val2014", q['image'])
        raw_img = Image.open(img_path).convert("RGB")
        prompt = f"USER: <image>\n{q['text']}\nASSISTANT:"
        inputs = processor(text=prompt, images=raw_img, return_tensors='pt').to("cuda", torch.float16)
        with torch.no_grad():
            out = ct_dpo_model.generate(**inputs, max_new_tokens=30)
        answer = processor.decode(out[0], skip_special_tokens=True).split("ASSISTANT:")[-1].strip()
        ct_dpo_responses.append(answer)
        
    del ct_dpo_model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    # --- PDF & CSV Generation ---
    print("Building Exhaustive Review PDF and CSV...")
    pdf_path = "outputs/figures/exhaustive_50_review.pdf"
    csv_path = "outputs/exhaustive_50_review.csv"
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        # Setup the grading rubric columns
        writer.writerow(["Image_File", "Question", "Ground_Truth", "Vanilla_Response", "Vanilla_Grade (FP/FN/Correct)", "CT_DPO_Response", "CT_DPO_Grade (FP/FN/Correct)"])
        
        with PdfPages(pdf_path) as pdf:
            for i, q in enumerate(questions):
                gt_label = str(q.get('label', '')).upper()
                
                # Write to CSV
                writer.writerow([
                    q['image'], 
                    q['text'], 
                    gt_label, 
                    vanilla_responses[i], 
                    "",  # Blank for you to fill
                    ct_dpo_responses[i], 
                    ""   # Blank for you to fill
                ])
                
                # Build PDF Page
                fig, ax = plt.subplots(figsize=(8, 10))
                img_path = os.path.join("data/coco/val2014", q['image'])
                img = mpimg.imread(img_path)
                ax.imshow(img)
                ax.axis('off')
                
                ax.set_title(f"Image: {q['image']}\nQuestion: {q['text']} (Ground Truth: {gt_label})", fontsize=12, fontweight='bold', pad=15)
                
                v_text = textwrap.fill(vanilla_responses[i], width=65)
                c_text = textwrap.fill(ct_dpo_responses[i], width=65)
                
                desc = (
                    f"--- VANILLA MODEL ---\n[Path: llava-hf/llava-1.5-7b-hf]\nResponse: {v_text}\n\n"
                    f"--- CT-DPO MODEL ---\n[Path: checkpoints/ct_dpo/final]\nResponse: {c_text}"
                )
                
                # Attach text to bottom of image
                fig.text(0.5, 0.05, desc, ha='center', va='bottom', fontsize=11, 
                         bbox=dict(facecolor='#f4f4f4', alpha=0.95, edgecolor='black', boxstyle='round,pad=1.2'))
                
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

    print(f"Success! \nPDF saved to: {pdf_path}\nCSV saved to: {csv_path}")

if __name__ == "__main__":
    main()
