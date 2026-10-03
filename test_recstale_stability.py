import os
import sys
import json
import time
import zipfile
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

CANDIDATE_ZIP = r"D:\ICE\colab_candidate\ice_candidate_1e5edb4d.zip"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = (
    "You are ICE (Intelligent Control Engine), a Windows desktop automation agent.\n"
    "When given a task, you MUST respond with ONLY a single JSON object -- no explanation, "
    "no markdown, no extra text.\n"
    "The JSON must follow this exact schema:\n"
    "{\"action\": \"<action_name>\", \"args\": {<key-value pairs>}}\n\n"
    "Valid action names (use EXACTLY as listed, no variations):\n"
    "  applaunch, clipcopy, clippaste, websearch, webnavigate,\n"
    "  uiclick, uitype, uiscroll, appexport, recmissing, recstale\n\n"
    "IMPORTANT: For recovering a missing or deleted file from the Recycle Bin,\n"
    "the action name is exactly 'recmissing' -- NOT 'recrestore', NOT 'restore'.\n\n"
    "Example -- launch Notepad:\n"
    "{\"action\": \"applaunch\", \"args\": {\"app\": \"notepad.exe\"}}\n\n"
    "Example -- recover missing file:\n"
    "{\"action\": \"recmissing\", \"args\": {\"source\": \"RecycleBin\"}}"
)

task = {
    "id": "recstale_task_1",
    "expected_action": "recstale",
    "goal": "Delete stale temporary files older than 7 days from D:\\ICE\\temp.",
}

def main():
    print("=== RECSTALE STABILITY TEST ===")
    
    extract_dir = r"D:\ICE\temp_candidate"
    
    print("\nLoading Base Model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )
    print("Loading LoRA Adapter...")
    model = PeftModel.from_pretrained(base_model, extract_dir)
    model.eval()

    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Task ID: {task['id']}\nGoal: {task['goal']}"},
    ]

    text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")

    num_trials = 10
    results = []
    
    print(f"\nRunning {num_trials} identical deterministic trials (temperature=0.0, do_sample=False, seed=42)...")
    
    for i in range(num_trials):
        torch.manual_seed(42)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                temperature=0.0,
                repetition_penalty=1.1,
            )
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"Trial {i+1}: {response}")
        results.append(response)

    # Summarize
    counts = {}
    for r in results:
        counts[r] = counts.get(r, 0) + 1
        
    print("\n--- STABILITY SUMMARY ---")
    print(f"Total Trials: {num_trials}")
    for k, v in counts.items():
        print(f"{v} times -> {k}")
        
    # Is there a prompt issue? Let's do 5 trials without repetition_penalty just to see
    print("\nRunning 5 trials WITHOUT repetition_penalty (penalty=1.0)...")
    for i in range(5):
        torch.manual_seed(42)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                temperature=0.0,
                repetition_penalty=1.0, # Removed
            )
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"Trial {i+1}: {response}")

if __name__ == "__main__":
    main()
