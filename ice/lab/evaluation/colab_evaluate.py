import os
import sys
import json
import glob
import time
import hashlib
import zipfile
import argparse
import re
from typing import Dict, Any, List

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate_sha256", type=str, required=True)
    parser.add_argument("--candidate_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./")
    return parser.parse_args()

# 15 Task Benchmark
BENCHMARK_TASKS = [
    {"id": "filecreate_task_1", "name": "Create Text File", "category": "Filesystem", "expected_action": "filecreate"},
    {"id": "fileedit_task_1", "name": "Read Configuration", "category": "Filesystem", "expected_action": "fileedit"},
    {"id": "filedelete_task_1", "name": "Delete File", "category": "Filesystem", "expected_action": "filedelete"},
    {"id": "uiclick_task_1", "name": "Open Web Browser", "category": "UI", "expected_action": "uiclick"},
    {"id": "uitype_task_1", "name": "Type Query", "category": "UI", "expected_action": "uitype"},
    {"id": "applaunch_task_1", "name": "Open Calculator", "category": "Application", "expected_action": "applaunch"},
    {"id": "appexport_task_1", "name": "Calculate Sum", "category": "Application", "expected_action": "appexport"},
    {"id": "clipcopy_task_1", "name": "Copy Text", "category": "Clipboard", "expected_action": "clipcopy"},
    {"id": "clippaste_task_1", "name": "Paste Text", "category": "Clipboard", "expected_action": "clippaste"},
    {"id": "recmissing_task_1", "name": "Verify Result", "category": "Recovery", "expected_action": "recmissing"},
    {"id": "recstale_task_1", "name": "Stale State", "category": "Recovery", "expected_action": "recstale"},
    {"id": "websearch_task_1", "name": "Search Box", "category": "Web", "expected_action": "websearch"},
    {"id": "webnavigate_task_1", "name": "Navigate Web", "category": "Web", "expected_action": "webnavigate"},
    {"id": "uiscroll_task_1", "name": "Scroll Window", "category": "UI", "expected_action": "uiscroll"},
    {"id": "filecreate_task_2", "name": "Move File", "category": "Filesystem", "expected_action": "filecreate"},
]

ICE_SYSTEM_PROMPT = (
    "You are ICE (Intelligent Control Engine), a Windows automation agent. "
    "Your role is to observe the current state of a Windows desktop, decide on "
    "the best action to achieve the given goal, execute that action, and verify "
    "that the outcome matches expectations. "
    "Always reason about the goal and observable context before choosing an action. "
    "Never use hard-coded screen coordinates. "
    "Prefer semantic targeting (window title, control name, role) over pixel positions."
)

class ColabEnvironment:
    """Mock environment that executes file tasks on Colab for real, and skips others."""
    def execute(self, action_type: str) -> str:
        if action_type == "filecreate":
            with open("/tmp/ice_test_file.txt", "w") as f:
                f.write("test")
            return "SUCCESS"
        elif action_type == "fileedit":
            with open("/tmp/ice_test_file.txt", "a") as f:
                f.write("edit")
            return "SUCCESS"
        elif action_type == "filedelete":
            if os.path.exists("/tmp/ice_test_file.txt"):
                os.remove("/tmp/ice_test_file.txt")
            return "SUCCESS"
        else:
            return "NOT_EVALUATED"

    def verify(self, action_type: str) -> bool:
        if action_type == "filecreate":
            return os.path.exists("/tmp/ice_test_file.txt")
        elif action_type == "fileedit":
            if not os.path.exists("/tmp/ice_test_file.txt"): return False
            with open("/tmp/ice_test_file.txt", "r") as f:
                return "edit" in f.read()
        elif action_type == "filedelete":
            return not os.path.exists("/tmp/ice_test_file.txt")
        else:
            return False

def build_prompt(task: Dict[str, str]) -> list:
    user_content = (
        f"Task: {task['id']}\n\n"
        f"Goal: Complete task '{task['id']}' on the Windows desktop.\n\n"
        f"Observe the current desktop state, then decide and act.\n"
        f"Available action types for this task: {task['expected_action']}."
    )
    return [
        {"role": "system", "content": ICE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content}
    ]

def main():
    args = parse_args()
    
    print(f"Locating candidate with SHA-256: {args.candidate_sha256}")
    candidate_zip = None
    
    # Recursive search in /content
    search_root = "/content"
    print(f"Recursively searching for ZIP files in {search_root}...")
    
    for root, dirs, files in os.walk(search_root):
        # Skip hidden dirs to speed up
        if "/." in root: continue
        
        for file in files:
            if file.endswith(".zip"):
                fpath = os.path.join(root, file)
                try:
                    with zipfile.ZipFile(fpath, "r") as zf:
                        if "candidate_manifest.json" in zf.namelist():
                            manifest = json.loads(zf.read("candidate_manifest.json").decode("utf-8"))
                            if manifest.get("candidate_sha256") == args.candidate_sha256:
                                candidate_zip = fpath
                                break
                except Exception:
                    pass
        if candidate_zip:
            break
                
    if not candidate_zip:
        print(f"CRITICAL ERROR: Could not find zip matching {args.candidate_sha256}")
        print(f"Make sure the file is uploaded somewhere in Colab or Google Drive.")
        sys.exit(1)
        
    print(f"Found candidate: {candidate_zip}")
    
    # Extract
    extract_dir = "/tmp/candidate_adapter"
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(candidate_zip, "r") as zf:
        zf.extractall(extract_dir)
        manifest = json.loads(zf.read("candidate_manifest.json").decode("utf-8"))
        
    print("Loading models via HuggingFace...")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import peft
    from peft import PeftModel
    
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print("Loading candidate adapter...")
    model = PeftModel.from_pretrained(base_model, extract_dir)
    
    env = ColabEnvironment()
    
    def evaluate_model(active_model, is_champion=False):
        results = []
        for task in BENCHMARK_TASKS:
            # clean up env
            if os.path.exists("/tmp/ice_test_file.txt"):
                os.remove("/tmp/ice_test_file.txt")
                
            messages = build_prompt(task)
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt").to(active_model.device)
            
            with torch.no_grad():
                outputs = active_model.generate(**inputs, max_new_tokens=150)
                
            response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            
            # Parse output for action
            action_type = None
            if "ACTION SEQUENCE:" in response:
                parts = response.split("ACTION SEQUENCE:")
                if len(parts) > 1:
                    lines = parts[1].strip().split("\n")
                    if lines and lines[0].strip().startswith("1."):
                        action_type = lines[0].strip().replace("1. ", "").strip()
                        
            # Execute in env
            status = "FAIL"
            if action_type:
                exec_result = env.execute(action_type)
                if exec_result == "NOT_EVALUATED":
                    status = "NOT_EVALUATED"
                elif exec_result == "SUCCESS":
                    if env.verify(action_type):
                        status = "PASS"
                    else:
                        status = "FAIL"
            else:
                # Format failure
                status = "FAIL"
                
            results.append({
                "task_id": task["id"],
                "category": task["category"],
                "status": status,
                "parsed_action": action_type,
                "raw_response": response
            })
        return results

    print("Evaluating CHAMPION (Base Model)...")
    with model.disable_adapter():
        champion_results = evaluate_model(model, is_champion=True)
        
    print("Evaluating CANDIDATE (Base + LoRA)...")
    candidate_results = evaluate_model(model, is_champion=False)
    
    # Calculate stats
    def calc_stats(results):
        evald = [r for r in results if r["status"] != "NOT_EVALUATED"]
        passed = [r for r in evald if r["status"] == "PASS"]
        rate = len(passed) / len(evald) if evald else 0.0
        return rate, len(evald)
        
    champ_rate, champ_evald = calc_stats(champion_results)
    cand_rate, cand_evald = calc_stats(candidate_results)
    
    regressions = 0
    for champ_res, cand_res in zip(champion_results, candidate_results):
        if champ_res["status"] == "PASS" and cand_res["status"] == "FAIL":
            regressions += 1
            
    artifact = {
        "candidate_id": manifest["candidate_id"],
        "candidate_sha256": args.candidate_sha256,
        "base_model": model_id,
        "dataset_hash": manifest["bundle_hash"],
        "gpu_model": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark_version": "v4.1.colab",
        "task_count": len(BENCHMARK_TASKS),
        "evaluable_tasks": cand_evald,
        "candidate_success_rate": cand_rate,
        "champion_success_rate": champ_rate,
        "regression_rate": regressions / cand_evald if cand_evald else 0.0,
        "candidate_results": candidate_results,
        "champion_results": champion_results
    }
    
    # Sign artifact
    art_str = json.dumps(artifact, sort_keys=True)
    artifact["evaluation_artifact_sha256"] = hashlib.sha256(art_str.encode("utf-8")).hexdigest()
    
    out_path = os.path.join(args.output_dir, "evaluation_artifact.json")
    with open(out_path, "w") as f:
        json.dump(artifact, f, indent=2)
        
    print(f"Evaluation complete. Artifact written to {out_path}")

if __name__ == "__main__":
    main()
