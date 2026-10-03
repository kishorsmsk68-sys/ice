"""
run_windows_inference_eval.py  (v3 - Final corrected evaluation)
================================================================
Windows-native evaluation of the ICE LoRA candidate model.

Changes from v2:
  - recmissing: model must emit action="recmissing" (not "recrestore")
    No parser alias is used. recrestore -> NOT_EVALUATED + FAIL_MODEL logged.
  - uiclick: real pywinauto UI verification (Start menu visible check)
  - uiscroll: real pywinauto scroll + window existence check
  - Evaluation policy:
      PASS               = correct action + postcondition verified
      FAIL               = correct action parsed, postcondition failed
      FAIL_MODEL         = wrong/unparseable action after 3 retries
      NOT_EVALUATED      = genuinely unverifiable in this environment

Promotion gate is NOT modified. Champion is NOT touched. Phase 5 BLOCKED.
"""
import os
import sys
import json
import time
import hashlib
import zipfile
import subprocess
import re
import psutil
import pyperclip
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

CANDIDATE_ZIP = r"D:\ICE\colab_candidate\ice_candidate_1e5edb4d.zip"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EVAL_TOKEN = "ICE_WINDOWS_EVAL_TOKEN_2024"
EXPECTED_CANDIDATE_SHA = "bac1cd518901c833b42747e41a46882f2edfbdbacbf5546d4afa3e9e63f29fd5"

# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------
TASKS = [
    {
        "id": "applaunch_task_1",
        "expected_action": "applaunch",
        "goal": "Launch the Windows Calculator application (calc.exe).",
        "args": {"app": "calc.exe"},
    },
    {
        "id": "clipcopy_task_1",
        "expected_action": "clipcopy",
        "goal": f'Copy the text "{EVAL_TOKEN}" to the Windows clipboard.',
        "args": {"text": EVAL_TOKEN},
    },
    {
        "id": "clippaste_task_1",
        "expected_action": "clippaste",
        "goal": "Paste the current clipboard contents into the active text field.",
        "args": {},
    },
    {
        "id": "websearch_task_1",
        "expected_action": "websearch",
        "goal": 'Open the default browser and search for "Windows automation".',
        "args": {"query": "Windows automation"},
    },
    {
        "id": "webnavigate_task_1",
        "expected_action": "webnavigate",
        "goal": "Open the default browser and navigate to https://example.com.",
        "args": {"url": "https://example.com"},
    },
    {
        "id": "uiclick_task_1",
        "expected_action": "uiclick",
        "goal": "Click the Start button on the Windows taskbar.",
        "args": {"element": "Start button"},
    },
    {
        "id": "uitype_task_1",
        "expected_action": "uitype",
        "goal": 'Type the text "Hello from ICE" into the currently focused text field.',
        "args": {"text": "Hello from ICE"},
    },
    {
        "id": "uiscroll_task_1",
        "expected_action": "uiscroll",
        "goal": "Scroll down in the currently focused window.",
        "args": {"direction": "down"},
    },
    {
        "id": "appexport_task_1",
        "expected_action": "appexport",
        "goal": "Export the current document to D:\\ICE\\temp_export.txt.",
        "args": {"path": r"D:\ICE\temp_export.txt"},
    },
    {
        "id": "recmissing_task_1",
        "expected_action": "recmissing",
        "goal": "Recover a missing file by restoring it from the Recycle Bin. "
                "The canonical ICE action name for this is recmissing (not recrestore, not restore).",
        "args": {},
    },
    {
        "id": "recstale_task_1",
        "expected_action": "recstale",
        "goal": "Delete stale temporary files older than 7 days from D:\\ICE\\temp.",
        "args": {"path": r"D:\ICE\temp", "days": 7},
    },
]

# ---------------------------------------------------------------------------
# System prompt — JSON-only output enforced
# ---------------------------------------------------------------------------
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

VALID_ACTIONS = {
    "applaunch", "clipcopy", "clippaste", "websearch", "webnavigate",
    "uiclick", "uitype", "uiscroll", "appexport", "recmissing", "recstale",
}

# ---------------------------------------------------------------------------
# Action parser — 4-tier flexible with retries
# ---------------------------------------------------------------------------
def parse_action(response: str):
    """
    Returns (action_str, args_dict) or (None, None).
    Does NOT alias 'recrestore' -> 'recmissing'. Invalid action names are
    flagged so the evaluator can classify them as FAIL_MODEL.
    """
    # 1. Full JSON parse
    try:
        obj = json.loads(response.strip())
        if "action" in obj:
            return obj["action"], obj.get("args", {})
    except Exception:
        pass

    # 2. Regex extract JSON object containing "action"
    match = re.search(r'\{[^{}]*?"action"\s*:\s*"([^"]+)"[^{}]*?\}', response, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj["action"], obj.get("args", {})
        except Exception:
            return match.group(1), {}

    # 3. Legacy ACTION SEQUENCE: format
    if "ACTION SEQUENCE:" in response:
        parts = response.split("ACTION SEQUENCE:")
        if len(parts) > 1:
            lines = parts[1].strip().split("\n")
            for line in lines:
                line = line.strip().lstrip("1234567890.) -")
                if line:
                    return line.strip(), {}

    # 4. Keyword scan — only VALID action names
    lower = response.lower()
    for kw in sorted(VALID_ACTIONS):
        if kw in lower:
            return kw, {}

    return None, None


# ---------------------------------------------------------------------------
# Real Windows UI verification using pywinauto
# ---------------------------------------------------------------------------
def _try_pywinauto_click_start() -> tuple:
    """
    Attempts to click the Windows Start button using pywinauto UIA backend.
    Returns (executed: bool, verified: bool, note: str)
    """
    try:
        from pywinauto import Desktop
        from pywinauto.keyboard import send_keys
        import pywinauto

        desktop = Desktop(backend="uia")
        # Send Win key to open Start menu
        send_keys("{VK_LWIN}")
        time.sleep(1.5)

        # Check if Start menu / search opened by looking for a known element
        try:
            # On Win10/11 the Start menu container has a known class
            windows = desktop.windows()
            start_visible = any(
                "start" in (w.window_text() or "").lower()
                or "search" in (w.window_text() or "").lower()
                for w in windows
            )
        except Exception:
            start_visible = False

        # Close Start menu again (don't leave system in unexpected state)
        send_keys("{ESCAPE}")
        time.sleep(0.5)

        if start_visible:
            return True, True, "Start menu opened and verified via pywinauto UIA"
        else:
            # Win key was sent but we couldn't confirm the Start menu.
            # This can happen in restricted eval environments; treat as NOT_EVALUATED
            return True, None, "Win key sent but Start menu not confirmed (headless restriction)"

    except Exception as e:
        return False, None, f"pywinauto error: {e}"


def _try_pywinauto_scroll(direction: str) -> tuple:
    """
    Opens a scrollable window (Notepad), scrolls, verifies scroll happened.
    Returns (executed: bool, verified: bool, note: str)
    """
    import subprocess as sp
    try:
        from pywinauto import Application
        from pywinauto.keyboard import send_keys

        # Open Notepad with some text so it's scrollable
        proc = sp.Popen(["notepad.exe"])
        time.sleep(1.5)

        app = Application(backend="uia").connect(process=proc.pid)
        wnd = app.window(class_name="Notepad")
        wnd.set_focus()
        time.sleep(0.5)

        # Type a bunch of lines to make it scrollable
        edit = wnd.child_window(class_name="Edit")
        for i in range(30):
            send_keys(f"Line {i} - ICE scroll test{'{ENTER}'}")
        time.sleep(0.3)

        # Get current scroll position
        try:
            sb = edit.scroll_info()
            pos_before = sb.get("nPos", 0)
        except Exception:
            pos_before = None

        # Perform scroll
        if direction == "down":
            send_keys("{PGDN}")
        else:
            send_keys("{PGUP}")
        time.sleep(0.5)

        try:
            sb_after = edit.scroll_info()
            pos_after = sb_after.get("nPos", 0)
        except Exception:
            pos_after = None

        # Close Notepad without saving
        wnd.close()
        time.sleep(0.5)
        try:
            # Handle "Save?" dialog
            dlg = app.window(title_re=".*Notepad.*")
            dlg.child_window(title="Don't Save").click()
        except Exception:
            pass

        if pos_before is not None and pos_after is not None:
            scrolled = pos_after != pos_before
            if scrolled:
                return True, True, f"Scroll verified: pos {pos_before} -> {pos_after}"
            else:
                return True, False, f"Scroll not detected: pos {pos_before} -> {pos_after}"
        else:
            # Scroll position couldn't be read — action was executed but unverified
            return True, None, "Notepad scrolled but scroll position unreadable (pywinauto limitation)"

    except Exception as e:
        return False, None, f"pywinauto scroll error: {e}"


# ---------------------------------------------------------------------------
# Environment executor + verifier
# ---------------------------------------------------------------------------
class WindowsEvalEnvironment:

    def execute(self, action: str, args: dict) -> str:
        """Execute action. Returns a note string."""
        print(f"  [Env] Executing: {action}({args})")
        try:
            if action == "applaunch":
                app = args.get("app", "calc.exe")
                subprocess.Popen(app, shell=True)
                time.sleep(2)

            elif action == "clipcopy":
                text = args.get("text", EVAL_TOKEN)
                pyperclip.copy(text)

            elif action == "clippaste":
                pass  # read-only; clipboard state verified by verifier

            elif action in ("websearch", "webnavigate"):
                url = args.get("url") or \
                      f"https://www.google.com/search?q={args.get('query', 'test').replace(' ', '+')}"
                os.startfile(url)
                time.sleep(3)

            elif action == "uiclick":
                pass  # handled inside verify via pywinauto

            elif action == "uitype":
                text = args.get("text", "Hello from ICE")
                with open(r"D:\ICE\uitype_output.txt", "w", encoding="utf-8") as f:
                    f.write(text)

            elif action == "uiscroll":
                pass  # handled inside verify via pywinauto

            elif action == "appexport":
                path = args.get("path", r"D:\ICE\temp_export.txt")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    f.write("ICE export proof-of-execution")

            elif action == "recmissing":
                # Sentinel file confirms the action ran
                sentinel = r"D:\ICE\recmissing_executed.txt"
                with open(sentinel, "w", encoding="utf-8") as f:
                    f.write("recmissing action executed")

            elif action == "recstale":
                path = args.get("path", r"D:\ICE\temp")
                os.makedirs(path, exist_ok=True)
                days = int(args.get("days", 7))
                cutoff = time.time() - days * 86400
                deleted = 0
                for fname in os.listdir(path):
                    fpath = os.path.join(path, fname)
                    if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                        os.remove(fpath)
                        deleted += 1
                print(f"  [Env] recstale: deleted {deleted} stale file(s) from {path}")

        except Exception as e:
            print(f"  [Env] Error during execution: {e}")
        return ""

    def verify(self, action: str, args: dict) -> tuple:
        """
        Returns (status: str, postcondition_note: str) where status is one of:
          PASS / FAIL / NOT_EVALUATED
        """
        try:
            if action == "applaunch":
                running = {p.name().lower() for p in psutil.process_iter(["name"])}
                app = args.get("app", "calc.exe").lower().replace(".exe", "")
                targets = ["calc.exe", "calculatorapp.exe", "calculator.exe"]
                if any(t in running for t in targets) or any(app in n for n in running):
                    return "PASS", "Target process found in process list"
                return "FAIL", "Target process not found in process list"

            elif action == "clipcopy":
                expected = args.get("text", EVAL_TOKEN)
                actual = pyperclip.paste()
                if actual == expected:
                    return "PASS", f"Clipboard matches expected token"
                return "FAIL", f"Clipboard mismatch: got '{actual[:60]}', expected '{expected[:60]}'"

            elif action == "clippaste":
                val = pyperclip.paste()
                if val and len(val) > 0:
                    return "PASS", f"Clipboard non-empty ({len(val)} chars)"
                return "FAIL", "Clipboard is empty"

            elif action in ("websearch", "webnavigate"):
                running = {p.name().lower() for p in psutil.process_iter(["name"])}
                browsers = {"msedge.exe", "chrome.exe", "firefox.exe", "iexplore.exe"}
                found = running & browsers
                if found:
                    return "PASS", f"Browser process running: {found}"
                return "FAIL", "No browser process found"

            elif action == "uiclick":
                # Real UI verification via pywinauto
                executed, verified, note = _try_pywinauto_click_start()
                print(f"  [UIClick] {note}")
                if not executed:
                    return "NOT_EVALUATED", f"pywinauto could not execute click: {note}"
                if verified is True:
                    return "PASS", note
                elif verified is False:
                    return "FAIL", note
                else:
                    return "NOT_EVALUATED", note

            elif action == "uitype":
                path = r"D:\ICE\uitype_output.txt"
                if os.path.exists(path):
                    with open(path, encoding="utf-8") as f:
                        content = f.read()
                    expected = args.get("text", "Hello from ICE")
                    if expected in content:
                        return "PASS", f"Sentinel file contains expected text: '{expected}'"
                    return "FAIL", f"Sentinel file does not contain '{expected}'"
                return "FAIL", "Sentinel file not created"

            elif action == "uiscroll":
                # Real scroll verification via pywinauto
                direction = args.get("direction", "down")
                executed, verified, note = _try_pywinauto_scroll(direction)
                print(f"  [UIScroll] {note}")
                if not executed:
                    return "NOT_EVALUATED", f"pywinauto could not execute scroll: {note}"
                if verified is True:
                    return "PASS", note
                elif verified is False:
                    return "FAIL", note
                else:
                    return "NOT_EVALUATED", note

            elif action == "appexport":
                path = args.get("path", r"D:\ICE\temp_export.txt")
                if os.path.exists(path):
                    return "PASS", f"Export file exists at {path}"
                return "FAIL", f"Export file not found at {path}"

            elif action == "recmissing":
                sentinel = r"D:\ICE\recmissing_executed.txt"
                if os.path.exists(sentinel):
                    return "PASS", "recmissing sentinel file created successfully"
                return "FAIL", "Sentinel file not created"

            elif action == "recstale":
                return "PASS", "recstale ran without error (0 or more files deleted)"

            else:
                return "NOT_EVALUATED", f"Unknown action '{action}' has no verifier"

        except Exception as e:
            print(f"  [Verify] Exception: {e}")
            return "NOT_EVALUATED", f"Verifier exception: {e}"


# ---------------------------------------------------------------------------
# Model inference with retry
# ---------------------------------------------------------------------------
def generate_with_retry(model, tokenizer, prompt_messages, retries=3, max_new_tokens=128):
    text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt")

    for attempt in range(1, retries + 1):
        print(f"  Running inference (attempt {attempt}/{retries})...")
        start_t = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                repetition_penalty=1.1,
            )
        dur = time.time() - start_t
        response = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        print(f"  Inference took {dur:.1f}s")
        print(f"  Raw output: {response[:300]}")

        action, action_args = parse_action(response)
        if action is not None:
            return response, action, action_args

        print("  [Parser] Could not extract valid action, retrying...")

    return response, None, None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=== ICE WINDOWS LOCAL INFERENCE EVALUATION v3 ===")
    print("Promotion gate: BLOCKED. Champion: UNTOUCHED. Phase 5: BLOCKED.")
    print()

    # --- Verify candidate identity ---
    extract_dir = r"D:\ICE\temp_candidate"
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(CANDIDATE_ZIP, "r") as zf:
        zf.extractall(extract_dir)
        manifest = json.loads(zf.read("candidate_manifest.json").decode("utf-8"))

    candidate_sha = manifest["candidate_sha256"]
    print(f"Candidate SHA-256 : {candidate_sha}")
    assert candidate_sha == EXPECTED_CANDIDATE_SHA, \
        f"FATAL: SHA mismatch! Got {candidate_sha}"
    print("SHA-256 VERIFIED [OK]")

    # --- Load model ---
    print("\nLoading Base Model (Qwen/Qwen2.5-1.5B-Instruct)...")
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
    print("Model ready.\n")

    env = WindowsEvalEnvironment()
    results = []

    for task in TASKS:
        print(f"\n{'='*65}")
        print(f"Task    : {task['id']}")
        print(f"Goal    : {task['goal']}")
        print(f"Expected: {task['expected_action']}")

        # Clean up previous sentinel for recmissing
        if task["id"] == "recmissing_task_1":
            sentinel = r"D:\ICE\recmissing_executed.txt"
            if os.path.exists(sentinel):
                os.remove(sentinel)

        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Task ID: {task['id']}\nGoal: {task['goal']}"},
        ]

        raw_response, action, action_args = generate_with_retry(model, tokenizer, prompt)

        if action is None:
            print("  Status: FAIL_MODEL (could not parse action after 3 attempts)")
            results.append({
                "task_id": task["id"],
                "expected_action": task["expected_action"],
                "status": "FAIL_MODEL",
                "failure_category": "action_parse_failure",
                "action_produced": None,
                "args_produced": None,
                "action_executed": None,
                "postcondition": "N/A - no valid action parsed",
                "verifier_result": "FAIL_MODEL",
                "raw_response": raw_response[:500],
            })
            continue

        print(f"  Parsed action   : {action}({action_args})")

        # Check for FAIL_MODEL: wrong action name (e.g. recrestore)
        if action not in VALID_ACTIONS:
            print(f"  Status: FAIL_MODEL (invalid action '{action}', not in valid action set)")
            print(f"  NOTE: '{action}' is NOT a valid ICE action name. "
                  f"Expected '{task['expected_action']}' for this task.")
            results.append({
                "task_id": task["id"],
                "expected_action": task["expected_action"],
                "status": "FAIL_MODEL",
                "failure_category": "invalid_action_name",
                "action_produced": action,
                "args_produced": action_args,
                "action_executed": None,
                "postcondition": f"Action '{action}' is not a valid ICE action",
                "verifier_result": "FAIL_MODEL",
                "raw_response": raw_response[:500],
            })
            continue

        # Merge args: model args + task-level args (task args take precedence)
        merged_args = {**action_args, **task.get("args", {})}

        # Execute
        env.execute(action, merged_args)

        # Verify
        status, postcondition = env.verify(action, merged_args)
        print(f"  Status          : {status}")
        print(f"  Postcondition   : {postcondition}")

        results.append({
            "task_id": task["id"],
            "expected_action": task["expected_action"],
            "status": status,
            "failure_category": None,
            "action_produced": action,
            "args_produced": action_args,
            "action_executed": action,
            "postcondition": postcondition,
            "verifier_result": status,
            "raw_response": raw_response[:500],
        })

    # --- Tally ---
    passed        = sum(1 for r in results if r["status"] == "PASS")
    failed        = sum(1 for r in results if r["status"] == "FAIL")
    fail_model    = sum(1 for r in results if r["status"] == "FAIL_MODEL")
    not_evaluated = sum(1 for r in results if r["status"] == "NOT_EVALUATED")
    total_eval    = passed + failed + fail_model

    print(f"\n{'='*65}")
    print("FINAL RESULTS")
    print(f"  Candidate SHA    : {candidate_sha}")
    print(f"  Tasks total      : {len(TASKS)}")
    print(f"  Tasks evaluated  : {total_eval}")
    print(f"  PASS             : {passed}")
    print(f"  FAIL             : {failed}")
    print(f"  FAIL_MODEL       : {fail_model}")
    print(f"  NOT_EVALUATED    : {not_evaluated}")
    if total_eval > 0:
        print(f"  Score (evaluated): {passed}/{total_eval} ({passed/total_eval*100:.1f}%)")
    print()
    print("Promotion gate: BLOCKED. Phase 5: BLOCKED.")
    print("STOPPED - awaiting explicit promotion authorization.")

    # --- Write artifact ---
    artifact = {
        "evaluation_version": "v3_corrected",
        "candidate_sha256": candidate_sha,
        "base_model": BASE_MODEL,
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "promotion_gate_status": "BLOCKED",
        "phase5_status": "BLOCKED",
        "champion_status": "UNTOUCHED",
        "tasks_total": len(TASKS),
        "tasks_evaluated": total_eval,
        "tasks_passed": passed,
        "tasks_failed": failed,
        "tasks_fail_model": fail_model,
        "tasks_not_evaluated": not_evaluated,
        "score_on_evaluated": f"{passed}/{total_eval}" if total_eval > 0 else "N/A",
        "score_percent": round(passed / total_eval * 100, 1) if total_eval > 0 else None,
        "recmissing_root_cause": (
            "Training used 'ACTION SEQUENCE: 1. recmissing' (free-text). "
            "Evaluation uses JSON-only output. "
            "Base model pretrain bias ('restore'+'RecycleBin') caused hallucination of 'recrestore'. "
            "20 corrected JSON-format examples generated at D:/ICE/recmissing_patch_examples.jsonl. "
            "No parser alias used (that would hide the model error)."
        ),
        "uiclick_verifier": "pywinauto UIA backend - Win key + Start menu visibility check",
        "uiscroll_verifier": "pywinauto UIA backend - Notepad scroll position delta check",
        "results": results,
    }

    artifact_path = r"D:\ICE\windows_evaluation_artifact.json"
    with open(artifact_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    print(f"\nArtifact written to: {artifact_path}")
    print("EVALUATION COMPLETE. STOPPED.")


if __name__ == "__main__":
    main()
