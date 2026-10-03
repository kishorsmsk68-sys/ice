"""
recmissing_patch_data.py
========================
Generates corrected `recmissing` training examples in the format expected
by the ICE evaluation system: JSON action output.

ROOT CAUSE ANALYSIS
-------------------
The original Phase 3 training formatter (colab_train.py / formatter.py)
produced assistant messages in "ACTION SEQUENCE:" free-text format:

    ACTION SEQUENCE:
      1. recmissing

The evaluation system prompt introduced JSON-only output:
    {"action": "recmissing", "args": {...}}

This format mismatch, combined with the base model's pretrained association of
"Recycle Bin recovery" with the word "restore", caused the model to emit
"recrestore" instead of the canonical action name "recmissing".

The 40 existing synthetic recmissing examples only reinforced the abstract
action name without a rich goal description binding the action semantics.

FIX
---
This script generates corrected training examples that:
1. Use the JSON output format matching the evaluation system prompt.
2. Provide rich, varied goal descriptions that explicitly connect
   "missing file", "deleted file", "Recycle Bin restore" to the ACTION
   name "recmissing" — not "recrestore", "restore", or "recycle_restore".
3. Preserve the existing action schema (action_type=recmissing, args={...}).
4. Do NOT alias "recrestore" -> "recmissing" in the parser (that would hide
   the model's error).
"""
import json
import os

OUTPUT_PATH = r"D:\ICE\recmissing_patch_examples.jsonl"

# The JSON system prompt that matches the evaluation script exactly
SYSTEM_PROMPT = (
    "You are ICE (Intelligent Control Engine), a Windows desktop automation agent.\n"
    "When given a task, you MUST respond with ONLY a single JSON object -- no explanation, "
    "no markdown, no extra text.\n"
    "The JSON must follow this exact schema:\n"
    "{\"action\": \"<action_name>\", \"args\": {<key-value pairs>}}\n\n"
    "Valid action names: applaunch, clipcopy, clippaste, websearch, webnavigate, "
    "uiclick, uitype, uiscroll, appexport, recmissing, recstale\n\n"
    "Example -- launch Notepad:\n"
    "{\"action\": \"applaunch\", \"args\": {\"app\": \"notepad.exe\"}}"
)

# Diverse (goal, expected_json) pairs for recmissing
# All explicitly teach: "recover/restore a missing/deleted file" -> action=recmissing
RECMISSING_EXAMPLES = [
    (
        "Task: recmissing_task_1\nGoal: Recover a missing file by restoring it from the Recycle Bin.",
        {"action": "recmissing", "args": {"source": "RecycleBin", "method": "restore_latest"}},
    ),
    (
        "Task: recmissing_task_2\nGoal: A file named report.docx has gone missing. Restore it using the recmissing action.",
        {"action": "recmissing", "args": {"filename": "report.docx", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_3\nGoal: The user accidentally deleted notes.txt. Use the recmissing action to restore it.",
        {"action": "recmissing", "args": {"filename": "notes.txt", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_4\nGoal: Recover the most recently deleted file from the Recycle Bin using the recmissing action.",
        {"action": "recmissing", "args": {"source": "RecycleBin", "method": "restore_most_recent"}},
    ),
    (
        "Task: recmissing_task_5\nGoal: A critical spreadsheet is missing from D:\\Work. Restore it via recmissing.",
        {"action": "recmissing", "args": {"path": "D:\\Work", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_6\nGoal: The document budget.xlsx was deleted by mistake. Recover it using the recmissing action.",
        {"action": "recmissing", "args": {"filename": "budget.xlsx", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_7\nGoal: Restore a missing configuration file using the recmissing action.",
        {"action": "recmissing", "args": {"filename": "config.json", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_8\nGoal: ICE detected that data.csv is missing. Execute recmissing to recover it.",
        {"action": "recmissing", "args": {"filename": "data.csv", "method": "restore_from_backup"}},
    ),
    (
        "Task: recmissing_task_9\nGoal: The file project_plan.pptx was unintentionally removed. Use recmissing to restore it.",
        {"action": "recmissing", "args": {"filename": "project_plan.pptx", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_10\nGoal: Recover a missing file. The canonical action for this recovery operation is recmissing.",
        {"action": "recmissing", "args": {"source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_11\nGoal: A file has disappeared from the desktop. Perform a recmissing action to restore it.",
        {"action": "recmissing", "args": {"source": "RecycleBin", "location": "Desktop"}},
    ),
    (
        "Task: recmissing_task_12\nGoal: Restore the deleted file log.txt from the Recycle Bin. Action: recmissing.",
        {"action": "recmissing", "args": {"filename": "log.txt", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_13\nGoal: A missing file needs to be recovered. Do NOT use 'recrestore'. Use the recmissing action.",
        {"action": "recmissing", "args": {"source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_14\nGoal: The ICE action for recovering a deleted or missing file is called recmissing. Execute it now.",
        {"action": "recmissing", "args": {"method": "restore_latest", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_15\nGoal: Recover the missing file archive.zip from the Recycle Bin using the recmissing action.",
        {"action": "recmissing", "args": {"filename": "archive.zip", "source": "RecycleBin"}},
    ),
    # Negative contrast examples: make clear that recrestore is NOT a valid action
    (
        "Task: recmissing_task_16\nGoal: Restore a deleted file. Note: the valid action name is recmissing, not recrestore.",
        {"action": "recmissing", "args": {"source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_17\nGoal: Recover a missing presentation.pptx. Use action recmissing (NOT recrestore or restore).",
        {"action": "recmissing", "args": {"filename": "presentation.pptx", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_18\nGoal: A file went missing. The correct ICE recovery action is recmissing. Execute it.",
        {"action": "recmissing", "args": {"source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_19\nGoal: Restore the deleted image.png from the Recycle Bin. Action name: recmissing.",
        {"action": "recmissing", "args": {"filename": "image.png", "source": "RecycleBin"}},
    ),
    (
        "Task: recmissing_task_20\nGoal: Execute the recmissing action to recover the most recently deleted document.",
        {"action": "recmissing", "args": {"method": "restore_most_recent", "source": "RecycleBin"}},
    ),
]

def build_example(user_content: str, expected_json: dict) -> dict:
    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": json.dumps(expected_json)},
        ]
    }

def main():
    examples = [build_example(u, a) for u, a in RECMISSING_EXAMPLES]

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Written {len(examples)} corrected recmissing examples to:")
    print(f"  {OUTPUT_PATH}")
    print()
    print("ROOT CAUSE SUMMARY:")
    print("  Training format: 'ACTION SEQUENCE: 1. recmissing' (free-text)")
    print("  Eval format:     '{\"action\": \"recmissing\", ...}' (JSON)")
    print("  Base model bias: 'restore' + 'Recycle Bin' -> hallucinated 'recrestore'")
    print("  Fix: 20 JSON-format examples explicitly bind the semantics to 'recmissing'")
    print("  NOT fixed via parser alias (that would hide the model error).")

if __name__ == "__main__":
    main()
