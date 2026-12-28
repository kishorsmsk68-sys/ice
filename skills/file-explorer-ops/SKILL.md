---
name: file-explorer-ops
description: List, search, create, rename, move, or safely delete files and folders on Windows without slow GUI Explorer clicking.
---

# File Explorer Operations Skill
1. Use native Rust `ice_core.fs_*` helpers (`fs_list_dir`, `fs_find_files`, `fs_create_dir`, `fs_create_file`, `fs_rename_or_move`, `fs_safe_delete`).
2. Never delete protected system paths (`C:\Windows`, `C:\Program Files`, drive roots).
3. Require explicit user confirmation (`confirm_delete=True`) before deleting any file or folder (Freefall/Skydive guardrail).
