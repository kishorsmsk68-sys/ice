---
name: multi-app-windows
description: Open, close, minimize, or launch multiple apps and browser tabs in sequence (YouTube, Gemini, ChatGPT, Calculator, Notepad, Chrome, Edge, Spotify).
---

# Multi-App Windows Skill
1. Split multi-item commands using `ice_core.split_multi_command`.
2. Execute every sub-command sequentially — never stop after the first app or tab.
3. Prefer direct OS / browser URL launch over slow vision clicking.
