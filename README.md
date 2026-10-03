# 🧊 Ice AI — Multi-Device Agentic Assistant

An autonomous, vision-based desktop assistant built on a **Perceive → Think → Act** loop.
Controls any Windows UI by seeing the screen, understanding voice commands, and executing OS events.

---

## Architecture

```
Voice Input (faster-whisper)
        │
        ▼
  Screen Capture (mss)
        │
        ▼
  Groq/OpenRouter Vision API  ← action history context
        │
        ▼
  Action Executor (PyAutoGUI)
        │
        ▼
  Visual Feedback (post-action screenshot)
        │
        ▼
  Voice Output (Piper TTS)
```

## Project Structure

```
ice/
├── ice/
│   ├── __init__.py
│   ├── config.py          # typed config loader (.env)
│   ├── capture.py         # mss screen capture → PIL Image
│   ├── listen.py          # faster-whisper + VAD → transcript
│   ├── speak.py           # Piper TTS output
│   ├── reason.py          # Llama-3.2-Vision → structured action dict
│   ├── act.py             # PyAutoGUI OS event executor
│   ├── state_machine.py   # IDLE/PLANNING/EXECUTING/CONFIRMING/ERROR
│   ├── task_runner.py     # FIFO queue + LIFO interrupt stack
│   ├── history.py         # bounded action history log
│   └── agent.py           # main Perceive→Think→Act loop
├── models/                # Piper .onnx model files (download separately)
├── logs/                  # auto-created at runtime
├── .env.example
├── .gitignore
└── pyproject.toml
```

## Setup

### 1. Clone & install
```powershell
git clone <repo-url>
cd ice
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Configure
```powershell
copy .env.example .env
# Edit .env — add your GROQ_API_KEY and OPENROUTER_API_KEY
```

### 3. Dependencies & Models
**Tesseract OCR:**
- Download and install [Tesseract for Windows](https://github.com/UB-Mannheim/tesseract/wiki).
- Ensure `C:\Program Files\Tesseract-OCR` is added to your system PATH.

**Piper TTS Model:**
```powershell
mkdir models
# Download from https://github.com/rhasspy/piper/releases
# Place en_US-lessac-medium.onnx and .onnx.json in models/
```

**Playwright Browsers:**
```powershell
playwright install
```

**Managed browser selection:**
ICE opens an installed browser channel, never the bundled test Chromium. Chrome is the default; set Edge explicitly before starting ICE:
```powershell
$env:ICE_BROWSER_CHANNEL = "msedge"   # or "chrome"
```
You can also say `open Chrome` or `open Edge`; the selected installed browser is then used for search and navigation.
Browser actions are serialized on a dedicated worker thread so the synchronous Playwright API remains compatible with ICE's asyncio voice workers.

### 4. Run
```powershell
ice              # normal mode
ice --debug      # verbose logging
```

## Controls

| Action | How |
|---|---|
| Speak a command | Just talk — VAD detects utterance end automatically |
| Abort current task | `Ctrl+Shift+Q` |
| Emergency stop | Move mouse to top-left corner (PyAutoGUI failsafe) |

## Phases

| Phase | Status | Description |
|---|---|---|
| 1 — Core Loop | ✅ Done | Voice → Screen → Llama-3.2-Vision → Action → TTS |
| 2 — Task Chaining | ✅ Done | StateMachine, FIFO/LIFO queues, history, safety gate |
| 3 — OmniParser | 🔄 In Progress | YOLO11 active + OpenCV refinement; Florence-2 pending |
| 4 — Multi-Device | 🔲 Planned | mDNS discovery + WebSocket relay |
| 5 — Persistence | 🔲 Planned | SQLite memory + FAISS recall + safety firewall |
| 6 — Safety Gate | ✅ Done | Context-aware risky action gating + UIA integration |
