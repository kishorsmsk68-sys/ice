"""
ice/ui_server.py
────────────────
Production-grade web dashboard for Ice AI.

Serves a chat-centric HTML UI over HTTP. Uses Server-Sent Events (SSE)
for real-time streaming of agent events to the browser.

Features:
  - Chat-style conversation log (user messages + AI responses)
  - Agent state indicator (IDLE / PLANNING / EXECUTING / ERROR)
  - Real-time SSE streaming of all events
  - POST /command endpoint for text input from chat form / floating widget
  - POST /vision endpoint for webcam frame face recognition
  - Live camera feed panel with face recognition overlay
  - CORS-compatible for local development
"""

from __future__ import annotations

import hmac
import json
import queue
import secrets
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from loguru import logger


# ── In-memory event store ─────────────────────────────────────────────────────
_event_log: list[dict] = []
_clients: list[queue.Queue] = []
_log_lock = threading.Lock()


class InterventionCommandQueue(queue.Queue[str]):
    """Command queue with an immediate, out-of-band stop hook."""

    def __init__(self) -> None:
        super().__init__()
        self._intervention_handler: Callable[[str], bool] | None = None

    def set_intervention_handler(self, handler: Callable[[str], bool] | None) -> None:
        self._intervention_handler = handler

    def put(self, item, block=True, timeout=None):
        handler = self._intervention_handler
        if handler is not None:
            try:
                if handler(str(item)):
                    return
            except Exception as exc:
                logger.debug(f"[UI] Intervention handler failed: {exc}")
        return super().put(item, block, timeout)

# ── HTML Dashboard ────────────────────────────────────────────────────────────
_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>🧊 Ice AI</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<!-- MediaPipe Hands -->
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/camera_utils/camera_utils.js" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/control_utils/control_utils.js" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/drawing_utils/drawing_utils.js" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js" crossorigin="anonymous"></script>
<style>
  :root {
    --bg: #050914; --bg2: #0a1221; --bg3: #101c30;
    --border: #1c3552; --accent: #63e6ff; --accent2: #9b7bff;
    --green: #48e0ae; --yellow: #ffd166; --red: #ff6b8a;
    --text: #edf6ff; --muted: #7890ad;
    --user-bubble: linear-gradient(135deg, #143b5a, #182950);
    --ai-bubble: rgba(12, 28, 48, .86);
    --glow: 0 0 55px rgba(99,230,255,.12);
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; font-family: 'Inter', sans-serif; background: var(--bg); color: var(--text); overflow: hidden; }

  /* animated bg grid */
  body::before {
    content: ''; position: fixed; inset: 0; z-index: 0;
    background-image: radial-gradient(circle at 12% 8%, rgba(99,230,255,.14), transparent 25%),
      radial-gradient(circle at 88% 18%, rgba(155,123,255,.12), transparent 24%),
      linear-gradient(rgba(99,230,255,.025) 1px, transparent 1px),
      linear-gradient(90deg, rgba(99,230,255,.025) 1px, transparent 1px);
    background-size: auto, auto, 48px 48px, 48px 48px;
    animation: gridScroll 30s linear infinite;
  }
  @keyframes gridScroll { to { background-position: 50px 50px; } }

  /* ── Layout ── */
  #root { position: relative; z-index: 1; display: flex; height: 100vh; max-width: 1400px; margin: 0 auto; }

  /* ── Sidebar (camera + user identity) ── */
  #sidebar {
    width: 300px; min-width: 300px; display: flex; flex-direction: column; gap: 16px;
    padding: 20px 16px; border-right: 1px solid rgba(99,230,255,.1);
    background: rgba(5,9,20,.72); backdrop-filter: blur(24px);
    overflow-y: auto; flex-shrink: 0;
  }
  #sidebar::-webkit-scrollbar { width: 4px; }
  #sidebar::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

  .sidebar-title {
    font-size: 0.65rem; text-transform: uppercase; letter-spacing: .1em;
    color: var(--muted); margin-bottom: 4px; font-weight: 600;
  }

  /* ── Camera panel ── */
  #cameraPanel {
    border-radius: 16px; overflow: hidden; border: 1px solid var(--border);
    background: rgba(10,18,33,.9); position: relative; aspect-ratio: 4/3;
    box-shadow: 0 8px 32px rgba(0,0,0,.35);
  }
  #camVideo {
    width: 100%; height: 100%; object-fit: cover; display: block;
    border-radius: 16px; transform: scaleX(-1); /* mirror effect */
  }
  #camCanvas { display: none; }
  #camOverlay {
    position: absolute; inset: 0; display: flex; align-items: flex-end;
    padding: 12px; pointer-events: none;
  }
  #faceBadge {
    display: flex; align-items: center; gap: 8px;
    background: rgba(5,9,20,.82); backdrop-filter: blur(12px);
    border: 1px solid var(--border); border-radius: 12px;
    padding: 8px 12px; font-size: 0.8rem; transition: all 0.4s;
    opacity: 0; transform: translateY(6px);
  }
  #faceBadge.visible { opacity: 1; transform: translateY(0); }
  #faceBadge.recognized { border-color: rgba(72,224,174,.55); }
  #faceBadge.unknown    { border-color: rgba(255,107,138,.35); }
  .face-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  #faceBadge.recognized .face-dot { background: var(--green); animation: pulse 1.5s infinite; }
  #faceBadge.unknown    .face-dot { background: var(--red); }
  #faceLabel { color: var(--text); font-weight: 600; }
  #faceConf  { color: var(--muted); font-size: 0.7rem; }

  #camOffPlaceholder {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 8px;
    background: rgba(8,14,26,.9); border-radius: 16px;
  }
  #camOffPlaceholder .cam-icon { font-size: 2.5rem; opacity: 0.4; }
  #camOffPlaceholder p { font-size: 0.75rem; color: var(--muted); text-align: center; padding: 0 12px; }

  /* ── Camera toggle button ── */
  #camToggleBtn {
    width: 100%; padding: 10px; border-radius: 12px; border: 1px solid var(--border);
    background: rgba(16,28,48,.8); color: var(--text); cursor: pointer;
    font-family: 'Inter', sans-serif; font-size: 0.82rem; font-weight: 600;
    transition: all 0.2s; display: flex; align-items: center; justify-content: center; gap: 8px;
  }
  #camToggleBtn:hover { background: rgba(99,230,255,.1); border-color: rgba(99,230,255,.4); }
  #camToggleBtn.active { background: rgba(72,224,174,.1); border-color: rgba(72,224,174,.5); color: var(--green); }

  /* ── Identity card ── */
  #identityCard {
    border-radius: 14px; border: 1px solid var(--border);
    background: rgba(10,18,33,.7); padding: 16px; display: flex; flex-direction: column; gap: 10px;
  }
  .id-avatar {
    width: 52px; height: 52px; border-radius: 50%;
    background: linear-gradient(135deg, var(--accent2), #0a3d5c);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; border: 2px solid rgba(99,230,255,.3);
    box-shadow: 0 0 20px rgba(99,230,255,.15);
    transition: all 0.5s;
  }
  .id-avatar.recognized { border-color: rgba(72,224,174,.6); box-shadow: 0 0 24px rgba(72,224,174,.25); }
  #idName { font-size: 1rem; font-weight: 700; color: var(--text); }
  #idStatus { font-size: 0.72rem; color: var(--muted); }
  #idTime   { font-size: 0.68rem; color: var(--muted); margin-top: 2px; }

  .stat-row { display: flex; justify-content: space-between; align-items: center; }
  .stat-box {
    flex: 1; text-align: center; padding: 8px 4px;
    border-radius: 10px; background: rgba(16,28,48,.6); border: 1px solid var(--border);
    font-size: 0.68rem; color: var(--muted);
  }
  .stat-box:not(:last-child) { margin-right: 6px; }
  .stat-val { font-size: 0.95rem; font-weight: 700; color: var(--text); display: block; margin-bottom: 2px; }

  /* ── Main panel ── */
  #app {
    flex: 1; display: flex; flex-direction: column;
    border-left: 1px solid rgba(99,230,255,.08); border-right: 1px solid rgba(99,230,255,.08);
    background: rgba(5,9,20,.52); overflow: hidden;
  }

  /* ── Header ── */
  header {
    display: flex; align-items: center; gap: 14px;
    padding: 20px 28px; border-bottom: 1px solid var(--border);
    background: rgba(7,13,23,0.78); backdrop-filter: blur(24px);
    flex-shrink: 0;
  }
  .logo { width: 42px; height: 42px; border-radius: 14px; display: grid; place-items: center; background: radial-gradient(circle at 35% 30%, #c8f7ff, var(--accent) 25%, #2876b8 58%, #171e50); box-shadow: 0 0 28px rgba(99,230,255,.35); position: relative; }
  .logo::after { content: ''; width: 10px; height: 10px; border: 2px solid white; border-radius: 50%; opacity: .9; }
  .header-text h1 { font-size: 1.18rem; font-weight: 750; letter-spacing: -.02em; background: linear-gradient(90deg, var(--accent), var(--accent2)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .header-text p  { font-size: 0.71rem; color: var(--muted); margin-top: 3px; letter-spacing: .04em; text-transform: uppercase; }

  #greeter {
    margin-left: auto; font-size: 0.82rem; color: var(--accent);
    font-weight: 600; opacity: 0; transition: opacity 0.6s;
    display: flex; align-items: center; gap: 8px;
  }
  #greeter.show { opacity: 1; }
  #greeter .wave { display: inline-block; animation: waveAnim 1.5s ease-in-out 3; }
  @keyframes waveAnim { 0%,100%{transform:rotate(0deg)} 25%{transform:rotate(20deg)} 75%{transform:rotate(-10deg)} }

  .state-pill {
    display: flex; align-items: center; gap: 8px;
    padding: 8px 14px; border-radius: 20px; font-size: 0.7rem; font-weight: 700; letter-spacing: .08em;
    border: 1px solid var(--border); background: rgba(16,28,48,.8);
    transition: all 0.4s;
  }
  .state-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); transition: background 0.4s; }
  .state-pill.IDLE     { border-color: rgba(100,116,128,0.4); }
  .state-pill.PLANNING { border-color: rgba(0,212,255,0.4); }
  .state-pill.PLANNING .state-dot { background: var(--accent); animation: pulse 1s infinite; }
  .state-pill.EXECUTING { border-color: rgba(0,229,160,0.4); }
  .state-pill.EXECUTING .state-dot { background: var(--green); animation: pulse 0.7s infinite; }
  .state-pill.ERROR    { border-color: rgba(255,71,87,0.4); }
  .state-pill.ERROR .state-dot { background: var(--red); }
  @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.5;transform:scale(1.4)} }

  /* ── Chat area ── */
  #chat {
    flex: 1; overflow-y: auto; padding: 30px 34px;
    display: flex; flex-direction: column; gap: 14px;
    scroll-behavior: smooth;
  }
  #chat::-webkit-scrollbar { width: 6px; }
  #chat::-webkit-scrollbar-track { background: transparent; }
  #chat::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

  /* ── Message bubbles ── */
  .msg { display: flex; gap: 10px; align-items: flex-start; animation: fadeUp 0.25s ease; }
  @keyframes fadeUp { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
  .msg.user { flex-direction: row-reverse; }

  .avatar {
    width: 32px; height: 32px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.9rem; flex-shrink: 0; font-weight: 600;
    border: 1px solid var(--border);
  }
  .avatar.user-av { background: linear-gradient(135deg, var(--accent2), #4c1d95); }
  .avatar.ai-av   { background: linear-gradient(135deg, #0a3d5c, #0a1f3c); color: var(--accent); }

  .bubble {
    max-width: 75%; padding: 13px 16px; border-radius: 18px;
    font-size: 0.88rem; line-height: 1.6;
    border: 1px solid var(--border);
  }
  .msg.user  .bubble { background: var(--user-bubble); border-color: rgba(99,230,255,0.25); border-bottom-right-radius: 5px; box-shadow: 0 8px 26px rgba(0,0,0,.14); }
  .msg.ai    .bubble { background: var(--ai-bubble); border-bottom-left-radius: 5px; box-shadow: 0 8px 26px rgba(0,0,0,.12); }
  .msg.sys   .bubble { background: transparent; border-color: transparent; color: var(--muted); font-size: 0.78rem; font-style: italic; }
  .msg.error .bubble { background: rgba(255,71,87,0.08); border-color: rgba(255,71,87,0.3); color: var(--red); }
  .msg.done  .bubble { background: rgba(0,229,160,0.08); border-color: rgba(0,229,160,0.3); color: var(--green); }
  .msg.greet .bubble { background: linear-gradient(135deg,rgba(72,224,174,.08),rgba(99,230,255,.06)); border-color: rgba(72,224,174,.35); }

  .bubble .label { font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-bottom: 4px; }
  .bubble .action-tag {
    display: inline-block; background: rgba(0,212,255,0.1); border: 1px solid rgba(0,212,255,0.25);
    border-radius: 6px; padding: 2px 8px; font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem; color: var(--accent); margin: 2px;
  }
  .bubble .params-row { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--muted); margin-top: 4px; }

  /* ── Typing indicator ── */
  #typingIndicator { display: none; align-items: center; gap: 10px; padding: 0 20px 8px; }
  #typingIndicator.show { display: flex; }
  .typing-dots { display: flex; gap: 4px; }
  .typing-dots span { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); animation: typingBounce 1.2s infinite; }
  .typing-dots span:nth-child(2) { animation-delay: 0.2s; }
  .typing-dots span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes typingBounce { 0%,80%,100%{transform:scale(0.6);opacity:0.4} 40%{transform:scale(1);opacity:1} }
  .typing-text { font-size: 0.75rem; color: var(--muted); }

  /* ── Input bar ── */
  #inputBar {
    padding: 18px 28px 22px; border-top: 1px solid var(--border);
    background: rgba(7,13,23,0.78); backdrop-filter: blur(24px);
    flex-shrink: 0;
  }
  .input-row { display: flex; gap: 10px; align-items: center; background: rgba(16,28,48,.8); border: 1px solid var(--border); border-radius: 17px; padding: 5px; box-shadow: var(--glow); }
  #cmdInput {
    flex: 1; background: transparent; border: 0;
    border-radius: 12px; padding: 13px 15px;
    color: var(--text); font-size: 0.92rem; font-family: 'Inter', sans-serif;
    outline: none;
  }
  #cmdInput::placeholder { color: var(--muted); }
  #sendBtn {
    min-width: 82px; height: 42px; border-radius: 13px; border: none; cursor: pointer;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: #07111f; display: flex; align-items: center; justify-content: center;
    font-size: 0.78rem; font-weight: 800; letter-spacing: .08em;
    transition: opacity 0.2s, transform 0.1s; flex-shrink: 0;
  }
  #sendBtn:hover { opacity: 0.9; }
  #sendBtn:active { transform: scale(0.95); }
  #sendBtn:disabled { opacity: 0.4; cursor: not-allowed; }
  #voiceBtn { width: 42px; height: 42px; border-radius: 13px; border: 1px solid var(--border); background: rgba(22,42,68,.8); color: var(--accent); cursor: pointer; font-size: .75rem; font-weight: 800; transition: .2s; }
  #voiceBtn:hover, #voiceBtn.active { background: rgba(99,230,255,.16); border-color: var(--accent); box-shadow: 0 0 22px rgba(99,230,255,.2); }
  #voiceBtn.active { animation: pulse 1.1s infinite; }
  .input-hint { font-size: 0.69rem; color: var(--muted); margin-top: 9px; text-align: center; letter-spacing: .02em; }
  .quick-actions { display: flex; gap: 8px; justify-content: center; margin-top: 10px; flex-wrap: wrap; }
  .quick-chip { border: 1px solid var(--border); background: rgba(16,28,48,.55); color: var(--muted); border-radius: 999px; padding: 5px 10px; font-size: .68rem; cursor: pointer; transition: .2s; font-family: 'Inter',sans-serif; }
  .quick-chip:hover { color: var(--accent); border-color: rgba(99,230,255,.45); transform: translateY(-1px); }

  /* ── Connection dot ── */
  #connBar {
    position: fixed; bottom: 80px; right: 20px; z-index: 100;
    display: flex; align-items: center; gap: 7px;
    background: rgba(10,18,33,.88); border: 1px solid var(--border); box-shadow: 0 10px 30px rgba(0,0,0,.25);
    border-radius: 20px; padding: 6px 12px; font-size: 0.72rem;
  }
  .cdot { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); }
  .cdot.connected    { background: var(--green); animation: pulse 2s infinite; }
  .cdot.disconnected { background: var(--red); }

  /* ── Scan animation on face recognition ── */
  @keyframes scanLine {
    0%   { top: 0%; opacity: 1; }
    100% { top: 100%; opacity: 0; }
  }
  .scan-line {
    position: absolute; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    animation: scanLine 1.8s ease-in-out infinite;
    pointer-events: none; z-index: 2;
  }
  #cameraPanel:not(.scanning) .scan-line { display: none; }
  #cameraPanel.scanning { border-color: rgba(99,230,255,.5); box-shadow: 0 0 24px rgba(99,230,255,.18); }
</style>
</head>
<body>
<div id="root">

  <!-- ── Sidebar ── -->
  <aside id="sidebar">
    <div>
      <div class="sidebar-title">Live Camera</div>
      <div id="cameraPanel">
        <video id="camVideo" autoplay muted playsinline></video>
        <canvas id="camCanvas"></canvas>
        <div id="camOffPlaceholder">
          <div class="cam-icon">📷</div>
          <p>Camera is off. Click "Enable Camera" to start face recognition.</p>
        </div>
        <div id="camOverlay">
          <div id="faceBadge">
            <div class="face-dot"></div>
            <span id="faceLabel">Scanning…</span>
            <span id="faceConf"></span>
          </div>
        </div>
      </div>
    </div>

    <button id="camToggleBtn" type="button">📷 Enable Camera</button>
    <button id="gestureToggleBtn" type="button" style="display:none; margin-top:-8px; border: 1px solid var(--border); background: rgba(16,28,48,.8); color: var(--accent); padding: 10px; border-radius: 12px; cursor: pointer; font-weight:600; transition:.2s;">🖐 Enable Gestures</button>

    <div id="gestureSettings" style="display:none; padding:12px; background:rgba(10,18,33,.9); border:1px solid var(--border); border-radius:12px; font-size:0.75rem;">
      <div style="margin-bottom:8px; font-weight:600; color:var(--text);">Gesture Settings</div>
      <label style="display:flex; justify-content:space-between; margin-bottom:6px; color:var(--muted);">
        Sensitivity: <input type="range" id="gestSens" min="1" max="3" step="0.1" value="1.5" style="width:100px;">
      </label>
      <label style="display:flex; justify-content:space-between; margin-bottom:6px; color:var(--muted);">
        Smoothing: <input type="range" id="gestSmooth" min="0.1" max="0.9" step="0.1" value="0.5" style="width:100px;">
      </label>
      <label style="display:flex; justify-content:space-between; color:var(--muted);">
        Active Area: <input type="range" id="gestArea" min="0.3" max="1.0" step="0.1" value="0.6" style="width:100px;">
      </label>
      <div style="margin-top:9px; color:var(--muted); line-height:1.35;">Open palm + move: orbit a 3D viewport. Two raised fingers: scroll. Pinch: click or drag.</div>
    </div>

    <div id="identityCard">
      <div style="display:flex;align-items:center;gap:12px;">
        <div class="id-avatar" id="idAvatar">👤</div>
        <div>
          <div id="idName">Not identified</div>
          <div id="idStatus">Camera offline</div>
        </div>
      </div>
      <div class="stat-row">
        <div class="stat-box"><span class="stat-val" id="statConf">—</span>Confidence</div>
        <div class="stat-box"><span class="stat-val" id="statFrames">0</span>Frames</div>
        <div class="stat-box"><span class="stat-val" id="statGreets">0</span>Greetings</div>
      </div>
      <div id="idTime"></div>
    </div>
  </aside>

  <!-- ── Main App ── -->
  <div id="app">
    <header>
      <div class="logo"></div>
      <div class="header-text">
        <h1>Ice AI</h1>
        <p>Autonomous desktop intelligence</p>
      </div>
      <div id="greeter"><span class="wave">👋</span><span id="greeterText"></span></div>
      <div class="state-pill IDLE" id="statePill">
        <div class="state-dot" id="stateDot"></div>
        <span id="stateLabel">IDLE</span>
      </div>
    </header>

    <div id="chat">
      <div class="msg sys">
        <div class="bubble">🧊 Ice AI connected. Enable camera to activate face recognition.</div>
      </div>
    </div>

    <div id="typingIndicator">
      <div class="typing-dots"><span></span><span></span><span></span></div>
      <div class="typing-text">Ice AI is working…</div>
    </div>

    <div id="inputBar">
      <form id="cmdForm" class="input-row">
        <button id="voiceBtn" type="button" title="Use browser microphone">MIC</button>
        <input id="cmdInput" type="text" placeholder="Tell Ice AI what to do…" autocomplete="off" autofocus/>
        <button id="sendBtn" type="submit">➤ SEND</button>
      </form>
      <div class="quick-actions">
        <button class="quick-chip" type="button" data-command="Open Chrome">Open Chrome</button>
        <button class="quick-chip" type="button" data-command="Show my calendar">My calendar</button>
        <button class="quick-chip" type="button" data-command="Find my latest email">Latest email</button>
        <button class="quick-chip" type="button" data-command="Who am I?">Who am I?</button>
      </div>
      <div class="input-hint">Press Enter to send  ·  Dashboard at localhost:7860</div>
    </div>
  </div>
</div>

<div id="connBar">
  <div class="cdot disconnected" id="connDot"></div>
  <span id="connLabel">Connecting…</span>
</div>

<script>
// ── DOM refs ──────────────────────────────────────────────────────────────────
const chat       = document.getElementById('chat');
const input      = document.getElementById('cmdInput');
const form       = document.getElementById('cmdForm');
const sendBtn    = document.getElementById('sendBtn');
const voiceBtn   = document.getElementById('voiceBtn');
const typingEl   = document.getElementById('typingIndicator');
const statePill  = document.getElementById('statePill');
const stateLabel = document.getElementById('stateLabel');
const connDot    = document.getElementById('connDot');
const connLabel  = document.getElementById('connLabel');
const greeter    = document.getElementById('greeter');
const greeterText= document.getElementById('greeterText');

// Camera refs
const camVideo   = document.getElementById('camVideo');
const camCanvas  = document.getElementById('camCanvas');
const camPanel   = document.getElementById('cameraPanel');
const camOff     = document.getElementById('camOffPlaceholder');
const camBtn     = document.getElementById('camToggleBtn');
const faceBadge  = document.getElementById('faceBadge');
const faceLabel  = document.getElementById('faceLabel');
const faceConf   = document.getElementById('faceConf');
const idAvatar   = document.getElementById('idAvatar');
const idName     = document.getElementById('idName');
const idStatus   = document.getElementById('idStatus');
const idTime     = document.getElementById('idTime');
const statConf   = document.getElementById('statConf');
const statFrames = document.getElementById('statFrames');
const statGreets = document.getElementById('statGreets');

// ── State ─────────────────────────────────────────────────────────────────────
let es = null;
let cameraOn = false;
let stream = null;
let captureInterval = null;
let frameCount = 0;
let greetCount = 0;
let lastGreetedUser = null;
let currentUser = null;
let greetTimeout = null;

// ── Helpers ───────────────────────────────────────────────────────────────────
function esc(s) {
  return String(s)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function scrollBottom() {
  chat.scrollTo({ top: chat.scrollHeight, behavior: 'smooth' });
}

function addMsg(cls, content, label='') {
  const div = document.createElement('div');
  div.className = `msg ${cls}`;
  let avatarHtml = '';
  if (cls === 'user') avatarHtml = `<div class="avatar user-av">You</div>`;
  else if (cls === 'ai' || cls === 'greet') avatarHtml = `<div class="avatar ai-av">❄</div>`;
  div.innerHTML = `${avatarHtml}<div class="bubble">${label ? `<div class="label">${esc(label)}</div>` : ''}${content}</div>`;
  chat.appendChild(div);
  scrollBottom();
  return div;
}

function setTyping(show) {
  typingEl.classList.toggle('show', show);
  if (show) scrollBottom();
}

function setState(state) {
  statePill.className = `state-pill ${state}`;
  stateLabel.textContent = state;
  if (state === 'IDLE') setTyping(false);
  else if (state === 'PLANNING' || state === 'EXECUTING') setTyping(true);
}

function capitalise(s) {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

function now() {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

// ── Greeter ───────────────────────────────────────────────────────────────────
function greetUser(name) {
  if (name === lastGreetedUser) return;   // already greeted this session
  lastGreetedUser = name;
  greetCount++;
  statGreets.textContent = greetCount;

  const displayName = capitalise(name);
  const hour = new Date().getHours();
  let timeOfDay = hour < 12 ? 'Good morning' : hour < 17 ? 'Good afternoon' : 'Good evening';
  const msg = `${timeOfDay}, ${displayName}! 👋 Great to see you! I'm Ice AI and I'm ready to help you.`;

  // Show greeting in header
  greeterText.textContent = `Welcome back, ${displayName}!`;
  greeter.classList.add('show');
  if (greetTimeout) clearTimeout(greetTimeout);
  greetTimeout = setTimeout(() => greeter.classList.remove('show'), 8000);

  // Show greeting in chat
  addMsg('greet', esc(msg), '👁 Face Recognition');

  // Also send greeting to agent so it can speak it aloud
  fetch('/command', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Ice-Token': ICE_TOKEN },
    body: JSON.stringify({ text: `[FACE_RECOGNIZED] User identified as ${displayName}. Please greet them warmly by name.` }),
  }).catch(() => {});
}

// ── Gesture logic (MediaPipe) ────────────────────────────────────────────────
let handsModel = null;
let gesturesEnabled = false;
let lastGestureTime = 0;
const gestureToggleBtn = document.getElementById('gestureToggleBtn');
const gestureSettings = document.getElementById('gestureSettings');
const gestSens = document.getElementById('gestSens');
const gestSmooth = document.getElementById('gestSmooth');
const gestArea = document.getElementById('gestArea');

gestureToggleBtn.addEventListener('click', () => {
  if (!gesturesEnabled) {
    enableGestures();
  } else {
    disableGestures();
  }
});

function enableGestures() {
  if (!cameraOn) return;
  gesturesEnabled = true;
  gestureToggleBtn.textContent = '⏹ Disable Gestures';
  gestureToggleBtn.style.background = 'rgba(99,230,255,.16)';
  gestureSettings.style.display = 'block';
  
  if (!handsModel) {
    idStatus.textContent = 'Loading gesture AI...';
    handsModel = new Hands({locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`});
    handsModel.setOptions({
      maxNumHands: 2,
      modelComplexity: 1,
      minDetectionConfidence: 0.7,
      minTrackingConfidence: 0.7
    });
    handsModel.onResults(onHandsResults);
  }
  processGestureFrame();
}

function disableGestures() {
  gesturesEnabled = false;
  gestureToggleBtn.textContent = '🖐 Enable Gestures';
  gestureToggleBtn.style.background = 'rgba(16,28,48,.8)';
  gestureSettings.style.display = 'none';
  if (cameraOn) idStatus.textContent = 'Camera active — scanning…';
}

async function processGestureFrame() {
  if (!gesturesEnabled || !cameraOn || !camVideo.videoWidth) return;
  try {
    await handsModel.send({image: camVideo});
  } catch (err) {
    console.warn("MediaPipe error:", err);
  }
  // requestAnimationFrame to keep processing as fast as the browser allows
  requestAnimationFrame(processGestureFrame);
}

function onHandsResults(results) {
  if (!gesturesEnabled) return;
  
  // Throttle API requests to ~20 FPS (every 50ms)
  const now = performance.now();
  if (now - lastGestureTime < 50) return;
  lastGestureTime = now;

  const payload = {
    hands: [],
    settings: {
      sensitivity: parseFloat(gestSens.value),
      smoothing: parseFloat(gestSmooth.value),
      activeArea: parseFloat(gestArea.value)
    }
  };

  if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
    for (let i = 0; i < results.multiHandLandmarks.length; i++) {
      const landmarks = results.multiHandLandmarks[i];
      // Handedness: results.multiHandedness[i].label (Left or Right)
      const isRight = results.multiHandedness[i].label === "Right";
      // MediaPipe landmarks are normalized [0.0, 1.0].
      // Video is mirrored on screen via CSS, but MediaPipe sees raw unmirrored coordinates.
      // So x=0 is the left side of the raw image (which is the right side of the user).
      
      const thumbTip = landmarks[4];
      const indexTip = landmarks[8];
      
      // Calculate distance between thumb and index tip (Euclidean)
      const dx = thumbTip.x - indexTip.x;
      const dy = thumbTip.y - indexTip.y;
      const dist = Math.sqrt(dx*dx + dy*dy);
      const isPinching = dist < 0.05; // Pinch threshold
      const indexUp = landmarks[8].y < landmarks[6].y;
      const middleUp = landmarks[12].y < landmarks[10].y;
      const ringUp = landmarks[16].y < landmarks[14].y;
      const pinkyUp = landmarks[20].y < landmarks[18].y;
      const ringDown = landmarks[16].y > landmarks[14].y;
      const pinkyDown = landmarks[20].y > landmarks[18].y;
      const isOrbit = indexUp && middleUp && ringUp && pinkyUp && dist >= 0.05;
      const isScroll = indexUp && middleUp && ringDown && pinkyDown && dist >= 0.05;

      payload.hands.push({
        isRight: isRight,
        x: indexTip.x, 
        y: indexTip.y, 
        isPinching: isPinching,
        pinchDist: dist,
        gesture: isOrbit ? 'orbit' : (isScroll ? 'scroll' : 'pointer'),
        scrollY: (landmarks[8].y + landmarks[12].y) / 2
      });
    }

    fetch('/gesture', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Ice-Token': ICE_TOKEN },
      body: JSON.stringify(payload),
    }).catch(()=>{});
  }
}

// ── Camera logic ──────────────────────────────────────────────────────────────
async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
    });
    camVideo.srcObject = stream;
    camOff.style.display = 'none';
    camVideo.style.display = 'block';
    cameraOn = true;
    camBtn.classList.add('active');
    camBtn.textContent = '⏹ Disable Camera';
    idStatus.textContent = 'Camera active — scanning…';
    gestureToggleBtn.style.display = 'block';

    // Add scan animation
    const scanEl = document.createElement('div');
    scanEl.className = 'scan-line';
    scanEl.id = 'scanLine';
    camPanel.appendChild(scanEl);
    camPanel.classList.add('scanning');

    // Start capturing frames every 4 seconds
    captureInterval = setInterval(captureAndSend, 4000);
    // First capture after 1.5s (let camera warm up)
    setTimeout(captureAndSend, 1500);
  } catch (err) {
    addMsg('error', `Camera error: ${esc(err.message)}`);
  }
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  if (captureInterval) { clearInterval(captureInterval); captureInterval = null; }
  camVideo.srcObject = null;
  camVideo.style.display = 'none';
  camOff.style.display = 'flex';
  cameraOn = false;
  camBtn.classList.remove('active');
  camBtn.textContent = '📷 Enable Camera';
  camPanel.classList.remove('scanning');
  const sl = document.getElementById('scanLine');
  if (sl) sl.remove();
  faceBadge.className = 'badge';
  idStatus.textContent = 'Camera offline';
  idName.textContent = 'Not identified';
  idAvatar.textContent = '👤';
  idAvatar.className = 'id-avatar';
  idAvatar.className = 'id-avatar';
  currentUser = null;
  lastGreetedUser = null;
  gestureToggleBtn.style.display = 'none';
  if (gesturesEnabled) disableGestures();
}

function captureAndSend() {
  if (!cameraOn || !stream) return;
  const ctx = camCanvas.getContext('2d');
  camCanvas.width  = camVideo.videoWidth  || 320;
  camCanvas.height = camVideo.videoHeight || 240;
  // Draw mirrored image for natural selfie orientation
  ctx.translate(camCanvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(camVideo, 0, 0);
  const dataUrl = camCanvas.toDataURL('image/jpeg', 0.75);

  frameCount++;
  statFrames.textContent = frameCount;

  fetch('/vision', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Ice-Token': ICE_TOKEN },
    body: JSON.stringify({ frame: dataUrl }),
  })
  .then(r => r.json())
  .then(data => {
    handleRecognition(data);
  })
  .catch(err => console.warn('[Camera] vision error:', err));
}

function handleRecognition(data) {
  const user = data.user;
  const conf = data.confidence || 0;
  const err  = data.error;

  if (err && !data.cached) {
    // Engine not ready yet — keep scanning silently
    return;
  }

  if (user) {
    currentUser = user;
    const displayName = capitalise(user);
    const confPct = Math.round(conf * 100);

    // Update badge
    faceBadge.className = 'recognized visible';
    faceLabel.textContent = displayName;
    faceConf.textContent = confPct > 0 ? `${confPct}%` : '';

    // Update identity card
    idAvatar.textContent = displayName[0].toUpperCase();
    idAvatar.className = 'id-avatar recognized';
    idName.textContent = displayName;
    idStatus.textContent = '✓ Identity verified';
    idTime.textContent = `Last seen: ${now()}`;
    statConf.textContent = confPct > 0 ? `${confPct}%` : '✓';

    // Greet the user (only once per session)
    greetUser(user);
  } else if (!data.cached) {
    // No match
    faceBadge.className = 'unknown visible';
    faceLabel.textContent = 'Unknown';
    faceConf.textContent = '';
    if (currentUser) {
      // User walked away
      idStatus.textContent = 'Searching…';
      idAvatar.className = 'id-avatar';
    }
  }
}

camBtn.addEventListener('click', () => {
  if (cameraOn) stopCamera();
  else startCamera();
});

// ── SSE ───────────────────────────────────────────────────────────────────────
function handleEvent(ev) {
  const { type, data } = ev;
  switch(type) {
    case 'state': setState(data); break;
    case 'transcription': addMsg('user', esc(data)); setState('PLANNING'); break;
    case 'speech':
    case 'chat':
      addMsg('ai', esc(data), 'Ice AI');
      break;
    case 'thought': addMsg('ai', `<div class="label">Thought</div>${esc(data)}`); break;
    case 'action': {
      const act = typeof data === 'object' ? data : { action: data };
      const aName = act.action || data;
      const params = Object.assign({}, act);
      delete params.action; delete params.thought;
      const paramStr = Object.keys(params).length
        ? `<div class="params-row">${esc(JSON.stringify(params))}</div>` : '';
      addMsg('ai', `<span class="action-tag">${esc(aName)}</span>${paramStr}`, 'Action');
      break;
    }
    case 'done':
      setTyping(false);
      addMsg('done', '✅ Task completed!');
      setState('IDLE');
      break;
    case 'error':
      setTyping(false);
      addMsg('error', `⚠️ ${esc(data)}`);
      setState('IDLE');
      break;
    case 'listening': document.body.classList.toggle('voice-listening', Boolean(data)); break;
    case 'history': if (Array.isArray(data)) data.forEach(handleEvent); break;
  }
}

const ICE_TOKEN = __ICE_UI_TOKEN__;

function connect() {
  if (es) { try { es.close(); } catch(_) {} }
  es = new EventSource('/events?token=' + encodeURIComponent(ICE_TOKEN));
  es.onopen  = () => { connDot.className = 'cdot connected'; connLabel.textContent = 'Live'; };
  es.onerror = () => { connDot.className = 'cdot disconnected'; connLabel.textContent = 'Reconnecting…'; setTimeout(connect, 3000); };
  es.onmessage = (e) => { try { handleEvent(JSON.parse(e.data)); } catch(_) {} };
}

function sendCommand(text) {
  text = String(text||'').trim();
  if (!text) return;
  addMsg('user', esc(text));
  sendBtn.disabled = true;
  setTimeout(() => sendBtn.disabled = false, 500);
  fetch('/command', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Ice-Token': ICE_TOKEN },
    body: JSON.stringify({ text }),
  }).catch(err => addMsg('error', `Failed to send: ${esc(err.message)}`));
}

form.addEventListener('submit', (e) => {
  e.preventDefault();
  const text = input.value.trim();
  input.value = '';
  sendCommand(text);
});

// Browser voice
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null, voiceActive = false;
if (SR) {
  recognition = new SR();
  recognition.continuous = true;
  recognition.interimResults = false;
  recognition.lang = 'en-US';
  recognition.onstart  = () => { voiceActive=true; voiceBtn.classList.add('active'); voiceBtn.textContent='STOP'; };
  recognition.onend    = () => { if(voiceActive){try{recognition.start()}catch(_){}} else{voiceBtn.classList.remove('active');voiceBtn.textContent='MIC';} };
  recognition.onerror  = (e) => { if(e.error!=='no-speech') addMsg('error',`Mic: ${esc(e.error)}`); };
  recognition.onresult = (e) => {
    const r = e.results[e.results.length-1][0].transcript.trim();
    if (!r) return;
    const cmd = r.toLowerCase().replace(/^(hey ice|hey eyes|hey ais)\s*/i,'').trim();
    if (cmd) sendCommand(cmd);
  };
  voiceBtn.addEventListener('click', () => {
    voiceActive = !voiceActive;
    if (voiceActive) try{recognition.start()}catch(_){}
    else recognition.stop();
  });
} else {
  voiceBtn.disabled=true;
}

connect();
document.querySelectorAll('.quick-chip').forEach(chip => {
  chip.addEventListener('click', () => { input.value = chip.dataset.command||''; input.focus(); });
});
</script>
</body>
</html>
"""


# ── HTTP Handler ──────────────────────────────────────────────────────────────

class _Handler(BaseHTTPRequestHandler):
    """Minimal HTTP + SSE handler for the Ice AI dashboard."""

    def log_message(self, fmt, *args):
        pass  # silence default request logging

    def _allowed_hosts(self) -> set[str]:
        hosts = {"127.0.0.1", "localhost", "::1", "[::1]"}
        server_host = str(getattr(self.server, "server_address", ("",))[0] or "").lower().strip()
        if server_host and server_host not in ("0.0.0.0", "::"):
            hosts.add(server_host)
        return hosts

    def _is_valid_host_and_origin(self) -> bool:
        allowed = self._allowed_hosts()
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        if host_hdr:
            parsed_host = urlparse(f"http://{host_hdr}").hostname or ""
            if parsed_host.lower() not in allowed:
                return False
        origin_hdr = (self.headers.get("Origin") or "").strip()
        if origin_hdr:
            parsed_origin = urlparse(origin_hdr)
            origin_host = (parsed_origin.hostname or "").lower()
            if origin_host not in allowed or parsed_origin.scheme not in ("http", "https"):
                return False
        return True

    def _has_valid_token(self, query_params: dict[str, list[str]]) -> bool:
        expected = getattr(self.server, "auth_token", None)
        if not expected:
            return False
        provided = (self.headers.get("X-Ice-Token") or "").strip()
        if not provided:
            vals = query_params.get("token") or []
            if vals:
                provided = vals[0].strip()
        if not provided:
            return False
        return hmac.compare_digest(provided, expected)

    def _reject(self, code: int, msg: str) -> None:
        body = json.dumps({"error": msg}).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        if not self._is_valid_host_and_origin():
            self._reject(403, "Forbidden origin or host")
            return
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        if not self._is_valid_host_and_origin():
            self._reject(403, "Forbidden origin or host")
            return
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            token = getattr(self.server, "auth_token", "")
            body = _HTML.replace("__ICE_UI_TOKEN__", json.dumps(token)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif path == "/events":
            if not self._has_valid_token(query):
                self._reject(401, "Unauthorized")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            q: queue.Queue = queue.Queue(maxsize=100)
            with _log_lock:
                _clients.append(q)
                for ev in _event_log[-100:]:
                    try:
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    except Exception:
                        pass
                try:
                    self.wfile.flush()
                except Exception:
                    pass

            try:
                while True:
                    try:
                        ev = q.get(timeout=25)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except Exception:
                pass
            finally:
                with _log_lock:
                    try:
                        _clients.remove(q)
                    except ValueError:
                        pass

        elif path == "/status":
            with _log_lock:
                event_count = len(_event_log)
                client_count = len(_clients)
            body = json.dumps({
                "status": "ok",
                "events": event_count,
                "clients": client_count,
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        if not self._is_valid_host_and_origin():
            if 0 < content_length <= 65536:
                self.rfile.read(content_length)
            self._reject(403, "Forbidden origin or host")
            return
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if not self._has_valid_token(query):
            if 0 < content_length <= 65536:
                self.rfile.read(content_length)
            self._reject(401, "Unauthorized")
            return
        body_bytes = self.rfile.read(content_length)

        if path == "/command":
            try:
                data = json.loads(body_bytes.decode("utf-8"))
                text = data.get("text", "").strip()
                if text:
                    get_ui().command_queue.put(text)
                response = json.dumps({"status": "ok"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            except Exception as e:
                logger.error(f"[UI] POST /command error: {e}")
                self.send_response(400)
                self.end_headers()

        elif path == "/vision":
            # ── Face recognition endpoint ─────────────────────────────────────
            try:
                from ice.face_recognition_server import process_frame
                data = json.loads(body_bytes.decode("utf-8"))
                frame_b64 = data.get("frame", "")
                result = process_frame(frame_b64)

                # If a user was just recognized, also inject into agent context
                if result.get("user") and not result.get("cached"):
                    name = result["user"].capitalize()
                    ui = get_ui()
                    # Emit recognition event to SSE clients so dashboard can react
                    ui.emit("face_recognized", {"user": name})

                response = json.dumps(result).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            except Exception as e:
                logger.error(f"[UI] POST /vision error: {e}")
                err_body = json.dumps({"user": None, "confidence": 0.0, "error": str(e)}).encode()
                self.send_response(200)   # keep 200 so JS doesn't treat as connection error
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)

        elif path == "/gesture":
            # ── Hand Gesture endpoint ─────────────────────────────────────────
            try:
                from ice.gesture_controller import process_gesture
                data = json.loads(body_bytes.decode("utf-8"))
                result = process_gesture(data)
                response = json.dumps(result).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            except Exception as e:
                logger.error(f"[UI] POST /gesture error: {e}")
                self.send_response(400)
                self.end_headers()

        else:
            self.send_response(404)
            self.end_headers()


# ── UIServer ──────────────────────────────────────────────────────────────────

class UIServer:
    """
    Lightweight HTTP server that serves the Ice AI chat dashboard.
    Streams agent events to browsers via Server-Sent Events.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 7860) -> None:
        self.host = host
        self.port = port
        self.auth_token: str = secrets.token_urlsafe(32)
        self._server: ThreadingHTTPServer | None = None
        self.command_queue: InterventionCommandQueue = InterventionCommandQueue()

    def set_intervention_handler(self, handler: Callable[[str], bool] | None) -> None:
        self.command_queue.set_intervention_handler(handler)

    def has_command(self) -> bool:
        return not self.command_queue.empty()

    def pop_command(self) -> str | None:
        try:
            return self.command_queue.get_nowait()
        except queue.Empty:
            return None

    def start(self) -> None:
        try:
            self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
            self._server.daemon_threads = True
            self._server.auth_token = self.auth_token  # type: ignore[attr-defined]
            thread = threading.Thread(
                target=self._server.serve_forever,
                daemon=True,
                name="ice-ui",
            )
            thread.start()
            logger.success(f"[UI] Dashboard running → http://{self.host}:{self.port}")
        except OSError as e:
            logger.error(f"[UI] Could not start server on port {self.port}: {e}")

    def emit(self, event_type: str, data: Any) -> None:
        ev = {
            "type": event_type,
            "data": data,
            "ts": datetime.utcnow().isoformat(),
        }
        with _log_lock:
            _event_log.append(ev)
            if len(_event_log) > 300:
                _event_log.pop(0)
            dead = []
            for q in _clients:
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                try:
                    _clients.remove(q)
                except ValueError:
                    pass

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()


# ── Singleton ─────────────────────────────────────────────────────────────────
_ui: UIServer | None = None
_ui_lock = threading.Lock()


def get_ui() -> UIServer:
    global _ui
    if _ui is None:
        with _ui_lock:
            if _ui is None:
                _ui = UIServer()
    return _ui
