"""
ice/experts/game_builder.py
────────────────────────────
Small Game Builder for ICE AI.

When the user asks ICE to "make a small game" / "build a game" / "create a [genre] game",
this module generates a fully playable, self-contained game and optionally opens it.

Supported game types:
  HTML5 Canvas / 3D Perspective Web Games (100% offline-safe, zero CDN dependency):
    space_shooter   – player ship, enemies, bullets, particles, Web Audio SFX, score/HUD
    snake           – classic snake on canvas with grid, high score, speed ramp
    breakout        – brick-breaker with paddle (mouse + keyboard), multi-level bricks
    pong            – player vs AI paddle, physics bounce, first-to-7 match
    platformer      – side-scrolling platformer with coins, patrolling enemies, gravity
    racing          – top-down lane racer avoiding traffic with animated road markings
    puzzle          – 15-tile sliding puzzle with guaranteed solvable shuffle & win detection
    memory_match    – 4x4 card matching game with flip animations & best score
    runner_3d       – 3D perspective lane runner & coin collector (Canvas 3D projection)
    custom          – AI-generated self-contained HTML5 game (falls back to space_shooter)

  Python / Desktop Mini-Games (when user explicitly asks for Python/Pygame/desktop):
    pygame_snake    – Python Snake with Pygame + automatic built-in Tkinter GUI fallback

  3D Interactive Blender Scene (when user explicitly asks for a 3D game in Blender):
    blender_3d_game – Generates Blender 3D game world / animated scene script

Public API
──────────
detect_game_intent(instruction: str) -> bool
detect_game_type(instruction: str) -> str
validate_html_game(html_content: str) -> tuple[bool, str]
validate_python_game(py_content: str) -> tuple[bool, str]
generate_game_code_ai(instruction: str, target_format: str = "html") -> str
build_game(instruction: str, output_dir: str = ..., open_browser: bool = True, prefer_ai: bool = True) -> dict
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import tempfile
import webbrowser
from pathlib import Path
from typing import Any, Callable

from loguru import logger


# ---------------------------------------------------------------------------
# Game intent & genre detection
# ---------------------------------------------------------------------------

_GAME_KEYWORDS: dict[str, list[str]] = {
    "blender_3d_game": [
        "blender game", "game in blender", "3d game in blender", "blender 3d game",
        "interactive blender game",
    ],
    "pygame_snake": [
        "python snake", "pygame snake", "python game", "pygame game",
        "desktop game", "tkinter game", "pygame",
    ],
    "runner_3d": [
        "3d runner", "coin collector", "3d coin", "3d endless runner",
        "three.js", "threejs", "3d obstacle", "3d lane",
    ],
    "space_shooter": [
        "space shooter", "space game", "spaceship game", "shoot em up", "shoot-em-up",
        "galaga", "asteroids", "space invader", "shooting game", "shooter game",
        "alien shooter", "laser game",
    ],
    "snake": [
        "snake game", "snake", "classic snake", "make a snake",
    ],
    "breakout": [
        "breakout", "brick breaker", "brick-breaker", "brick game", "arkanoid",
        "smash bricks", "ball paddle brick",
    ],
    "pong": [
        "pong", "ping pong", "table tennis game",
    ],
    "platformer": [
        "platformer", "platform game", "side scroller", "side-scroller",
        "mario", "jump game", "collect coins", "run and jump", "runner game",
    ],
    "racing": [
        "racing game", "car game", "race game", "driving game", "obstacle racing",
        "top down racing", "car avoid", "racing",
    ],
    "puzzle": [
        "puzzle game", "sliding puzzle", "15 puzzle", "tile puzzle", "15-tile",
    ],
    "memory_match": [
        "memory game", "memory match", "card game", "matching game", "card matching",
        "flip card", "concentration game",
    ],
}

_BLENDER_WORLD_EXCLUSIONS = (
    "gaming world", "game world", "gamming world", "game diorama", "game level in blender",
)


def detect_game_intent(instruction: str) -> bool:
    """
    Return True when the user is asking ICE to create/build/make a playable small game
    (as opposed to a static Blender RPG diorama like 'make a gaming world').
    """
    instr = instruction.lower().strip()
    if any(ex in instr for ex in _BLENDER_WORLD_EXCLUSIONS) and "blender" in instr:
        return False
    if any(ex in instr for ex in ("gaming world", "game world", "gamming world", "full gaming world")):
        return False

    has_game_word = any(
        w in instr
        for w in (
            "game", "mini game", "minigame", "arcade", "snake", "pong",
            "breakout", "platformer", "space shooter", "coin collector", "3d runner",
        )
    )
    has_build_verb = any(
        v in instr
        for v in ("make", "create", "build", "generate", "code", "write", "play", "design")
    )
    return has_game_word and has_build_verb


def detect_game_type(instruction: str) -> str:
    """Detect game genre from user instruction (returns 'custom' for unrecognized genres)."""
    instr = instruction.lower()
    for game_type, keywords in _GAME_KEYWORDS.items():
        if any(kw in instr for kw in keywords):
            return game_type
    # Generic prompts like "make a small game" default to space_shooter
    if re.search(r"\b(small|mini|simple|fun|playable|arcade|html5|web)\s+game\b", instr) or instr.strip() in (
        "make a game", "create a game", "build a game"
    ):
        return "space_shooter"
    return "custom"


# ---------------------------------------------------------------------------
# Validators (HTML/JS via Node.js when present + Python AST)
# ---------------------------------------------------------------------------

def validate_html_game(html_content: str) -> tuple[bool, str]:
    """
    Validate generated HTML5 game for offline safety, required structure,
    and valid JavaScript syntax (checked via Node.js `--check` when available).
    """
    if not html_content or len(html_content.strip()) < 60:
        return False, "HTML game output too short"

    lower = html_content.lower()
    if "<html" not in lower or "<script" not in lower or "</script>" not in lower:
        return False, "Missing required <html> or <script> tags"

    if "<canvas" not in lower and "addeventlistener" not in lower:
        return False, "Missing <canvas> or interactive event listeners"

    # Reject external CDN script tags so games never fail offline
    if re.search(r'<script[^>]+src=["\']https?://', html_content, re.I):
        return False, "External CDN <script src=...> is forbidden for offline reliability"

    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html_content, re.S | re.I)
    if not scripts:
        return False, "No inline <script> body found"

    node_exe = shutil.which("node")
    if node_exe:
        for idx, js in enumerate(scripts):
            if not js.strip():
                continue
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
                tmp.write(js)
                tmp_path = tmp.name
            try:
                res = subprocess.run([node_exe, "--check", tmp_path], capture_output=True, text=True, timeout=10)
                if res.returncode != 0:
                    err = (res.stderr or res.stdout or "JS syntax error").strip()
                    return False, f"JS syntax error in <script> #{idx}: {err[:300]}"
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    return True, ""


def validate_python_game(py_content: str) -> tuple[bool, str]:
    """Validate generated Python mini-game compiles cleanly via AST parsing."""
    if not py_content or len(py_content) < 100:
        return False, "Python game script too short"
    try:
        ast.parse(py_content)
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"


# ---------------------------------------------------------------------------
# HTML5 Game Templates (100% self-contained, zero external CDNs)
# ---------------------------------------------------------------------------

def _html_space_shooter(slug: str) -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ICE Space Shooter</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #000; display: flex; flex-direction: column; align-items: center;
         justify-content: center; height: 100vh; font-family: 'Courier New', monospace; color: #0ff; }
  canvas { border: 2px solid #0ff; box-shadow: 0 0 20px #0ff4; cursor: crosshair; }
  #hud { width: 540px; display: flex; justify-content: space-between; padding: 6px 0; font-size: 16px; }
</style>
</head>
<body>
<div id="hud"><span id="score">Score: 0</span><span id="lives">❤️❤️❤️</span><span id="level">Lvl: 1</span></div>
<canvas id="c" width="540" height="620"></canvas>
<script>
const c = document.getElementById('c'), ctx = c.getContext('2d');
const W = c.width, H = c.height;
const scoreEl = document.getElementById('score');
const livesEl = document.getElementById('lives');
const levelEl = document.getElementById('level');

const AudioCtx = window.AudioContext || window.webkitAudioContext;
let AC = null;
function ensureAudio() { if (!AC && AudioCtx) AC = new AudioCtx(); }
function playBeep(freq=440, dur=0.1, vol=0.15, type='square') {
  try {
    ensureAudio();
    if (!AC) return;
    const o = AC.createOscillator(), g = AC.createGain();
    o.connect(g); g.connect(AC.destination);
    o.frequency.setValueAtTime(freq, AC.currentTime);
    o.type = type;
    g.gain.setValueAtTime(vol, AC.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, AC.currentTime + dur);
    o.start(); o.stop(AC.currentTime + dur);
  } catch(e) {}
}
function playExplosion() {
  for (let i = 0; i < 3; i++)
    setTimeout(() => playBeep(60 + Math.random()*80, 0.14, 0.18, 'sawtooth'), i*45);
}
function playShoot() { playBeep(880, 0.05, 0.1, 'square'); }

let score = 0, lives = 3, level = 1, gameOver = false, gameStarted = false;
const keys = {};
document.addEventListener('keydown', e => {
  keys[e.key] = true;
  if ((gameOver || !gameStarted) && (e.key === 'Enter' || e.key === ' ')) {
    e.preventDefault();
    resetGame();
    return;
  }
  if (e.key === ' ') { e.preventDefault(); if (!gameOver && gameStarted) shoot(); }
  if (['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)) e.preventDefault();
});
document.addEventListener('keyup', e => { keys[e.key] = false; });
c.addEventListener('click', () => {
  if (!gameStarted || gameOver) resetGame();
  else shoot();
});
c.addEventListener('mousemove', e => {
  if (!gameStarted || gameOver) return;
  const r = c.getBoundingClientRect();
  player.x = Math.max(player.w/2 + 10, Math.min(W - player.w/2 - 10, e.clientX - r.left));
});

const player = { x: W/2, y: H-70, w: 36, h: 28, speed: 5, color: '#0ff',
                  lastShot: 0, shotCooldown: 240 };
let bullets = [], enemies = [], enemyBullets = [], stars = [], particles = [];

for (let i = 0; i < 80; i++)
  stars.push({ x: Math.random()*W, y: Math.random()*H, s: Math.random()*1.5+0.5, sp: Math.random()*0.5+0.2 });

function resetGame() {
  score = 0; lives = 3; level = 1; gameOver = false; gameStarted = true;
  bullets = []; enemies = []; enemyBullets = []; particles = [];
  player.x = W/2; player.y = H-70;
  spawnWave();
  updateHUD();
}

function spawnWave() {
  enemies = [];
  const cols = 8, rows = 3 + Math.min(level-1, 3);
  for (let r = 0; r < rows; r++) {
    for (let col = 0; col < cols; col++) {
      enemies.push({ x: 60 + col*55, y: 50 + r*44, w: 32, h: 24,
                     dx: 0.8 + level*0.15, dir: 1, hp: 1,
                     color: ['#f0f','#0ff','#ff0'][r%3] });
    }
  }
}

function shoot() {
  const now = Date.now();
  if (now - player.lastShot < player.shotCooldown) return;
  player.lastShot = now;
  bullets.push({ x: player.x, y: player.y - 14, w: 4, h: 14, speed: 10, color: '#ff0' });
  playShoot();
}

function spawnParticle(x, y, color) {
  for (let i = 0; i < 8; i++)
    particles.push({ x, y, dx: (Math.random()-0.5)*4, dy: (Math.random()-0.5)*4,
                     life: 1, color, size: 3+Math.random()*3 });
}

function updateHUD() {
  scoreEl.textContent = 'Score: ' + score;
  livesEl.textContent = '❤️'.repeat(Math.max(0, lives));
  levelEl.textContent = 'Lvl: ' + level;
}

function update() {
  if (gameOver || !gameStarted) return;

  if ((keys['ArrowLeft'] || keys['a']) && player.x - player.w/2 > 10) player.x -= player.speed;
  if ((keys['ArrowRight'] || keys['d']) && player.x + player.w/2 < W-10) player.x += player.speed;
  if ((keys['ArrowUp'] || keys['w']) && player.y - player.h/2 > H/2) player.y -= player.speed;
  if ((keys['ArrowDown'] || keys['s']) && player.y + player.h/2 < H-10) player.y += player.speed;

  stars.forEach(s => { s.y += s.sp; if (s.y > H) { s.y = 0; s.x = Math.random()*W; }});
  bullets = bullets.filter(b => { b.y -= b.speed; return b.y > -20; });

  let hitEdge = false;
  enemies.forEach(e => {
    e.x += e.dx * e.dir;
    if (e.x > W-40 || e.x < 40) hitEdge = true;
  });
  if (hitEdge) enemies.forEach(e => { e.dir *= -1; e.y += 18; });

  if (Math.random() < 0.012 * level && enemies.length) {
    const e = enemies[Math.floor(Math.random()*enemies.length)];
    enemyBullets.push({ x: e.x, y: e.y+12, w: 4, h: 10, speed: 3+level*0.5, color: '#f44' });
  }
  enemyBullets = enemyBullets.filter(b => { b.y += b.speed; return b.y < H+20; });

  for (let bi = enemyBullets.length - 1; bi >= 0; bi--) {
    const b = enemyBullets[bi];
    if (Math.abs(b.x - player.x) < player.w/2 + 2 && Math.abs(b.y - player.y) < player.h/2 + 5) {
      enemyBullets.splice(bi, 1);
      lives--;
      playExplosion();
      spawnParticle(player.x, player.y, '#f00');
      updateHUD();
      if (lives <= 0) { gameOver = true; break; }
    }
  }

  for (let bi = bullets.length - 1; bi >= 0; bi--) {
    const b = bullets[bi];
    for (let ei = enemies.length - 1; ei >= 0; ei--) {
      const e = enemies[ei];
      if (Math.abs(b.x - e.x) < e.w/2+2 && Math.abs(b.y - e.y) < e.h/2+2) {
        bullets.splice(bi, 1);
        e.hp--;
        if (e.hp <= 0) {
          spawnParticle(e.x, e.y, e.color);
          enemies.splice(ei, 1);
          score += 10 * level;
          playExplosion();
          updateHUD();
        }
        break;
      }
    }
  }

  for (let ei = 0; ei < enemies.length; ei++) {
    if (enemies[ei].y > H - 80) { gameOver = true; break; }
  }

  if (enemies.length === 0 && !gameOver) {
    level++;
    updateHUD();
    spawnWave();
    playBeep(1200, 0.3, 0.2, 'sine');
  }

  particles = particles.filter(p => { p.x += p.dx; p.y += p.dy; p.life -= 0.04; return p.life > 0; });
}

function drawShip(x, y, w, h, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x, y - h/2);
  ctx.lineTo(x - w/2, y + h/2);
  ctx.lineTo(x, y + h/4);
  ctx.lineTo(x + w/2, y + h/2);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#ff8c00';
  ctx.beginPath();
  ctx.ellipse(x, y + h/2 + 4, 5, 8+Math.random()*4, 0, 0, Math.PI*2);
  ctx.fill();
}

function drawEnemy(e) {
  ctx.fillStyle = e.color;
  ctx.beginPath();
  ctx.moveTo(e.x, e.y - e.h/2);
  ctx.lineTo(e.x + e.w/2, e.y);
  ctx.lineTo(e.x + e.w/4, e.y + e.h/2);
  ctx.lineTo(e.x - e.w/4, e.y + e.h/2);
  ctx.lineTo(e.x - e.w/2, e.y);
  ctx.closePath();
  ctx.fill();
}

function draw() {
  ctx.fillStyle = '#000510';
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#fff';
  stars.forEach(s => { ctx.globalAlpha = 0.5+s.s*0.3; ctx.fillRect(s.x, s.y, s.s, s.s); });
  ctx.globalAlpha = 1;

  if (!gameStarted) {
    ctx.fillStyle = '#0ff';
    ctx.font = 'bold 36px Courier New';
    ctx.textAlign = 'center';
    ctx.fillText('ICE SPACE SHOOTER', W/2, H/2 - 60);
    ctx.font = '18px Courier New';
    ctx.fillStyle = '#8ff';
    ctx.fillText('Arrows / WASD / Mouse to move', W/2, H/2);
    ctx.fillText('SPACE or Click to shoot', W/2, H/2 + 30);
    ctx.fillStyle = '#ff0';
    ctx.font = 'bold 20px Courier New';
    ctx.fillText('[Enter] / [Space] / Click to Start', W/2, H/2 + 80);
    ctx.textAlign = 'left';
    return;
  }

  bullets.forEach(b => {
    ctx.fillStyle = b.color;
    ctx.shadowBlur = 8; ctx.shadowColor = b.color;
    ctx.fillRect(b.x - b.w/2, b.y, b.w, b.h);
    ctx.shadowBlur = 0;
  });

  enemyBullets.forEach(b => {
    ctx.fillStyle = b.color;
    ctx.shadowBlur = 6; ctx.shadowColor = b.color;
    ctx.fillRect(b.x - b.w/2, b.y, b.w, b.h);
    ctx.shadowBlur = 0;
  });

  enemies.forEach(e => { ctx.shadowBlur = 6; ctx.shadowColor = e.color; drawEnemy(e); ctx.shadowBlur = 0; });

  ctx.shadowBlur = 10; ctx.shadowColor = '#0ff';
  drawShip(player.x, player.y, player.w, player.h, '#0ff');
  ctx.shadowBlur = 0;

  particles.forEach(p => {
    ctx.globalAlpha = p.life;
    ctx.fillStyle = p.color;
    ctx.fillRect(p.x - p.size/2, p.y - p.size/2, p.size, p.size);
  });
  ctx.globalAlpha = 1;

  if (gameOver) {
    ctx.fillStyle = 'rgba(0,0,0,0.7)';
    ctx.fillRect(0, H/2-80, W, 160);
    ctx.fillStyle = '#f44';
    ctx.font = 'bold 42px Courier New';
    ctx.textAlign = 'center';
    ctx.fillText('GAME OVER', W/2, H/2 - 20);
    ctx.fillStyle = '#ff0';
    ctx.font = '20px Courier New';
    ctx.fillText(`Final Score: ${score}`, W/2, H/2 + 20);
    ctx.fillStyle = '#0ff';
    ctx.fillText('[Enter] or Click to Restart', W/2, H/2 + 55);
    ctx.textAlign = 'left';
  }
}

function loop() { update(); draw(); requestAnimationFrame(loop); }
loop();
</script>
</body>
</html>
"""


def _html_snake(slug: str) -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ICE Snake</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:#111; display:flex; flex-direction:column; align-items:center;
         justify-content:center; height:100vh; font-family:'Courier New',monospace; color:#0f0; }
  canvas { border: 2px solid #0f0; box-shadow: 0 0 20px #0f04; cursor:pointer; }
  #hud { width:420px; display:flex; justify-content:space-between; padding:6px 0; font-size:16px; }
</style>
</head>
<body>
<div id="hud"><span id="score">Score: 0</span><span id="best">Best: 0</span><span id="spd">Speed: 1</span></div>
<canvas id="c" width="420" height="420"></canvas>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
const CELL=20,COLS=21,ROWS=21,W=c.width,H=c.height;
const AudioCtx=window.AudioContext||window.webkitAudioContext;
let AC=null;
function beep(f,d,v=0.1){try{if(!AC&&AudioCtx)AC=new AudioCtx();if(!AC)return;const o=AC.createOscillator(),g=AC.createGain();o.connect(g);g.connect(AC.destination);o.frequency.value=f;g.gain.setValueAtTime(v,AC.currentTime);g.gain.exponentialRampToValueAtTime(0.001,AC.currentTime+d);o.start();o.stop(AC.currentTime+d);}catch(e){}}

let snake=[{x:10,y:10}],dir={x:1,y:0},nextDir={x:1,y:0},food={x:5,y:5},
    score=0,best=0,gameOver=false,started=false,speed=150,lastTime=0;

document.addEventListener('keydown',e=>{
  if(!started&&(e.key==='Enter'||e.key===' ')){started=true;e.preventDefault();return;}
  if(gameOver&&(e.key==='Enter'||e.key===' ')){resetGame();e.preventDefault();return;}
  if((e.key==='ArrowLeft'||e.key==='a')&&dir.x!==1){nextDir={x:-1,y:0};e.preventDefault();}
  if((e.key==='ArrowRight'||e.key==='d')&&dir.x!==-1){nextDir={x:1,y:0};e.preventDefault();}
  if((e.key==='ArrowUp'||e.key==='w')&&dir.y!==1){nextDir={x:0,y:-1};e.preventDefault();}
  if((e.key==='ArrowDown'||e.key==='s')&&dir.y!==-1){nextDir={x:0,y:1};e.preventDefault();}
});
c.addEventListener('click',()=>{if(!started)started=true;else if(gameOver)resetGame();});

function placeFood(){
  do{food={x:Math.floor(Math.random()*COLS),y:Math.floor(Math.random()*ROWS)};}
  while(snake.some(s=>s.x===food.x&&s.y===food.y));
}
function resetGame(){
  snake=[{x:10,y:10}];dir={x:1,y:0};nextDir={x:1,y:0};
  score=0;gameOver=false;speed=150;placeFood();
  document.getElementById('score').textContent='Score: 0';
  document.getElementById('spd').textContent='Speed: 1';
}

function update(ts){
  if(!started||gameOver)return;
  if(ts-lastTime<speed)return;
  lastTime=ts;
  dir={...nextDir};
  const head={x:snake[0].x+dir.x,y:snake[0].y+dir.y};
  if(head.x<0||head.x>=COLS||head.y<0||head.y>=ROWS||snake.some(s=>s.x===head.x&&s.y===head.y)){
    gameOver=true;if(score>best){best=score;document.getElementById('best').textContent='Best: '+best;}
    beep(200,0.3,0.2);return;
  }
  snake.unshift(head);
  if(head.x===food.x&&head.y===food.y){
    score+=10;speed=Math.max(60,speed-3);
    document.getElementById('score').textContent='Score: '+score;
    document.getElementById('spd').textContent='Speed: '+Math.round((150-speed)/9+1);
    beep(880,0.1,0.15);placeFood();
  } else { snake.pop(); }
}

function draw(){
  ctx.fillStyle='#111';ctx.fillRect(0,0,W,H);
  ctx.strokeStyle='#1a1a1a';ctx.lineWidth=0.5;
  for(let x=0;x<COLS;x++){ctx.beginPath();ctx.moveTo(x*CELL,0);ctx.lineTo(x*CELL,H);ctx.stroke();}
  for(let y=0;y<ROWS;y++){ctx.beginPath();ctx.moveTo(0,y*CELL);ctx.lineTo(W,y*CELL);ctx.stroke();}

  if(!started){
    ctx.fillStyle='#0f0';ctx.font='bold 32px Courier New';ctx.textAlign='center';
    ctx.fillText('ICE SNAKE',W/2,H/2-40);ctx.font='16px Courier New';
    ctx.fillStyle='#8f8';ctx.fillText('Arrow Keys / WASD to move',W/2,H/2+10);
    ctx.fillStyle='#ff0';ctx.font='bold 18px Courier New';
    ctx.fillText('[Enter] or Click to Start',W/2,H/2+50);ctx.textAlign='left';return;
  }
  ctx.fillStyle='#f00';ctx.shadowBlur=12;ctx.shadowColor='#f00';
  ctx.beginPath();ctx.arc(food.x*CELL+CELL/2,food.y*CELL+CELL/2,CELL/2-2,0,Math.PI*2);ctx.fill();
  ctx.shadowBlur=0;
  snake.forEach((seg,i)=>{
    const t=1-i/snake.length;
    ctx.fillStyle=`rgb(0,${Math.floor(180+t*75)},0)`;
    ctx.shadowBlur=i===0?10:0;ctx.shadowColor='#0f0';
    ctx.fillRect(seg.x*CELL+1,seg.y*CELL+1,CELL-2,CELL-2);
    ctx.shadowBlur=0;
  });
  if(gameOver){
    ctx.fillStyle='rgba(0,0,0,0.65)';ctx.fillRect(0,H/2-70,W,140);
    ctx.fillStyle='#f00';ctx.font='bold 36px Courier New';ctx.textAlign='center';
    ctx.fillText('GAME OVER',W/2,H/2-10);
    ctx.fillStyle='#0f0';ctx.font='18px Courier New';
    ctx.fillText('Score: '+score,W/2,H/2+30);
    ctx.fillStyle='#ff0';ctx.fillText('[Enter] or Click Restart',W/2,H/2+60);ctx.textAlign='left';
  }
}
function loop(ts){update(ts);draw();requestAnimationFrame(loop);}
placeFood();loop(0);
</script>
</body>
</html>
"""


def _html_breakout(slug: str) -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ICE Breakout</title>
<style>
  * {margin:0;padding:0;box-sizing:border-box;}
  body {background:#0a0010;display:flex;flex-direction:column;align-items:center;
        justify-content:center;height:100vh;font-family:'Courier New',monospace;color:#f0f;}
  canvas {border:2px solid #f0f;box-shadow:0 0 20px #f0f4;cursor:pointer;}
  #hud {width:480px;display:flex;justify-content:space-between;padding:6px 0;font-size:16px;}
</style>
</head>
<body>
<div id="hud"><span id="score">Score: 0</span><span id="lives">❤️❤️❤️</span><span id="lvl">Level: 1</span></div>
<canvas id="c" width="480" height="540"></canvas>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
const W=c.width,H=c.height;
const AudioCtx=window.AudioContext||window.webkitAudioContext;
let AC=null;
function beep(f,d,v=0.1,t='square'){try{if(!AC&&AudioCtx)AC=new AudioCtx();if(!AC)return;const o=AC.createOscillator(),g=AC.createGain();o.connect(g);g.connect(AC.destination);o.type=t;o.frequency.value=f;g.gain.setValueAtTime(v,AC.currentTime);g.gain.exponentialRampToValueAtTime(0.001,AC.currentTime+d);o.start();o.stop(AC.currentTime+d);}catch(e){}}

const ROWS=5,COLS=10,BW=42,BH=18,BPAD=4;
const BOFF_X=10,BOFF_Y=60;
let ball={x:240,y:400,r:8,dx:3,dy:-4,speed:4};
let paddle={x:180,y:510,w:90,h:12};
let bricks=[],score=0,lives=3,level=1,gameOver=false,started=false,won=false;
const mx={x:240,active:false};
const keys={};
c.addEventListener('mousemove',e=>{const r=c.getBoundingClientRect();mx.x=e.clientX-r.left;mx.active=true;});
c.addEventListener('touchmove',e=>{const r=c.getBoundingClientRect();mx.x=e.touches[0].clientX-r.left;mx.active=true;},{passive:true});
c.addEventListener('click',()=>{if(!started)started=true;else if(gameOver||won)resetGame();});
document.addEventListener('keydown',e=>{
  keys[e.key]=true;mx.active=false;
  if(!started&&(e.key==='Enter'||e.key===' ')){started=true;e.preventDefault();return;}
  if((gameOver||won)&&(e.key==='Enter'||e.key===' ')){resetGame();e.preventDefault();return;}
});
document.addEventListener('keyup',e=>keys[e.key]=false);

const COLORS=['#ff4466','#ff8822','#ffcc00','#44ff88','#4488ff','#cc44ff'];
function makeBricks(){
  bricks=[];
  for(let r=0;r<ROWS;r++)for(let col=0;col<COLS;col++){
    bricks.push({x:BOFF_X+col*(BW+BPAD),y:BOFF_Y+r*(BH+BPAD),w:BW,h:BH,
                 hp:ROWS-r,color:COLORS[r%COLORS.length],alive:true});
  }
}
function resetBall(){ball.x=W/2;ball.y=H-120;ball.dx=3*(Math.random()>0.5?1:-1);ball.dy=-4;}
function resetGame(){
  score=0;lives=3;level=1;gameOver=false;won=false;resetBall();makeBricks();
  paddle.x=W/2-45;
  document.getElementById('score').textContent='Score: 0';
  document.getElementById('lives').textContent='❤️❤️❤️';
  document.getElementById('lvl').textContent='Level: 1';
}

function update(){
  if(!started||gameOver||won)return;
  if(keys['ArrowLeft']||keys['a'])paddle.x=Math.max(0,paddle.x-7);
  else if(keys['ArrowRight']||keys['d'])paddle.x=Math.min(W-paddle.w,paddle.x+7);
  else if(mx.active)paddle.x=Math.min(W-paddle.w,Math.max(0,mx.x-paddle.w/2));

  ball.x+=ball.dx*(1+level*0.08);ball.y+=ball.dy*(1+level*0.08);
  if(ball.x-ball.r<0){ball.x=ball.r;ball.dx=Math.abs(ball.dx);}
  if(ball.x+ball.r>W){ball.x=W-ball.r;ball.dx=-Math.abs(ball.dx);}
  if(ball.y-ball.r<0){ball.y=ball.r;ball.dy=Math.abs(ball.dy);beep(440,0.05);}
  if(ball.y+ball.r>=paddle.y&&ball.y+ball.r<=paddle.y+paddle.h+6&&
     ball.x>=paddle.x&&ball.x<=paddle.x+paddle.w&&ball.dy>0){
    ball.dy=-Math.abs(ball.dy);
    ball.dx=((ball.x-(paddle.x+paddle.w/2))/(paddle.w/2))*5;
    beep(660,0.07,0.15);
  }
  if(ball.y>H+20){
    lives--;document.getElementById('lives').textContent='❤️'.repeat(Math.max(0,lives));
    beep(220,0.3,0.2,'sawtooth');
    if(lives<=0){gameOver=true;}else resetBall();
  }
  bricks.filter(b=>b.alive).forEach(b=>{
    if(ball.x+ball.r>b.x&&ball.x-ball.r<b.x+b.w&&ball.y+ball.r>b.y&&ball.y-ball.r<b.y+b.h){
      const oX=Math.min(ball.x+ball.r-b.x,b.x+b.w-(ball.x-ball.r));
      const oY=Math.min(ball.y+ball.r-b.y,b.y+b.h-(ball.y-ball.r));
      if(oX<oY)ball.dx=-ball.dx;else ball.dy=-ball.dy;
      b.hp--;if(b.hp<=0){b.alive=false;score+=10*(level+1);
        document.getElementById('score').textContent='Score: '+score;beep(880,0.05,0.1);}
    }
  });
  if(!bricks.some(b=>b.alive)){
    level++;document.getElementById('lvl').textContent='Level: '+level;
    if(level>5){won=true;}else{makeBricks();resetBall();}
  }
}

function draw(){
  ctx.fillStyle='#0a0010';ctx.fillRect(0,0,W,H);
  if(!started){
    ctx.fillStyle='#f0f';ctx.font='bold 32px Courier New';ctx.textAlign='center';
    ctx.fillText('ICE BREAKOUT',W/2,H/2-50);ctx.font='16px Courier New';ctx.fillStyle='#c8c';
    ctx.fillText('Mouse or Arrow Keys / A,D to move',W/2,H/2);
    ctx.fillStyle='#ff0';ctx.font='bold 18px Courier New';
    ctx.fillText('[Enter] or Click to Start',W/2,H/2+45);ctx.textAlign='left';return;
  }
  bricks.filter(b=>b.alive).forEach(b=>{
    ctx.fillStyle=b.color;ctx.shadowBlur=6;ctx.shadowColor=b.color;
    ctx.fillRect(b.x,b.y,b.w,b.h);
    ctx.fillStyle='rgba(255,255,255,0.15)';ctx.fillRect(b.x,b.y,b.w,b.h/3);
    ctx.shadowBlur=0;
  });
  ctx.fillStyle='#fff';ctx.shadowBlur=15;ctx.shadowColor='#f0f';
  ctx.beginPath();ctx.arc(ball.x,ball.y,ball.r,0,Math.PI*2);ctx.fill();ctx.shadowBlur=0;
  const pg=ctx.createLinearGradient(paddle.x,paddle.y,paddle.x,paddle.y+paddle.h);
  pg.addColorStop(0,'#f0f');pg.addColorStop(1,'#80f');
  ctx.fillStyle=pg;ctx.shadowBlur=10;ctx.shadowColor='#f0f';
  ctx.fillRect(paddle.x,paddle.y,paddle.w,paddle.h);ctx.shadowBlur=0;
  if(gameOver){
    ctx.fillStyle='rgba(0,0,0,0.7)';ctx.fillRect(0,H/2-80,W,160);
    ctx.fillStyle='#f00';ctx.font='bold 38px Courier New';ctx.textAlign='center';
    ctx.fillText('GAME OVER',W/2,H/2-10);
    ctx.fillStyle='#ff0';ctx.font='18px Courier New';
    ctx.fillText('Score: '+score+' | [Enter] or Click Restart',W/2,H/2+40);ctx.textAlign='left';
  }
  if(won){
    ctx.fillStyle='rgba(0,0,0,0.7)';ctx.fillRect(0,H/2-80,W,160);
    ctx.fillStyle='#ff0';ctx.font='bold 36px Courier New';ctx.textAlign='center';
    ctx.fillText('YOU WIN! 🏆',W/2,H/2-10);
    ctx.fillStyle='#0f0';ctx.font='18px Courier New';
    ctx.fillText('Score: '+score+' | [Enter] or Click Restart',W/2,H/2+40);ctx.textAlign='left';
  }
}
function loop(){update();draw();requestAnimationFrame(loop);}
makeBricks();loop();
</script>
</body>
</html>
"""


def _html_pong(slug: str) -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ICE Pong</title>
<style>
  * {margin:0;padding:0;box-sizing:border-box;}
  body {background:#000;display:flex;flex-direction:column;align-items:center;
        justify-content:center;height:100vh;font-family:'Courier New',monospace;color:#fff;}
  canvas {border:2px solid #fff;cursor:pointer;}
  #hud {width:540px;display:flex;justify-content:space-around;padding:6px 0;font-size:18px;}
</style>
</head>
<body>
<div id="hud"><span id="p1s">Player: 0</span><span style="color:#888">vs AI</span><span id="ais">AI: 0</span></div>
<canvas id="c" width="540" height="360"></canvas>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
const W=c.width,H=c.height,PW=12,PH=70,BALL_R=8;
const AudioCtx=window.AudioContext||window.webkitAudioContext;
let AC=null;
function beep(f,d,v=0.1){try{if(!AC&&AudioCtx)AC=new AudioCtx();if(!AC)return;const o=AC.createOscillator(),g=AC.createGain();o.connect(g);g.connect(AC.destination);o.frequency.value=f;g.gain.setValueAtTime(v,AC.currentTime);g.gain.exponentialRampToValueAtTime(0.001,AC.currentTime+d);o.start();o.stop(AC.currentTime+d);}catch(e){}}

let p1={x:14,y:H/2-PH/2,score:0},ai={x:W-14-PW,y:H/2-PH/2,score:0};
let ball={x:W/2,y:H/2,dx:4*(Math.random()>0.5?1:-1),dy:3*(Math.random()>0.5?1:-1)};
let gameOver=false,started=false,winner='';
const keys={};
document.addEventListener('keydown',e=>{keys[e.key]=true;
  if(!started&&(e.key==='Enter'||e.key===' ')){started=true;e.preventDefault();}
  if(gameOver&&(e.key==='Enter'||e.key===' ')){resetGame();e.preventDefault();}
  if(['ArrowUp','ArrowDown'].includes(e.key))e.preventDefault();
});
document.addEventListener('keyup',e=>keys[e.key]=false);
c.addEventListener('click',()=>{if(!started)started=true;else if(gameOver)resetGame();});
c.addEventListener('mousemove',e=>{if(!started||gameOver)return;const r=c.getBoundingClientRect();p1.y=Math.max(5,Math.min(H-PH-5,e.clientY-r.top-PH/2));});

function resetBall(){ball.x=W/2;ball.y=H/2;ball.dx=4*(Math.random()>0.5?1:-1);ball.dy=3*(Math.random()>0.5?1:-1);}
function resetGame(){p1.score=0;ai.score=0;gameOver=false;winner='';resetBall();
  document.getElementById('p1s').textContent='Player: 0';document.getElementById('ais').textContent='AI: 0';}

function update(){
  if(!started||gameOver)return;
  if((keys['ArrowUp']||keys['w'])&&p1.y>5)p1.y-=5;
  if((keys['ArrowDown']||keys['s'])&&p1.y<H-PH-5)p1.y+=5;
  const aiCenter=ai.y+PH/2;const diff=ball.y-aiCenter;
  if(Math.abs(diff)>5)ai.y+=Math.min(Math.abs(diff)*0.07,4)*Math.sign(diff);
  ai.y=Math.max(5,Math.min(H-PH-5,ai.y));
  ball.x+=ball.dx;ball.y+=ball.dy;
  if(ball.y-BALL_R<0){ball.y=BALL_R;ball.dy=Math.abs(ball.dy);beep(440,0.05);}
  if(ball.y+BALL_R>H){ball.y=H-BALL_R;ball.dy=-Math.abs(ball.dy);beep(440,0.05);}
  if(ball.x-BALL_R<=p1.x+PW&&ball.y>=p1.y&&ball.y<=p1.y+PH&&ball.dx<0){
    ball.dx=Math.abs(ball.dx)+0.2;ball.dy+=((ball.y-(p1.y+PH/2))/PH)*4;beep(660,0.07,0.15);}
  if(ball.x+BALL_R>=ai.x&&ball.y>=ai.y&&ball.y<=ai.y+PH&&ball.dx>0){
    ball.dx=-(Math.abs(ball.dx)+0.2);ball.dy+=((ball.y-(ai.y+PH/2))/PH)*4;beep(660,0.07,0.15);}
  if(ball.x<0){ai.score++;document.getElementById('ais').textContent='AI: '+ai.score;beep(220,0.3);resetBall();if(ai.score>=7){gameOver=true;winner='AI Wins!';}}
  if(ball.x>W){p1.score++;document.getElementById('p1s').textContent='Player: '+p1.score;beep(880,0.1);resetBall();if(p1.score>=7){gameOver=true;winner='You Win!';}}
}
function draw(){
  ctx.fillStyle='#000';ctx.fillRect(0,0,W,H);
  ctx.setLineDash([10,10]);ctx.strokeStyle='#333';ctx.lineWidth=2;
  ctx.beginPath();ctx.moveTo(W/2,0);ctx.lineTo(W/2,H);ctx.stroke();ctx.setLineDash([]);
  if(!started){ctx.fillStyle='#fff';ctx.font='bold 28px Courier New';ctx.textAlign='center';
    ctx.fillText('ICE PONG',W/2,H/2-40);ctx.font='16px Courier New';ctx.fillStyle='#aaa';
    ctx.fillText('Arrow Keys / W,S or Mouse to move',W/2,H/2+5);
    ctx.fillStyle='#ff0';ctx.font='bold 18px Courier New';
    ctx.fillText('[Enter] or Click to Start — First to 7!',W/2,H/2+50);ctx.textAlign='left';return;}
  ctx.fillStyle='#fff';ctx.shadowBlur=15;ctx.shadowColor='#fff';
  ctx.beginPath();ctx.arc(ball.x,ball.y,BALL_R,0,Math.PI*2);ctx.fill();ctx.shadowBlur=0;
  ctx.fillStyle='#fff';ctx.shadowBlur=8;ctx.shadowColor='#0ff';
  ctx.fillRect(p1.x,p1.y,PW,PH);ctx.shadowColor='#f0f';ctx.fillRect(ai.x,ai.y,PW,PH);ctx.shadowBlur=0;
  if(gameOver){ctx.fillStyle='rgba(0,0,0,0.7)';ctx.fillRect(0,H/2-70,W,140);
    ctx.fillStyle='#ff0';ctx.font='bold 36px Courier New';ctx.textAlign='center';
    ctx.fillText(winner,W/2,H/2-5);ctx.font='18px Courier New';ctx.fillStyle='#0f0';
    ctx.fillText('[Enter] or Click Restart',W/2,H/2+40);ctx.textAlign='left';}
}
function loop(){update();draw();requestAnimationFrame(loop);}
loop();
</script>
</body>
</html>
"""


def _html_platformer(slug: str) -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ICE Platformer</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box;}
  body{background:#0a1428;display:flex;flex-direction:column;align-items:center;
       justify-content:center;height:100vh;font-family:'Courier New',monospace;color:#ff0;}
  canvas{border:2px solid #ff0;box-shadow:0 0 15px #ff04;cursor:pointer;}
  #hud{width:600px;display:flex;justify-content:space-between;padding:6px 0;font-size:16px;}
</style>
</head>
<body>
<div id="hud"><span id="score">Score: 0</span><span id="coins">Coins: 0</span><span id="lives">❤️❤️❤️</span></div>
<canvas id="c" width="600" height="400"></canvas>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
const W=c.width,H=c.height,G=0.5,JUMP=-11;
const AudioCtx=window.AudioContext||window.webkitAudioContext;
let AC=null;
function beep(f,d,v=0.12,t='sine'){try{if(!AC&&AudioCtx)AC=new AudioCtx();if(!AC)return;const o=AC.createOscillator(),g=AC.createGain();o.connect(g);g.connect(AC.destination);o.type=t;o.frequency.value=f;g.gain.setValueAtTime(v,AC.currentTime);g.gain.exponentialRampToValueAtTime(0.001,AC.currentTime+d);o.start();o.stop(AC.currentTime+d);}catch(e){}}

const keys={};
document.addEventListener('keydown',e=>{keys[e.key]=true;
  if(!started&&(e.key==='Enter'||e.key===' ')){started=true;e.preventDefault();return;}
  if(gameOver&&(e.key==='Enter'||e.key===' ')){resetGame();e.preventDefault();return;}
  if((e.key===' '||e.key==='ArrowUp'||e.key==='w')&&player.onGround){player.vy=JUMP;player.onGround=false;beep(440,0.1);}
  if([' ','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.key))e.preventDefault();
});
document.addEventListener('keyup',e=>keys[e.key]=false);
c.addEventListener('click',()=>{if(!started)started=true;else if(gameOver)resetGame();});

let score=0,coinsCollected=0,lives=3,gameOver=false,started=false,camX=0;

const platforms=[
  {x:0,y:360,w:200,h:40},{x:250,y:310,w:120,h:20},{x:420,y:260,w:100,h:20},
  {x:570,y:310,w:150,h:20},{x:770,y:260,w:120,h:20},{x:940,y:300,w:200,h:20},
  {x:1190,y:250,w:100,h:20},{x:1340,y:290,w:180,h:20},{x:1570,y:240,w:120,h:20},
  {x:1740,y:280,w:200,h:40},
];
const coins=[];
platforms.forEach(p=>{
  for(let i=0;i<Math.floor(p.w/40);i++)
    coins.push({x:p.x+i*40+20,y:p.y-25,r:8,alive:true});
});
const enemies=platforms.slice(1).map(p=>({x:p.x+30,y:p.y-24,w:24,h:24,dx:1.2,onPlatform:p}));

let player={x:60,y:280,w:28,h:36,vx:0,vy:0,onGround:false,color:'#ff0'};

function resetGame(){
  player={x:60,y:280,w:28,h:36,vx:0,vy:0,onGround:false,color:'#ff0'};
  score=0;coinsCollected=0;lives=3;gameOver=false;camX=0;
  coins.forEach(cc=>cc.alive=true);
  enemies.forEach(e=>{e.x=e.onPlatform.x+30;e.dx=1.2;});
  document.getElementById('score').textContent='Score: 0';
  document.getElementById('coins').textContent='Coins: 0';
  document.getElementById('lives').textContent='❤️❤️❤️';
}

function update(){
  if(!started||gameOver)return;
  if(keys['ArrowLeft']||keys['a'])player.vx=-4;
  else if(keys['ArrowRight']||keys['d'])player.vx=4;
  else player.vx*=0.8;
  player.vy=Math.min(player.vy+G,15);
  player.x+=player.vx;player.y+=player.vy;
  player.onGround=false;
  platforms.forEach(p=>{
    if(player.x+player.w>p.x&&player.x<p.x+p.w&&
       player.y+player.h>=p.y&&player.y+player.h<=p.y+p.h+12&&player.vy>=0){
      player.y=p.y-player.h;player.vy=0;player.onGround=true;
    }
  });
  if(player.y>H+100){lives--;document.getElementById('lives').textContent='❤️'.repeat(Math.max(0,lives));beep(200,0.3,0.18,'sawtooth');
    player.x=60;player.y=200;player.vx=0;player.vy=0;camX=0;if(lives<=0){gameOver=true;}}
  camX=Math.max(0,player.x-200);
  coins.filter(cc=>cc.alive).forEach(cc=>{
    if(Math.abs((player.x+player.w/2)-cc.x)<22&&Math.abs((player.y+player.h/2)-cc.y)<24){
      cc.alive=false;coinsCollected++;score+=50;beep(880,0.1,0.15);
      document.getElementById('coins').textContent='Coins: '+coinsCollected;
      document.getElementById('score').textContent='Score: '+score;
    }
  });
  enemies.forEach(e=>{
    e.x+=e.dx;
    if(e.x<e.onPlatform.x||e.x+e.w>e.onPlatform.x+e.onPlatform.w)e.dx*=-1;
    if(player.x+player.w>e.x&&player.x<e.x+e.w&&player.y+player.h>e.y&&player.y<e.y+e.h){
      if(player.vy>0&&player.y+player.h<e.y+e.h*0.6){
        player.vy=-8;score+=100;beep(660,0.15);document.getElementById('score').textContent='Score: '+score;
        e.x=-9999;
      } else {
        lives--;document.getElementById('lives').textContent='❤️'.repeat(Math.max(0,lives));beep(220,0.3,0.18,'sawtooth');
        player.x=60;player.y=200;player.vx=0;player.vy=0;camX=0;if(lives<=0)gameOver=true;
      }
    }
  });
  if(player.x>1900){score+=1000;gameOver=true;document.getElementById('score').textContent='Score: '+score;}
}

function draw(){
  const sky=ctx.createLinearGradient(0,0,0,H);sky.addColorStop(0,'#0a1428');sky.addColorStop(1,'#1a2860');
  ctx.fillStyle=sky;ctx.fillRect(0,0,W,H);
  if(!started){ctx.fillStyle='#ff0';ctx.font='bold 32px Courier New';ctx.textAlign='center';
    ctx.fillText('ICE PLATFORMER',W/2,H/2-50);ctx.font='16px Courier New';ctx.fillStyle='#aa8';
    ctx.fillText('Arrow/WASD to move, Space/Up to jump',W/2,H/2);
    ctx.fillStyle='#0ff';ctx.font='bold 18px Courier New';
    ctx.fillText('[Enter] or Click to Start',W/2,H/2+50);ctx.textAlign='left';return;}
  ctx.save();ctx.translate(-camX,0);
  platforms.forEach(p=>{ctx.fillStyle='#2a4860';ctx.fillRect(p.x,p.y,p.w,p.h);ctx.fillStyle='#3a6880';ctx.fillRect(p.x,p.y,p.w,6);});
  coins.filter(cc=>cc.alive).forEach(cc=>{ctx.fillStyle='#ff0';ctx.shadowBlur=10;ctx.shadowColor='#ff0';ctx.beginPath();ctx.arc(cc.x,cc.y,cc.r,0,Math.PI*2);ctx.fill();ctx.shadowBlur=0;});
  enemies.forEach(e=>{if(e.x<-100)return;ctx.fillStyle='#f04';ctx.fillRect(e.x,e.y,e.w,e.h);ctx.fillStyle='#fff';ctx.fillRect(e.x+4,e.y+4,6,6);ctx.fillRect(e.x+e.w-10,e.y+4,6,6);});
  ctx.fillStyle=player.color;ctx.shadowBlur=10;ctx.shadowColor='#ff0';
  ctx.fillRect(player.x,player.y,player.w,player.h);ctx.shadowBlur=0;
  ctx.restore();
  if(gameOver){ctx.fillStyle='rgba(0,0,0,0.7)';ctx.fillRect(0,H/2-80,W,160);
    ctx.textAlign='center';
    if(player.x>1900){ctx.fillStyle='#ff0';ctx.font='bold 34px Courier New';ctx.fillText('LEVEL COMPLETE! 🏆',W/2,H/2-10);}
    else{ctx.fillStyle='#f44';ctx.font='bold 36px Courier New';ctx.fillText('GAME OVER',W/2,H/2-10);}
    ctx.fillStyle='#0f0';ctx.font='18px Courier New';ctx.fillText('Score: '+score+' | [Enter] or Click Restart',W/2,H/2+40);ctx.textAlign='left';}
}
function loop(){update();draw();requestAnimationFrame(loop);}
loop();
</script>
</body>
</html>
"""


def _html_racing(slug: str) -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ICE Racing</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box;}
  body{background:#1a1a0a;display:flex;flex-direction:column;align-items:center;
       justify-content:center;height:100vh;font-family:'Courier New',monospace;color:#ff0;}
  canvas{border:2px solid #ff0;cursor:pointer;}
  #hud{width:400px;display:flex;justify-content:space-between;padding:6px 0;font-size:16px;}
</style>
</head>
<body>
<div id="hud"><span id="score">Score: 0</span><span id="spd">Speed: 1</span><span id="lives">❤️❤️❤️</span></div>
<canvas id="c" width="400" height="600"></canvas>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
const W=c.width,H=c.height;
const AudioCtx=window.AudioContext||window.webkitAudioContext;
let AC=null;
function beep(f,d,v=0.1,t='sawtooth'){try{if(!AC&&AudioCtx)AC=new AudioCtx();if(!AC)return;const o=AC.createOscillator(),g=AC.createGain();o.connect(g);g.connect(AC.destination);o.type=t;o.frequency.value=f;g.gain.setValueAtTime(v,AC.currentTime);g.gain.exponentialRampToValueAtTime(0.001,AC.currentTime+d);o.start();o.stop(AC.currentTime+d);}catch(e){}}

let player={x:W/2-18,y:H-120,w:36,h:60,speed:5,color:'#f00'};
let obstacles=[],score=0,lives=3,gameOver=false,started=false,roadSpeed=4,spawnTimer=0,roadOffset=0;
const keys={};
document.addEventListener('keydown',e=>{keys[e.key]=true;
  if(!started&&(e.key==='Enter'||e.key===' ')){started=true;e.preventDefault();}
  if(gameOver&&(e.key==='Enter'||e.key===' ')){resetGame();e.preventDefault();}
  if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))e.preventDefault();
});
document.addEventListener('keyup',e=>keys[e.key]=false);
c.addEventListener('click',()=>{if(!started)started=true;else if(gameOver)resetGame();});

const COLORS=['#4488ff','#44ff88','#ff8844','#aa44ff','#44aaff'];
function spawnObstacle(){
  const lane=Math.floor(Math.random()*3);
  const x=80+lane*96;
  obstacles.push({x,y:-80,w:36,h:60,color:COLORS[Math.floor(Math.random()*COLORS.length)]});
}
function resetGame(){player.x=W/2-18;obstacles=[];score=0;lives=3;gameOver=false;roadSpeed=4;roadOffset=0;
  document.getElementById('score').textContent='Score: 0';
  document.getElementById('lives').textContent='❤️❤️❤️';}

function update(){
  if(!started||gameOver)return;
  if((keys['ArrowLeft']||keys['a'])&&player.x>68)player.x-=player.speed;
  if((keys['ArrowRight']||keys['d'])&&player.x<W-106)player.x+=player.speed;
  score++;roadSpeed=4+Math.floor(score/300)*0.5;
  roadOffset=(roadOffset+roadSpeed)%70;
  document.getElementById('score').textContent='Score: '+score;
  document.getElementById('spd').textContent='Speed: '+Math.floor(roadSpeed);
  spawnTimer++;if(spawnTimer>Math.max(30,80-Math.floor(score/200))){spawnTimer=0;spawnObstacle();}
  obstacles=obstacles.filter(o=>{
    o.y+=roadSpeed;
    if(o.x+o.w>player.x&&o.x<player.x+player.w&&o.y+o.h>player.y&&o.y<player.y+player.h){
      lives--;document.getElementById('lives').textContent='❤️'.repeat(Math.max(0,lives));beep(220,0.3);
      o.y=H+100;if(lives<=0)gameOver=true;
    }
    return o.y<H+100;
  });
}
function drawCar(x,y,w,h,color,shadow){
  ctx.fillStyle=color;ctx.shadowBlur=shadow?12:0;ctx.shadowColor=color;
  ctx.fillRect(x,y+h*0.2,w,h*0.6);ctx.fillRect(x+w*0.1,y,w*0.8,h);
  ctx.fillStyle='#111';ctx.fillRect(x+2,y+h*0.1,w*0.3,h*0.2);ctx.fillRect(x+w*0.6,y+h*0.1,w*0.3,h*0.2);
  ctx.fillStyle='#ff8';ctx.fillRect(x,y+h*0.65,w*0.3,h*0.15);ctx.fillRect(x+w*0.65,y+h*0.65,w*0.3,h*0.15);
  ctx.shadowBlur=0;
}
function draw(){
  ctx.fillStyle='#1a1a0a';ctx.fillRect(0,0,W,H);
  ctx.fillStyle='#2a2a1a';ctx.fillRect(60,0,W-120,H);
  ctx.fillStyle='#3a3a2a';ctx.fillRect(60,0,8,H);ctx.fillRect(W-68,0,8,H);
  ctx.setLineDash([40,30]);ctx.lineDashOffset=-roadOffset;ctx.lineWidth=3;
  [152,248].forEach(lx=>{ctx.strokeStyle='rgba(255,220,0,0.45)';ctx.beginPath();ctx.moveTo(lx,0);ctx.lineTo(lx,H);ctx.stroke();});
  ctx.setLineDash([]);ctx.lineDashOffset=0;
  if(!started){ctx.fillStyle='#ff0';ctx.font='bold 28px Courier New';ctx.textAlign='center';
    ctx.fillText('ICE RACING',W/2,H/2-50);ctx.font='16px Courier New';ctx.fillStyle='#aa8';
    ctx.fillText('Arrow Keys / WASD',W/2,H/2);ctx.fillStyle='#0ff';ctx.font='bold 18px Courier New';
    ctx.fillText('[Enter] or Click to Start',W/2,H/2+50);ctx.textAlign='left';return;}
  obstacles.forEach(o=>drawCar(o.x,o.y,o.w,o.h,o.color,false));
  drawCar(player.x,player.y,player.w,player.h,player.color,true);
  if(gameOver){ctx.fillStyle='rgba(0,0,0,0.7)';ctx.fillRect(0,H/2-80,W,160);
    ctx.fillStyle='#f44';ctx.font='bold 36px Courier New';ctx.textAlign='center';
    ctx.fillText('GAME OVER',W/2,H/2-10);ctx.fillStyle='#ff0';ctx.font='18px Courier New';
    ctx.fillText('Score: '+score+' | [Enter] or Click Restart',W/2,H/2+40);ctx.textAlign='left';}
}
function loop(){update();draw();requestAnimationFrame(loop);}
loop();
</script>
</body>
</html>
"""


def _html_puzzle(slug: str) -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ICE 15 Puzzle</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box;}
  body{background:#0a0a1e;display:flex;flex-direction:column;align-items:center;
       justify-content:center;height:100vh;font-family:'Courier New',monospace;color:#0ff;}
  canvas{border:2px solid #0ff;box-shadow:0 0 15px #0ff4;cursor:pointer;}
  #hud{width:400px;display:flex;justify-content:space-between;padding:6px 0;font-size:16px;}
  #msg{font-size:18px;padding:8px;color:#ff0;}
</style>
</head>
<body>
<div id="hud"><span id="moves">Moves: 0</span><span>15-Tile Puzzle</span><span id="best">Best: --</span></div>
<canvas id="c" width="400" height="400"></canvas>
<div id="msg">Click tiles adjacent to the empty space!</div>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
const N=4,CELL=100,W=c.width,H=c.height;
const AudioCtx=window.AudioContext||window.webkitAudioContext;
let AC=null;
function beep(f,d,v=0.08){try{if(!AC&&AudioCtx)AC=new AudioCtx();if(!AC)return;const o=AC.createOscillator(),g=AC.createGain();o.connect(g);g.connect(AC.destination);o.frequency.value=f;g.gain.setValueAtTime(v,AC.currentTime);g.gain.exponentialRampToValueAtTime(0.001,AC.currentTime+d);o.start();o.stop(AC.currentTime+d);}catch(e){}}

let board=[],blankR=N-1,blankC=N-1,moves=0,best=null,solved=false;

function initBoard(){
  board=Array.from({length:N*N},(_,i)=>(i+1)%(N*N));
  blankR=N-1;blankC=N-1;
  for(let i=0;i<500;i++){
    const dirs=[];
    if(blankR>0)dirs.push([-1,0]);if(blankR<N-1)dirs.push([1,0]);
    if(blankC>0)dirs.push([0,-1]);if(blankC<N-1)dirs.push([0,1]);
    const[dr,dc]=dirs[Math.floor(Math.random()*dirs.length)];
    const nr=blankR+dr,nc=blankC+dc;
    board[blankR*N+blankC]=board[nr*N+nc];board[nr*N+nc]=0;
    blankR=nr;blankC=nc;
  }
  moves=0;solved=false;
  document.getElementById('moves').textContent='Moves: 0';
  document.getElementById('msg').textContent='Click tiles to move. Arrange 1-15!';
}

function tryMove(r,col){
  if(solved)return;
  const dr=Math.abs(r-blankR),dc=Math.abs(col-blankC);
  if(!((dr===1&&dc===0)||(dr===0&&dc===1)))return;
  board[blankR*N+blankC]=board[r*N+col];board[r*N+col]=0;blankR=r;blankC=col;
  moves++;document.getElementById('moves').textContent='Moves: '+moves;beep(660,0.07);
  if(board.every((v,i)=>v===(i===N*N-1?0:i+1))){
    solved=true;if(!best||moves<best){best=moves;document.getElementById('best').textContent='Best: '+best;}
    document.getElementById('msg').textContent='🏆 Solved in '+moves+' moves! Click to shuffle.';beep(880,0.4,0.2);
  }
}
c.addEventListener('click',e=>{
  const rect=c.getBoundingClientRect();
  const col=Math.floor((e.clientX-rect.left)/CELL),row=Math.floor((e.clientY-rect.top)/CELL);
  if(solved){initBoard();return;}
  if(row>=0&&row<N&&col>=0&&col<N)tryMove(row,col);
});

function draw(){
  ctx.fillStyle='#0a0a1e';ctx.fillRect(0,0,W,H);
  for(let r=0;r<N;r++){
    for(let cc=0;cc<N;cc++){
      const v=board[r*N+cc];const x=cc*CELL,y=r*CELL;
      if(v===0){ctx.fillStyle='#111';ctx.fillRect(x+2,y+2,CELL-4,CELL-4);continue;}
      const isCorrect=(v===r*N+cc+1);
      ctx.fillStyle=isCorrect?'#0a3a2a':'#0a1a3a';ctx.fillRect(x+2,y+2,CELL-4,CELL-4);
      ctx.fillStyle='#1a2a4a';ctx.fillRect(x+2,y+2,CELL-4,CELL/4);
      ctx.strokeStyle=isCorrect?'#0f8':'#0ff';ctx.lineWidth=1.5;
      ctx.strokeRect(x+2,y+2,CELL-4,CELL-4);
      ctx.fillStyle=isCorrect?'#0f8':'#0ff';ctx.font='bold 28px Courier New';ctx.textAlign='center';ctx.textBaseline='middle';
      ctx.fillText(v,x+CELL/2,y+CELL/2);
    }
  }
  ctx.textAlign='left';ctx.textBaseline='alphabetic';
  if(solved){ctx.fillStyle='rgba(0,0,0,0.55)';ctx.fillRect(0,0,W,H);
    ctx.fillStyle='#ff0';ctx.font='bold 32px Courier New';ctx.textAlign='center';
    ctx.fillText('🏆 SOLVED!',W/2,H/2);ctx.textAlign='left';}
}
function loop(){draw();requestAnimationFrame(loop);}
initBoard();loop();
</script>
</body>
</html>
"""


def _html_memory_match(slug: str) -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ICE Memory Match</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box;}
  body{background:#0e0e1a;display:flex;flex-direction:column;align-items:center;
       justify-content:center;height:100vh;font-family:'Courier New',monospace;color:#0ff;}
  canvas{border:2px solid #0ff;box-shadow:0 0 15px #0ff4;cursor:pointer;}
  #hud{width:480px;display:flex;justify-content:space-between;padding:6px 0;font-size:16px;}
</style>
</head>
<body>
<div id="hud"><span id="moves">Flips: 0</span><span id="matched">Matched: 0/8</span><span id="best">Best: --</span></div>
<canvas id="c" width="480" height="480"></canvas>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
const N=4,CELL=120,W=c.width,H=c.height;
const AudioCtx=window.AudioContext||window.webkitAudioContext;
let AC=null;
function beep(f,d,v=0.1){try{if(!AC&&AudioCtx)AC=new AudioCtx();if(!AC)return;const o=AC.createOscillator(),g=AC.createGain();o.connect(g);g.connect(AC.destination);o.frequency.value=f;g.gain.setValueAtTime(v,AC.currentTime);g.gain.exponentialRampToValueAtTime(0.001,AC.currentTime+d);o.start();o.stop(AC.currentTime+d);}catch(e){}}

const EMOJIS=['🌟','🎮','🚀','🦄','🎸','🎯','💎','🌈'];
let cards=[],flipped=[],matched=[],flips=0,busy=false,best=null,won=false;

function init(){
  const vals=[...EMOJIS,...EMOJIS].sort(()=>Math.random()-0.5);
  cards=vals.map((v,i)=>({v,flipped:false,matched:false,row:Math.floor(i/N),col:i%N}));
  flipped=[];matched=[];flips=0;busy=false;won=false;
  document.getElementById('moves').textContent='Flips: 0';
  document.getElementById('matched').textContent='Matched: 0/8';
}

document.addEventListener('keydown',e=>{if(won&&(e.key==='Enter'||e.key===' '))init();});
c.addEventListener('click',e=>{
  if(won){init();return;}
  if(busy)return;
  const r=c.getBoundingClientRect();
  const col=Math.floor((e.clientX-r.left)/CELL),row=Math.floor((e.clientY-r.top)/CELL);
  const idx=row*N+col;
  if(idx<0||idx>=cards.length)return;
  const card=cards[idx];
  if(card.flipped||card.matched||flipped.length>=2)return;
  card.flipped=true;flipped.push(idx);flips++;
  document.getElementById('moves').textContent='Flips: '+flips;
  beep(660,0.08,0.1);
  if(flipped.length===2){
    busy=true;
    if(cards[flipped[0]].v===cards[flipped[1]].v){
      setTimeout(()=>{
        flipped.forEach(i=>{cards[i].matched=true;matched.push(i);});
        flipped=[];busy=false;
        document.getElementById('matched').textContent='Matched: '+matched.length/2+'/8';
        beep(880,0.2,0.15);
        if(matched.length===cards.length){
          won=true;
          if(!best||flips<best){best=flips;document.getElementById('best').textContent='Best: '+best;}
        }
      },450);
    } else {
      setTimeout(()=>{flipped.forEach(i=>cards[i].flipped=false);flipped=[];busy=false;beep(220,0.1);},750);
    }
  }
});

function draw(){
  ctx.fillStyle='#0e0e1a';ctx.fillRect(0,0,W,H);
  cards.forEach(card=>{
    const x=card.col*CELL+6,y=card.row*CELL+6,w=CELL-12,h=CELL-12;
    if(card.matched){
      ctx.fillStyle='#0a2a1a';ctx.fillRect(x,y,w,h);
      ctx.strokeStyle='#0f8';ctx.lineWidth=2;ctx.strokeRect(x,y,w,h);
      ctx.font='44px serif';ctx.textAlign='center';ctx.textBaseline='middle';
      ctx.fillText(card.v,x+w/2,y+h/2);
    } else if(card.flipped){
      const bg=ctx.createLinearGradient(x,y,x,y+h);bg.addColorStop(0,'#1a2a4a');bg.addColorStop(1,'#0a1a3a');
      ctx.fillStyle=bg;ctx.fillRect(x,y,w,h);
      ctx.strokeStyle='#0ff';ctx.lineWidth=2;ctx.strokeRect(x,y,w,h);
      ctx.font='44px serif';ctx.textAlign='center';ctx.textBaseline='middle';
      ctx.fillText(card.v,x+w/2,y+h/2);
    } else {
      const bg=ctx.createLinearGradient(x,y,x+w,y+h);bg.addColorStop(0,'#1a1a3a');bg.addColorStop(1,'#0a0a2a');
      ctx.fillStyle=bg;ctx.fillRect(x,y,w,h);
      ctx.strokeStyle='#0ff4';ctx.lineWidth=1.5;ctx.strokeRect(x,y,w,h);
      ctx.fillStyle='#0ff3';ctx.font='28px Courier New';ctx.textAlign='center';ctx.textBaseline='middle';
      ctx.fillText('?',x+w/2,y+h/2);
    }
  });
  ctx.textAlign='left';ctx.textBaseline='alphabetic';
  if(won){
    ctx.fillStyle='rgba(0,0,0,0.75)';ctx.fillRect(0,H/2-75,W,150);
    ctx.fillStyle='#0f8';ctx.font='bold 34px Courier New';ctx.textAlign='center';
    ctx.fillText('🏆 ALL MATCHED!',W/2,H/2-15);
    ctx.fillStyle='#ff0';ctx.font='18px Courier New';
    ctx.fillText('Flips: '+flips+' | Click or [Enter] Again',W/2,H/2+35);
    ctx.textAlign='left';
  }
}
function loop(){draw();requestAnimationFrame(loop);}
init();loop();
</script>
</body>
</html>
"""


def _html_runner_3d(slug: str) -> str:
    """Offline-safe 3D Perspective Lane Runner & Coin Collector (Canvas 3D projection)."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>ICE 3D Coin Runner</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box;}
  body{background:#050814;display:flex;flex-direction:column;align-items:center;
       justify-content:center;height:100vh;font-family:'Courier New',monospace;color:#0ff;}
  canvas{border:2px solid #0ff;box-shadow:0 0 24px #0ff4;cursor:pointer;}
  #hud{width:640px;display:flex;justify-content:space-between;padding:6px 0;font-size:16px;}
</style>
</head>
<body>
<div id="hud"><span id="score">Score: 0</span><span id="coins">Coins: 0</span><span id="best">Best: 0</span></div>
<canvas id="c" width="640" height="480"></canvas>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
const W=c.width,H=c.height,HORIZON=170,FOV=260;
const AudioCtx=window.AudioContext||window.webkitAudioContext;
let AC=null;
function beep(f,d,v=0.12,t='sine'){try{if(!AC&&AudioCtx)AC=new AudioCtx();if(!AC)return;const o=AC.createOscillator(),g=AC.createGain();o.connect(g);g.connect(AC.destination);o.type=t;o.frequency.value=f;g.gain.setValueAtTime(v,AC.currentTime);g.gain.exponentialRampToValueAtTime(0.001,AC.currentTime+d);o.start();o.stop(AC.currentTime+d);}catch(e){}}

let lane=1,targetX=0,playerX=0,playerY=0,vy=0,onGround=true;
let speed=0.22,dist=0,score=0,coins=0,best=0,started=false,gameOver=false;
let items=[],particles=[],spawnZ=18;

function laneX(l){return (l-1)*2.4;}
function resetGame(){
  lane=1;targetX=0;playerX=0;playerY=0;vy=0;onGround=true;
  speed=0.22;dist=0;score=0;coins=0;gameOver=false;started=true;
  items=[];particles=[];spawnZ=16;
  document.getElementById('score').textContent='Score: 0';
  document.getElementById('coins').textContent='Coins: 0';
}

document.addEventListener('keydown',e=>{
  if(!started&&(e.key==='Enter'||e.key===' ')){resetGame();e.preventDefault();return;}
  if(gameOver&&(e.key==='Enter'||e.key===' ')){resetGame();e.preventDefault();return;}
  if(!started||gameOver)return;
  if((e.key==='ArrowLeft'||e.key==='a')&&lane>0){lane--;targetX=laneX(lane);beep(360,0.04);}
  if((e.key==='ArrowRight'||e.key==='d')&&lane<2){lane++;targetX=laneX(lane);beep(360,0.04);}
  if((e.key==='ArrowUp'||e.key==='w'||e.key===' ')&&onGround){vy=0.26;onGround=false;beep(520,0.09);e.preventDefault();}
});
c.addEventListener('click',()=>{if(!started||gameOver)resetGame();});

function project(x,y,z){
  const scale=FOV/Math.max(0.5,z);
  return {sx:W/2+x*scale, sy:HORIZON+(2.2-y)*scale, scale};
}

function spawnRow(){
  const kind=Math.random();
  const l=Math.floor(Math.random()*3);
  if(kind<0.55){
    for(let k=0;k<3;k++)
      items.push({type:'coin',lane:l,x:laneX(l),y:0.6,z:18+k*1.6,rot:k});
  } else {
    items.push({type:'obs',lane:l,x:laneX(l),y:0.0,z:19});
    if(Math.random()<0.5){
      const cl=(l+1+Math.floor(Math.random()*2))%3;
      items.push({type:'coin',lane:cl,x:laneX(cl),y:0.6,z:19,rot:0});
    }
  }
}

function update(){
  if(!started||gameOver)return;
  playerX+=(targetX-playerX)*0.22;
  if(!onGround){
    playerY+=vy;vy-=0.016;
    if(playerY<=0){playerY=0;vy=0;onGround=true;}
  }
  dist+=speed;
  speed=Math.min(0.45,0.22+score*0.00008);
  score+=1;
  document.getElementById('score').textContent='Score: '+score;
  spawnZ-=speed;
  if(spawnZ<=12){spawnRow();spawnZ=16;}

  for(let i=items.length-1;i>=0;i--){
    const it=items[i];
    it.z-=speed;
    it.rot=(it.rot||0)+0.1;
    if(it.z<2.5&&it.z>1.1){
      if(Math.abs(playerX-it.x)<1.0){
        if(it.type==='coin'&&Math.abs(playerY-0.3)<1.2){
          coins++;score+=50;beep(880,0.08,0.14);
          document.getElementById('coins').textContent='Coins: '+coins;
          for(let p=0;p<6;p++)particles.push({x:W/2,y:H-90,dx:(Math.random()-0.5)*5,dy:(Math.random()-0.5)*5,life:1,col:'#ff0'});
          items.splice(i,1);continue;
        }
        if(it.type==='obs'&&playerY<0.9){
          gameOver=true;beep(160,0.35,0.2,'sawtooth');
          if(score>best){best=score;document.getElementById('best').textContent='Best: '+best;}
          break;
        }
      }
    }
    if(it.z<0.6)items.splice(i,1);
  }
  particles=particles.filter(p=>{p.x+=p.dx;p.y+=p.dy;p.life-=0.05;return p.life>0;});
}

function draw(){
  const sky=ctx.createLinearGradient(0,0,0,HORIZON);
  sky.addColorStop(0,'#040615');sky.addColorStop(1,'#142450');
  ctx.fillStyle=sky;ctx.fillRect(0,0,W,HORIZON);
  const gnd=ctx.createLinearGradient(0,HORIZON,0,H);
  gnd.addColorStop(0,'#081020');gnd.addColorStop(1,'#02050c');
  ctx.fillStyle=gnd;ctx.fillRect(0,HORIZON,W,H-HORIZON);

  // 3D Track Edges & Lane Grid
  const pTL=project(-3.8,0,22),pTR=project(3.8,0,22),pBL=project(-3.8,0,1),pBR=project(3.8,0,1);
  ctx.fillStyle='#101a34';
  ctx.beginPath();ctx.moveTo(pTL.sx,pTL.sy);ctx.lineTo(pTR.sx,pTR.sy);ctx.lineTo(pBR.sx,pBR.sy);ctx.lineTo(pBL.sx,pBL.sy);ctx.closePath();ctx.fill();
  ctx.strokeStyle='#0ff';ctx.lineWidth=2;
  ctx.beginPath();ctx.moveTo(pTL.sx,pTL.sy);ctx.lineTo(pBL.sx,pBL.sy);ctx.moveTo(pTR.sx,pTR.sy);ctx.lineTo(pBR.sx,pBR.sy);ctx.stroke();

  [-1.2,1.2].forEach(lx=>{
    const a=project(lx,0,22),b=project(lx,0,1);
    ctx.strokeStyle='rgba(0,255,255,0.35)';ctx.lineWidth=1.5;
    ctx.beginPath();ctx.moveTo(a.sx,a.sy);ctx.lineTo(b.sx,b.sy);ctx.stroke();
  });
  // Horizontal perspective depth stripes
  for(let z=1;z<20;z+=2){
    const zz=z-(dist%2);if(zz<0.8)continue;
    const l=project(-3.8,0,zz),r=project(3.8,0,zz);
    ctx.strokeStyle='rgba(0,255,255,0.18)';ctx.lineWidth=1;
    ctx.beginPath();ctx.moveTo(l.sx,l.sy);ctx.lineTo(r.sx,r.sy);ctx.stroke();
  }

  if(!started){
    ctx.fillStyle='#0ff';ctx.font='bold 34px Courier New';ctx.textAlign='center';
    ctx.fillText('ICE 3D COIN RUNNER',W/2,H/2-50);
    ctx.font='16px Courier New';ctx.fillStyle='#8ff';
    ctx.fillText('Left / Right (A / D) to switch lanes, Space / Up to Jump',W/2,H/2);
    ctx.fillStyle='#ff0';ctx.font='bold 18px Courier New';
    ctx.fillText('[Enter] or Click to Run!',W/2,H/2+45);ctx.textAlign='left';return;
  }

  // Painter's sort back-to-front
  const sorted=[...items].sort((a,b)=>b.z-a.z);
  sorted.forEach(it=>{
    const p=project(it.x,it.y,it.z);
    if(it.type==='coin'){
      const rx=Math.max(3,Math.abs(Math.cos(it.rot))*0.42*p.scale);
      const ry=0.42*p.scale;
      ctx.fillStyle='#ffd700';ctx.shadowBlur=10;ctx.shadowColor='#ff0';
      ctx.beginPath();ctx.ellipse(p.sx,p.sy-ry,rx,ry,0,0,Math.PI*2);ctx.fill();
      ctx.shadowBlur=0;
    } else {
      const bw=1.1*p.scale,bh=1.15*p.scale;
      ctx.fillStyle='#d22';ctx.fillRect(p.sx-bw/2,p.sy-bh,bw,bh);
      ctx.fillStyle='#f66';ctx.fillRect(p.sx-bw/2,p.sy-bh,bw,bh*0.25);
      ctx.strokeStyle='#fff4';ctx.strokeRect(p.sx-bw/2,p.sy-bh,bw,bh);
    }
  });

  // 3D Player cube at z=1.8
  const pp=project(playerX,playerY,1.8);
  const pw=0.85*pp.scale,ph=1.1*pp.scale;
  ctx.fillStyle='#0ff';ctx.shadowBlur=14;ctx.shadowColor='#0ff';
  ctx.fillRect(pp.sx-pw/2,pp.sy-ph,pw,ph);
  ctx.fillStyle='#9ff';ctx.fillRect(pp.sx-pw/2,pp.sy-ph,pw,ph*0.24);
  ctx.shadowBlur=0;

  particles.forEach(p=>{ctx.globalAlpha=p.life;ctx.fillStyle=p.col;ctx.fillRect(p.x,p.y,5,5);});
  ctx.globalAlpha=1;

  if(gameOver){
    ctx.fillStyle='rgba(0,0,0,0.72)';ctx.fillRect(0,H/2-80,W,160);
    ctx.fillStyle='#f44';ctx.font='bold 38px Courier New';ctx.textAlign='center';
    ctx.fillText('CRASHED!',W/2,H/2-15);
    ctx.fillStyle='#ff0';ctx.font='18px Courier New';
    ctx.fillText('Score: '+score+' | Coins: '+coins+' | [Enter] Restart',W/2,H/2+35);ctx.textAlign='left';
  }
}
function loop(){update();draw();requestAnimationFrame(loop);}
loop();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Python / Pygame + Built-in Tkinter Fallback Mini-Game
# ---------------------------------------------------------------------------

def _pygame_snake_code(slug: str) -> str:
    """Standalone Python Snake game using Pygame with automatic Tkinter GUI fallback."""
    return '''#!/usr/bin/env python3
"""
ICE Snake Game - Python Desktop Edition
Uses Pygame if installed; otherwise launches automatically with Python's built-in Tkinter GUI.
Run with: python snake.py
"""
import random
import sys

try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False


def run_pygame():
    pygame.init()
    W, H = 600, 600
    CELL = 20
    COLS, ROWS = W // CELL, H // CELL
    FPS_BASE = 10

    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("ICE Snake (Pygame)")
    clock = pygame.time.Clock()
    font_big = pygame.font.SysFont("Courier", 42, bold=True)
    font_med = pygame.font.SysFont("Courier", 24)
    font_small = pygame.font.SysFont("Courier", 18)

    def new_food(snake):
        while True:
            pos = (random.randint(0, COLS - 1), random.randint(0, ROWS - 1))
            if pos not in snake:
                return pos

    snake = [(COLS // 2, ROWS // 2)]
    direction = (1, 0)
    next_dir = (1, 0)
    food = new_food(snake)
    score = 0
    best = 0
    fps = FPS_BASE
    game_over = False

    while True:
        clock.tick(fps)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT and direction != (1, 0):
                    next_dir = (-1, 0)
                elif event.key == pygame.K_RIGHT and direction != (-1, 0):
                    next_dir = (1, 0)
                elif event.key == pygame.K_UP and direction != (0, 1):
                    next_dir = (0, -1)
                elif event.key == pygame.K_DOWN and direction != (0, -1):
                    next_dir = (0, 1)
                elif event.key == pygame.K_r and game_over:
                    snake = [(COLS // 2, ROWS // 2)]
                    direction = (1, 0)
                    next_dir = (1, 0)
                    food = new_food(snake)
                    score = 0
                    fps = FPS_BASE
                    game_over = False
                elif event.key == pygame.K_q:
                    pygame.quit()
                    sys.exit()

        if not game_over:
            direction = next_dir
            head = (snake[0][0] + direction[0], snake[0][1] + direction[1])
            if head[0] < 0 or head[0] >= COLS or head[1] < 0 or head[1] >= ROWS or head in snake:
                game_over = True
                best = max(best, score)
            else:
                snake.insert(0, head)
                if head == food:
                    score += 10
                    fps = min(FPS_BASE + score // 50, 25)
                    food = new_food(snake)
                else:
                    snake.pop()

        screen.fill((0, 0, 0))
        pygame.draw.ellipse(screen, (220, 30, 30), (food[0] * CELL + 2, food[1] * CELL + 2, CELL - 4, CELL - 4))
        for i, (sx, sy) in enumerate(snake):
            col = (0, 220, 0) if i == 0 else (0, 150, 0)
            pygame.draw.rect(screen, col, (sx * CELL + 1, sy * CELL + 1, CELL - 2, CELL - 2))
        screen.blit(font_med.render(f"Score: {score}  Best: {best}", True, (255, 220, 0)), (10, 10))
        if game_over:
            screen.blit(font_big.render("GAME OVER", True, (220, 30, 30)), (W // 2 - 120, H // 2 - 40))
            screen.blit(font_small.render("[R] Restart   [Q] Quit", True, (255, 255, 255)), (W // 2 - 110, H // 2 + 20))
        pygame.display.flip()


def run_tkinter():
    import tkinter as tk

    W, H, CELL = 420, 420, 20
    COLS, ROWS = W // CELL, H // CELL
    root = tk.Tk()
    root.title("ICE Snake (Python Tkinter)")
    root.resizable(False, False)
    canvas = tk.Canvas(root, width=W, height=H, bg="#111111", highlightthickness=0)
    canvas.pack()

    state = {
        "snake": [(10, 10)],
        "dir": (1, 0),
        "next_dir": (1, 0),
        "food": (5, 5),
        "score": 0,
        "best": 0,
        "over": False,
    }

    def place_food():
        while True:
            p = (random.randint(0, COLS - 1), random.randint(0, ROWS - 1))
            if p not in state["snake"]:
                state["food"] = p
                return

    def on_key(e):
        k = e.keysym
        d = state["dir"]
        if k in ("Left", "a") and d != (1, 0):
            state["next_dir"] = (-1, 0)
        elif k in ("Right", "d") and d != (-1, 0):
            state["next_dir"] = (1, 0)
        elif k in ("Up", "w") and d != (0, 1):
            state["next_dir"] = (0, -1)
        elif k in ("Down", "s") and d != (0, -1):
            state["next_dir"] = (0, 1)
        elif k in ("r", "R", "Return") and state["over"]:
            state["snake"] = [(10, 10)]
            state["dir"] = (1, 0)
            state["next_dir"] = (1, 0)
            state["score"] = 0
            state["over"] = False
            place_food()

    root.bind("<Key>", on_key)

    def tick():
        if not state["over"]:
            state["dir"] = state["next_dir"]
            hx, hy = state["snake"][0]
            dx, dy = state["dir"]
            head = (hx + dx, hy + dy)
            if head[0] < 0 or head[0] >= COLS or head[1] < 0 or head[1] >= ROWS or head in state["snake"]:
                state["over"] = True
                state["best"] = max(state["best"], state["score"])
            else:
                state["snake"].insert(0, head)
                if head == state["food"]:
                    state["score"] += 10
                    place_food()
                else:
                    state["snake"].pop()

        canvas.delete("all")
        fx, fy = state["food"]
        canvas.create_oval(fx * CELL + 2, fy * CELL + 2, (fx + 1) * CELL - 2, (fy + 1) * CELL - 2, fill="#ff3333")
        for i, (sx, sy) in enumerate(state["snake"]):
            canvas.create_rectangle(
                sx * CELL + 1, sy * CELL + 1, (sx + 1) * CELL - 1, (sy + 1) * CELL - 1,
                fill="#00ff66" if i == 0 else "#00aa44", outline=""
            )
        canvas.create_text(10, 12, anchor="w", fill="#ffdd00", font=("Courier", 12, "bold"),
                           text=f"Score: {state['score']}  Best: {state['best']}")
        if state["over"]:
            canvas.create_text(W // 2, H // 2 - 12, fill="#ff4444", font=("Courier", 24, "bold"), text="GAME OVER")
            canvas.create_text(W // 2, H // 2 + 18, fill="#ffffff", font=("Courier", 12), text="[R] or [Enter] to Restart")
        root.after(110, tick)

    place_food()
    tick()
    root.mainloop()


if __name__ == "__main__":
    if HAS_PYGAME:
        run_pygame()
    else:
        run_tkinter()
'''


# ---------------------------------------------------------------------------
# AI Custom Game Codegen (Groq -> Gemini -> OpenRouter)
# ---------------------------------------------------------------------------

_GAME_AI_HTML_SYSTEM = """\
You are an expert HTML5 Canvas game developer.
Generate a COMPLETE, self-contained, immediately playable HTML5 Canvas mini-game.

STRICT RULES:
1. Output ONLY raw HTML starting with <!DOCTYPE html>. NO markdown fences. NO explanations.
2. Zero external dependencies — NO <script src="http...">, NO CDNs, NO external images or audio files.
3. Include a crisp HUD (Score, Lives/Best), start screen, Game Over screen, and [Enter]/Click restart loop.
4. Support smooth keyboard (Arrow keys / WASD / Space) and/or mouse controls.
5. Include lightweight Web Audio API sound effects (wrapped in try/catch).
6. Make sure the JavaScript is 100% valid ES6 with zero syntax errors.
"""


def generate_game_code_ai(instruction: str, target_format: str = "html", max_attempts: int = 3) -> str:
    """
    Generate a full custom playable game using ICE's AI codegen chain with multi-pass
    self-repair (feeding Node.js `--check` / HTML validation errors back to the AI).
    """
    from ice.blender_ai_codegen import _fetch_code_from_ai, _strip_fences

    if target_format == "python":
        raise RuntimeError("AI Python desktop game codegen uses validated built-in template")

    system_prompt = _GAME_AI_HTML_SYSTEM
    try:
        from ice.skills_loader import SkillRegistry
        skill_ctx = SkillRegistry().build_active_prompt(f"ai game builder html5 game {instruction}", top_k=1)
        if skill_ctx:
            system_prompt = f"{system_prompt}\n\n{skill_ctx}"
    except Exception:
        pass

    user_msg = (
        f"Build a fun, polished, responsive HTML5 Canvas game for this request:\n{instruction}\n\n"
        "Requirements: single self-contained HTML file with <canvas>, score/HUD, Web Audio SFX, "
        "start/game-over/restart loop, keyboard+mouse support, NO external CDNs."
    )
    last_err = ""
    for attempt in range(1, max(1, max_attempts) + 1):
        prompt_in = user_msg if attempt == 1 else (
            user_msg
            + f"\n\nCRITICAL FIX REQUIRED (attempt {attempt}/{max_attempts}): Previous HTML/JS failed validation:\n"
            f"{last_err[:800]}\nFix all JS syntax errors and remove any external CDN links. Output ONLY raw HTML."
        )
        raw = _fetch_code_from_ai(system_prompt, prompt_in)
        if not raw:
            last_err = "All AI providers failed to return game code"
            continue

        html = _strip_fences(raw)
        m = re.search(r"<!DOCTYPE\s+html|<html", html, re.I)
        if m and m.start() > 0:
            html = html[m.start():]

        ok, err = validate_html_game(html)
        if ok:
            return html
        last_err = err
        logger.warning(f"[GameBuilder AI] Attempt {attempt}/{max_attempts} failed validation: {err[:200]}")

    raise RuntimeError(f"[GameBuilder AI] Generated game failed validation after {max_attempts} attempts: {last_err[:300]}")


# ---------------------------------------------------------------------------
# Template dispatch table
# ---------------------------------------------------------------------------

_HTML_TEMPLATES: dict[str, Callable[[str], str]] = {
    "space_shooter": _html_space_shooter,
    "snake":         _html_snake,
    "breakout":      _html_breakout,
    "pong":          _html_pong,
    "platformer":    _html_platformer,
    "racing":        _html_racing,
    "puzzle":        _html_puzzle,
    "memory_match":  _html_memory_match,
    "runner_3d":     _html_runner_3d,
}


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def build_game(
    instruction: str,
    output_dir: str = r"D:\ice\outputs\games",
    open_browser: bool = True,
    prefer_ai: bool = True,
) -> dict[str, Any]:
    """
    Generate and optionally launch a playable game from a natural language instruction.

    Returns:
        dict with: success, game_path, game_type, message (plus optional script_code)
    """
    output_dir_p = Path(output_dir)
    output_dir_p.mkdir(parents=True, exist_ok=True)

    game_type = detect_game_type(instruction)
    slug = re.sub(r"[^a-z0-9]+", "_", instruction.lower())[:30].strip("_") or game_type
    logger.info(f"[GameBuilder] Detected game type: {game_type} for: {instruction!r}")

    result: dict[str, Any] = {
        "success": False,
        "game_path": "",
        "game_type": game_type,
        "message": "",
    }

    try:
        if game_type == "blender_3d_game":
            from ice.blender_generator import build_pro_blender_script
            script_code = build_pro_blender_script(
                f"create a gaming world in blender: {instruction}", use_ai=prefer_ai
            )
            game_path = output_dir_p / f"{slug}_blender_game.py"
            game_path.write_text(script_code, encoding="utf-8")
            result["success"] = True
            result["game_path"] = str(game_path)
            result["script_code"] = script_code
            result["message"] = f"3D Blender interactive game script saved to {game_path}"
            return result

        if game_type == "pygame_snake":
            py_code = _pygame_snake_code(slug)
            ok, err = validate_python_game(py_code)
            if not ok:
                raise RuntimeError(f"Python game validation failed: {err}")
            game_path = output_dir_p / f"{slug}.py"
            game_path.write_text(py_code, encoding="utf-8")
            result["success"] = True
            result["game_path"] = str(game_path)
            result["message"] = (
                f"Python Snake game saved to {game_path}\n"
                f"Run with: python {game_path}"
            )
            logger.success(f"[GameBuilder] ✓ Python game saved: {game_path}")
            return result

        # HTML5 Canvas / 3D Runner Web Game — AI-first for ALL requests (templates are fallback only)
        html_content: str | None = None
        if prefer_ai:
            try:
                html_content = generate_game_code_ai(instruction, target_format="html")
                result["generated_by"] = "ai"
                logger.success(f"[GameBuilder] ✓ AI HTML5 game validated ({len(html_content)} bytes) for {game_type}")
            except Exception as ai_exc:
                logger.warning(f"[GameBuilder] AI codegen skipped/failed ({ai_exc!r}); falling back to {game_type} template")
                if game_type == "custom":
                    game_type = "space_shooter"
                    result["game_type"] = game_type

        if html_content is None:
            template_fn = _HTML_TEMPLATES.get(game_type, _html_space_shooter)
            html_content = template_fn(slug)
            result["generated_by"] = "template_fallback"

        ok, err = validate_html_game(html_content)
        if not ok:
            raise RuntimeError(f"HTML5 game validation failed: {err}")

        game_path = output_dir_p / f"{slug}.html"
        game_path.write_text(html_content, encoding="utf-8")
        result["success"] = True
        result["game_path"] = str(game_path)
        result["message"] = f"Game saved to {game_path}"
        logger.success(f"[GameBuilder] ✓ HTML5 game saved: {game_path}")

        if open_browser:
            try:
                abs_uri = game_path.resolve().as_uri()
                chrome_paths = [
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
                ]
                launched = False
                for cp in chrome_paths:
                    if os.path.exists(cp):
                        subprocess.Popen([cp, "--no-default-browser-check", "--no-first-run", abs_uri])
                        launched = True
                        break
                if not launched:
                    webbrowser.open(abs_uri)
                result["message"] += " — opened in browser."
                logger.info(f"[GameBuilder] Opened game in browser: {abs_uri}")
            except Exception as e:
                logger.warning(f"[GameBuilder] Could not auto-open browser: {e}")
                result["message"] += f" — open manually: {game_path}"

    except Exception as exc:
        result["message"] = f"Game generation error: {exc}"
        logger.error(f"[GameBuilder] Error: {exc}")

    return result
