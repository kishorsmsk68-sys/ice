# ICE Idea Bank

Persistent memory of product, architecture, and feature ideas for ICE (`D:\ice`).
When asked **"what are my previous ideas?"**, read this file first.

---

## 1. Social / Media Plugin Brain ($0 Edition)
- **Added:** 2026-12-14
- **Status:** Idea / Planned (Milestone 7)
- **Goal:** Add a `social` brain (`brains/social.yaml`, isolated `brain_social_v1` namespace) to monitor/summarize content from YouTube, Instagram, and other platforms, help control/draft replies, and turn approved interactions into training data for `ice-qwen` — at **$0 API cost**.
- **Safe & $0 Implementation Plan:**
  - **YouTube ($0):** Poll public channel Atom/RSS feeds (`youtube.com/feeds/videos.xml?channel_id=...`), use YouTube Data API v3 free quota (10,000 units/day), or summarize pasted video links/transcripts locally.
  - **Instagram & Other Socials ($0, Ban-Safe):** Avoid 24/7 headless scraping or automated likes/follows/comments (high ban/CAPTCHA risk). Instead use:
    1. Official JSON exports (*Download Your Information* / *Google Takeout*) for offline curation.
    2. An active **"Send to ICE" bookmarklet/hotkey** that sends only the currently viewed post/video to `POST /route`.
  - **Approval Gate & Security:** `social.feed.summarize` and `social.reply.draft` run automatically; `social.reply.send` / `social.post.publish` enter `WAITING` and require `/approve`. External content is quarantined (`tainted=True`) in `KnowledgeStore` to prevent prompt injection.
  - **Training Loop ($0):** Export only **user-approved/edited drafts** (redacted via `redact_dict`) to JSONL for periodic fine-tuning on Google Colab / Kaggle Free GPU.

---

## 2. ICE Cloud 2.0 ($0 Render Control Plane + Laptop Bridge)
- **Added:** 2026-12-13
- **Status:** Live (`https://ice-cloud-2.onrender.com`)
- **Goal:** Run an authenticated, zero-trust multi-brain control plane (`system`, `research`, `whatsapp`, `blender`) on $0 hosting (Render Free Docker) while keeping local GUI/heavy inference on the Windows laptop (`ice/cloud_bridge.py`).
- **Next Upgrade Ideas:**
  - Connect a free external Postgres (Neon/Supabase Free) so cloud job history persists across Render Free restarts/sleeps.
  - Add `--lite` / `ICE_LITE_MODE=1` to `ice/agent.py` to skip MediaPipe camera + screen SSIM when running purely as a cloud bridge.

---

## 3. Continuous Self-Improving QLoRA Loop (Colab / Kaggle)
- **Added:** 2026-12-07
- **Status:** Planned / Partial (`ICE_Qwen_Colab_Trainer.ipynb`)
- **Goal:** Automatically collect successful/corrected trajectories (redacted JSONL) when local `ice-qwen` falls short, and fine-tune adapters on free Colab/Kaggle T4 GPUs.

---

## 4. AI Anime Movie Director & Visual Critic (Production Engine)
- **Added:** 2026-12-20
- **Status:** Built (`ice/director_engine.py`, `ice/threejs_studio.py`, `ice/anatomy_canon.py`, `ice/meta_prompts.py`)
- **Goal:** Give ICE's own brain reusable, production-style capability to plan multi-shot anime/3D shorts (`shots.json`), enforce measured human anatomy canons & architectural PBR ratios, self-critique rendered frames (grounding, scale, exposure, contrast), and switch between PBR and Anime Toon cel-shading.
- **Next Upgrade Ideas:**
  - Integrate DWPose / Depth-Anything on Colab T4 for reference pose extraction.
  - Connect Piper/Kokoro TTS + FFmpeg to stitch `shots.json` camera captures into final `.mp4` videos.
