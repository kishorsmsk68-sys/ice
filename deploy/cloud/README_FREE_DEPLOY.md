# ICE Cloud 2.0 — $0 / No-Credit-Card Deployment Guide

> **Note:** Hugging Face Docker Spaces now require a PRO subscription (`402 Payment Required`). Use **Render Free** below for $0 / no-credit-card Docker hosting.

## Free Stack (Zero Card Required)
1. **Render Free Web Service (`render.yaml` + `deploy/cloud/Dockerfile`)**:
   - Supports Docker containers on the **Free** plan with **no credit card required**.
   - `render.yaml` at the repo root configures `ICE_CLOUD_EMBEDDED_WORKER=1`, `ICE_CLOUD_DB_PATH=/tmp/ice_cloud.db`, health check `/health`, and auto-generates `ICE_CLOUD_API_TOKEN`.
   - Note: Free instances spin down after 15 minutes of inactivity and use ephemeral `/tmp` storage unless paired with a free external Postgres (e.g. Neon/Supabase Free).
2. **Deploy Steps on Render**:
   - Push `D:\ice` to a GitHub repository.
   - Sign in to [Render](https://render.com) with GitHub (no card needed).
   - Click **New + → Blueprint** (or **Web Service**), select your repo, and Render will pick up `render.yaml`.
   - Copy the generated `ICE_CLOUD_API_TOKEN` from the service's **Environment** tab.
3. **Verify Live**:
   - `GET https://<your-service>.onrender.com/health` → `{"status": "ok", "brains_enabled": 4}`
4. **Connect Your Windows Laptop (`D:\ice`)**:
   ```powershell
   D:\ice\scripts\start_with_cloud.ps1 -CloudUrl "https://<your-service>.onrender.com" -ApiToken "<your-token>"
   ```
