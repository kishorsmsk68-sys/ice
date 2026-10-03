# Ice AI production hardening

This document is the release checklist for moving Ice from a development
desktop assistant to a reliable production product.

## Current hardening added

- `ICE_ENV` provides an explicit `development`, `staging`, or `production`
  runtime profile.
- Every command has a maximum input size.
- Every task has a wall-clock deadline. A stuck background node cannot keep the
  scheduler waiting forever.
- Recovery is bounded by both a maximum number of strategies and a time budget.
  It never retries a destructive MCP write.
- Idempotent MCP reads use bounded exponential backoff. Writes are attempted
  once because a retry could duplicate an email, event, document, or payment.
- MCP audit logs redact credentials and message bodies and truncate large
  values.
- Existing safety approval remains fail-closed: an unavailable approval UI
  denies the action.
- Groq and OpenRouter use bounded circuit breakers. Repeated provider failures
  open a cooldown window and allow one health-check probe after the window.
- A deterministic offline tier can still open known local applications, open an
  explicit URL, click a named button role, or scroll. Unknown requests fail
  closed instead of claiming completion.
- VisionNet remains opt-in at runtime and its heavyweight PyTorch,
  TorchVision, and Transformers packages are now in the optional `vision` extra.
- Local scratch-folder operations use a configured root (`ICE_SCRATCH_DIR`),
  reject path traversal, refuse overwrites, and verify absolute-path
  postconditions before the task can complete.

## Recommended production settings

Copy the values into the real `.env` file, then change credentials and paths
for the production machine:

```text
ICE_ENV=production
ICE_LOG_LEVEL=INFO
ICE_MAX_COMMAND_CHARS=2000
ICE_TASK_TIMEOUT_S=300
ICE_RECOVERY_MAX_STRATEGIES=6
ICE_RECOVERY_TIMEOUT_S=45
ICE_MCP_READ_RETRIES=2
ICE_MCP_RETRY_DELAY_S=0.5
ICE_AUDIT_MAX_VALUE_CHARS=500
ICE_PROVIDER_FAILURE_THRESHOLD=3
ICE_PROVIDER_COOLDOWN_S=60
OFFLINE_REASONING_ENABLED=true

# Keep expensive optional components off until they pass their own test.
VISION_NET_ENABLED=false
VISION_NET_ALLOW_REMOTE_MODELS=false
# Install the optional learned refinement stack only when it is being tested:
# pip install -e ".[vision]"
LIVEKIT_ENABLED=false
DASHBOARD_ENABLED=false
```

For a lower-power machine, use `GESTURE_MAX_FPS=10` and
`OBJECT_DETECTION_INTERVAL_S=3` or higher. Object detection should eventually
be switched to on-demand inference instead of running continuously.

## Failure-recovery policy

Ice should recover according to the failure class, not by blindly repeating
the same action:

| Failure | Action | User-facing result |
|---|---|---|
| Speech/VAD failure | Reopen the microphone once, then keep the pill open | “I didn’t catch that.” |
| Intent ambiguity | Ask one short clarification question | No desktop action |
| Stale screen/coordinate | Fresh capture, OCR/UIA/DOM re-detection | Retry only after verification |
| Browser navigation | Re-check active window and URL | Re-plan from current state |
| MCP read failure | Retry with bounded exponential backoff | Report service unavailable after budget |
| MCP write failure | Never automatic-retry | Ask user whether to try again |
| Approval timeout/denial | Stop the step and preserve state | Say what was blocked |
| Model/API rate limit | Use the configured fallback once | Do not loop indefinitely |
| Camera/gesture failure | Disable that worker and keep voice/text alive | Log degraded capability |
| Unknown exception | Cancel the current plan, reset to IDLE | Safe failure message |

The most important rule is that “completed” is only spoken after a
postcondition is verified. A model response or a click without verification is
not success.

## Release gates

1. Run syntax and unit tests.
2. Run a staging smoke test for: wake word, text command, read-only Gmail,
   read-only Calendar, one approved write, one denied write, camera failure,
   MCP process failure, and Ctrl+Shift+Q abort.
3. Confirm that `logs/mcp_audit.jsonl` contains no tokens, passwords, or full
   email bodies.
4. Confirm recovery completes within `ICE_RECOVERY_TIMEOUT_S` and a whole task
   completes within `ICE_TASK_TIMEOUT_S`.
5. Confirm CPU and memory after 15 minutes idle and during a camera task.
6. Back up `logs/ice_memory.db`, Chroma data, OAuth tokens, and model files
   outside the application directory. CockroachDB is not currently used.
7. Deploy with a process supervisor that restarts Ice after a crash and keeps
   stdout/stderr in a rotating log location.

## AI tuning metrics

Track these metrics per release instead of tuning only by feel:

- wake-word false activations per hour;
- speech-to-text word error rate on the user’s normal microphone;
- intent accuracy and clarification rate;
- task success rate after verification;
- recovery success rate by strategy and failure class;
- median and p95 time-to-first-response;
- MCP read error rate and approval-denial rate;
- CPU, GPU, RAM, and camera inference time;
- unsafe-action blocks and “completed but not verified” count (target: zero).

Keep a small, versioned evaluation set for real commands. Do not train on raw
private email, calendar contents, OAuth tokens, or screenshots without
redaction and explicit consent.

## Safe rollout

Use this order:

```text
development -> staging (real integrations, test account) -> canary -> production
```

Only promote a build when the staging evaluation passes. Keep the previous
build and configuration available for rollback, and rotate Google OAuth/API
credentials if they were ever committed, printed, or placed in a shared log.
