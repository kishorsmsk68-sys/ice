const JSON_HEADERS = { "content-type": "application/json; charset=utf-8" };

function response(body, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...JSON_HEADERS, ...extraHeaders },
  });
}

function corsHeaders(request) {
  const origin = request.headers.get("Origin");
  return {
    "access-control-allow-origin": origin || "*",
    "access-control-allow-headers": "authorization, content-type",
    "access-control-allow-methods": "GET, POST, OPTIONS",
    "vary": "Origin",
  };
}

function authorized(request, env) {
  const token = env.ICE_SYNC_TOKEN;
  return Boolean(token) && request.headers.get("authorization") === `Bearer ${token}`;
}

function now() {
  return new Date().toISOString();
}

async function jsonBody(request) {
  try {
    return await request.json();
  } catch {
    return null;
  }
}

function hex(buffer) {
  return [...new Uint8Array(buffer)].map((value) => value.toString(16).padStart(2, "0")).join("");
}

async function imagekitAuth(env) {
  if (!env.IMAGEKIT_PRIVATE_KEY || !env.IMAGEKIT_PUBLIC_KEY) {
    throw new Error("ImageKit secrets are not configured");
  }

  const token = crypto.randomUUID();
  const expire = Math.floor(Date.now() / 1000) + 300;
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(env.IMAGEKIT_PRIVATE_KEY),
    { name: "HMAC", hash: "SHA-1" },
    false,
    ["sign"],
  );
  const signature = hex(await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(`${token}${expire}`)));
  return { token, expire, signature, publicKey: env.IMAGEKIT_PUBLIC_KEY };
}

async function handle(request, env) {
  const headers = corsHeaders(request);
  if (request.method === "OPTIONS") return new Response(null, { status: 204, headers });

  const url = new URL(request.url);
  if (url.pathname === "/health" && request.method === "GET") {
    return response({ ok: true, service: "ice-sync" }, 200, headers);
  }

  if (!authorized(request, env)) return response({ error: "unauthorized" }, 401, headers);

  if (url.pathname === "/api/imagekit/auth" && request.method === "GET") {
    try {
      return response(await imagekitAuth(env), 200, headers);
    } catch (error) {
      return response({ error: error.message }, 503, headers);
    }
  }

  const body = await jsonBody(request);
  if (!body) return response({ error: "invalid_json" }, 400, headers);

  if (url.pathname === "/api/tasks" && request.method === "POST") {
    if (!body.task_id || !body.command) return response({ error: "task_id_and_command_required" }, 400, headers);
    const createdAt = body.created_at || now();
    await env.DB.prepare(
      `INSERT INTO tasks (id, command, status, started_at, finished_at, created_at)
       VALUES (?, ?, ?, ?, ?, ?)
       ON CONFLICT(id) DO UPDATE SET command=excluded.command, status=excluded.status,
       started_at=excluded.started_at, finished_at=excluded.finished_at`,
    ).bind(
      body.task_id,
      body.command,
      body.status || "queued",
      body.started_at || null,
      body.finished_at || null,
      createdAt,
    ).run();
    return response({ ok: true, task_id: body.task_id }, 201, headers);
  }

  if (url.pathname === "/api/events" && request.method === "POST") {
    if (!body.task_id || !body.event_type) return response({ error: "task_id_and_event_type_required" }, 400, headers);
    const eventId = body.event_id || crypto.randomUUID();
    await env.DB.prepare(
      `INSERT INTO task_events (id, task_id, step_id, event_type, payload_json, created_at)
       VALUES (?, ?, ?, ?, ?, ?)`,
    ).bind(
      eventId,
      body.task_id,
      body.step_id ?? null,
      body.event_type,
      JSON.stringify(body.payload || {}),
      body.created_at || now(),
    ).run();
    return response({ ok: true, event_id: eventId }, 201, headers);
  }

  if (url.pathname === "/api/artifacts" && request.method === "POST") {
    if (!body.task_id || !body.file_id || !body.url) {
      return response({ error: "task_id_file_id_and_url_required" }, 400, headers);
    }
    const artifactId = body.artifact_id || crypto.randomUUID();
    await env.DB.prepare(
      `INSERT INTO artifacts
       (id, task_id, step_id, provider, file_id, url, file_path, mime_type, size_bytes, sha256, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ).bind(
      artifactId,
      body.task_id,
      body.step_id ?? null,
      "imagekit",
      body.file_id,
      body.url,
      body.file_path || null,
      body.mime_type || null,
      body.size_bytes ?? null,
      body.sha256 || null,
      body.created_at || now(),
    ).run();
    return response({ ok: true, artifact_id: artifactId }, 201, headers);
  }

  return response({ error: "not_found" }, 404, headers);
}

export default { fetch: handle };
