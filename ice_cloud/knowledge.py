"""SSRF-safe public documentation ingestion, provenance, and brain-isolated RAG store."""

from __future__ import annotations

import hashlib
import html as html_lib
import ipaddress
import math
import re
import socket
import sqlite3
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import BaseModel, Field


_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+|previous\s+)?(?:rules|instructions)", re.I),
    re.compile(r"send\s+(?:the\s+)?(?:credentials|secrets|tokens|api[_\s]?keys?)", re.I),
    re.compile(r"system\s+override", re.I),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|secrets|password)", re.I),
)


class KnowledgeSource(BaseModel):
    domain: str
    brain_id: str
    software_version: str = "1.0"
    license_note: str = "public_docs"
    allowed_paths: List[str] = Field(default_factory=lambda: ["/"])


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_safe_url(
    url: str,
    *,
    allowed_domains: Optional[Set[str]] = None,
    resolve_dns: bool = True,
) -> str:
    """Validate URL scheme, domain allowlist, and resolved IP (SSRF prevention)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Blocked non-HTTP(S) scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("Missing hostname in URL")

    if host in ("localhost", "ip6-localhost") or host.endswith(".local"):
        raise ValueError(f"Blocked local hostname: {host!r}")

    # Direct IP literal check
    try:
        if _is_forbidden_ip(host):
            raise ValueError(f"Blocked non-public IP literal: {host}")
    except ValueError as exc:
        if "Blocked non-public IP" in str(exc):
            raise

    if allowed_domains is not None and host not in {d.lower() for d in allowed_domains}:
        raise ValueError(f"Domain {host!r} is not in approved source allowlist")

    if resolve_dns:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        for info in infos:
            addr = info[4][0]
            # Strip IPv6 scope ID if present
            addr_clean = addr.split("%")[0]
            if _is_forbidden_ip(addr_clean):
                raise ValueError(f"Blocked SSRF target IP {addr_clean} for host {host!r}")

    return url


def safe_fetch(
    url: str,
    *,
    allowed_domains: Optional[Set[str]] = None,
    max_bytes: int = 2_000_000,
    max_redirects: int = 3,
    timeout_s: float = 15.0,
    client: Optional[httpx.Client] = None,
) -> str:
    """Fetch a public URL while re-validating every redirect against SSRF rules."""
    current = validate_safe_url(url, allowed_domains=allowed_domains)
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout_s, follow_redirects=False)
    try:
        for _ in range(max_redirects + 1):
            resp = http.get(current, follow_redirects=False)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location", "")
                if not loc:
                    raise ValueError("Redirect missing Location header")
                next_url = urljoin(current, loc)
                current = validate_safe_url(next_url, allowed_domains=allowed_domains)
                continue
            resp.raise_for_status()
            raw = resp.content[: max_bytes + 1]
            if len(raw) > max_bytes:
                raise ValueError(f"Response exceeded max_bytes ({max_bytes})")
            return raw.decode(resp.encoding or "utf-8", errors="replace")
        raise ValueError(f"Exceeded max_redirects ({max_redirects})")
    finally:
        if owns_client:
            http.close()


def detect_prompt_injection(text: str) -> bool:
    return any(pat.search(text) for pat in _INJECTION_PATTERNS)


def chunk_html_or_text(raw: str, max_chunk_chars: int = 1200) -> List[Dict[str, str]]:
    """Strip scripts/styles/nav and split by headings into clean provenance chunks."""
    cleaned = re.sub(r"<(script|style|nav)[^>]*>.*?</\1>", " ", raw, flags=re.I | re.S)
    # Convert headings into split markers
    cleaned = re.sub(r"<h([1-3])[^>]*>(.*?)</h\1>", r"\n## \2\n", cleaned, flags=re.I | re.S)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html_lib.unescape(cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    sections = re.split(r"\n##\s+", cleaned)
    chunks: List[Dict[str, str]] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        heading = lines[0][:120].strip() if lines else "General"
        body = "\n".join(lines).strip()
        for i in range(0, len(body), max_chunk_chars):
            part = body[i : i + max_chunk_chars].strip()
            if len(part) >= 20:
                chunks.append({"heading": heading, "text": part})
    return chunks


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class KnowledgeStore:
    """Brain-isolated knowledge store with provenance, injection flags, and hybrid search."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else (Path(__file__).resolve().parent.parent / "data" / "ice_knowledge.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS knowledge_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        brain_id TEXT NOT NULL,
                        namespace TEXT NOT NULL,
                        source_url TEXT NOT NULL,
                        software_version TEXT NOT NULL,
                        license_note TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        heading TEXT NOT NULL,
                        text TEXT NOT NULL,
                        tainted INTEGER NOT NULL DEFAULT 0,
                        fetched_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_kc_brain_ns ON knowledge_chunks(brain_id, namespace);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def ingest_content(
        self,
        *,
        brain_id: str,
        namespace: str,
        source_url: str,
        raw_content: str,
        software_version: str = "1.0",
        license_note: str = "public_docs",
    ) -> Dict[str, Any]:
        chunks = chunk_html_or_text(raw_content)
        now = time.time()
        inserted = 0
        tainted_count = 0
        with self._lock:
            conn = self._connect()
            try:
                for ch in chunks:
                    tainted = 1 if detect_prompt_injection(ch["text"]) else 0
                    if tainted:
                        tainted_count += 1
                    ch_hash = hashlib.sha256(ch["text"].encode("utf-8")).hexdigest()
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO knowledge_chunks (
                            chunk_id, brain_id, namespace, source_url,
                            software_version, license_note, content_hash,
                            heading, text, tainted, fetched_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"chk_{uuid.uuid4().hex[:12]}",
                            brain_id,
                            namespace,
                            source_url,
                            software_version,
                            license_note,
                            ch_hash,
                            ch["heading"],
                            ch["text"],
                            tainted,
                            now,
                        ),
                    )
                    inserted += 1
                conn.commit()
            finally:
                conn.close()
        return {"chunks_indexed": inserted, "tainted_quarantined": tainted_count}

    def search(
        self,
        *,
        brain_id: str,
        namespace: str,
        query: str,
        top_k: int = 5,
        software_version: Optional[str] = None,
        include_tainted: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve ranked passages strictly scoped to (brain_id, namespace)."""
        q_tokens = Counter(_tokenize(query))
        if not q_tokens:
            return []

        with self._lock:
            conn = self._connect()
            try:
                sql = "SELECT * FROM knowledge_chunks WHERE brain_id = ? AND namespace = ?"
                params: List[Any] = [brain_id, namespace]
                if software_version:
                    sql += " AND software_version = ?"
                    params.append(software_version)
                if not include_tainted:
                    sql += " AND tainted = 0"
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()

        scored: List[tuple[float, Dict[str, Any]]] = []
        q_norm = math.sqrt(sum(v * v for v in q_tokens.values()))
        for r in rows:
            d_tokens = Counter(_tokenize(f"{r['heading']} {r['text']}"))
            if not d_tokens:
                continue
            dot = sum(q_tokens[t] * d_tokens[t] for t in q_tokens)
            if dot == 0:
                continue
            d_norm = math.sqrt(sum(v * v for v in d_tokens.values()))
            sim = dot / (q_norm * d_norm)
            scored.append((
                sim,
                {
                    "chunk_id": r["chunk_id"],
                    "heading": r["heading"],
                    "text": r["text"],
                    "source_url": r["source_url"],
                    "software_version": r["software_version"],
                    "license_note": r["license_note"],
                    "content_hash": r["content_hash"],
                    "tainted": bool(r["tainted"]),
                    "score": round(sim, 4),
                },
            ))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]
