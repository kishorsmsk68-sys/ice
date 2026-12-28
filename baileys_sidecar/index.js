/**
 * ICE AI — Baileys WhatsApp Sidecar (Production V2)
 * ──────────────────────────────────────────────────
 * Headless WhatsApp Web engine powered by @whiskeysockets/baileys.
 * Runs as a child process, communicating with ICE Python via stdin/stdout JSON lines.
 *
 * Capabilities:
 *   - send_message: Text messages with link previews & JID resolution
 *   - send_media: Image, document (PDF/Word/etc), video, audio
 *   - send_voice_note: Audio push-to-talk (PTT)
 *   - react: Emoji reactions to messages
 *   - check_number: Validate phone number registration on WhatsApp
 *   - search_contacts: Fuzzy search synced contacts and group chats
 *   - get_status: Link status, account details, sync statistics
 *   - ping: Health check
 *   - logout: Clears session and requests fresh QR
 */

import makeWASocket, {
  DisconnectReason,
  useMultiFileAuthState,
  fetchLatestBaileysVersion,
  makeCacheableSignalKeyStore,
} from "@whiskeysockets/baileys";
import pino from "pino";
import qrcode from "qrcode-terminal";
import { createInterface } from "readline";
import { existsSync, mkdirSync, statSync } from "fs";
import { join, dirname, basename, extname } from "path";
import { fileURLToPath } from "url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const AUTH_DIR = join(__dirname, "auth_info");
if (!existsSync(AUTH_DIR)) mkdirSync(AUTH_DIR, { recursive: true });

// Silent logger — preserve clean stdio protocol
const logger = pino({ level: "silent" });

let sock = null;
let isReady = false;
let isConnecting = false;

// In-memory directory caches synced from WhatsApp events
const contactsMap = new Map(); // jid -> { jid, name, notify, phone }
const chatsMap = new Map();    // jid -> { id, name, isGroup, unreadCount }

// ── JSON Output Helpers ───────────────────────────────────────────────────────

function emit(obj) {
  process.stdout.write(JSON.stringify(obj) + "\n");
}

function respond(id, success, extra = {}) {
  emit({ id, success, ...extra });
}

// ── Normalization & Contact Search ───────────────────────────────────────────

function normalizePhone(input) {
  if (!input) return "";
  let digits = String(input).replace(/\D/g, "");
  // If user passed a 10-digit number without country code, keep as digits
  return digits;
}

function normalizeJid(contact) {
  if (!contact) return null;
  contact = String(contact).trim();
  if (contact.endsWith("@s.whatsapp.net") || contact.endsWith("@g.us")) {
    return contact;
  }
  const digits = normalizePhone(contact);
  if (digits.length >= 7) {
    return `${digits}@s.whatsapp.net`;
  }
  return null;
}

function nameVariants(contact) {
  contact = String(contact || "").toLowerCase().trim();
  contact = contact.replace(/\s+(in|on|via|using)\s+(wh?ats?\s?app)/gi, "").trim();
  contact = contact.replace(/\s*message\s+to\s*/gi, "").trim();

  const variants = [contact];
  const titled = contact.charAt(0).toUpperCase() + contact.slice(1);
  if (!variants.includes(titled)) variants.push(titled);

  const words = contact.split(/\s+/).filter(Boolean);
  if (words.length > 0 && !variants.includes(words[0])) {
    variants.push(words[0]);
  }

  const digits = normalizePhone(contact);
  if (digits.length >= 7) {
    variants.push(`${digits}@s.whatsapp.net`);
  }

  return [...new Set(variants)];
}

async function resolveRecipientJid(contact) {
  if (!contact) throw new Error("Recipient contact cannot be empty");

  // 1. Direct JID check
  if (contact.endsWith("@s.whatsapp.net") || contact.endsWith("@g.us")) {
    return contact;
  }

  // 2. Direct Phone number
  const digits = normalizePhone(contact);
  if (digits.length >= 9) {
    const directJid = `${digits}@s.whatsapp.net`;
    // If socket available, verify on WhatsApp
    if (sock && isReady) {
      try {
        const results = await sock.onWhatsApp(directJid);
        if (results && results.length > 0 && results[0].exists) {
          return results[0].jid;
        }
      } catch {
        // Fallback to direct JID
      }
    }
    return directJid;
  }

  // 3. Search in cached contacts
  const query = contact.toLowerCase().trim();

  // Check exact/prefix match in contactsMap
  for (const [jid, c] of contactsMap.entries()) {
    const cName = (c.name || c.notify || "").toLowerCase();
    if (cName === query || cName.startsWith(query)) {
      return jid;
    }
  }

  // Check substring in contactsMap
  for (const [jid, c] of contactsMap.entries()) {
    const cName = (c.name || c.notify || "").toLowerCase();
    if (cName.includes(query)) {
      return jid;
    }
  }

  // Check in chats / groups
  for (const [jid, ch] of chatsMap.entries()) {
    const title = (ch.name || "").toLowerCase();
    if (title === query || title.includes(query)) {
      return jid;
    }
  }

  // Check participating groups dynamically
  if (sock) {
    try {
      const groups = await sock.groupFetchAllParticipating();
      for (const [jid, group] of Object.entries(groups || {})) {
        if (group.subject && group.subject.toLowerCase().includes(query)) {
          chatsMap.set(jid, { id: jid, name: group.subject, isGroup: true });
          return jid;
        }
      }
    } catch {}
  }

  // If phone digits exist in query
  if (digits.length >= 7) {
    return `${digits}@s.whatsapp.net`;
  }

  throw new Error(`Could not find WhatsApp contact or chat matching: "${contact}"`);
}

// ── Message Dispatchers ───────────────────────────────────────────────────────

async function handleSendMessage(contact, text) {
  if (!sock || !isReady) throw new Error("WhatsApp not connected");
  const jid = await resolveRecipientJid(contact);
  const sent = await sock.sendMessage(jid, { text: String(text || "") });
  return {
    message_id: sent?.key?.id || "",
    jid: jid,
  };
}

async function handleSendMedia(contact, mediaPath, caption = "") {
  if (!sock || !isReady) throw new Error("WhatsApp not connected");
  if (!mediaPath || !existsSync(mediaPath)) {
    throw new Error(`Media file not found at: ${mediaPath}`);
  }

  const jid = await resolveRecipientJid(contact);
  const ext = extname(mediaPath).toLowerCase();
  const fileName = basename(mediaPath);

  let messagePayload;
  if ([".jpg", ".jpeg", ".png", ".webp", ".bmp"].includes(ext)) {
    messagePayload = { image: { url: mediaPath }, caption: caption || undefined };
  } else if ([".mp4", ".mov", ".avi", ".mkv", ".webm"].includes(ext)) {
    messagePayload = { video: { url: mediaPath }, caption: caption || undefined };
  } else if ([".mp3", ".wav", ".m4a", ".aac", ".ogg"].includes(ext)) {
    messagePayload = { audio: { url: mediaPath }, mimetype: "audio/mp4" };
  } else {
    // Document fallback (PDF, DOCX, ZIP, etc)
    messagePayload = {
      document: { url: mediaPath },
      fileName: fileName,
      caption: caption || undefined,
    };
  }

  const sent = await sock.sendMessage(jid, messagePayload);
  return {
    message_id: sent?.key?.id || "",
    jid: jid,
    fileName: fileName,
  };
}

async function handleSendVoiceNote(contact, audioPath) {
  if (!sock || !isReady) throw new Error("WhatsApp not connected");
  if (!audioPath || !existsSync(audioPath)) {
    throw new Error(`Audio file not found: ${audioPath}`);
  }

  const jid = await resolveRecipientJid(contact);
  const sent = await sock.sendMessage(jid, {
    audio: { url: audioPath },
    ptt: true,
    mimetype: "audio/ogg; codecs=opus",
  });

  return {
    message_id: sent?.key?.id || "",
    jid: jid,
  };
}

async function handleReact(contact, messageId, reaction = "👍") {
  if (!sock || !isReady) throw new Error("WhatsApp not connected");
  const jid = await resolveRecipientJid(contact);
  const sent = await sock.sendMessage(jid, {
    react: {
      text: reaction,
      key: { remoteJid: jid, id: messageId },
    },
  });
  return { success: true, message_id: sent?.key?.id || "" };
}

async function handleCheckNumber(phone) {
  if (!sock || !isReady) throw new Error("WhatsApp not connected");
  const digits = normalizePhone(phone);
  if (!digits) throw new Error("Invalid phone number");
  const testJid = `${digits}@s.whatsapp.net`;
  const [res] = await sock.onWhatsApp(testJid);
  return {
    exists: Boolean(res?.exists),
    jid: res?.jid || testJid,
  };
}

function handleSearchContacts(query) {
  query = String(query || "").toLowerCase();
  const results = [];

  for (const [jid, c] of contactsMap.entries()) {
    const name = c.name || c.notify || "";
    if (!query || name.toLowerCase().includes(query) || jid.includes(query)) {
      results.push({ jid, name, type: "contact" });
    }
  }

  for (const [jid, ch] of chatsMap.entries()) {
    const name = ch.name || "";
    if (!query || name.toLowerCase().includes(query) || jid.includes(query)) {
      results.push({ jid, name, type: ch.isGroup ? "group" : "chat" });
    }
  }

  return results.slice(0, 50);
}

// ── Connection Management ─────────────────────────────────────────────────────

async function connectToWhatsApp() {
  if (isConnecting) return;
  isConnecting = true;

  try {
    const { state, saveCreds } = await useMultiFileAuthState(AUTH_DIR);
    const { version, isLatest } = await fetchLatestBaileysVersion().catch(() => ({
      version: [2, 3000, 1015901307],
      isLatest: true,
    }));

    sock = makeWASocket({
      version,
      logger,
      auth: {
        creds: state.creds,
        keys: makeCacheableSignalKeyStore(state.keys, logger),
      },
      printQRInTerminal: false,
      generateHighQualityLinkPreview: false,
      browser: ["ICE AI Executive", "Desktop", "2.0.0"],
      syncFullHistory: false,
      markOnlineOnConnect: true,
      connectTimeoutMs: 60_000,
      defaultQueryTimeoutMs: 60_000,
      keepAliveIntervalMs: 15_000,
    });

    sock.ev.on("connection.update", async (update) => {
      const { connection, lastDisconnect, qr } = update;

      if (qr) {
        // Output formatted QR to stderr for immediate human terminal scanning
        process.stderr.write("\n" + "=".repeat(62) + "\n");
        process.stderr.write("📱 [ICE AI] SCAN THIS QR CODE WITH WHATSAPP TO LOG IN:\n");
        process.stderr.write("=".repeat(62) + "\n");
        qrcode.generate(qr, { small: true }, (ascii) => {
          process.stderr.write(ascii + "\n");
        });
        process.stderr.write("=".repeat(62) + "\n\n");

        emit({ type: "qr", data: qr });
      }

      if (connection === "close") {
        isReady = false;
        isConnecting = false;
        const statusCode = lastDisconnect?.error?.output?.statusCode;
        const shouldReconnect = statusCode !== DisconnectReason.loggedOut;

        emit({
          type: "disconnected",
          code: statusCode,
          willReconnect: shouldReconnect,
        });

        if (shouldReconnect) {
          setTimeout(connectToWhatsApp, 3500);
        }
      }

      if (connection === "open") {
        isReady = true;
        isConnecting = false;
        emit({
          type: "ready",
          user: sock.user || {},
        });
      }
    });

    sock.ev.on("creds.update", saveCreds);

    // Sync contacts into memory
    sock.ev.on("contacts.upsert", (contacts) => {
      for (const c of contacts) {
        if (!c.id) continue;
        const existing = contactsMap.get(c.id) || {};
        contactsMap.set(c.id, {
          jid: c.id,
          name: c.name || existing.name || "",
          notify: c.notify || existing.notify || "",
          phone: normalizePhone(c.id),
        });
      }
    });

    sock.ev.on("contacts.update", (updates) => {
      for (const u of updates) {
        if (!u.id) continue;
        const existing = contactsMap.get(u.id) || {};
        contactsMap.set(u.id, {
          ...existing,
          jid: u.id,
          name: u.name || existing.name || "",
          notify: u.notify || existing.notify || "",
        });
      }
    });

    // Sync chats into memory
    sock.ev.on("chats.upsert", (chats) => {
      for (const ch of chats) {
        if (!ch.id) continue;
        chatsMap.set(ch.id, {
          id: ch.id,
          name: ch.name || "",
          isGroup: ch.id.endsWith("@g.us"),
          unreadCount: ch.unreadCount || 0,
        });
      }
    });

    // Handle incoming messages
    sock.ev.on("messages.upsert", ({ messages, type }) => {
      if (type !== "notify") return;
      for (const msg of messages) {
        if (!msg.message || msg.key.fromMe) continue;
        const from = msg.key.remoteJid || "";
        const text =
          msg.message.conversation ||
          msg.message.extendedTextMessage?.text ||
          msg.message.imageMessage?.caption ||
          msg.message.videoMessage?.caption ||
          "";
        if (text || msg.message) {
          emit({
            type: "incoming_message",
            id: msg.key.id,
            from: from,
            text: text,
            isGroup: from.endsWith("@g.us"),
            timestamp: msg.messageTimestamp,
          });
        }
      }
    });
  } catch (err) {
    isConnecting = false;
    emit({ type: "error", message: err.message });
    setTimeout(connectToWhatsApp, 5000);
  }
}

// ── Stdin Protocol Handler ────────────────────────────────────────────────────

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

rl.on("line", async (line) => {
  if (!line.trim()) return;
  let cmd;
  try {
    cmd = JSON.parse(line);
  } catch {
    return;
  }

  const { id, action } = cmd;

  if (action === "ping") {
    respond(id, isReady, {
      connected: isReady,
      user: sock?.user || null,
      contacts_count: contactsMap.size,
      chats_count: chatsMap.size,
    });
    return;
  }

  if (action === "status") {
    respond(id, true, {
      connected: isReady,
      user: sock?.user || null,
      contacts_count: contactsMap.size,
      chats_count: chatsMap.size,
    });
    return;
  }

  if (action === "search_contacts") {
    const results = handleSearchContacts(cmd.query);
    respond(id, true, { results });
    return;
  }

  if (!isReady && action !== "logout") {
    respond(id, false, {
      error: "WhatsApp not connected yet. Please scan the QR code.",
      not_ready: true,
    });
    return;
  }

  try {
    if (action === "send_message") {
      const res = await handleSendMessage(cmd.contact, cmd.text);
      respond(id, true, res);
    } else if (action === "send_media") {
      const res = await handleSendMedia(cmd.contact, cmd.media_path, cmd.caption);
      respond(id, true, res);
    } else if (action === "send_voice_note") {
      const res = await handleSendVoiceNote(cmd.contact, cmd.audio_path);
      respond(id, true, res);
    } else if (action === "react") {
      const res = await handleReact(cmd.contact, cmd.message_id, cmd.reaction);
      respond(id, true, res);
    } else if (action === "check_number") {
      const res = await handleCheckNumber(cmd.phone);
      respond(id, true, res);
    } else if (action === "logout") {
      if (sock) await sock.logout();
      isReady = false;
      respond(id, true, { logged_out: true });
    } else {
      respond(id, false, { error: `Unsupported Baileys action: ${action}` });
    }
  } catch (err) {
    respond(id, false, { error: err.message });
  }
});

rl.on("close", () => process.exit(0));

process.on("uncaughtException", (err) => {
  emit({ type: "error", message: err.message });
});

// Boot connection
connectToWhatsApp();
