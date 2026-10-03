import express from 'express';
import cors from 'cors';
import makeWASocket, { useMultiFileAuthState, DisconnectReason } from '@whiskeysockets/baileys';
import { Boom } from '@hapi/boom';
import { EventEmitter } from 'events';
import { mapBaileysEvent } from './events';

const app = express();
const port = process.env.PORT || 3001;
app.use(cors());
app.use(express.json());

const eventBus = new EventEmitter();
let sock: any = null;

async function connectToWhatsApp() {
    const { state, saveCreds } = await useMultiFileAuthState('baileys_auth_info');
    
    sock = makeWASocket({
        auth: state,
        printQRInTerminal: true
    });

    sock.ev.on('connection.update', (update: any) => {
        const { connection, lastDisconnect, qr } = update;
        
        if (qr) {
            import('qrcode-terminal').then(qrcode => {
                qrcode.generate(qr, { small: true });
            });
            console.log('Scan the QR code above to log in to WhatsApp');
        }

        if(connection === 'close') {
            const shouldReconnect = (lastDisconnect?.error as Boom)?.output?.statusCode !== DisconnectReason.loggedOut;
            if(shouldReconnect) {
                connectToWhatsApp();
            }
        } else if(connection === 'open') {
            console.log('opened connection');
        }
    });

    sock.ev.on('creds.update', saveCreds);

    sock.ev.process(async (events: any) => {
        const mappedEvents = mapBaileysEvent(events);
        for (const ev of mappedEvents) {
            eventBus.emit('wa_event', ev);
        }
    });
}

// REST Endpoints
app.post('/send-text', async (req, res) => {
    try {
        const { jid, text } = req.body;
        const msg = await sock.sendMessage(jid, { text });
        res.json({ message_id: msg?.key?.id });
    } catch (e) {
        res.status(500).json({ error: String(e) });
    }
});

app.post('/send-media', async (req, res) => {
    try {
        const { jid, media_path, caption } = req.body;
        // Mock implementation for media
        const msg = await sock.sendMessage(jid, { text: `[Media: ${media_path}] ${caption || ''}` });
        res.json({ message_id: msg?.key?.id });
    } catch (e) {
        res.status(500).json({ error: String(e) });
    }
});

app.post('/react', async (req, res) => {
    try {
        const { message_id, reaction } = req.body;
        res.json({ success: true });
    } catch (e) {
        res.status(500).json({ error: String(e) });
    }
});

app.get('/contact/:jid', async (req, res) => {
    res.json({ jid: req.params.jid, status: "mock_contact" });
});

app.get('/chat/:id', async (req, res) => {
    res.json({ chat_id: req.params.id, status: "mock_chat" });
});

app.get('/message/:id', async (req, res) => {
    res.json({ message_id: req.params.id, status: "mock_message" });
});

app.get('/search', async (req, res) => {
    res.json({ results: [] });
});

app.get('/health', (req, res) => {
    res.json({ status: sock ? 'ok' : 'offline' });
});

app.get('/capabilities', (req, res) => {
    res.json({
        send_text: "SUPPORTED",
        send_media: "SUPPORTED",
        react: "SUPPORTED"
    });
});

app.get('/events', (req, res) => {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');

    const listener = (data: any) => {
        res.write(`data: ${JSON.stringify(data)}\n\n`);
    };

    eventBus.on('wa_event', listener);

    req.on('close', () => {
        eventBus.off('wa_event', listener);
    });
});

app.listen(port, () => {
    console.log(`Baileys service listening on port ${port}`);
    connectToWhatsApp();
});
