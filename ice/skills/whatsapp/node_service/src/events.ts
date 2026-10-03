/**
 * Maps Baileys raw events to a stable JSON event format for the SSE stream.
 * This is the transport-side normalization before Python's EventNormalizer does the canonical mapping.
 */

export function mapBaileysEvent(events: any): any[] {
    const mapped: any[] = [];
    
    if (events['messages.upsert']) {
        const upsert = events['messages.upsert'];
        for (const msg of upsert.messages) {
            mapped.push({
                type: 'message',
                payload: msg
            });
        }
    }
    
    if (events['message-receipt.update']) {
        for (const receipt of events['message-receipt.update']) {
            mapped.push({
                type: 'receipt',
                payload: receipt
            });
        }
    }
    
    // Add other event mappings as needed
    
    return mapped;
}
