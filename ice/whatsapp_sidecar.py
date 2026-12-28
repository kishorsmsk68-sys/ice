"""
ice/whatsapp_sidecar.py
───────────────────────
A standalone process that controls WhatsApp Web via Playwright.
Reads JSON commands from stdin and writes JSON responses to stdout.
This guarantees perfect isolation from the main Ice agent's asyncio loops.
"""

import sys
import json
import asyncio
import os
from pathlib import Path

# Add project root to path so we can import config
sys.path.insert(0, str(Path(__file__).parent.parent))

from playwright.async_api import async_playwright

_page = None

def _name_variants(contact: str) -> list[str]:
    contact = contact.strip()
    variants = [contact]
    if ' ' not in contact and len(contact) > 1:
        spaced = contact[0] + ' ' + contact[1:]
        variants.append(spaced)
        variants.append(spaced.title())
    variants.append(contact.title())
    first_word = contact.split()[0] if contact.split() else contact
    if first_word not in variants:
        variants.append(first_word)
    seen, unique = set(), []
    for v in variants:
        if v.lower() not in seen:
            seen.add(v.lower())
            unique.append(v)
    return unique


async def _search_and_open(page, contact):
    for term in _name_variants(contact):
        try:
            search_box = page.locator('div[data-testid="chat-list-search"]')
            if await search_box.count() == 0:
                return False

            await search_box.click()
            await page.keyboard.press("Control+A")
            await page.keyboard.press("Backspace")
            await page.keyboard.type(term, delay=50)
            await asyncio.sleep(1.5)

            result = page.locator('div[data-testid="cell-frame-container"]').first
            if await result.count() > 0:
                await result.click()
                await asyncio.sleep(0.5)
                return True
        except Exception:
            continue
    return False


async def main():
    global _page
    
    from ice.config import cfg
    profile_dir = cfg.data_dir / "whatsapp_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    session_file = profile_dir / "Default" / "Network" / "Cookies"
    legacy_session_file = profile_dir / "Default" / "Cookies"
    has_session = session_file.exists() or legacy_session_file.exists()

    async with async_playwright() as p:
        browser = await p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=has_session,
            viewport={"width": 1280, "height": 720},
            args=["--disable-blink-features=AutomationControlled"],
        )
        _page = await browser.new_page()
        await _page.goto("https://web.whatsapp.com", wait_until="domcontentloaded")

        try:
            await _page.wait_for_selector('div[data-testid="chat-list"], canvas[aria-label="Scan me!"]', timeout=30000)
            if not has_session:
                await _page.wait_for_selector('div[data-testid="chat-list"]', timeout=120000)
        except Exception:
            pass
        
        # Signal ready
        print(json.dumps({"type": "ready"}), flush=True)

        while True:
            # Run in executor to avoid blocking the event loop on stdin read
            line = await asyncio.get_event_loop().run_in_executor(None, sys.stdin.readline)
            if not line:
                break  # EOF
            
            try:
                cmd = json.loads(line)
            except Exception:
                continue

            req_id = cmd.get("id")
            action = cmd.get("action")
            
            if action == "ping":
                print(json.dumps({"id": req_id, "success": True}), flush=True)
                
            elif action == "send_message":
                contact = cmd.get("contact", "")
                text = cmd.get("text", "")
                success = False
                try:
                    if await _search_and_open(_page, contact):
                        msg_box = _page.locator('div[data-testid="conversation-compose-box-input"]')
                        await msg_box.click()
                        await _page.keyboard.type(text, delay=20)
                        await _page.keyboard.press("Enter")
                        await asyncio.sleep(1.0)
                        success = True
                except Exception:
                    pass
                print(json.dumps({"id": req_id, "success": success}), flush=True)
                
            elif action == "get_unread":
                unreads = []
                try:
                    cells = await _page.locator('div[data-testid="cell-frame-container"]').all()
                    for cell in cells[:15]:
                        badge = cell.locator('span[data-testid="icon-unread-count"]')
                        if await badge.count() > 0:
                            count = await badge.first.inner_text()
                            name_el = cell.locator("span[title]").first
                            name = await name_el.get_attribute("title") if await name_el.count() > 0 else "Unknown"
                            unreads.append({"contact": name, "count": count})
                except Exception:
                    pass
                print(json.dumps({"id": req_id, "success": True, "data": unreads}), flush=True)

            else:
                print(json.dumps({"id": req_id, "success": False, "error": "Unknown action"}), flush=True)

if __name__ == "__main__":
    asyncio.run(main())
