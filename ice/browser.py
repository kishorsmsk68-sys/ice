"""
ice/browser.py
──────────────
Playwright-based browser native control for Ice AI.
Provides 100% reliable fallback clicking when PyAutoGUI coordinate math fails on web pages.
"""

from __future__ import annotations

import time
import threading
import os
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from typing import Any
from loguru import logger

_browser_context = None
_page = None
_playwright = None
_browser = None
_owner_thread_id = None
_managed_browser = False
_requested_channel: str | None = None
_active_channel: str | None = None
_browser_executor: ThreadPoolExecutor | None = None
_browser_executor_lock = threading.Lock()
_browser_worker_thread_id: int | None = None


def _run_browser_operation(func, *args, **kwargs):
    """Run a synchronous Playwright operation on its dedicated owning worker thread.

    ICE uses asyncio-based pipelines (LiveKit / Deepgram). Playwright's sync API
    fails if invoked on a thread with an active asyncio event loop. We isolate all
    Playwright operations onto a dedicated, loop-free serial worker thread.
    """
    global _browser_executor, _browser_worker_thread_id

    import asyncio
    has_running_loop = False
    try:
        loop = asyncio.get_running_loop()
        if loop and loop.is_running():
            has_running_loop = True
    except RuntimeError:
        has_running_loop = False

    if threading.get_ident() == _browser_worker_thread_id and not has_running_loop:
        return func(*args, **kwargs)

    with _browser_executor_lock:
        if _browser_executor is None:
            def _init_thread():
                try:
                    asyncio.set_event_loop(None)
                except Exception:
                    pass
            _browser_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="ice-browser",
                initializer=_init_thread,
            )
        executor = _browser_executor

    def invoke():
        global _browser_worker_thread_id
        _browser_worker_thread_id = threading.get_ident()
        try:
            asyncio.set_event_loop(None)
        except Exception:
            pass
        return func(*args, **kwargs)

    result = executor.submit(invoke).result()

    if func.__name__ == "close_browser":
        with _browser_executor_lock:
            if _browser_executor is executor:
                _browser_executor = None
                _browser_worker_thread_id = None
        executor.shutdown(wait=True, cancel_futures=True)
    return result


def _browser_operation(func):
    """Decorator for public synchronous browser operations."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        return _run_browser_operation(func, *args, **kwargs)
    return wrapper


def set_browser_channel(channel: str) -> bool:
    """Select an installed browser channel for the next managed session."""
    global _requested_channel, _active_channel
    aliases = {
        "chrome": "chrome",
        "google chrome": "chrome",
        "edge": "msedge",
        "microsoft edge": "msedge",
        "msedge": "msedge",
    }
    normalized = aliases.get(str(channel or "").strip().lower())
    if normalized is None:
        logger.warning(f"[Browser] Unsupported browser channel: {channel}")
        return False
    if _page is not None and _active_channel not in {None, normalized}:
        close_browser()
    _requested_channel = normalized
    return True


def _configured_channels() -> list[str]:
    requested = _requested_channel or os.getenv(
        "ICE_BROWSER_CHANNEL",
        os.getenv("BROWSER_CHANNEL", "msedge"),
    ).strip().lower()
    if requested in {"edge", "microsoft edge", "msedge"}:
        return ["msedge", "chrome"]
    if requested in {"chrome", "google chrome"}:
        return ["chrome", "msedge"]
    return ["msedge", "chrome"]


def _unique(locator, description: str):
    """Require one semantic target; never silently choose the first match."""
    count = locator.count()
    if count != 1:
        raise RuntimeError(f"Browser target is not unique: {description} (matches={count})")
    return locator


def _init_browser():
    """Lazy initialize playwright."""
    global _browser_context, _page, _playwright, _browser, _owner_thread_id, _managed_browser, _active_channel
    current_thread_id = threading.get_ident()
    if _page is not None:
        if _owner_thread_id != current_thread_id:
            logger.warning("[Browser] Resetting a Playwright page owned by another thread.")
            _page = None
            _browser_context = None
            _browser = None
            _playwright = None
            _owner_thread_id = None
            _managed_browser = False
            _active_channel = None
        try:
            if _page is not None:
                _page.title()
                return _page
        except Exception:
            _page = None
            _browser_context = None
            _browser = None
            _playwright = None

    try:
        from playwright.sync_api import sync_playwright
        p = sync_playwright().start()
        _playwright = p
        _owner_thread_id = current_thread_id
        
        # Strategy 1: Connect to an existing browser session via CDP (Remote Debugging Port)
        # Note: The user must start Chrome with `--remote-debugging-port=9222`
        try:
            browser = p.chromium.connect_over_cdp("http://localhost:9222")
            logger.info("[Browser] Connected to existing browser session via CDP.")
            
            # Find an active page rather than creating a new context blindly
            contexts = browser.contexts
            if contexts and contexts[0].pages:
                _page = contexts[0].pages[0]
            else:
                _browser_context = browser.contexts[0] if contexts else browser.new_context()
                _page = _browser_context.new_page()
            _browser = browser
            _managed_browser = False
            _active_channel = "cdp"
            return _page
        except Exception:
            pass # Fallback to Strategy 2
            
        # Strategy 2: Launch an installed, user-facing browser channel. Do
        # not silently launch Playwright's bundled test Chromium: it has a
        # different profile/UI and is the source of confusing browser tests.
        browser = None
        for channel in _configured_channels():
            try:
                logger.info(f"[Browser] Launching installed {channel} session.")
                browser = p.chromium.launch(channel=channel, headless=False)
                break
            except Exception as exc:
                logger.warning(f"[Browser] Could not launch {channel}: {exc}")
        if browser is None:
            logger.error("[Browser] No installed Chrome/Edge channel could be launched.")
            p.stop()
            _playwright = None
            _owner_thread_id = None
            return None
        _browser = browser
        _managed_browser = True
        _active_channel = channel
        _browser_context = browser.new_context(viewport={"width": 1280, "height": 720})
        _page = _browser_context.new_page()
        return _page
    except ImportError:
        logger.error("[Browser] Playwright not installed. Run: pip install playwright && playwright install")
        return None
    except Exception as e:
        logger.error(f"[Browser] Failed to init Playwright: {e}")
        return None


def execute_browser_action(action_dict: dict[str, Any]) -> bool:
    """
    Execute a browser-native action.
    Returns True if handled successfully, False if not handled or failed.
    """
    action_name = action_dict.get("action", "")
    params = action_dict.get("params", {})

    if action_name not in (
        "click", "double_click", "right_click", "click_by_text", "click_by_selector",
        "click_by_role", "fill_by_label", "read_text", "goto_url",
    ):
        return False

    # Coordinate clicks are desktop-safe by default. Only callers that
    # explicitly request browser-native coordinates may send them to a
    # Playwright page; otherwise act.py must use the real foreground window.
    if action_name in ("click", "double_click", "right_click") and not params.get("browser_native"):
        return False

    page = _init_browser()
    if not page:
        return False

    try:
        if action_name == "click":
            x = params.get("x")
            y = params.get("y")
            if x is not None and y is not None:
                logger.info(f"[Browser] click({x}, {y})")
                page.mouse.click(int(x), int(y))
                return True

        elif action_name == "double_click":
            x = params.get("x")
            y = params.get("y")
            if x is not None and y is not None:
                logger.info(f"[Browser] double_click({x}, {y})")
                page.mouse.dblclick(int(x), int(y))
                return True

        elif action_name == "right_click":
            x = params.get("x")
            y = params.get("y")
            if x is not None and y is not None:
                logger.info(f"[Browser] right_click({x}, {y})")
                page.mouse.click(int(x), int(y), button="right")
                return True
                
        elif action_name == "goto_url":
            url = params.get("url")
            if url:
                if not url.startswith("http"):
                    url = "https://" + url
                logger.info(f"[Browser] Navigating natively to {url}")
                page.goto(url, wait_until="domcontentloaded")
                return True
                
        elif action_name == "click_by_text":
            text = params.get("text")
            if text:
                logger.info(f"[Browser] Clicking text: '{text}'")
                _unique(page.get_by_text(text, exact=False), f"text={text!r}").click(timeout=3000)
                return True
                
        elif action_name == "click_by_selector":
            selector = params.get("selector")
            if selector:
                logger.info(f"[Browser] Clicking selector: '{selector}'")
                _unique(page.locator(selector), f"selector={selector!r}").click(timeout=3000)
                return True

        elif action_name == "click_by_role":
            role = params.get("role")
            name = params.get("name")
            if role and name:
                locator = page.get_by_role(str(role), name=str(name), exact=bool(params.get("exact", True)))
                _unique(locator, f"role={role!r}, name={name!r}").click(timeout=3000)
                return True

        elif action_name == "fill_by_label":
            label = params.get("label")
            value = params.get("value", "")
            if label is not None:
                locator = _unique(page.get_by_label(str(label), exact=True), f"label={label!r}")
                locator.fill(str(value), timeout=3000)
                return True

        elif action_name == "read_text":
            text = params.get("text")
            if text:
                locator = _unique(page.get_by_text(str(text), exact=False), f"text={text!r}")
                locator.wait_for(state="visible", timeout=3000)
                return True
                
    except Exception as e:
        logger.error(f"[Browser] Native action failed: {e}")
        return False

    return False


def open_managed_browser(channel: str | None = None) -> bool:
    """Open the single browser page used by deterministic browser tasks."""
    if channel is not None and not set_browser_channel(channel):
        return False
    page = _init_browser()
    if page is None:
        return False
    try:
        if not page.url or page.url == "about:blank":
            page.goto("about:blank", wait_until="domcontentloaded")
        return True
    except Exception as exc:
        logger.error(f"[Browser] Could not open managed browser: {exc}")
        return False


def goto_url(url: str) -> bool:
    page = _init_browser()
    if page is None:
        return False
    try:
        target = url if str(url).startswith(("http://", "https://")) else f"https://{url}"
        page.goto(target, wait_until="domcontentloaded", timeout=15000)
        return True
    except Exception as exc:
        logger.error(f"[Browser] Navigation failed: {exc}")
        return False


def search_web(query: str) -> bool:
    from urllib.parse import quote_plus
    return goto_url(f"https://www.google.com/search?q={quote_plus(str(query).strip())}")


def page_info() -> dict[str, str] | None:
    page = _init_browser()
    if page is None:
        return None
    try:
        return {"url": page.url, "title": page.title()}
    except Exception as exc:
        logger.error(f"[Browser] Could not read page info: {exc}")
        return None


def is_search_results_page() -> bool:
    info = page_info()
    if not info:
        return False
    return "google." in info["url"].lower() and "search" in info["url"].lower()


def find_text(text: str) -> bool:
    page = _init_browser()
    if page is None or not str(text).strip():
        return False
    try:
        locator = page.get_by_text(str(text).strip(), exact=False)
        locator.first.wait_for(state="visible", timeout=5000)
        return True
    except Exception as exc:
        logger.error(f"[Browser] Text not found: {exc}")
        return False


def click_text(text: str) -> bool:
    page = _init_browser()
    if page is None or not str(text).strip():
        return False
    try:
        locator = page.get_by_text(str(text).strip(), exact=False)
        locator.first.click(timeout=5000)
        page.wait_for_load_state("domcontentloaded", timeout=10000)
        return True
    except Exception as exc:
        logger.error(f"[Browser] Text click failed: {exc}")
        return False


def open_first_result() -> bool:
    page = _init_browser()
    if page is None:
        return False
    try:
        before = page.url
        links = page.locator("a")
        count = links.count()
        for index in range(count):
            link = links.nth(index)
            href = str(link.get_attribute("href") or "")
            text = str(link.inner_text(timeout=500) or "").strip()
            if not href.startswith(("http://", "https://")):
                continue
            if "google." in href and "/search" in href:
                continue
            if any(marker in href.lower() for marker in ("/aclk", "googleadservices", "doubleclick")):
                continue
            if not text or text.lower() in {"sign in", "images", "maps", "videos", "news"}:
                continue
            if "sponsored" in text.lower() or "advertisement" in text.lower():
                continue
            link.click(timeout=3000)
            page.wait_for_load_state("domcontentloaded", timeout=10000)
            return page.url != before
        return False
    except Exception as exc:
        logger.error(f"[Browser] Could not open a search result: {exc}")
        return False


def go_back() -> bool:
    page = _init_browser()
    if page is None:
        return False
    try:
        page.go_back(wait_until="domcontentloaded", timeout=10000)
        return True
    except Exception as exc:
        logger.error(f"[Browser] Back navigation failed: {exc}")
        return False


def open_new_tab() -> bool:
    global _browser_context, _page
    page = _init_browser()
    if page is None:
        return False
    try:
        context = page.context
        _page = context.new_page()
        _page.bring_to_front()
        return True
    except Exception as exc:
        logger.error(f"[Browser] New tab failed: {exc}")
        return False


def close_tab() -> bool:
    global _page
    page = _init_browser()
    if page is None:
        return False
    try:
        pages = page.context.pages
        if len(pages) <= 1:
            return False
        page.close()
        _page = pages[-2]
        _page.bring_to_front()
        return True
    except Exception as exc:
        logger.error(f"[Browser] Close tab failed: {exc}")
        return False


def close_browser() -> bool:
    global _browser_context, _page, _playwright, _browser, _owner_thread_id, _managed_browser, _active_channel
    try:
        if _browser is not None and _managed_browser:
            _browser.close()
        if _playwright is not None:
            _playwright.stop()
        _browser_context = None
        _page = None
        _browser = None
        _playwright = None
        _owner_thread_id = None
        _managed_browser = False
        _active_channel = None
        return True
    except Exception as exc:
        logger.error(f"[Browser] Close browser failed: {exc}")
        return False


# The functions above intentionally remain simple synchronous implementations;
# these wrappers marshal every Playwright call to the same dedicated thread.
# This is required when an agent action originates inside an asyncio loop.
for _browser_public_name in (
    "execute_browser_action",
    "open_managed_browser",
    "goto_url",
    "search_web",
    "page_info",
    "is_search_results_page",
    "find_text",
    "click_text",
    "open_first_result",
    "go_back",
    "open_new_tab",
    "close_tab",
    "close_browser",
):
    globals()[_browser_public_name] = _browser_operation(
        globals()[_browser_public_name]
    )
