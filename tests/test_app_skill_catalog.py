from ice.app_skills.catalog import SKILL_CATALOG, detect_skill


def test_catalog_has_researched_control_surfaces_for_major_apps():
    assert set(("browser", "explorer", "notepad", "vscode", "office", "settings", "whatsapp")) <= set(SKILL_CATALOG)
    assert SKILL_CATALOG["browser"].control_surface == "Playwright DOM"
    assert "filesystem" in SKILL_CATALOG["explorer"].control_surface
    assert "UI Automation" in SKILL_CATALOG["whatsapp"].control_surface


def test_catalog_routes_apps_by_active_window_or_command():
    assert detect_skill(active_app="chrome").key == "browser"
    assert detect_skill(command="open the File Explorer folder").key == "explorer"
    assert detect_skill(command="send a WhatsApp message").key == "whatsapp"
