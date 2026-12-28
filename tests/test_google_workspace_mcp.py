from ice.mcp.registry import MCPRegistry
from ice.mcp.servers.google_workspace import (
    GOOGLE_WORKSPACE_ALLOWED_TOOLS,
    google_workspace_tool_policy,
    register_google_workspace,
)
from ice.mcp.types import MCPRisk, MCPTool


class FakeWorkspaceConnection:
    def list_tools(self):
        return [
            MCPTool("drive.search_files", "Search Drive"),
            MCPTool("calendar.create_event", "Create event"),
            MCPTool("docs.append_text", "Append Docs text"),
            MCPTool("sheets.get_values", "Read Sheets"),
            MCPTool("slides.batch_update", "Update Slides"),
            MCPTool("calendar.delete_event", "Delete event"),
        ]

    def call_tool(self, name, arguments):
        raise AssertionError(f"Not expected in policy test: {name} {arguments}")


def test_workspace_allowlist_contains_all_five_services():
    assert any(name.startswith("drive.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)
    assert any(name.startswith("calendar.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)
    assert any(name.startswith("docs.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)
    assert any(name.startswith("sheets.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)
    assert any(name.startswith("slides.") for name in GOOGLE_WORKSPACE_ALLOWED_TOOLS)


def test_workspace_policy_separates_read_write_and_delete():
    assert google_workspace_tool_policy(MCPTool("drive.search_files", "Search")).risk == MCPRisk.READ
    assert google_workspace_tool_policy(MCPTool("calendar.create_event", "Create")).risk == MCPRisk.WRITE
    assert google_workspace_tool_policy(MCPTool("calendar.delete_event", "Delete")).risk == MCPRisk.DESTRUCTIVE


def test_workspace_registry_filters_and_transforms_tools():
    registry = MCPRegistry()
    register_google_workspace(registry, FakeWorkspaceConnection())

    assert registry.resolve("google_workspace", "drive.search_files").risk == MCPRisk.READ
    assert registry.resolve("google_workspace", "calendar.create_event").requires_approval is True


def test_calendar_event_creation_routing():
    from PIL import Image
    from ice.reason import decide

    blank = Image.new("RGB", (640, 480), color=(0, 0, 0))
    action = decide(blank, "make a scheule a event for tomorrow named janani on calender")
    assert action["action"] == "mcp_call"
    assert action["params"]["server"] == "google_workspace"
    assert action["params"]["tool"] == "calendar.create_event"
    assert action["params"]["arguments"]["summary"] == "Janani"
    assert "start" in action["params"]["arguments"]
    assert "end" in action["params"]["arguments"]


def test_calendar_event_list_routing():
    from PIL import Image
    from ice.reason import decide

    blank = Image.new("RGB", (640, 480), color=(0, 0, 0))
    action = decide(blank, "what is event on my calender towmmorow")
    assert action["action"] == "mcp_call"
    assert action["params"]["server"] == "google_workspace"
    assert action["params"]["tool"] == "calendar.list_events"
    assert "time_min" in action["params"]["arguments"]
    assert "time_max" in action["params"]["arguments"]


def test_agent_fast_path_calendar_create():
    from ice.agent import Agent
    res = Agent._try_mcp_fast_path("schedule event", "add a new event called Project Review tomorrow at 4 pm on calendar")
    assert res is not None
    assert res["action"] == "mcp_call"
    assert res["params"]["server"] == "google_workspace"
    assert res["params"]["tool"] == "calendar.create_event"
    assert "Project Review" in res["params"]["arguments"]["summary"]
    assert "T16:00:00" in res["params"]["arguments"]["start"]


def test_agent_fast_path_calendar_list():
    from ice.agent import Agent
    res = Agent._try_mcp_fast_path("check agenda", "what is on my calendar tomorrow")
    assert res is not None
    assert res["action"] == "mcp_call"
    assert res["params"]["server"] == "google_workspace"
    assert res["params"]["tool"] == "calendar.list_events"
    assert "time_min" in res["params"]["arguments"]


def test_workspace_server_create_event_dict_unpack(monkeypatch):
    from ice.mcp.servers import google_workspace_server

    class FakeEvents:
        def __init__(self):
            self.last_body = None
        def insert(self, calendarId, body):
            self.last_body = body
            return self
        def execute(self):
            return {"id": "ev_123", **self.last_body}

    class FakeService:
        def events(self):
            return fake_events

    fake_events = FakeEvents()
    monkeypatch.setattr(google_workspace_server, "_service", lambda name: FakeService())

    res = google_workspace_server._calendar({
        "_tool": "calendar.create_event",
        "title": "Meeting With Janani",
        "start": {"dateTime": "2026-11-22T10:00:00+05:30"},
        "end": {"dateTime": "2026-11-22T11:00:00+05:30"},
    })

    assert res["id"] == "ev_123"
    assert res["summary"] == "Meeting With Janani"
    assert res["start"] == {"dateTime": "2026-11-22T10:00:00+05:30"}
    assert res["end"] == {"dateTime": "2026-11-22T11:00:00+05:30"}


def test_drive_search_files_routing():
    from PIL import Image
    from ice.reason import decide

    blank = Image.new("RGB", (640, 480), color=(0, 0, 0))
    action = decide(blank, "search my drive for Q3 financial report")
    assert action["action"] == "mcp_call"
    assert action["params"]["server"] == "google_workspace"
    assert action["params"]["tool"] == "drive.search_files"
    assert action["params"]["arguments"]["query"] == "Q3 financial report"


def test_drive_create_folder_routing():
    from PIL import Image
    from ice.reason import decide

    blank = Image.new("RGB", (640, 480), color=(0, 0, 0))
    action = decide(blank, "create folder Projects on drive")
    assert action["action"] == "mcp_call"
    assert action["params"]["server"] == "google_workspace"
    assert action["params"]["tool"] == "drive.create_folder"
    assert action["params"]["arguments"]["name"] == "Projects"


def test_docs_create_document_routing():
    from PIL import Image
    from ice.reason import decide

    blank = Image.new("RGB", (640, 480), color=(0, 0, 0))
    action = decide(blank, "create a google doc named Project Proposal")
    assert action["action"] == "mcp_call"
    assert action["params"]["server"] == "google_workspace"
    assert action["params"]["tool"] == "docs.create_document"
    assert action["params"]["arguments"]["title"] == "Project Proposal"


def test_sheets_create_spreadsheet_routing():
    from PIL import Image
    from ice.reason import decide

    blank = Image.new("RGB", (640, 480), color=(0, 0, 0))
    action = decide(blank, "create a spreadsheet named Budget 2026")
    assert action["action"] == "mcp_call"
    assert action["params"]["server"] == "google_workspace"
    assert action["params"]["tool"] == "sheets.create_spreadsheet"
    assert action["params"]["arguments"]["title"] == "Budget 2026"


def test_slides_create_presentation_routing():
    from PIL import Image
    from ice.reason import decide

    blank = Image.new("RGB", (640, 480), color=(0, 0, 0))
    action = decide(blank, "create a presentation named Pitch Deck")
    assert action["action"] == "mcp_call"
    assert action["params"]["server"] == "google_workspace"
    assert action["params"]["tool"] == "slides.create_presentation"
    assert action["params"]["arguments"]["title"] == "Pitch Deck"


def test_agent_fast_path_drive_and_docs():
    from ice.agent import Agent

    # Drive search
    res = Agent._try_mcp_fast_path("search drive", "search my drive for taxes")
    assert res is not None
    assert res["params"]["tool"] == "drive.search_files"
    assert res["params"]["arguments"]["query"] == "taxes"

    # Drive create folder
    res = Agent._try_mcp_fast_path("create folder", "create folder Invoices on drive")
    assert res is not None
    assert res["params"]["tool"] == "drive.create_folder"
    assert res["params"]["arguments"]["name"] == "Invoices"

    # Docs create
    res = Agent._try_mcp_fast_path("create doc", "create a google doc named Meeting Notes")
    assert res is not None
    assert res["params"]["tool"] == "docs.create_document"
    assert res["params"]["arguments"]["title"] == "Meeting Notes"

    # Sheets create
    res = Agent._try_mcp_fast_path("create sheet", "create a spreadsheet named Expenses")
    assert res is not None
    assert res["params"]["tool"] == "sheets.create_spreadsheet"
    assert res["params"]["arguments"]["title"] == "Expenses"

    # Slides create
    res = Agent._try_mcp_fast_path("create slides", "create a presentation named All Hands")
    assert res is not None
    assert res["params"]["tool"] == "slides.create_presentation"
    assert res["params"]["arguments"]["title"] == "All Hands"


def test_workspace_server_flexible_arguments_and_missing(monkeypatch):
    from ice.mcp.servers import google_workspace_server

    class FakeFiles:
        def __init__(self):
            self.last_body = None
            self.last_list_kwargs = None
        def create(self, body, fields):
            self.last_body = body
            return self
        def list(self, **kwargs):
            self.last_list_kwargs = kwargs
            return self
        def execute(self):
            if self.last_body is not None:
                return {"id": "f_123", **self.last_body}
            return {"files": [{"id": "f_999", "name": "found"}]}

    class FakeDocs:
        def __init__(self):
            self.last_body = None
        def create(self, body):
            self.last_body = body
            return self
        def execute(self):
            return {"documentId": "doc_123", **self.last_body}

    class FakeSheets:
        def __init__(self):
            self.last_body = None
        def create(self, body):
            self.last_body = body
            return self
        def execute(self):
            return {"spreadsheetId": "sheet_123", **self.last_body}

    class FakeSlides:
        def __init__(self):
            self.last_body = None
        def create(self, body):
            self.last_body = body
            return self
        def execute(self):
            return {"presentationId": "slide_123", **self.last_body}

    fake_files = FakeFiles()
    fake_docs = FakeDocs()
    fake_sheets = FakeSheets()
    fake_slides = FakeSlides()

    class FakeService:
        def files(self):
            return fake_files
        def documents(self):
            return fake_docs
        def spreadsheets(self):
            return fake_sheets
        def presentations(self):
            return fake_slides

    monkeypatch.setattr(google_workspace_server, "_service", lambda name: FakeService())

    # 1. drive.create_folder with 'title' instead of 'name'
    res = google_workspace_server._drive({"_tool": "drive.create_folder", "title": "MyFolder"})
    assert res["id"] == "f_123"
    assert res["name"] == "MyFolder"

    # drive.create_folder missing arguments
    err = google_workspace_server._drive({"_tool": "drive.create_folder"})
    assert "error" in err

    # 2. docs.create_document with 'name' instead of 'title'
    res = google_workspace_server._docs({"_tool": "docs.create_document", "name": "MyDoc"})
    assert res["documentId"] == "doc_123"
    assert res["title"] == "MyDoc"

    # docs.create_document missing arguments
    err = google_workspace_server._docs({"_tool": "docs.create_document"})
    assert "error" in err

    # 3. sheets.create_spreadsheet with 'name' instead of 'title'
    res = google_workspace_server._sheets({"_tool": "sheets.create_spreadsheet", "name": "MySheet"})
    assert res["spreadsheetId"] == "sheet_123"
    assert res["properties"]["title"] == "MySheet"

    # sheets.create_spreadsheet missing arguments
    err = google_workspace_server._sheets({"_tool": "sheets.create_spreadsheet"})
    assert "error" in err

    # 4. slides.create_presentation with 'name' instead of 'title'
    res = google_workspace_server._slides({"_tool": "slides.create_presentation", "name": "MySlide"})
    assert res["presentationId"] == "slide_123"
    assert res["title"] == "MySlide"

    # slides.create_presentation missing arguments
    err = google_workspace_server._slides({"_tool": "slides.create_presentation"})
    assert "error" in err


def test_gmail_server_structured_error_responses():
    from ice.mcp.servers import gmail_server

    class FakeMessages:
        def list(self, userId, q, maxResults):
            return self
        def execute(self):
            # Simulate no messages found
            return {"messages": []}

    class FakeUsers:
        def messages(self):
            return FakeMessages()

    class FakeGmailService:
        def users(self):
            return FakeUsers()

    fake_service = FakeGmailService()

    # read_latest_message when no messages match: returns structured dict with 'error'
    res = gmail_server._call_tool(fake_service, "read_latest_message", {"query": "in:inbox"})
    assert isinstance(res, dict)
    assert "error" in res
    assert "messages" in res

    # read_message with missing message_id
    res = gmail_server._call_tool(fake_service, "read_message", {})
    assert isinstance(res, dict)
    assert "error" in res

    # create_draft with missing recipient
    res = gmail_server._call_tool(fake_service, "create_draft", {"body": "hello"})
    assert isinstance(res, dict)
    assert "error" in res

    # send_message with missing recipient
    res = gmail_server._call_tool(fake_service, "send_message", {"body": "hello"})
    assert isinstance(res, dict)
    assert "error" in res

    # send_draft with missing draft_id
    res = gmail_server._call_tool(fake_service, "send_draft", {})
    assert isinstance(res, dict)
    assert "error" in res

    # unknown tool
    res = gmail_server._call_tool(fake_service, "non_existent_tool", {})
    assert isinstance(res, dict)
    assert "error" in res

    # verify _result marks isError=True on error dictionaries
    err_res = gmail_server._result({"error": "test error"})
    assert err_res["isError"] is True
    assert err_res["structuredContent"] == {"error": "test error"}


