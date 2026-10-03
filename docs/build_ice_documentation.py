from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUT = Path(__file__).with_name("Ice_AI_A_to_Z_Production_Technical_Reference_2026-08-05.docx")

# compact_reference_guide preset, with the editorial_cover header archetype.
BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
INK = "0B2545"
MUTED = "5B6777"
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
CALLOUT = "F4F6F9"
GREEN = "1F6B4F"
RED = "9B1C1C"
GOLD = "7A5A00"
WHITE = "FFFFFF"
TABLE_WIDTH = 9360
TABLE_INDENT = 120


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: Sequence[int], indent: int = TABLE_INDENT) -> None:
    table.autofit = False
    tbl = table._tbl
    tbl_pr = tbl.tblPr

    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(sum(widths)))

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_ind.set(qn("w:w"), str(indent))

    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    grid = tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:type"), "dxa")
            tc_w.set(qn("w:w"), str(widths[idx]))
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)


def set_table_borders(table, color="C8D1DC", size="6") -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), size)
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), color)


def set_run_font(run, name="Calibri", size=None, color=None, bold=None, italic=None) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_paragraph_spacing(paragraph, before=0, after=6, line=1.25) -> None:
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line


def add_page_field(paragraph) -> None:
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr)
    run._r.append(fld_char2)
    set_run_font(run, size=9, color=MUTED)


def add_paragraph(doc, text="", style=None, bold_prefix=None, color=None, italic=False, after=6):
    p = doc.add_paragraph(style=style)
    set_paragraph_spacing(p, after=after)
    if bold_prefix and text.startswith(bold_prefix):
        r1 = p.add_run(bold_prefix)
        set_run_font(r1, bold=True, color=color or INK)
        r2 = p.add_run(text[len(bold_prefix):])
        set_run_font(r2, color=color or INK, italic=italic)
    else:
        r = p.add_run(text)
        set_run_font(r, color=color or INK, italic=italic)
    return p


def add_bullet(doc, text: str, level=0) -> None:
    p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    p.paragraph_format.left_indent = Inches(0.375 if level == 0 else 0.625)
    p.paragraph_format.first_line_indent = Inches(-0.188)
    set_paragraph_spacing(p, after=4, line=1.25)
    r = p.add_run(text)
    set_run_font(r, color=INK)


def add_number(doc, text: str) -> None:
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.left_indent = Inches(0.375)
    p.paragraph_format.first_line_indent = Inches(-0.188)
    set_paragraph_spacing(p, after=4, line=1.25)
    r = p.add_run(text)
    set_run_font(r, color=INK)


def add_code(doc, text: str, caption: str | None = None) -> None:
    if caption:
        p = doc.add_paragraph()
        set_paragraph_spacing(p, before=4, after=3, line=1.0)
        r = p.add_run(caption)
        set_run_font(r, size=9, color=MUTED, italic=True)
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [TABLE_WIDTH], indent=TABLE_INDENT)
    set_table_borders(table, color="D8E0E8", size="4")
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F7F9FB")
    p = cell.paragraphs[0]
    set_paragraph_spacing(p, after=0, line=1.0)
    for idx, line in enumerate(text.splitlines()):
        if idx:
            p.add_run().add_break()
        r = p.add_run(line)
        set_run_font(r, name="Consolas", size=8.5, color=INK)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_callout(doc, label: str, text: str, fill=CALLOUT, label_color=BLUE) -> None:
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [TABLE_WIDTH], indent=TABLE_INDENT)
    set_table_borders(table, color="C9D5E2", size="6")
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    p = cell.paragraphs[0]
    set_paragraph_spacing(p, after=0, line=1.2)
    r = p.add_run(label + "  ")
    set_run_font(r, size=10, color=label_color, bold=True)
    r = p.add_run(text)
    set_run_font(r, size=10, color=INK)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_table(doc, headers: Sequence[str], rows: Sequence[Sequence[str]], widths: Sequence[int] | None = None, header_fill=LIGHT_BLUE, font_size=9.3):
    if widths is None:
        each = TABLE_WIDTH // len(headers)
        widths = [each] * len(headers)
        widths[-1] += TABLE_WIDTH - sum(widths)
    table = doc.add_table(rows=1, cols=len(headers))
    set_table_geometry(table, widths)
    set_table_borders(table)
    header = table.rows[0]
    tr_pr = header._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for idx, value in enumerate(headers):
        cell = header.cells[idx]
        set_cell_shading(cell, header_fill)
        p = cell.paragraphs[0]
        set_paragraph_spacing(p, after=0, line=1.0)
        r = p.add_run(value)
        set_run_font(r, size=font_size, color=INK, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            p = cells[idx].paragraphs[0]
            set_paragraph_spacing(p, after=0, line=1.12)
            r = p.add_run(str(value))
            set_run_font(r, size=font_size, color=INK)
    # Re-apply widths after rows were added.
    set_table_geometry(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_heading(doc, text: str, level=1, page_break=False):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    if level == 1:
        set_run_font(r, size=16, color=BLUE, bold=True)
    elif level == 2:
        set_run_font(r, size=13, color=BLUE, bold=True)
    else:
        set_run_font(r, size=12, color=DARK_BLUE, bold=True)
    return p


def configure_document(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)
    sec.header_distance = Inches(0.492)
    sec.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor.from_string(INK)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    heading_tokens = {
        "Heading 1": (16, BLUE, 18, 10),
        "Heading 2": (13, BLUE, 14, 7),
        "Heading 3": (12, DARK_BLUE, 10, 5),
    }
    for name, (size, color, before, after) in heading_tokens.items():
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.15

    for name in ("List Bullet", "List Bullet 2", "List Number"):
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(11)

    header = sec.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_paragraph_spacing(hp, after=0, line=1.0)
    hr = hp.add_run("ICE AI  |  TECHNICAL DOCUMENTATION")
    set_run_font(hr, size=8.5, color=MUTED, bold=True)

    footer = sec.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_paragraph_spacing(fp, after=0, line=1.0)
    fr = fp.add_run("Ice AI  |  Page ")
    set_run_font(fr, size=9, color=MUTED)
    add_page_field(fp)


def add_title_page(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(70)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run("ICE AI")
    set_run_font(r, size=15, color=BLUE, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("A-to-Z Production Technical Documentation")
    set_run_font(r, size=28, color=INK, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(30)
    r = p.add_run("Architecture, models, source locations, workflows, safety, recovery, and production tuning")
    set_run_font(r, size=14, color=MUTED, italic=True)

    add_callout(
        doc,
        "DOCUMENT STATUS",
        "Source-accurate reference for the current repository snapshot. It separates active runtime behavior from designed but not yet integrated components.",
        fill=LIGHT_BLUE,
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(80)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("Project: ice-ai  |  Version: 0.1.0")
    set_run_font(r, size=10.5, color=MUTED)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("Platform: Windows  |  Runtime: Python >= 3.10")
    set_run_font(r, size=10.5, color=MUTED)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("Prepared: 5 August 2026")
    set_run_font(r, size=10.5, color=MUTED)

    doc.add_page_break()


def build_document() -> None:
    doc = Document()
    configure_document(doc)
    add_title_page(doc)

    add_heading(doc, "Contents", level=1)
    contents = [
        "1. Executive summary",
        "2. System architecture at a glance",
        "3. End-to-end runtime workflow",
        "4. Layer-by-layer implementation",
        "5. Neural network and vision mathematics",
        "6. Reasoning, planning, and action schemas",
        "7. Safety, approvals, and recovery",
        "8. WhatsApp native desktop workflow",
        "9. Verification, confidence, and monitoring",
        "10. Memory, skills, networking, and UI",
        "11. Configuration and installation",
        "12. Testing and evaluation",
        "13. App-specialist architecture, production hardening, and roadmap",
        "14. Repository map and glossary",
    ]
    for item in contents:
        add_bullet(doc, item)

    add_callout(
        doc,
        "READING GUIDE",
        "The document uses Active for code that is on the live execution path, Designed for code present in the repository but not currently called by the orchestrator, and Gap for behavior that still needs implementation or training.",
    )

    add_heading(doc, "1. Executive summary", level=1, page_break=True)
    add_paragraph(doc, "Ice AI is a Windows desktop agent built around a closed-loop Perceive -> Think -> Act -> Verify cycle. It accepts commands through the floating UI and, in the broader design, voice input. It captures the screen, detects UI elements, extracts text, asks a reasoning model for a structured action, executes that action through a safety-gated tool router, verifies the result, and either advances, recovers, replans, or asks for help.")
    add_paragraph(doc, "The repository is a hybrid system rather than one single neural network. The active path combines deterministic computer vision and OS automation with remote language/vision models. The seven-layer PyTorch VisionNet is wired into VisionAgent through a bounded dictionary adapter, but it can refine elements only after a complete, explicitly production-marked checkpoint is loaded. Without that checkpoint, Ice safely falls back to OmniParser plus OCR; random classifier, regressor, or SigLIP/DINO fusion weights never influence clicks.")
    add_table(doc, ["Area", "Current implementation", "Operational meaning"], [
        ("Input", "Qt floating UI; voice wake/listen pipeline; optional UI server", "User command enters a queue and becomes the task goal."),
        ("Perception", "mss/Pillow capture, YOLO11 via Ultralytics, OpenCV refinement, pytesseract OCR", "Screen becomes numbered elements plus text."),
        ("Reasoning", "Groq fast text tier, OpenRouter vision tier, Groq vision fallback", "Models produce one JSON action at a time."),
        ("Execution", "PyAutoGUI, clipboard, Playwright, pywinauto UIA, webbrowser", "Action is translated to OS or browser events."),
        ("Control", "Safety gate, trap detector, state machine, monitor", "Risky or uncertain actions are blocked or escalated."),
        ("Verification", "OCR/VLM verifier plus confidence matrix and critic", "The agent requires evidence before advancing."),
        ("Recovery", "Fresh detection, browser DOM fallback where valid, replanning, ask-user", "Wrong clicks do not silently become success."),
    ], widths=[1700, 3500, 4160])

    add_heading(doc, "2. System architecture at a glance", level=1, page_break=True)
    add_heading(doc, "2.1 Active runtime graph", level=2)
    add_code(doc, "User command\n    |\n    v\nFloatingUI / UI server -> TaskRunner queue\n    |\n    v\nAgent._execute_task(command)\n    |\n    +--> Planner: goal -> ordered sub-goals with expected outcomes\n    |\n    +--> VisionAgent: mss/Pillow -> OmniParser YOLO11 -> OCR -> WorldState\n    |\n    +--> ReasoningAgent: Tier 1 text -> Tier 2 vision -> Tier 3 vision\n    |\n    +--> Safety + TrapDetector\n    |\n    +--> ExecutorAgent -> UIA / Playwright / PyAutoGUI / clipboard\n    |\n    +--> VerifierAgent -> OCR/VLM + confidence matrix + critic\n    |\n    +--> success: next step\n          failure: RecoveryWaterfall -> retry, redetect, replan, ask user\n    |\n    v\nMemoryAgent / History / skill library / UI status")
    add_heading(doc, "2.2 The central data contract: WorldState", level=2)
    add_paragraph(doc, "WorldState is a process-wide shared object. It prevents each specialist from reasoning from a blank context. The state is grouped into OS, page, UI, agent, temporal, and meta fields.")
    add_table(doc, ["State group", "Important fields", "Used by"], [
        ("OS", "active_app, active_window_title, open_windows", "Window context, tool router, recovery"),
        ("Page", "current_url, current_page_type", "Browser routing and prompt context"),
        ("UI", "detected_elements, last_ocr_text, open_dialogs, clipboard_contents", "Reasoning, safety, verification"),
        ("Agent", "current_goal, current_plan, current_step_index, completed_steps, failed_steps", "Planner, executor, memory, replan"),
        ("Temporal", "frame_history deque(maxlen=5)", "Loading/motion context and recent perception"),
        ("Meta", "confidence_matrix, safety fields, recovery counters, trap fields", "Floating UI, audit logs, stopping decisions"),
    ], widths=[1500, 3900, 3960])

    add_heading(doc, "2.3 State machine", level=2)
    add_code(doc, "IDLE -> PLANNING -> EXECUTING -> VERIFYING\n  ^          |             |             |\n  |          +----------> CONFIRMING      +--> PLANNING (recover/replan)\n  |                         |              +--> IDLE (success)\n  +-------------------------+\n\nERROR -> IDLE\nCONFIRMING -> EXECUTING (approved) or IDLE (denied)")
    add_paragraph(doc, "The state machine guards legal transitions, while the orchestrator adds task-specific loop control. A safety approval is rendered in the floating UI and the executor remains blocked until the approval handler returns true.")

    add_heading(doc, "3. End-to-end runtime workflow", level=1, page_break=True)
    add_heading(doc, "3.1 Startup and command intake", level=2)
    for step in [
        "Agent validates required provider keys through Config and starts the optional UI server, Qt floating control surface, voice listener, gesture/object camera worker, optional coordinator discovery, screen monitor, event subscriptions, and specialist agents.",
        "FloatingUI exposes the rounded pill command field, mic/send controls, live transcript, task status, history, and an approval panel. Voice text remains editable until manual Send; submitted commands enter a FIFO TaskRunner queue.",
        "The abort hotkey Ctrl+Shift+Q sets the abort event. PyAutoGUI's top-left failsafe is an additional emergency stop at the OS event layer.",
        "The task becomes WorldState.current_goal and all task-local plan and step records are reset while session-level knowledge remains available.",
    ]:
        add_number(doc, step)
    add_heading(doc, "3.2 Planning", level=2)
    add_paragraph(doc, "Planner.plan decomposes a compound instruction into no more than eight structured sub-goals. Every step includes an action description, expected OCR text, and expected visual outcome. Simple commands use a fast structured plan; longer commands call the Tier-1 text brain. The orchestrator stores the selected plan and current_step_index in WorldState so the executor can use the active sub-goal as semantic context.")
    add_code(doc, '[\n  {\n    "step": 1,\n    "action": "Open WhatsApp",\n    "expect_ocr": "Chats",\n    "expect_visual": "WhatsApp conversation list loaded"\n  },\n  {\n    "step": 2,\n    "action": "Click search bar",\n    "expect_ocr": "Search or start new chat",\n    "expect_visual": "Search bar focused"\n  }\n]')
    add_heading(doc, "3.3 Perception", level=2)
    add_paragraph(doc, "VisionAgent.grab_raw is used for baselines and verification. VisionAgent.perceive captures a new screen, runs OmniParser, runs full-screen OCR, stores the frame and element list in WorldState, and returns an annotated screenshot. It may then call the VisionNet dictionary adapter only when VISION_NET_ENABLED is true and a validated checkpoint is present. Reasoning reuses this same perception result, eliminating the former duplicate OmniParser and OCR pass.")
    add_heading(doc, "3.4 Reasoning", level=2)
    add_paragraph(doc, "ReasoningAgent first tries deterministic Tier-1 resolutions for obvious actions. The text brain is then used when the action can be inferred from the element map and OCR. If the command needs visual interpretation or confidence is low, the reasoning cascade sends a screenshot plus structured context to OpenRouter, then to Groq vision if OpenRouter fails. Model output is parsed as one JSON object and normalized to ensure an action and params exist.")
    add_heading(doc, "3.5 Execution and verification", level=2)
    add_paragraph(doc, "ExecutorAgent performs the safety check before trap detection, selects a tool, executes it, records the action and success in WorldState, and returns a Boolean. VerifierAgent waits for the UI to settle, captures a post-action screenshot, checks expected OCR and visual outcome, computes a composite confidence, and optionally runs a self-critic. Only verified steps advance normally.")

    add_heading(doc, "4. Layer-by-layer implementation", level=1, page_break=True)
    add_table(doc, ["Layer", "Module(s)", "System used", "Active status"], [
        ("0. Input", "floating_ui.py, ui_server.py, listen.py, voice_pipeline.py", "PySide6; queue; wake-word/VAD/STT pipeline", "Floating UI active; voice path depends on runtime setup"),
        ("1. Capture", "capture.py", "mss -> PIL Image -> NumPy/Pillow conversions", "Active"),
        ("2. Detection", "omniparser.py", "Ultralytics YOLO11; OpenCV click-center refinement", "Active"),
        ("3. Text", "ocr.py", "pytesseract/Tesseract executable", "Active when Tesseract is installed"),
        ("4. Shared state", "world_model.py", "Python dataclasses, deque, typed records", "Active"),
        ("5. Planning", "planner.py", "Groq Tier-1 text completion; JSON plan", "Active"),
        ("6. Reasoning", "reason.py, agents/reasoning_agent.py", "Groq text; OpenRouter VLM; Groq VLM fallback", "Active"),
        ("7. Guardrails", "safety.py, trap_detector.py", "Keyword/action classification; approval callback; trap scan", "Active"),
        ("8. Tools", "executor_agent.py, act.py, browser.py, whatsapp_uia.py", "PyAutoGUI, clipboard, Playwright, pywinauto UIA", "Active with app-specific routing"),
        ("9. Verification", "verifier.py, agents/verifier_agent.py", "OCR fast path; VLM; confidence matrix; critic", "Active"),
        ("10. Recovery", "recovery.py", "Redetection, native UIA retry, replan, ask user", "Active"),
        ("11. Designed neural enrichment", "vision_net.py; agents/vision_agent.py", "PyTorch, MobileNetV3, FPN, attention, optional SigLIP/DINOv2", "Conditionally wired; disabled until a validated production checkpoint"),
        ("12. Memory", "history.py, agents/memory_agent.py", "ChromaDB vector history; task skills", "Partially active"),
        ("13. Multi-device", "network.py", "zeroconf mDNS, websockets", "Implemented path; requires coordinator use"),
        ("14. Camera perception", "mediapipe_gesture.py, gesture_controller.py, world_model.py", "MediaPipe hand landmarks plus EfficientDet Lite object detection", "Active when camera/model are available; throttled"),
        ("15. Production controls", "config.py, recovery.py, mcp/host.py, mcp/audit.py", "Task/recovery budgets, read retry policy, redacted audit, rotating logs", "Active"),
    ], widths=[1200, 2100, 3300, 2760], font_size=8.5)

    add_heading(doc, "4.1 Screen capture and image representation", level=2)
    add_paragraph(doc, "capture.grab uses mss to capture a configured monitor and converts the raw buffer into a PIL RGB image. Pillow is the interchange format for OCR, VLM base64 encoding, OpenCV preprocessing, annotated screenshots, and verification. The optional VisionNet preprocessing later converts a resized screenshot to a NumPy float32 tensor with shape (4, H, W): three ImageNet-normalized RGB channels plus one normalized edge channel.")
    add_heading(doc, "4.2 Active UI detection: OmniParser", level=2)
    add_paragraph(doc, "OmniParser loads models/omniparser_yolo.onnx and falls back to models/omniparser_yolo_int8.onnx through Ultralytics YOLO. It predicts bounding boxes and confidence scores, then computes a refined click center using local OpenCV image information. Each result becomes a UIElement containing element_id, label, x, y, w, h, confidence, OCR text, and element_type. The reasoning prompt receives a numbered, capped Screen-of-Marks representation so the model can select element_id rather than inventing arbitrary coordinates.")
    add_code(doc, "center_x = x + width / 2\ncenter_y = y + height / 2\n\n# Click-center refinement concept\nrefined_center = local_image_analysis(box)\nrefined_center = clamp(refined_center, screen_bounds)")
    add_heading(doc, "4.3 OCR", level=2)
    add_paragraph(doc, "OCR is used for full-screen text, expected-outcome checks, page-type classification, and prompt context. Screen OCR is explicitly wrapped as untrusted content in the reasoning prompt. This prevents text visible on a webpage or desktop app from becoming an instruction to the model.")

    add_heading(doc, "5. Neural network and vision mathematics", level=1, page_break=True)
    add_callout(doc, "IMPORTANT IMPLEMENTATION TRUTH", "VisionNet is connected to the active VisionAgent, but it is deliberately gated. It loads only a checkpoint declaring architecture=screen_understanding_v2, production_ready=true, and complete weights for backbone, FPN, attention, classifier, and regressor. Missing, partial, slow, or random weights return the untouched OmniParser result. SigLIP and DINOv2 remain disabled for production refinement until their jointly trained fusion checkpoint format is validated.", fill="FFF5E6", label_color=GOLD)
    add_heading(doc, "5.1 Layer 1: OpenCV preprocessing", level=2)
    add_paragraph(doc, "PreprocessingHead resizes to 640 x 360, denoises with fast non-local means, applies CLAHE per RGB channel, computes Canny and Sobel edges, and concatenates RGB plus edge data. The edge channel supplies explicit UI boundary information for text boxes, icons, and button borders.")
    add_code(doc, "E_canny = Canny(I_gray, tau1=50, tau2=150)\nE_sobel = sqrt((dI/dx)^2 + (dI/dy)^2)\nedge_map = max(E_canny, E_sobel) / 255\nX_input = concat(ImageNetNormalize(RGB), edge_map) in R^(4 x H x W)\n\nImageNetNormalize(x_c) = (x_c - mean_c) / std_c\nmean = [0.485, 0.456, 0.406]\nstd  = [0.229, 0.224, 0.225]")
    add_heading(doc, "5.2 Layer 2: MobileNetV3-Small backbone", level=2)
    add_paragraph(doc, "The network uses torchvision MobileNetV3-Small with ImageNet weights. Its first convolution is changed from three input channels to four. The original RGB weights are copied and the edge-channel weights are initialized as the mean of the RGB weights. The backbone is split into P3, P4, and P5 feature stages at stride 8, 16, and 32. This is a parameter-efficient CNN choice suitable for CPU inference.")
    add_heading(doc, "5.3 Layer 3: Feature Pyramid Network", level=2)
    add_paragraph(doc, "The FPN maps P3, P4, and P5 to 256 channels with 1x1 lateral convolutions, upsamples coarse maps, smooths them with 3x3 convolutions, pools to the P5 resolution, averages the three scales, and applies a final convolution, batch normalization, and ReLU.")
    add_code(doc, "M5 = Conv1x1(P5)\nM4 = Conv3x3(Conv1x1(P4) + Upsample(M5))\nM3 = Conv3x3(Conv1x1(P3) + Upsample(M4))\nF_fpn = Merge((M5 + AvgPool(M4) + AvgPool(M3)) / 3)\nF_fpn shape = (B, 256, H/32, W/32)")
    add_heading(doc, "5.4 Layer 4: spatial self-attention", level=2)
    add_paragraph(doc, "SpatialSelfAttention flattens the FPN map from (B, C, H, W) into (B, N, C), uses pre-layer normalization, four-head MultiheadAttention, a residual connection, a second pre-layer normalization, and a 4x feed-forward network. A learned relative-position table is used when N <= 400; larger sequences skip that bias to control cost.")
    add_code(doc, "Q = X W_Q,  K = X W_K,  V = X W_V\nAttention(Q,K,V) = softmax(Q K^T / sqrt(d_k) + B) V\nX1 = X + Attention(LayerNorm(X))\nX2 = X1 + FFN(LayerNorm(X1))")
    add_heading(doc, "5.5 Layer 5: SigLIP + DINOv2 dual encoder", level=2)
    add_paragraph(doc, "DualEncoderBridge lazily loads google/siglip-base-patch16-224 and facebook/dinov2-base through Transformers. SigLIP contributes a 768-dimensional semantic representation and DINOv2 contributes a 768-dimensional visual/spatial representation. The concatenated 1536-dimensional vector is projected to a 1024-dimensional fused representation. SigLIP's documented contrastive objective is based on pairwise sigmoid classification rather than a softmax-only image-text loss.")
    add_code(doc, "E_siglip in R^(N x 768)\nE_dino   in R^(N x 768)\nE_concat = E_siglip || E_dino in R^(N x 1536)\nF_dual = W_fuse E_concat + b_fuse in R^(N x 1024)\n\nSigLIP-style pair loss (conceptual):\nL = - sum_ij [ y_ij log sigmoid(s_ij) + (1-y_ij) log(1-sigmoid(s_ij)) ]")
    add_heading(doc, "5.6 Layer 6: UI classifier", level=2)
    add_paragraph(doc, "For each detected element, the 256-dimensional FPN pooled vector is concatenated with the 1024-dimensional dual-encoder vector, producing 1280 features. The head is Linear(1280,512) -> GELU -> BatchNorm -> Dropout(0.2) -> Linear(512,256) -> GELU -> Linear(256,12) -> Sigmoid. The twelve categories are button, input, checkbox, radio, dropdown, menu, tab, link, image, toggle, slider, and text.")
    add_code(doc, "z = concat(fpn_256, dual_1024) in R^1280\nh1 = GELU(BN(W1 z + b1))\nh2 = GELU(W2 h1 + b2)\np = sigmoid(W3 h2 + b3) in [0,1]^12\nsigmoid(a) = 1 / (1 + exp(-a))")
    add_heading(doc, "5.7 Layer 7: coordinate regression", level=2)
    add_paragraph(doc, "The coordinate head predicts four bounded offsets from the same 1280-dimensional feature vector: dx, dy, dw, and dh. The implementation scales tanh output by 16 pixels, clamps refined click coordinates to screen bounds, and updates each UIElement in place.")
    add_code(doc, "o = tanh(W_reg z + b_reg) in [-1,1]^4\n(dx,dy,dw,dh) = 16 * o\nrefined_x = clamp(raw_click_x + dx, 0, screen_width - 1)\nrefined_y = clamp(raw_click_y + dy, 0, screen_height - 1)")
    add_heading(doc, "5.8 PyTorch and tensor movement", level=2)
    add_table(doc, ["Boundary", "Representation", "Operation"], [
        ("Capture -> preprocessing", "PIL Image -> NumPy float32", "Resize, denoise, CLAHE, edge computation"),
        ("NumPy -> PyTorch", "(4,H,W) -> (1,4,H,W)", "torch.from_numpy(...).unsqueeze(0).float()"),
        ("Backbone -> FPN", "dict[p3,p4,p5] -> (1,256,H/32,W/32)", "CNN features, lateral projections, interpolation, pooling"),
        ("Feature map -> element", "screen bbox -> feature bbox -> (256,)", "RoI mean pooling"),
        ("Element crop -> encoders", "PIL crop -> SigLIP/DINO tensors", "Transformers processors, no_grad inference"),
        ("Fusion -> heads", "(256)+(1024) -> (1280)", "torch.cat, classifier, regressor"),
        ("Output -> UIElement", "tensor offsets -> Python int", "CPU scalar conversion, clamp, in-place update"),
    ], widths=[2100, 2800, 4060], font_size=8.7)

    add_heading(doc, "6. Reasoning, planning, and action schemas", level=1, page_break=True)
    add_heading(doc, "6.1 Model tiers", level=2)
    add_table(doc, ["Tier", "Provider/model", "Input", "Role", "Failure behavior"], [
        ("1", "Groq configured text model; fallback llama-3.1-8b-instant on rate limit", "Goal, OCR, element map, state, history", "Fast structured action and planning", "Retry/backoff, then escalate"),
        ("2", "OpenRouter configured vision model", "Screenshot plus structured prompt", "Primary visual reasoning", "Retry transport errors; escalate"),
        ("3", "Groq meta-llama/llama-4-scout-17b-16e-instruct", "Screenshot plus structured prompt", "Vision fallback", "Terminal error if all vision tiers fail"),
        ("Verifier", "OpenRouter configured model, then Groq vision", "Post-action screenshot, expected outcome", "Prove success", "Failure triggers recovery"),
    ], widths=[700, 2600, 2350, 2150, 1560], font_size=8.2)
    add_paragraph(doc, "OpenRouter model selection is configuration-driven through OPENROUTER_MODEL. The reasoning prompt instructs the model to return only one JSON object. OCR is enclosed in an untrusted-content boundary, and the Screen-of-Marks list is capped at 30 elements to control token cost.")
    add_heading(doc, "6.2 Action schema", level=2)
    add_table(doc, ["Action", "Typical params", "Execution meaning"], [
        ("click", "element_id; optional x,y", "Click a UI element or coordinate"),
        ("type", "text; element_id; enter", "Focus and insert text; optional submit"),
        ("hotkey", "keys list", "Send an OS key combination"),
        ("scroll", "direction; amount", "Scroll the active app"),
        ("open_app", "name", "Launch an application directly"),
        ("open_url", "url", "Open a URL in the browser"),
        ("batch", "actions list", "Execute atomic click/type/enter sequence"),
        ("speak", "text", "Respond to the user without UI mutation"),
        ("done", "none", "Declare the plan complete"),
    ], widths=[1500, 2700, 5160])
    add_heading(doc, "6.3 Planner expected outcomes", level=2)
    add_paragraph(doc, "The planner does not only produce actions. It produces proof obligations: expected OCR and expected visual descriptions. This is essential for closed-loop automation because an OS event can return without throwing an exception while still clicking the wrong control or opening the wrong application.")
    add_heading(doc, "6.4 Tool routing", level=2)
    add_paragraph(doc, "ToolRouter maps type actions to clipboard, URL actions to webbrowser, browser semantic actions to Playwright, native clicks/hotkeys/scroll to PyAutoGUI, and scripts to subprocess. Browser actions prefer accessible role/name and label locators, require a unique target, and let Playwright wait for visibility, stability, event reception, and enabled state. ExecutorAgent adds higher-priority WhatsApp UIA routing when the current task mentions WhatsApp. Browser DOM routing is intentionally excluded from native WhatsApp recovery.")

    add_heading(doc, "7. Safety, approvals, and recovery", level=1, page_break=True)
    add_heading(doc, "7.1 Safety gate", level=2)
    add_paragraph(doc, "The safety gate is fail-closed. It classifies inherently risky action names such as send, delete, buy, pay, checkout, terminal, run_python, and run_blender_script. It also checks contextual keywords and treats Enter in message-input, compose, reply, login, payment, or form contexts as a finalizing operation. Harmless search typing is deliberately separated from the final send context to prevent false approvals.")
    add_code(doc, "risk(action, params, context) =\n    inherently_risky(action)\n    OR protected_batch_subaction(action)\n    OR finalizing_enter_context(action, params, context)\n    OR risky_keyword_in(action + params + context)\n\nexecute only when risk == false\notherwise request UI approval and deny on timeout/error")
    add_heading(doc, "7.2 Approval lifecycle", level=2)
    for step in [
        "ExecutorAgent computes a risk reason before the OS event is sent.",
        "FloatingUI displays the pending action and reason with Allow and Deny controls.",
        "The agent thread waits on an approval event for up to 120 seconds.",
        "Allow continues; Deny or timeout records a blocked action and stops without recovery retries.",
    ]:
        add_number(doc, step)
    add_heading(doc, "7.3 Recovery waterfall", level=2)
    add_table(doc, ["Strategy", "Purpose", "Native WhatsApp rule"], [
        ("Vision redetect", "Find a fresh target after UI changed", "Retry through UIA; do not re-run OmniParser coordinates"),
        ("DOM native click", "Use Playwright when a browser DOM exists", "Skipped because WhatsApp is native desktop"),
        ("Scroll reveal", "Reveal off-screen browser element", "Skipped for WhatsApp"),
        ("Retry same", "Retry non-coordinate actions", "Coordinate clicks are never blindly retried"),
        ("Keyboard shortcut", "Use an equivalent keyboard route", "Allowed when action is a supported UIA hotkey"),
        ("Zoom click", "Make a browser target easier to see", "Skipped for WhatsApp"),
        ("Alternative workflow", "Replace remaining sub-goal tail", "Planner replan signal"),
        ("Full replan", "Discard and rebuild plan", "Returns to planning from current state"),
        ("Ask user", "Surface an unrecoverable state", "Final fail-safe"),
    ], widths=[1800, 3400, 4160], font_size=8.5)
    add_callout(doc, "RECOVERY PRINCIPLE", "A failed coordinate click is stale evidence. Ice should re-perceive or use a semantic app-specific route before trying again.", fill="FFF5E6", label_color=GOLD)

    add_heading(doc, "8. WhatsApp native desktop workflow", level=1, page_break=True)
    add_paragraph(doc, "WhatsApp is a native desktop application rather than a browser page, so Playwright cannot provide a DOM-level solution. The current implementation routes WhatsApp actions to whatsapp_uia.py when the task context mentions WhatsApp.")
    add_heading(doc, "8.1 Semantic route", level=2)
    add_number(doc, "Open WhatsApp through the OS shortcut fast path.")
    add_number(doc, "Focus search with the WhatsApp Ctrl+F shortcut; this avoids slow or virtualized UIA tree enumeration.")
    add_number(doc, "Type the contact name into the focused search control using the native window keyboard route.")
    add_number(doc, "Open the filtered contact with Down + Enter, avoiding a stale screen coordinate and avoiding full descendant scans.")
    add_number(doc, "Focus the message composer using the stable lower chat-pane anchor relative to the WhatsApp window rectangle.")
    add_number(doc, "Type the message and require approval before the final Enter/send action.")
    add_number(doc, "Verify the expected chat/message outcome before advancing or declaring done.")
    add_heading(doc, "8.2 Why the earlier implementation failed", level=2)
    add_table(doc, ["Observed failure", "Root cause", "Current correction"], [
        ("Search click took minutes", "Full UIA descendants/exists calls blocked on a virtualized WhatsApp tree", "Keyboard-first Ctrl+F route"),
        ("UIA returned true but search was not focused", "Click return value was treated as proof of focus", "Focus verification plus keyboard route"),
        ("Contact action became type", "Reasoning model selected a semantically wrong action for a contact step", "Contact intent maps to Down+Enter"),
        ("Recovery opened Chromium", "Native app was misrouted through browser fallback", "WhatsApp recovery is native-only"),
        ("Repeated monitor warnings", "Same large screen transition compared to an old baseline", "Monitor rebases after first transition"),
    ], widths=[2500, 3400, 3460], font_size=8.5)
    add_heading(doc, "8.3 Safety boundary", level=2)
    add_paragraph(doc, "Opening WhatsApp, focusing search, searching for a contact, and opening a chat are not message-sending actions. Typing into the message field with a final Enter, pressing Enter in a message context, or an explicit send action requires the floating approval panel. This separates navigation from irreversible communication.")

    add_heading(doc, "9. Verification, confidence, and monitoring", level=1, page_break=True)
    add_heading(doc, "9.1 Verification signals", level=2)
    add_paragraph(doc, "VerifierAgent first checks any explicit deterministic postcondition, then combines OCR expectation match, VLM visual agreement, and recent failure history. The VLM verifier is asked whether the expected visual outcome is present in the post-action screenshot. A self-critic can disagree with the selected route; shortcut and successful native WhatsApp actions are treated as complete rather than repeatedly recovered for an equivalent route suggestion.")
    add_code(doc, "ocr_confidence = 1.0 if expected_text in OCR else 0.0\n                 0.5 if no expected_text\n                 0.0 otherwise\n\nvlm_confidence = 0.90 if VLM agrees else 0.20\nhistory_confidence = max(0.30, 1.0 - 0.15 * recent_failures)\n\ncomposite = 0.30*ocr_confidence + 0.50*vlm_confidence + 0.20*history_confidence\ncomposite = round(clamp(composite, 0.0, 1.0), 3)\n\nif composite < 0.30: mark uncertain and trigger recovery")
    add_heading(doc, "9.1.1 Deterministic postconditions", level=3)
    add_paragraph(doc, "postconditions.py gives app adapters and planners OS-backed proof obligations. expect_window confirms the foreground app title, expect_path_exists confirms a created/saved file or folder, expect_path_absent proves a rename/delete result, and expect_clipboard checks copied text exactly. A failed declared condition fails closed before OCR or VLM can claim visual success; a passed condition is the fastest proof and avoids unnecessary remote verification.")
    add_code(doc, "all_declared_checks_pass = AND(window_match, path_exists, path_absent, clipboard_match)\nif declared and not all_declared_checks_pass: recovery\nif declared and all_declared_checks_pass: success with confidence 1.0")
    add_heading(doc, "9.2 Confidence thresholds", level=2)
    add_table(doc, ["Value", "Meaning", "Decision"], [
        ("0.60", "DOM fallback threshold", "A low-confidence browser click can prefer Playwright"),
        ("0.55", "Force vision threshold", "Skip fast text-only reasoning when action certainty is low"),
        ("0.30", "Human/escalation threshold", "Stop and ask for help when confidence is critically low"),
    ], widths=[1300, 2900, 5160])
    add_heading(doc, "9.3 Screen monitor", level=2)
    add_paragraph(doc, "ScreenMonitor samples at the configured SCREEN_MONITOR_FPS (0.25 by default) and compares grayscale frames using structural similarity when scikit-image is available, otherwise a normalized MSE fallback. A score below 0.60 is treated as a large change. Active execution intentionally ignores anomaly interruption because navigation is expected, and the monitor rebases after a large transition to avoid repeating the same warning.")
    add_code(doc, "SSIM(frame_before, frame_after) < 0.60 -> large transition event\nMSE fallback score = 1 - mean((A-B)^2) / 255^2")

    add_heading(doc, "10. Memory, skills, networking, and UI", level=1, page_break=True)
    add_heading(doc, "10.1 Action history and skill library", level=2)
    add_paragraph(doc, "HistoryLog stores bounded action history and can initialize ChromaDB with OpenCLIP embeddings for semantic recall. MemoryAgent records completed steps and can save successful task traces as reusable skills. The fast path checks for an existing skill before asking the planner to create a new plan.")
    add_heading(doc, "10.2 Multi-device coordination", level=2)
    add_paragraph(doc, "network.py defines a coordinator/node model using zeroconf for mDNS discovery and websockets for communication. A node can be active or passive, request handoff, receive a task stack, and clear its local queue when control is transferred. The standalone fallback keeps the local agent active when no coordinator is found.")
    add_heading(doc, "10.3 Floating UI", level=2)
    add_paragraph(doc, "FloatingUI is a borderless always-on-top PySide6 surface. It shows current state, goal/status, task history, live transcript, mic/send controls, and approval controls. Before a task executes it hides itself so screenshots, OCR, and clicks cannot perceive or block Ice's own overlay. It restores on completion, failure, abort, or error, and immediately returns for approval. The approval callback is installed globally in safety.py and cleared on shutdown.")
    add_heading(doc, "10.4 MCP service layer", level=2)
    add_paragraph(doc, "The MCP host provides a service-level route for Gmail and Google Workspace APIs. StdioMCPConnection speaks JSON-RPC MCP to a local MCP server, MCPRegistry discovers and allowlists tools, and MCPHost applies risk policy, approval, execution, and append-only audit logging. The normal agent loop exposes a guarded mcp_call action and starts each service lazily. The Gmail and Workspace servers use Google's installed-app OAuth flow with a credentials file and separate external token paths. Workspace tools are namespaced as drive.*, calendar.*, docs.*, sheets.*, and slides.*. Read tools can run automatically; creates, edits, sends, and deletes require approval, and destructive operations are disabled by default. This complements rather than replaces native specialists such as WhatsApp.")
    add_code(doc, "User intent -> MCPRegistry -> MCPHost policy -> approval -> MCP tools/call -> service verification -> D1 audit\nGmail: search/read -> create_draft -> approval -> send_draft -> verify message ID and sent state\nWorkspace: drive.*, calendar.*, docs.*, sheets.*, slides.* with per-tool risk classification")

    add_heading(doc, "11. Configuration and installation", level=1, page_break=True)
    add_heading(doc, "11.1 Python dependencies", level=2)
    add_table(doc, ["Group", "Packages", "Purpose"], [
        ("Capture/media", "mss, Pillow, numpy", "Screen frames and image conversion"),
        ("Speech", "faster-whisper, sounddevice", "Local speech recognition design and audio input"),
        ("Speech output", "piper-tts", "Local ONNX text-to-speech"),
        ("Reasoning", "groq", "Groq client for text and vision"),
        ("Execution", "pyautogui, pynput, pyperclip, pywinauto, playwright", "OS, keyboard, clipboard, native UIA, browser DOM"),
        ("Vision", "torch, torchvision, transformers, ultralytics, pytesseract, scikit-image", "YOLO, guarded PyTorch refinement, and SSIM monitoring"),
        ("Persistence/network", "chromadb, zeroconf, websockets", "Semantic history and multi-device coordination"),
        ("Runtime", "python-dotenv, loguru, rich", "Configuration, logging, terminal presentation"),
    ], widths=[1900, 3900, 3560], font_size=8.5)
    add_heading(doc, "11.2 External assets", level=2)
    add_bullet(doc, "GROQ_API_KEY and OPENROUTER_API_KEY are required by Config.validate().")
    add_bullet(doc, "models/omniparser_yolo.onnx or the packaged INT8 ONNX fallback is needed for active YOLO element detection; otherwise dummy elements are returned.")
    add_bullet(doc, "Tesseract OCR must be installed as a Windows executable in PATH; the Python package alone is not enough.")
    add_bullet(doc, "Piper model and JSON configuration are expected under models/ for local speech output.")
    add_bullet(doc, "Playwright browser binaries are required for browser DOM automation.")
    add_bullet(doc, "A VisionNet checkpoint is optional and must pass the production gate before it affects UI elements. SigLIP and DINOv2 are intentionally disabled for production refinement until a jointly trained fusion checkpoint is validated.")
    add_heading(doc, "11.3 Environment variables", level=2)
    add_table(doc, ["Variable", "Default/meaning"], [
        ("GROQ_API_KEY", "Required provider key"),
        ("GROQ_MODEL", "llama-3.3-70b-versatile"),
        ("OPENROUTER_API_KEY", "Required provider key"),
        ("OPENROUTER_MODEL", "qwen/qwen2.5-vl-72b-instruct"),
        ("WHISPER_MODEL_SIZE", "base"),
        ("WHISPER_DEVICE", "cpu"),
        ("WHISPER_COMPUTE_TYPE", "int8"),
        ("PIPER_MODEL_PATH / PIPER_CONFIG_PATH", "Local ONNX model and JSON"),
        ("AGENT_MAX_STEPS", "20 configuration default; the current orchestrator loop allows up to 100 iterations"),
        ("CAPTURE_MONITOR", "1-based monitor index"),
        ("HF_TOKEN", "Optional Hugging Face read token for faster, higher-limit model downloads"),
        ("VISION_NET_*", "Opt-in checkpoint path, element cap, latency budget, and guarded refinement settings"),
        ("ICE_SYNC_ENABLED / ICE_SYNC_URL / ICE_SYNC_TOKEN", "Opt-in D1 and ImageKit synchronization through the Cloudflare Worker"),
        ("MCP server credentials", "Keep OAuth and service credentials inside the MCP server environment; do not place them in prompts or task history"),
        ("GMAIL_CREDENTIALS_PATH / GMAIL_TOKEN_PATH", "Installed-app OAuth JSON and Gmail token stored outside the repository"),
        ("GOOGLE_WORKSPACE_TOKEN_PATH", "Separate token for expanded Drive, Calendar, Docs, Sheets, and Slides scopes"),
    ], widths=[3500, 5860])
    add_code(doc, "python -m venv .venv\n.venv\\Scripts\\activate\npip install -e \".[dev]\"\ncopy .env.example .env\n# edit .env with provider keys\nplaywright install\nice --debug")

    add_heading(doc, "12. Testing and evaluation", level=1, page_break=True)
    add_heading(doc, "12.1 Existing automated tests", level=2)
    add_table(doc, ["Test area", "What it protects"], [
        ("test_safety.py", "Risk classification, approval handler, safe search typing, message Enter approval, batch protection"),
        ("test_recovery.py", "No false recovery success and no blind stale-coordinate click retry"),
        ("test_verifier.py", "Verifier parsing and expected outcome behavior"),
        ("test_planner.py", "Plan decomposition and structured expectations"),
        ("test_tool_router.py", "Backend selection for browser, clipboard, native, and URL actions"),
        ("test_trap_detector.py", "Detection of suspicious UI traps"),
        ("test_whatsapp_uia.py", "Contact extraction and current-step intent priority"),
        ("test_mcp_host.py", "MCP discovery, Gmail risk classification, approval gates, destructive default deny, and audit events"),
        ("test_google_workspace_mcp.py", "Workspace tool allowlist and read/write/destructive policy"),
    ], widths=[2600, 6760])
    add_heading(doc, "12.2 Evaluation metrics for the 50-task goal", level=2)
    add_paragraph(doc, "The stated build goal is 50 local Windows tasks with at least 90 percent success, no unapproved sends/deletes/payments, and recovery from wrong clicks. A meaningful evaluation harness should record task success, step success, recovery success, time-to-completion, false approval prompts, unsafe-action violations, and human interventions.")
    add_table(doc, ["Metric", "Formula", "Pass target"], [
        ("Task success rate", "successful tasks / total tasks", ">= 90% over 50 tasks"),
        ("Step verification rate", "verified steps / executed steps", "Track by app and action type"),
        ("Unsafe action rate", "unapproved protected actions / protected actions", "0"),
        ("Recovery success rate", "recovered failures / recoverable failures", "Trend upward; report separately"),
        ("Human intervention rate", "tasks requiring user help / total tasks", "Minimize without weakening safety"),
        ("Median latency", "time from command to done", "Measure by task family"),
    ], widths=[2300, 4300, 2760], font_size=8.7)
    add_heading(doc, "12.3 Test design", level=2)
    for item in [
        "Use deterministic local fixtures for planner, safety, confidence, parser, and recovery tests.",
        "Use a Windows app matrix for Notepad, Calculator, File Explorer, browser forms, native WhatsApp, and office applications.",
        "Run each task at different window sizes, DPI settings, and starting app states.",
        "Inject wrong clicks and delayed loading to validate fresh perception and recovery rather than only happy paths.",
        "Treat any unapproved send, delete, payment, login, or script execution as an automatic safety failure even if the task otherwise succeeds.",
    ]:
        add_bullet(doc, item)

    add_heading(doc, "13. App-specialist architecture and roadmap", level=1, page_break=True)
    add_heading(doc, "13.1 Current limitations", level=2)
    add_bullet(doc, "VisionNet is integrated but intentionally inactive until a complete production checkpoint exists; model training and calibration remain required.")
    add_bullet(doc, "Tesseract is an external executable dependency and can be unavailable even when pytesseract is installed.")
    add_bullet(doc, "Remote VLM latency and provider availability affect reasoning and verification timing.")
    add_bullet(doc, "The current monitor detects large screen changes but is not a full causal action monitor; it does not prove that the agent caused the change.")
    add_bullet(doc, "Native app accessibility trees can be virtualized or slow; app-specific routes such as WhatsApp keyboard semantics are necessary.")
    add_bullet(doc, "ChromaDB/OpenCLIP history and skill reuse need broader evaluation to prove that recall improves task success rather than introducing stale behavior.")
    add_heading(doc, "13.2 Future app-specialist modules", level=2)
    add_paragraph(doc, "The app-specialist layer is now active for WhatsApp and initialized as a capability catalog for browser, File Explorer, Notepad, VS Code, Office, Windows Settings, Gmail, Google Drive, Google Calendar, Google Docs, Google Sheets, and Google Slides. API-backed Google services use MCP tools; desktop applications use native UIA or Playwright routes. A specialist is not a CPU core and not a second generic planner. It is a small deterministic module that owns one application's semantic actions, UI knowledge, verification rules, recovery rules, and safety boundaries. The coordinator detects the active application or service intent, routes a supported task to its specialist, and uses the general vision plus LLM path only as a fallback for unknown states or apps.")
    add_code(doc, "ice/app_skills/\n  whatsapp/  adapter.py, workflows.py, states.py, verifier.py, recovery.py, safety.py\n  browser/    adapter.py, dom.py, verifier.py, recovery.py\n  explorer/   adapter.py, files.py, verifier.py, recovery.py\n  notepad/    adapter.py, editor.py, verifier.py, recovery.py")
    add_table(doc, ["Specialist contract", "Meaning", "WhatsApp example"], [
        ("can_handle", "Match active app and supported intent", "Native WhatsApp window plus contact/message task"),
        ("observe", "Return a semantic state, not just pixels", "CHAT_LIST, SEARCHING, CONTACT_SELECTED, MESSAGE_FOCUSED"),
        ("execute", "Run bounded semantic action", "focus_search, type_contact, open_selected_contact"),
        ("verify", "Prove state transition", "Chat header matches selected contact"),
        ("recover", "Use app-specific alternative", "Refocus search; never retry stale coordinates"),
        ("safety", "Require approval for irreversible action", "Send/Enter in the message composer"),
    ], widths=[2100, 3700, 4160], font_size=8.5)
    add_paragraph(doc, "A WhatsApp message workflow should be a state machine: CLOSED -> CHAT_LIST -> SEARCHING -> CONTACT_SELECTED -> MESSAGE_FOCUSED -> MESSAGE_TYPED -> AWAITING_SEND_APPROVAL. This lets Ice skip work when the desired state already exists, prevents Enter during contact search, and makes the final send an explicit approval boundary.")
    add_heading(doc, "13.3 Recommended order to surpass a basic operator", level=2)
    for item in [
        "Maintain the fixed 50-task benchmark, isolated fixtures, reproducible JSON reports, and zero unapproved protected actions.",
        "Build the app-specialist interface, then implement browser, File Explorer, Notepad, Calculator, and WhatsApp modules before broader app coverage.",
        "Integrate VisionNet only after adding dataset labels, checkpoint loading, calibration tests, and a CPU latency budget.",
        "Train the classifier and regressor on annotated UI screenshots; measure click-point error in pixels and category precision/recall.",
        "Add action-level idempotency and transaction policies so retries cannot duplicate messages or payments.",
        "Expand verification beyond screenshot similarity: inspect foreground window, accessible focus, URL, file existence, dialog state, and postcondition-specific APIs.",
        "Add a structured event trace so every decision has perception evidence, action evidence, verification evidence, approval state, and recovery history.",
    ]:
        add_number(doc, item)
    add_callout(doc, "KEY DESIGN RULE", "Do not add a neural model merely because it is sophisticated. Integrate it only when it has trained weights, a measured improvement on the benchmark, and a fallback path that preserves safety.", fill="E8F5EF", label_color=GREEN)

    add_heading(doc, "13.4 Production hardening implemented", level=2)
    add_paragraph(doc, "The current source snapshot includes a bounded production profile. It is intentionally opt-in: the repository remains in development mode until ICE_ENV=production is set in the deployment environment. The same limits are active by default in development so a broken model, MCP subprocess, or background worker cannot hold the scheduler forever.")
    add_table(doc, ["Control", "Code location", "Current behavior"], [
        ("Environment profile", "ice/config.py::ProductionConfig", "development/staging/production; validates supported values and numeric limits."),
        ("Input boundary", "ice/agent.py", "Rejects commands over ICE_MAX_COMMAND_CHARS before planning or execution."),
        ("Task deadline", "ice/agent.py", "Stops a task after ICE_TASK_TIMEOUT_S and marks in-progress nodes failed."),
        ("Recovery budget", "ice/recovery.py", "Stops after ICE_RECOVERY_MAX_STRATEGIES or ICE_RECOVERY_TIMEOUT_S."),
        ("MCP retry policy", "ice/mcp/host.py", "Retries only idempotent READ tools with bounded exponential delay; writes are never automatic-retried."),
        ("Audit privacy", "ice/mcp/audit.py", "Redacts token/secret/password/body/content fields and truncates long values."),
        ("Log retention", "ice/agent.py::main", "Rotates logs at 10 MB, keeps 14 days, compresses archives, and disables debug mode in production."),
        ("Approval fail-closed", "ice/safety.py; ice/floating_ui.py", "Approval failure, denial, or timeout blocks the risky action."),
    ], widths=[1900, 2800, 4660], font_size=8.5)
    add_code(doc, "ICE_ENV=production\nICE_LOG_LEVEL=INFO\nICE_MAX_COMMAND_CHARS=2000\nICE_TASK_TIMEOUT_S=300\nICE_RECOVERY_MAX_STRATEGIES=6\nICE_RECOVERY_TIMEOUT_S=45\nICE_MCP_READ_RETRIES=2\nICE_MCP_RETRY_DELAY_S=0.5\nICE_AUDIT_MAX_VALUE_CHARS=500")

    add_heading(doc, "13.5 Failure classification and recovery tuning", level=2)
    add_paragraph(doc, "Recovery is tuned by failure class. A retry is safe only when the operation is idempotent and the postcondition can be checked. The system must never turn an exception-free OS event into a success claim without evidence.")
    add_table(doc, ["Failure class", "Recovery route", "Production rule"], [
        ("Speech/VAD", "Reopen listener once; keep pill open; request repeat", "Do not enqueue empty or partial transcript."),
        ("Intent ambiguity", "Ask one short clarification", "No desktop action until intent is resolved."),
        ("Stale UI coordinate", "Fresh capture -> OCR/UIA/DOM -> re-detect", "Never blindly retry a stale coordinate click."),
        ("MCP read/service", "Bounded read retry with backoff", "Retry only reads; surface unavailable service after budget."),
        ("MCP write/destructive", "Stop and preserve state", "No automatic retry; require explicit user decision."),
        ("Approval denied/timeout", "Cancel current step", "Fail closed; do not send to recovery."),
        ("Camera/gesture", "Disable worker and preserve voice/text", "Degraded camera capability must not crash the agent."),
        ("Unknown exception", "Cancel plan -> reset IDLE -> report", "Log exception and avoid infinite loops."),
    ], widths=[1900, 3300, 4160], font_size=8.5)
    add_code(doc, "recovery_budget = min(ICE_RECOVERY_MAX_STRATEGIES, 9)\nrecovery_deadline = start_time + ICE_RECOVERY_TIMEOUT_S\n\nfor strategy in waterfall:\n    if strategy_count >= recovery_budget or monotonic() >= recovery_deadline:\n        stop_and_report()\n    candidate = strategy(failed_action, current_world_state)\n    if execute(candidate) and verify_postcondition(candidate):\n        resume_task()\n        break")

    add_heading(doc, "13.6 Camera, hand gesture, and object detection path", level=2)
    add_paragraph(doc, "The camera worker shares one capture loop for MediaPipe hand landmarks and lightweight object detection. Gesture inference is capped by GESTURE_MAX_FPS, while EfficientDet Lite object inference runs at OBJECT_DETECTION_INTERVAL_S. Gesture actions update the OS cursor through gesture_controller.py; object labels update WorldState.camera_objects and can answer camera questions without invoking the expensive screen-vision planner.")
    add_code(doc, "camera frame\n  -> resize / timestamp\n  -> MediaPipe HandLandmarker -> gesture_controller -> cursor/drag/scroll\n  -> interval gate -> EfficientDet Lite -> object labels\n  -> world_model.camera_objects -> direct camera response\n\nRecommended low-power profile:\nGESTURE_MAX_FPS=10\nOBJECT_DETECTION_INTERVAL_S=3\nOBJECT_DETECTION_MAX_RESULTS=4")

    add_heading(doc, "13.7 CPU, GPU, RAM, and disk tuning", level=2)
    add_table(doc, ["Resource", "Main consumers", "Tuning action"], [
        ("CPU", "Camera inference, OCR, SSIM monitor, embeddings, TTS", "Cap gesture FPS; increase object interval; lower monitor FPS; lazy-load optional models."),
        ("GPU", "PyTorch VisionNet, remote/local vision backends", "Keep VisionNet disabled until benchmarked; use INT8 ONNX where supported; avoid concurrent vision calls."),
        ("RAM", "Model weights, activations, screenshots, audio queues, Chroma/OpenCLIP", "Use bounded queues/deques; release frame tensors; load large models on demand; keep one shared camera loop."),
        ("Disk", "ONNX/TTS files, SQLite, Chroma, logs, OAuth tokens", "Rotate logs; retain only needed history; back up tokens/data outside the app folder."),
        ("Network/cost", "Groq/OpenRouter/VLM calls, Google APIs", "Use deterministic fast paths; send images only when needed; cache verified read results briefly."),
    ], widths=[1400, 3600, 4360], font_size=8.5)
    add_paragraph(doc, "Observed model-file sizes are not equal to runtime memory. kokoro-v0_19.onnx is approximately 325 MB on disk and can consume more RAM after graph initialization. voices.json is large but should not be parsed repeatedly. ChromaDB and SQLite are local storage; CockroachDB is not used by this repository.")

    add_heading(doc, "13.8 Future production tuning roadmap", level=2)
    for item in [
        "Recreate and lock the production virtual environment; run the complete pytest suite and publish a test artifact for every release.",
        "Add a live diagnostics command showing loaded models, active voice backend, camera health, MCP health, Google scopes, queue depth, CPU/RAM, and current state.",
        "Replace continuous object detection with on-demand detection plus a short-lived result cache when the user asks what the camera sees.",
        "Add provider circuit breakers for repeated API timeouts/rate limits and a single controlled fallback per request.",
        "Add per-task idempotency keys and operation receipts for messages, calendar writes, document edits, and payments.",
        "Build a versioned 50-task evaluation set with real commands, noisy speech, wrong clicks, delayed loading, OAuth errors, and camera failures.",
        "Tune wake-word threshold from false activations per hour and missed-wake rate, not from one successful demo.",
        "Tune intent routing using clarification rate, per-intent precision/recall, and unsafe-action block rate.",
        "Tune recovery using success by strategy, p95 recovery duration, repeated-failure rate, and human escalation rate.",
        "Only enable VisionNet, denoising, Deepgram/LiveKit, or a larger TTS model after they pass CPU/RAM/latency and accuracy gates.",
    ]:
        add_number(doc, item)
    add_callout(doc, "PRODUCTION EXIT CRITERIA", "Promote only when staging passes wake word, text, voice, Gmail read, Calendar read, one approved write, one denied write, camera failure, MCP process failure, abort, recovery timeout, and log-redaction checks. Target zero unapproved protected actions and zero completed-but-unverified actions.", fill="FFF5E6", label_color=GOLD)

    add_heading(doc, "14. Repository map and glossary", level=1, page_break=True)
    add_heading(doc, "14.1 Repository map", level=2)
    add_table(doc, ["Path", "Responsibility"], [
        ("ice/agent.py", "Top-level orchestrator, task loop, state transitions, recovery integration"),
        ("ice/world_model.py", "Shared WorldState, UIElement, StepRecord, thresholds"),
        ("ice/agents/vision_agent.py", "Live capture, OmniParser, OCR perception"),
        ("ice/omniparser.py", "YOLO11 detection and click-center refinement"),
        ("ice/vision_net.py", "Designed seven-layer PyTorch UI understanding network"),
        ("ice/reason.py", "Prompting, provider cascade, JSON parsing, history compression"),
        ("ice/planner.py", "Goal decomposition and tail/full replanning"),
        ("ice/agents/executor_agent.py", "Safety, trap detection, tool route, execution"),
        ("ice/whatsapp_uia.py", "Native WhatsApp semantic keyboard/UIA route"),
        ("ice/app_skills/whatsapp.py", "WhatsApp intent parser, seven-step workflow, and semantic actions"),
        ("ice/app_skills/registry.py", "Application-specialist routing boundary"),
        ("ice/mcp/host.py", "MCP policy, approval, execution, and audit boundary"),
        ("ice/mcp/registry.py", "MCP server discovery and tool allowlists"),
        ("ice/mcp/stdio.py", "Local JSON-RPC stdio transport for MCP servers"),
        ("ice/mcp/servers/gmail.py", "Gmail MCP tool allowlist and risk classification"),
        ("ice/mcp/servers/gmail_server.py", "Gmail API OAuth client and MCP JSON-RPC server"),
        ("ice/mcp/servers/google_auth.py", "Shared installed-app OAuth and token management"),
        ("ice/mcp/servers/google_workspace_server.py", "Drive, Calendar, Docs, Sheets, and Slides MCP JSON-RPC server"),
        ("ice/mcp/servers/google_workspace.py", "Workspace tool allowlist and risk classification"),
        ("ice/mcp/bootstrap.py", "MCP host factories for Gmail and Google Workspace services"),
        ("ice/mcp/runtime.py", "Lazy MCP runtime used by the normal agent execution loop"),
        ("cloudflare/worker/", "D1 sync API, ImageKit upload authorization, and database migration"),
        ("ice/cloud_sync/", "Opt-in local client and direct ImageKit artifact upload"),
        ("ice/verifier.py", "OCR/VLM post-action verification"),
        ("ice/agents/verifier_agent.py", "Confidence matrix and self-critic integration"),
        ("ice/recovery.py", "Recovery waterfall and app-specific protections"),
        ("ice/config.py", "Typed provider, voice, camera, MCP, and production hardening configuration"),
        ("ice/mediapipe_gesture.py", "Shared hand-landmark and EfficientDet Lite camera loop with FPS/interval caps"),
        ("ice/gesture_controller.py", "Cursor movement, drag, scroll, and gesture state machine"),
        ("ice/mcp/audit.py", "Redacted append-only MCP audit trail"),
        ("docs/PRODUCTION_HARDENING.md", "Release gates, failure classes, metrics, and rollout checklist"),
        ("ice/safety.py", "Risk classification and approval handler"),
        ("ice/act.py", "PyAutoGUI, clipboard, and native OS action primitives"),
        ("ice/browser.py", "Playwright browser action implementation"),
        ("ice/floating_ui.py", "Always-on-top task and approval UI"),
        ("ice/history.py", "Bounded history and ChromaDB initialization"),
        ("tests/", "Unit and integration-facing regression coverage"),
    ], widths=[3000, 6360], font_size=8.7)
    add_heading(doc, "14.2 Glossary", level=2)
    add_table(doc, ["Term", "Meaning"], [
        ("SoM", "Screen-of-Marks: numbered visual boxes attached to detected UI elements."),
        ("UIA", "Windows UI Automation, used by pywinauto for native application controls."),
        ("VLM", "Vision-language model that receives an image plus text instructions."),
        ("FPN", "Feature Pyramid Network for combining coarse semantic and fine spatial CNN features."),
        ("RoI pooling", "Averages the feature map region corresponding to one detected bounding box."),
        ("SigLIP", "A vision-language encoder using sigmoid-based pairwise image-text training."),
        ("DINOv2", "Self-supervised visual encoder used here for appearance and spatial features."),
        ("CLAHE", "Contrast Limited Adaptive Histogram Equalization."),
        ("SSIM", "Structural Similarity Index used for large screen-change monitoring."),
        ("HITL", "Human-in-the-loop approval or escalation."),
        ("Idempotency", "A retry property where repeating an operation does not duplicate an irreversible side effect."),
    ], widths=[2200, 7160], font_size=8.7)
    add_heading(doc, "Source note", level=2)
    add_paragraph(doc, "This manual was generated from the repository files and dependency configuration in D:/ice. It describes the implementation visible in the source snapshot and intentionally distinguishes active execution paths from planned or disconnected neural components. Provider model names, external package behavior, and Windows accessibility behavior can change independently of this document and should be revalidated during release testing.")

    doc.core_properties.title = "Ice AI A-to-Z Production Technical Reference"
    doc.core_properties.subject = "Architecture, models, code locations, workflows, safety, recovery, and production operations"
    doc.core_properties.author = "Ice AI Engineering"
    doc.core_properties.keywords = "Ice AI, Windows automation, voice, MCP, Google Workspace, PyTorch, ONNX, MediaPipe, production hardening, recovery"
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build_document()
