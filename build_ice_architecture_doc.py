from pathlib import Path
from datetime import datetime
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE

OUT=Path(r"D:\ice\ICE_Complete_Architecture_and_Neural_Network_Report.docx")
NAVY="12233F"; BLUE="2F6FED"; CYAN="18A6B8"; PALE="EAF2FF"; LIGHT="F4F7FB"; INK="1E293B"; MUTED="5B6B82"
def shade(c,fill):
    p=c._tc.get_or_add_tcPr(); x=OxmlElement("w:shd"); x.set(qn("w:fill"),fill); p.append(x)
def borders(c,color="D8E1EE"):
    p=c._tc.get_or_add_tcPr(); b=OxmlElement("w:tcBorders")
    for e in ("top","left","bottom","right","insideH","insideV"):
        x=OxmlElement("w:"+e); x.set(qn("w:val"),"single"); x.set(qn("w:sz"),"6"); x.set(qn("w:color"),color); b.append(x)
    p.append(b)
def cell(c,text,bold=False,color=INK,size=8.5):
    c.text=""; p=c.paragraphs[0]; p.paragraph_format.space_after=Pt(1); r=p.add_run(str(text)); r.bold=bold; r.font.name="Aptos"; r.font.size=Pt(size); r.font.color.rgb=RGBColor.from_string(color); c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
def table(doc,heads,rows):
    t=doc.add_table(rows=1,cols=len(heads)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style="Table Grid"
    for i,x in enumerate(heads): cell(t.rows[0].cells[i],x,True,"FFFFFF",8.5); shade(t.rows[0].cells[i],NAVY); borders(t.rows[0].cells[i],NAVY)
    for row in rows:
        cs=t.add_row().cells
        for i,x in enumerate(row): cell(cs[i],x); shade(cs[i],"FFFFFF" if len(t.rows)%2 else LIGHT); borders(cs[i])
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
def para(doc,text,style=None):
    p=doc.add_paragraph(style=style); p.paragraph_format.space_after=Pt(5); p.add_run(text); return p
def code(doc,text):
    p=doc.add_paragraph(style="Code"); p.paragraph_format.left_indent=Inches(.18); p.paragraph_format.right_indent=Inches(.18); p.paragraph_format.keep_together=True; r=p.add_run(text.strip()); r.font.name="Consolas"; r.font.size=Pt(8); return p
def flow(doc,title,text):
    p=doc.add_paragraph(style="Flow"); r=p.add_run(title+"\n"); r.bold=True; r.font.name="Aptos"; r.font.size=Pt(10); r.font.color.rgb=RGBColor.from_string(BLUE); r=p.add_run(text.strip()); r.font.name="Consolas"; r.font.size=Pt(8); r.font.color.rgb=RGBColor.from_string(INK)
def note(doc,label,text,fill=PALE):
    t=doc.add_table(rows=1,cols=1); c=t.cell(0,0); shade(c,fill); borders(c,"B9CBE8"); c.text=""; p=c.paragraphs[0]; p.paragraph_format.space_after=Pt(1); r=p.add_run(label+"  "); r.bold=True; r.font.color.rgb=RGBColor.from_string(BLUE); r.font.size=Pt(9); r=p.add_run(text); r.font.size=Pt(9); r.font.color.rgb=RGBColor.from_string(INK); doc.add_paragraph().paragraph_format.space_after=Pt(1)
def bullet(doc,text): doc.add_paragraph(text,style="List Bullet")

doc=Document(); s=doc.sections[0]; s.top_margin=Inches(.72); s.bottom_margin=Inches(.7); s.left_margin=Inches(.82); s.right_margin=Inches(.82)
normal=doc.styles["Normal"]; normal.font.name="Aptos"; normal.font.size=Pt(9.5); normal.font.color.rgb=RGBColor.from_string(INK); normal.paragraph_format.space_after=Pt(5); normal.paragraph_format.line_spacing=1.08
for name,size,color in [("Title",30,NAVY),("Heading 1",18,NAVY),("Heading 2",13,BLUE),("Heading 3",10.5,CYAN)]:
    st=doc.styles[name]; st.font.name="Aptos Display" if name=="Title" else "Aptos"; st.font.size=Pt(size); st.font.bold=True; st.font.color.rgb=RGBColor.from_string(color); st.paragraph_format.space_before=Pt(10); st.paragraph_format.space_after=Pt(5)
doc.styles.add_style("Code",WD_STYLE_TYPE.PARAGRAPH); doc.styles["Code"].paragraph_format.keep_together=True
doc.styles.add_style("Flow",WD_STYLE_TYPE.PARAGRAPH); doc.styles["Flow"].paragraph_format.left_indent=Inches(.18); doc.styles["Flow"].paragraph_format.right_indent=Inches(.18)
head=s.header.paragraphs[0]; head.text="ICE  /  SYSTEM ARCHITECTURE"; head.runs[0].font.size=Pt(8); head.runs[0].font.bold=True; head.runs[0].font.color.rgb=RGBColor.from_string(BLUE)
foot=s.footer.paragraphs[0]; foot.alignment=WD_ALIGN_PARAGRAPH.RIGHT; foot.add_run("Engineering reference  •  Generated from D:\\ice source tree").font.size=Pt(8)

para(doc,"ICE", "Title"); para(doc,"Complete architecture, neural-network, algorithm, memory, and execution-flow reference","Subtitle"); note(doc,"Purpose","A source-grounded A-to-Z report for the current Ice desktop assistant. It explains where each component lives, what it does, how data moves through it, which models are loaded, and which paths are fallback, optional, disabled, or not demonstrated as active.")
table(doc,["Report field","Value"],[("Repository","D:\\ice"),("Generated",datetime.now().strftime("%Y-%m-%d")),("Primary entry point","ice\\agent.py -> main()"),("UI","ice\\floating_ui.py; optional ice\\ui_server.py"),("Model formats","ONNX and PyTorch"),("External reasoning","Groq and/or OpenRouter when configured"),("Integrations","MCP Google Workspace + Gmail; Windows UI/browser/WhatsApp")])
doc.add_heading("Executive summary",1); para(doc,"Ice is a hybrid local-and-cloud desktop agent. Local models and deterministic code handle wake-word detection, voice activity, shortcut matching, screen parsing, UI automation, and state. A remote language/vision model handles open-ended reasoning when configured. The agent turns the decision into a plan, applies safety policy, executes through a router, verifies the postcondition, updates world state and history, and reports through the floating UI and speech."); note(doc,"Accuracy boundary","This report distinguishes implemented in source from available only if configured and not observed as active. A model file existing on disk does not prove that it is loaded on every run.","FFF4E5")

doc.add_heading("1. Repository map and component locations",1)
table(doc,["Area","Location","Role / status"],[
("Runtime","ice\\agent.py","Orchestrates lifecycle, wake, task execution, UI, agents, world state and recovery."),
("Configuration","ice\\config.py; .env","Typed runtime settings and environment-variable loading."),
("Floating UI","ice\\floating_ui.py","Qt pill, cards, mic/send controls, wake/task visibility and animations."),
("Voice","ice\\listen.py; ice\\voice_pipeline.py","Audio capture, VAD, wake word, denoise hooks and transcription integration."),
("Reasoning","ice\\reason.py; ice\\agents\\reasoning_agent.py","LLM/vision calls and structured action parsing."),
("Planning","ice\\planner.py; ice\\conversation.py","Intent/context and multi-step plan construction."),
("Action","ice\\act.py; ice\\tool_router.py; ice\\task_runner.py","Windows/browser/UI actions and queued execution."),
("Perception","ice\\capture.py; ice\\ocr.py; ice\\omniparser.py; ice\\vision_net.py","Screen capture, OCR, ONNX parser and PyTorch screen network."),
("Safety / verification","ice\\safety.py; ice\\verifier.py; ice\\postconditions.py","Approval gates, visual verification and postconditions."),
("Memory / world","ice\\world_model.py; ice\\history.py; ice\\knowledge_graph.py","In-memory world state, SQLite history and UI graph."),
("MCP","ice\\mcp\\*; ice\\mcp\\servers\\*","Hosts, registry, policy, stdio transport, Gmail and Google Workspace."),
("Models","jarvis.onnx; models\\*.onnx; kokoro-v0_19.onnx; voices.json","Wake word, shortcut, WhatsApp, OmniParser, TTS model and voice data.")])

doc.add_heading("2. End-to-end system flow",1)
flow(doc,"Single full working flowchart",'''IDLE / BACKGROUND
  -> microphone frames -> VAD + Jarvis ONNX wake score
  -> WAKE ACCEPTED -> floating pill opens -> mic blue glow
  -> user speaks or types; transcript stays editable until Send
  -> input normalization + conversation + active window + world state
  -> INTENT / ROUTING
       shortcut -> shortcut executor
       Gmail/Calendar/Docs/Sheets/Slides -> MCP tool router
       WhatsApp -> specialist plan + WhatsApp UIA
       screen/UI -> capture + OCR/OmniParser/VisionNet + reasoning
       open-ended -> Groq/OpenRouter reasoning
  -> PLAN + ACTION DECISION -> confidence + risk policy + approval
  -> EXECUTE -> act.py / browser.py / uia.py / app skill / MCP
  -> OBSERVE -> screenshot/window context/OCR/parser
  -> VERIFY POSTCONDITION
       pass -> world state + history -> next step or complete
       fail -> recovery waterfall -> retry / alternate / ask user
  -> RESULT -> UI card + optional TTS -> pill stays for next command''')
para(doc,"The pill is a control surface, not the model itself. The current design keeps it visible after wake and during/after tasks, while keeping submission manual.")

doc.add_heading("3. Neural-network inventory",1)
table(doc,["Model / network","File / code location","Architecture / algorithm","Input -> output","Status"],[
("Jarvis wake word","jarvis.onnx; voice_pipeline.py::WakeWordDetector","ONNX inference; exact topology is encoded in the graph.","audio frames -> wake score","Present; runtime/config must load it."),
("Shortcut matcher","models\\shortcut_matcher.onnx; shortcuts.py","Small ONNX matcher with shortcut_vocab.json; regex fallback.","text -> shortcut label/confidence","Optional; deterministic fallback."),
("WhatsApp intent","models\\whatsapp_intent.onnx; app_skills\\whatsapp.py","ONNX intent plus deterministic entity extraction.","text -> intent/contact/message plan","Present specialist path."),
("OmniParser","models\\omniparser_yolo_int8.onnx; omniparser.py","Quantized YOLO-style UI detector; box and click-center refinement.","screenshot -> boxes/labels","Present; int8 fallback path."),
("ScreenUnderstandingNet","vision_net.py::ScreenUnderstandingNet","Preprocessing -> MobileNetV3 -> FPN -> attention -> dual encoder -> classification/coordinate heads.","screen/text -> features, class, coordinates","Architecture implemented; load is conditional."),
("Kokoro TTS","kokoro-v0_19.onnx; speak.py; voices.json","ONNX speech synthesis with raw PCM playback; SAPI/Piper fallbacks.","text -> audio","Optional local voice path."),
("Silero VAD","voice_pipeline.py::SileroVAD","Voice activity detection wrapper.","audio -> speech/silence","Optional/guarded."),
("DeepFilterNet / SpeechBrain","voice_pipeline.py loaders","Optional denoising backends.","audio -> denoised audio","Not guaranteed active."),
("Remote LLM/VLM","reason.py providers","Provider API call, prompt assembly and JSON decision parsing.","text/image/context -> decision","Only with keys/config.")])

doc.add_heading("4. Neural-network equations and algorithms",1)
doc.add_heading("4.1 Dense layer",2)
code(doc,'''z = W x + b
h = phi(z)
ReLU(z) = max(0, z)
Compute cost: O(d*m); parameter memory: O(d*m).''')
para(doc,"This is the common computation behind classifier and coordinate heads. Learned weights live in model files, not Python source.")
doc.add_heading("4.2 Convolution",2)
code(doc,'''y[c,i,j] = b[c] + sum(k,u,v) W[c,k,u,v] * x[k,i+u,j+v]
Stride/pooling reduces spatial size; deeper layers combine local edges and shapes.''')
doc.add_heading("4.3 Feature Pyramid Network",2)
code(doc,'''P_l = Conv1x1(C_l) + Upsample(P_(l+1))
P_l = Conv3x3(P_l)
Multi-scale features help detect small controls and large panels.''')
doc.add_heading("4.4 Spatial self-attention",2)
code(doc,'''Q = X W_Q; K = X W_K; V = X W_V
Attention(X) = softmax(Q K^T / sqrt(d_k)) V
Residual connections and normalization stabilize the block.''')
doc.add_heading("4.5 Classification and coordinates",2)
code(doc,'''p = softmax(W_c h + b_c)
class = argmax(p)
(x_hat,y_hat) = sigmoid(W_xy h + b_xy)
pixel_x = x_hat * image_width; pixel_y = y_hat * image_height
Use bounds checks before any click.''')
doc.add_heading("4.6 ONNX inference algorithm",2)
code(doc,'''1. Load ONNX Runtime session.
2. Read graph input name, shape and dtype.
3. Convert audio/image features to expected tensor.
4. Run session.run(outputs, {input_name: tensor}).
5. Decode wake score, boxes, logits or coordinates.
6. Apply thresholds and post-processing.
7. Return typed evidence; never click from a raw tensor.''')
doc.add_heading("4.7 Training status",2)
para(doc,"The repository is primarily inference and orchestration. No main-package dataset loader, optimizer, checkpoint trainer or end-to-end training command was found. The following are standard training equations, not a claim that Ice trains at runtime.")
code(doc,'''L_cls = - sum_c y_c log(p_c)
L_xy = (x-x_hat)^2 + (y-y_hat)^2
L = lambda_cls*L_cls + lambda_xy*L_xy + lambda_reg*||theta||_2^2
theta_(t+1) = theta_t - eta * grad_theta(L)''')

doc.add_heading("5. Voice and speech path",1)
flow(doc,"Voice flow",'''sounddevice microphone callback
  -> frame queue -> optional denoise -> VAD
  -> Jarvis ONNX wake score -> wake event
  -> pill opens -> speech-to-text -> editable pill field
  -> manual Send -> task submission''')
table(doc,["Component","Location","Memory / purpose","Fallback / disabled"],[
("Audio queues","voice_pipeline.py; listen.py","Short-lived NumPy/audio buffers; bounded queues limit RAM.","Optional models can fail without taking down all paths."),
("Wake detector","jarvis.onnx","ONNX session plus frame tensor; low-latency always-on.","Manual wake is the diagnostic bypass."),
("Speech recognition","voice_pipeline.py/config","Backend is configuration/runtime dependent.","Do not infer Whisper is active from an installed package."),
("TTS","speak.py","Kokoro is ~325.5 MB on disk plus runtime tensors; SAPI/Piper avoid it.","Backend is selected by availability/config.")])

doc.add_heading("6. Perception and UI automation",1)
flow(doc,"Perception -> action -> verification",'''capture.grab()
  -> ScreenMemory -> OCR / OmniParser / VisionNet
  -> VisionAgent -> ReasoningAgent
  -> safety.check_action_safety()
  -> act.py / uia.py / browser.py
  -> new screenshot -> verifier.py + postconditions.py
  -> world state + recovery on failure''')
table(doc,["Tool","Purpose","Memory profile"],[
("mss + NumPy + PIL","Fast screenshots and conversion","Full-screen arrays; scales with resolution."),
("Tesseract OCR","Extract labels/content","Temporary image plus text; CPU-bound."),
("OmniParser INT8","Local UI boxes/labels","~20.6 MB file; tensors scale with image."),
("PyAutoGUI","Universal mouse/keyboard fallback","No large model; external OS state."),
("Windows UIA","Structured controls/text","No neural model; COM/UIA object overhead."),
("Verifier VLM","Visual confirmation","Image payload plus remote response.")])

doc.add_heading("7. Planning, safety, verification and recovery",1)
doc.add_heading("7.1 Routing algorithm",2)
code(doc,'''Input: utterance u, active window w, world state s
1. Normalize while retaining original for audit.
2. Check deterministic shortcuts and specialist patterns.
3. Detect Google/WhatsApp/screen domain.
4. Otherwise call configured reasoning model.
5. Attach confidence and required capabilities.
6. Route to the narrowest executor.''')
doc.add_heading("7.2 Execution loop",2)
code(doc,'''while unfinished_steps:
    step = next_ready_step(plan, world_state)
    if safety_requires_approval(step):
        request_approval(); pause_until_decision()
    result = execute(step)
    observation = observe()
    verdict = verify(step, result, observation)
    record(step, result, verdict)
    if verdict.pass: update_world_state()
    else: retry_or_alternate(step, observation)
return final_result''')
para(doc,"ice/safety.py classifies risky actions and can request approval. MCP policy separately handles integration risk. verifier.py and postconditions.py determine whether an action actually worked; recovery.py handles retries or alternate routes.")

doc.add_heading("8. World state and memory",1)
table(doc,["Memory/state","Location","Stored","Purpose","Lifetime"],[
("WorldState","world_model.py","Windows, UI elements, task state, nodes and step records","Shared operational truth","Process lifetime; reset exists"),
("ScreenMemory","capture.py","Recent frames/timestamps","Avoid repeated capture and compare state","Bounded in memory"),
("Conversation","conversation.py","Messages, intent and context","Multi-step turns","Conversation/runtime"),
("SQLite history","history.py","Execution history and optional screenshot refs","Audit/debugging","Persistent"),
("UI knowledge graph","knowledge_graph.py","Window/control/label relationships","Reuse UI structure","Runtime unless serialized"),
("Agent memory","agents/memory_agent.py","Visual/action memories and consolidation","Reuse patterns","Config dependent"),
("MCP audit","mcp/audit.py","Tool calls, time and outcomes","Integration security/debugging","Log-backed")])
para(doc,"Largest visible artifacts are kokoro-v0_19.onnx (~325.5 MB), voices.json (~30.8 MB), OmniParser INT8 (~20.6 MB), and jarvis.onnx (~0.8 MB). Disk size is not RAM size: runtimes add weights, activations, graph buffers and provider workspaces.")

doc.add_heading("9. MCP and Google Workspace",1)
para(doc,"MCP is a host/registry/policy/runtime layer with stdio server processes. Google Workspace exposes Calendar, Docs, Drive, Sheets and Slides; Gmail is separate. One OAuth client JSON may serve multiple APIs, but token caches, scopes, API enablement and account permissions still determine access.")
table(doc,["Layer","Location","Behavior"],[
("MCP runtime","mcp/runtime.py; mcp/bootstrap.py","Builds Gmail and Workspace hosts."),
("Transport","mcp/stdio.py","JSON messages over standard input/output."),
("Registry/host","mcp/registry.py; mcp/host.py","Tool registration, validation, dispatch, approvals."),
("Policy","mcp/policy.py; servers/*.py","Risk and approval decisions."),
("Google auth","mcp/servers/google_auth.py","Prefers GOOGLE_CREDENTIALS_PATH; falls back to GMAIL_CREDENTIALS_PATH."),
("Workspace server","google_workspace_server.py","Drive, Calendar, Docs, Sheets and Slides service/tool dispatch."),
("Credentials",".env + external OAuth JSON","Client identity plus token cache; never embed secrets here.")])
note(doc,"Credential rule","One OAuth client JSON can support multiple Google Workspace APIs when scopes and consent allow it, while token caches are separate runtime artifacts.","E8F8F2")

doc.add_heading("10. Frameworks, libraries and installation",1)
table(doc,["Framework/library","Observed use","Status"],[
("Python","All application code","Core runtime"),
("PyTorch","vision_net.py","Implemented; conditional load"),
("ONNX Runtime","ONNX models","Model-specific/conditional"),
("Qt binding","floating_ui.py","Floating pill and animations"),
("NumPy/OpenCV/PIL","Audio/image processing","Core visual/numeric path"),
("sounddevice","Microphone and PCM playback","Voice path"),
("loguru/Rich","Logs and terminal UI","Runtime"),
("Google API client","MCP servers","Auth-dependent"),
("LangGraph","conversation.py","Imported; path-dependent"),
("Tesseract","ocr.py","Optional external executable"),
("PyAutoGUI/UIA/browser","Automation routes","Task-dependent")])
para(doc,"pyproject.toml is the project manifest. Definitive package versions should come from the active environment, not source imports alone.")

doc.add_heading("11. Active, optional, disabled and unused paths",1)
table(doc,["Classification","Components","Evidence / interpretation"],[
("Core active","agent, floating UI, world state, planner, task runner, action, safety, verifier, recovery","Imported and connected to orchestration."),
("Conditional","Kokoro, OpenRouter, Groq, OCR, VisionNet, denoise, browser automation","Guarded by config, keys, dependencies, model availability or task."),
("Fallback","Regex shortcuts, SAPI/Piper, PyAutoGUI, UIA, recovery","Used when preferred route is unavailable."),
("Authorization-dependent","Google Calendar, Docs, Drive, Sheets, Slides and Gmail MCP","Code exists; real calls require OAuth, scopes, APIs and token."),
("Not proven active","Specific ASR/Whisper selection; all models loaded simultaneously","Needs runtime logs/config; file presence is insufficient."),
("Not a training system","Dataset/optimizer/checkpoint training","No main-package training loop found.")])

doc.add_heading("12. Diagnostics and verification",1)
for x in ["Wake failure: check jarvis.onnx path, ONNX load, microphone device, VAD threshold and wake score logs; manual wake bypasses detection.","No speech output: check selected TTS backend, output device, SAPI fallback and whether Kokoro actually loaded.","Google failure: separate MCP transport, OAuth, API enablement, scope, permission and policy approval.","Wrong click: inspect screenshot freshness, parser confidence, coordinate bounds, active window, safety gate and verifier.","High CPU/GPU/RAM: disable optional denoise/VisionNet/TTS, lower screenshot resolution, bound buffers, avoid multiple VLMs, use INT8 ONNX."]: bullet(doc,x)
table(doc,["Check","Method","Expected evidence"],[
("Syntax","python -m py_compile ...","No syntax errors"),
("Tests","pytest -q","Summary and investigated failures"),
("Models","Get-ChildItem -Recurse *.onnx","Files/sizes vs config"),
("MCP","Start host and list tools","Gmail + Workspace definitions"),
("OAuth","Safe read call","Consent/token + API result"),
("Voice","Wake -> transcript -> manual Send","Wake/UI/task log"),
("Visual task","Safe open/read task","Capture -> action -> verify")])

doc.add_heading("Appendix A. Source-level API index",1)
table(doc,["File","Key classes/functions","Responsibility"],[
("voice_pipeline.py","SileroVAD, WakeWordDetector, VoicePipeline","Audio, VAD, wake, enhancement"),
("vision_net.py","ScreenUnderstandingNet + submodules","PyTorch multi-head screen network"),
("omniparser.py","OmniParser, get_parser","ONNX UI detection"),
("reason.py","brain_complete, decide, _call_vision_*","Model call and JSON decisions"),
("world_model.py","WorldState, TaskState, TaskNode, StepRecord","Operational state/task graph"),
("safety.py","check_action_safety","Risk and approval"),
("verifier.py","verify_action","Visual/action verification"),
("postconditions.py","check_postconditions","Rule-based checks"),
("mcp/host.py","MCPHost, MCPApprovalRequired","Dispatch and approvals"),
("mcp/servers/google_workspace_server.py","_calendar, _docs, _drive, _sheets, _slides","Google tool dispatch")])
doc.add_heading("Appendix B. One-task pseudocode",1)
code(doc,'''def handle_user_task(text):
    ui.show_pill()
    intent = classify_or_route(text)
    plan = planner.make_plan(intent, world_state.snapshot())
    for step in plan:
        if safety.needs_approval(step):
            ui.request_approval(step)
            if not ui.approved(): return ui.report("Cancelled")
        result = router.execute(step)
        observation = perceive_screen()
        if not verifier.success(step, result, observation):
            result = recovery.retry_or_alternate(step, observation)
        world_state.record(step, result)
        history.append(step, result)
    ui.report("Completed")
    speak.say_if_enabled("Completed")''')
para(doc,"This is a conceptual compression of the distributed implementation across agent.py, planner.py, task_runner.py, tool_router.py, act.py, verifier.py, recovery.py and MCP servers.")
doc.add_heading("Appendix C. Security and privacy",1)
for x in ["OAuth client JSON and token caches are secrets; keep them outside source control and logs.","Screenshots, OCR, conversation and MCP audit records may contain sensitive data; apply retention controls.","Remote reasoning/VLM calls may transmit prompts or images; make provider/network policy explicit.","Require approval for destructive, external-communication, financial, credential or irreversible actions."]: bullet(doc,x)
doc.add_page_break(); doc.add_heading("Final status summary",1); para(doc,"The repository contains a complete assistant-oriented inference architecture, not one monolithic neural network. Its key boundary is perception -> reasoning -> action -> verification -> state. Neural models produce evidence or decisions; deterministic routing, safety, postconditions and recovery decide whether an external action is allowed and whether it succeeded."); note(doc,"Next engineering priority","Add a runtime diagnostics command that prints loaded models, providers, memory estimates, MCP health, active Google scopes and the current voice backend. That turns this static report into a live “what is active now?” dashboard.","E8F8F2")
for p in doc.paragraphs:
    if p.style.name.startswith("Heading"): p.paragraph_format.keep_with_next=True
doc.core_properties.title="ICE Complete Architecture and Neural Network Report"; doc.core_properties.subject="Source-grounded architecture and algorithms"; doc.core_properties.author="Codex"
doc.save(OUT); print(OUT)

