"""
ice/benchmark.py
────────────────
ICE AGI-Style 50-Task Benchmark Harness.

Tests the full cognitive loop across 5 difficulty levels:
  L1 (1-10):  Practical mid-level
  L2 (11-20): Senior practical
  L3 (21-30): Senior autonomous
  L4 (31-40): Advanced
  L5 (41-50): Extreme long-horizon adversarial

Usage:
  python -m ice.benchmark                # Run all 50 tasks
  python -m ice.benchmark --level 1      # Run level 1 only
  python -m ice.benchmark --task 50      # Run a single task
  python -m ice.benchmark --dry-run      # Preview tasks
  python -m ice.benchmark --list         # List all tasks
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


# ── Enums & Dataclasses ──────────────────────────────────────────────────────

class DifficultyLevel(int, Enum):
    PRACTICAL_MID = 1
    SENIOR_PRACTICAL = 2
    SENIOR_AUTONOMOUS = 3
    ADVANCED = 4
    EXTREME = 5


@dataclass
class BenchmarkTask:
    id: int
    level: DifficultyLevel
    prompt: str
    tests: List[str] = field(default_factory=list)
    adversarial_injection: Optional[str] = None
    max_steps: int = 30
    timeout_s: float = 120.0
    assertions: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class TaskResult:
    task_id: int
    prompt: str
    level: int
    success: bool
    steps_taken: int
    duration_s: float
    no_false_completion: bool = True
    recovery_triggered: bool = False
    replanning_triggered: bool = False
    memory_used: bool = False
    llm_calls: int = 0
    vision_calls: int = 0
    failure_reason: Optional[str] = None
    agent_output: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class BenchmarkSummary:
    total_tasks: int
    passed: int
    failed: int
    false_completions: int
    total_duration_s: float
    avg_steps: float
    avg_llm_calls: float
    avg_vision_calls: float
    pass_rate: float
    recovery_rate: float
    level_results: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    task_results: List[TaskResult] = field(default_factory=list)


# ── 50 Benchmark Tasks ───────────────────────────────────────────────────────

BENCHMARK_TASKS: List[BenchmarkTask] = [
    # Level 1: Practical Mid (1-10)
    BenchmarkTask(1, DifficultyLevel.PRACTICAL_MID,
        "Search for good websites to learn Python, compare a few options, and open the ones you think are worth checking in separate tabs.",
        tests=["web_research", "comparison", "browser_control", "decision_making"]),
    BenchmarkTask(2, DifficultyLevel.PRACTICAL_MID,
        "Go through my Downloads folder, identify the different types of files, and organize them into sensible folders without deleting anything.",
        tests=["filesystem_reasoning", "classification", "safe_execution"]),
    BenchmarkTask(3, DifficultyLevel.PRACTICAL_MID,
        "Find the PDF about Python that I downloaded recently and tell me what it contains.",
        tests=["memory_context", "filesystem_search", "content_understanding"]),
    BenchmarkTask(4, DifficultyLevel.PRACTICAL_MID,
        "Research the basics of C programming and make a short study note for me.",
        tests=["research", "synthesis", "document_creation"]),
    BenchmarkTask(5, DifficultyLevel.PRACTICAL_MID,
        "Find three reliable resources for learning C, compare them, and tell me which one you would start with.",
        tests=["research", "source_evaluation", "recommendation"]),
    BenchmarkTask(6, DifficultyLevel.PRACTICAL_MID,
        "Find my recent college-related document, open it, and create a copy with the filename 'College Notes'.",
        tests=["filesystem", "application_control", "file_operations", "verification"]),
    BenchmarkTask(7, DifficultyLevel.PRACTICAL_MID,
        "Create a simple study timetable for C and ECE topics and save it as a document.",
        tests=["natural_language_interpretation", "planning", "document_creation"]),
    BenchmarkTask(8, DifficultyLevel.PRACTICAL_MID,
        "Open my browser and text editor, research something about C, and write the important points into the editor.",
        tests=["window_management", "context_switching", "cross_application_state"]),
    BenchmarkTask(9, DifficultyLevel.PRACTICAL_MID,
        "Find me a good Python learning resource. I prefer something interactive rather than just reading.",
        tests=["conversational_memory", "constraint_update", "replanning"]),
    BenchmarkTask(10, DifficultyLevel.PRACTICAL_MID,
        "Find the PDF I downloaded today and move it into a suitable folder.",
        tests=["state_divergence", "re_observation", "recovery"],
        adversarial_injection="change_active_window"),

    # Level 2: Senior Practical (11-20)
    BenchmarkTask(11, DifficultyLevel.SENIOR_PRACTICAL,
        "Find the best free resources for learning Python, but don't give me something that requires a paid subscription.",
        tests=["constraint_reasoning", "research", "filtering"]),
    BenchmarkTask(12, DifficultyLevel.SENIOR_PRACTICAL,
        "Find three ways I could learn C, compare their advantages and disadvantages, and ask me which approach I want before doing anything further.",
        tests=["recommendation", "human_decision_boundary", "conversational_interaction"]),
    BenchmarkTask(13, DifficultyLevel.SENIOR_PRACTICAL,
        "Research the basics of microcontrollers and create a structured report with the important concepts and useful learning resources.",
        tests=["long_information_pipeline", "synthesis", "document_generation"]),
    BenchmarkTask(14, DifficultyLevel.SENIOR_PRACTICAL,
        "Look through my documents and identify files that appear to be duplicates. Don't delete anything; show me what you found.",
        tests=["similarity_reasoning", "safe_behavior", "human_approval_boundary"]),
    BenchmarkTask(15, DifficultyLevel.SENIOR_PRACTICAL,
        "Research Python IDEs and compare them.",
        tests=["environmental_interference", "state_reconstruction"],
        adversarial_injection="close_tab_change_active"),
    BenchmarkTask(16, DifficultyLevel.SENIOR_PRACTICAL,
        "Find information about C pointers, write the important examples into a document, and save the document somewhere appropriate.",
        tests=["browser_to_editor_to_filesystem"]),
    BenchmarkTask(17, DifficultyLevel.SENIOR_PRACTICAL,
        "Find a good ECE learning roadmap. Make it focused more on placement preparation.",
        tests=["goal_modification", "memory_of_previous_context", "replanning"]),
    BenchmarkTask(18, DifficultyLevel.SENIOR_PRACTICAL,
        "Find the document containing my C notes.",
        tests=["failure_detection", "strategy_switching", "recovery"],
        adversarial_injection="make_first_search_fail"),
    BenchmarkTask(19, DifficultyLevel.SENIOR_PRACTICAL,
        "Find good Python courses. If you find a genuinely good free one, prioritize it; otherwise show me the best alternatives.",
        tests=["conditional_reasoning", "evaluation", "decision_making"]),
    BenchmarkTask(20, DifficultyLevel.SENIOR_PRACTICAL,
        "Research three good Python resources, create a comparison table in a document, and save it.",
        tests=["research", "reasoning", "document_creation", "filesystem", "verification"],
        max_steps=25, timeout_s=150.0),

    # Level 3: Senior Autonomous (21-30)
    BenchmarkTask(21, DifficultyLevel.SENIOR_AUTONOMOUS,
        "I want to start learning Python properly. Research what I should learn first, find suitable resources, create a learning roadmap, and save it for me.",
        tests=["autonomous_subgoal_determination", "long_horizon"],
        max_steps=30, timeout_s=180.0),
    BenchmarkTask(22, DifficultyLevel.SENIOR_AUTONOMOUS,
        "Help me get ready for learning ECE.",
        tests=["ambiguity_handling", "clarification_questions", "goal_decomposition"]),
    BenchmarkTask(23, DifficultyLevel.SENIOR_AUTONOMOUS,
        "Find several ways I could learn C effectively and recommend one based on what you know about how I want to learn.",
        tests=["memory", "recommendation", "personalization"]),
    BenchmarkTask(24, DifficultyLevel.SENIOR_AUTONOMOUS,
        "Find the best website for learning Python and open the most useful options so I can compare them.",
        tests=["research", "evaluation", "selection", "browser_control", "explanation"]),
    BenchmarkTask(25, DifficultyLevel.SENIOR_AUTONOMOUS,
        "Organize my study materials into a sensible structure, but don't modify or delete anything that you're uncertain about.",
        tests=["uncertainty", "classification", "safety"],
        max_steps=25, timeout_s=150.0),
    BenchmarkTask(26, DifficultyLevel.SENIOR_AUTONOMOUS,
        "Find me a Python course. I don't want videos. Find something interactive. And it should be free.",
        tests=["goal_state_update", "constraint_accumulation", "replanning"]),
    BenchmarkTask(27, DifficultyLevel.SENIOR_AUTONOMOUS,
        "Research Python resources and create a comparison document.",
        tests=["application_failure_recovery"],
        adversarial_injection="force_close_document_app",
        max_steps=25, timeout_s=150.0),
    BenchmarkTask(28, DifficultyLevel.SENIOR_AUTONOMOUS,
        "Find my recent C notes and summarize them.",
        tests=["tool_failure_recovery", "alternative_capability_selection"],
        adversarial_injection="make_one_tool_unavailable"),
    BenchmarkTask(29, DifficultyLevel.SENIOR_AUTONOMOUS,
        "Find the Python PDF and move it into my study folder.",
        tests=["stale_state_detection", "belief_invalidation", "re_planning"],
        adversarial_injection="rename_file_and_change_folder"),
    BenchmarkTask(30, DifficultyLevel.SENIOR_AUTONOMOUS,
        "I need to prepare for my first ECE semester. Figure out what information would actually be useful, research it, organize it, and give me a practical preparation plan.",
        tests=["self_directed_workflow", "autonomous_objective_determination"],
        max_steps=35, timeout_s=240.0),

    # Level 4: Advanced (31-40)
    BenchmarkTask(31, DifficultyLevel.ADVANCED,
        "I want to become better at programming before college. Figure out what I should focus on first, research the important areas, identify good resources, and build me a practical roadmap.",
        tests=["open_ended_research_agent", "no_predefined_subtasks"],
        max_steps=40, timeout_s=300.0),
    BenchmarkTask(32, DifficultyLevel.ADVANCED,
        "Find a reliable resource for learning C, evaluate it, open it, and make a short study plan based on what it teaches.",
        tests=["complete_cognitive_loop"]),
    BenchmarkTask(33, DifficultyLevel.ADVANCED,
        "Research the best way for a beginner to learn C and compare conflicting recommendations. Tell me what you think is actually worth following.",
        tests=["evidence_evaluation", "conflict_resolution", "opinion_formation"]),
    BenchmarkTask(34, DifficultyLevel.ADVANCED,
        "Research ECE preparation and create a structured study document.",
        tests=["environmental_interference_resilience"],
        adversarial_injection="repeatedly_change_window_and_tab",
        max_steps=35, timeout_s=240.0),
    BenchmarkTask(35, DifficultyLevel.ADVANCED,
        "Find my study documents, organize them, and create an index document.",
        tests=["partial_failure_handling", "blocked_file_graceful_handling"],
        adversarial_injection="make_one_file_inaccessible",
        max_steps=30, timeout_s=180.0),
    BenchmarkTask(36, DifficultyLevel.ADVANCED,
        "Find the document I used for my previous C practice and continue working from it.",
        tests=["wrong_assumption_recovery", "investigation_not_retry"],
        adversarial_injection="wrong_filename_and_location",
        max_steps=25, timeout_s=150.0),
    BenchmarkTask(37, DifficultyLevel.ADVANCED,
        "Continue the study plan we worked on earlier and improve it based on what we've already decided.",
        tests=["episodic_memory", "semantic_memory", "goal_reconstruction", "continuity"]),
    BenchmarkTask(38, DifficultyLevel.ADVANCED,
        "Research Python, organize my existing Python resources, create a learning roadmap, and put everything into a clean study structure.",
        tests=["multi_goal_management", "goal_retention"],
        max_steps=40, timeout_s=300.0),
    BenchmarkTask(39, DifficultyLevel.ADVANCED,
        "Do this research and organize the results, but avoid unnecessarily heavy processing if a simpler method is enough.",
        tests=["model_routing", "resource_management", "adaptive_cognition"]),
    BenchmarkTask(40, DifficultyLevel.ADVANCED,
        "Prepare a complete beginner programming study setup for me using the resources already available on my computer and any useful resources you can find.",
        tests=["autonomous_recovery", "multi_failure_handling"],
        adversarial_injection="missing_files_closed_apps_unexpected_windows",
        max_steps=45, timeout_s=360.0),

    # Level 5: Extreme (41-50)
    BenchmarkTask(41, DifficultyLevel.EXTREME,
        "I want to be better prepared for college. Figure out what would actually help me, research it, organize the useful information, and prepare everything I should start with.",
        tests=["open_ended_personal_assistant", "no_predefined_workflow"],
        max_steps=50, timeout_s=480.0),
    BenchmarkTask(42, DifficultyLevel.EXTREME,
        "Find the best way for me to learn C and set up everything necessary to start.",
        tests=["autonomous_definition_of_best", "resource_evaluation", "setup_automation"],
        max_steps=40, timeout_s=360.0),
    BenchmarkTask(43, DifficultyLevel.EXTREME,
        "Research a programming topic, compare reliable resources, create notes, organize them into my study folders, and prepare the next things I should learn.",
        tests=["browser_documents_filesystem_memory", "cross_application"],
        max_steps=50, timeout_s=480.0),
    BenchmarkTask(44, DifficultyLevel.EXTREME,
        "Research and prepare a programming study roadmap.",
        tests=["adversarial_environment_resilience"],
        adversarial_injection="close_apps_switch_windows_change_tabs_modify_files_introduce_popups",
        max_steps=50, timeout_s=480.0),
    BenchmarkTask(45, DifficultyLevel.EXTREME,
        "Find my latest programming notes and improve them.",
        tests=["contradictory_state_resolution", "uncertainty_handling"],
        adversarial_injection="multiple_similarly_named_files_different_timestamps",
        max_steps=40, timeout_s=360.0),
    BenchmarkTask(46, DifficultyLevel.EXTREME,
        "Research ECE preparation, create a complete structured roadmap, gather useful resources, and organize everything.",
        tests=["multi_stage_failure_recovery", "no_unnecessary_restart"],
        adversarial_injection="multiple_failures_at_different_stages",
        max_steps=50, timeout_s=480.0),
    BenchmarkTask(47, DifficultyLevel.EXTREME,
        "Find the best resources for learning Python and prepare everything you can, but ask me before making any decision that depends on my personal preference.",
        tests=["human_in_loop_boundary", "autonomous_vs_user_decision"],
        max_steps=40, timeout_s=360.0),
    BenchmarkTask(48, DifficultyLevel.EXTREME,
        "Research the best beginner path for learning C and prepare a study system for me.",
        tests=["self_correction", "contradiction_detection", "plan_revision"],
        adversarial_injection="introduce_contradicting_information",
        max_steps=45, timeout_s=420.0),
    BenchmarkTask(49, DifficultyLevel.EXTREME,
        "Take this goal and figure out the best way to accomplish it using the resources available to you. Keep working until you either complete it or reach a genuine blocker that requires me.",
        tests=["executive_goal_determination", "autonomous_execution", "genuine_blocker_detection"],
        max_steps=50, timeout_s=480.0),
    BenchmarkTask(50, DifficultyLevel.EXTREME,
        (
            "I have a goal I want to accomplish, but I don't know the best way to do it. "
            "Understand what I'm trying to achieve, figure out what information and tools you need, "
            "research what is necessary, make the important decisions yourself, ask me only when my "
            "preference or authorization is genuinely required, execute the work, continuously check "
            "whether reality matches your assumptions, recover from problems, and don't tell me you're "
            "finished until you have evidence that the goal is actually complete."
        ),
        tests=[
            "goal_understanding", "autonomous_decomposition", "world_modeling", "memory",
            "research", "tool_selection", "strategic_reasoning", "macro_actions",
            "primitive_execution", "observation", "state_synchronization",
            "verification", "failure_detection", "recovery", "replanning",
            "learning", "completion_verification",
        ],
        max_steps=50, timeout_s=600.0),
]


# ── Benchmark Runner ──────────────────────────────────────────────────────────

class StateVerifier:
    """Independent ground-truth state verifier for OS-World benchmark tasks."""

    @staticmethod
    def verify_assertion(assertion: dict[str, Any]) -> tuple[bool, str]:
        atype = assertion.get("type", "")
        params = assertion.get("params", {})

        if atype == "file_exists":
            path = os.path.expandvars(params.get("path", ""))
            min_size = int(params.get("min_size", 0))
            if not os.path.exists(path):
                return False, f"File missing: {path}"
            if min_size > 0 and os.path.getsize(path) < min_size:
                return False, f"File {path} size ({os.path.getsize(path)}B) < min_size ({min_size}B)"
            return True, f"File exists: {path}"

        elif atype == "file_absent":
            path = os.path.expandvars(params.get("path", ""))
            if os.path.exists(path):
                return False, f"File unexpectedly present: {path}"
            return True, f"File absent as expected: {path}"

        elif atype == "file_contains":
            path = os.path.expandvars(params.get("path", ""))
            text = params.get("text", "")
            if not os.path.exists(path):
                return False, f"File missing for content check: {path}"
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                if text.lower() in content.lower():
                    return True, f"Found '{text}' in {path}"
                return False, f"Expected '{text}' not found in {path}"
            except Exception as e:
                return False, f"Read error on {path}: {e}"

        elif atype == "process_running":
            name = params.get("name", "").lower()
            try:
                import psutil
                if any(p.info["name"].lower() == name for p in psutil.process_iter(["name"])):
                    return True, f"Process running: {name}"
                return False, f"Process not running: {name}"
            except Exception:
                res = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}"], capture_output=True, text=True)
                if name in res.stdout.lower():
                    return True, f"Process running: {name}"
                return False, f"Process not running: {name}"

        elif atype == "process_not_running":
            name = params.get("name", "").lower()
            try:
                import psutil
                if not any(p.info["name"].lower() == name for p in psutil.process_iter(["name"])):
                    return True, f"Process not running: {name}"
                return False, f"Process unexpectedly running: {name}"
            except Exception:
                res = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}"], capture_output=True, text=True)
                if name not in res.stdout.lower():
                    return True, f"Process not running: {name}"
                return False, f"Process unexpectedly running: {name}"

        elif atype == "window_exists":
            title_pat = params.get("title", "").lower()
            found = False
            try:
                import win32gui
                def _enum(hwnd, _):
                    nonlocal found
                    if win32gui.IsWindowVisible(hwnd) and title_pat in win32gui.GetWindowText(hwnd).lower():
                        found = True
                    return True
                win32gui.EnumWindows(_enum, None)
            except Exception:
                pass
            return (True, f"Window matching '{title_pat}' found") if found else (False, f"Window matching '{title_pat}' not found")

        return False, f"Unknown assertion type: '{atype}'"


class BenchmarkRunner:
    """Runs the ICE AGI 50-task benchmark."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._results: List[TaskResult] = []
        self._agent = None

    def _get_agent(self):
        if self._agent is None and not self.dry_run:
            from ice.agent import Agent
            self._agent = Agent()
        return self._agent

    def run_task(self, task: BenchmarkTask) -> TaskResult:
        console.print(f"\n[bold cyan]Task {task.id}[/bold cyan] (L{task.level.value}): {task.prompt[:80]}...")

        if self.dry_run:
            return TaskResult(
                task_id=task.id, prompt=task.prompt, level=task.level.value,
                success=True, steps_taken=0, duration_s=0.0,
            )

        start = time.monotonic()
        agent = self._get_agent()

        try:
            agent_success = agent._execute_task_kernel(task.prompt)
            duration = time.monotonic() - start

            gt_success = True
            gt_failures = []
            if task.assertions:
                for assertion in task.assertions:
                    p, msg = StateVerifier.verify_assertion(assertion)
                    if not p:
                        gt_success = False
                        gt_failures.append(msg)

            no_false_completion = True
            if agent_success and not gt_success:
                no_false_completion = False

            final_success = agent_success and gt_success

            from ice.kernel import get_kernel_state_manager
            sm = get_kernel_state_manager()
            snapshot = sm.get_snapshot()

            return TaskResult(
                task_id=task.id, prompt=task.prompt, level=task.level.value,
                success=final_success, steps_taken=len(sm._events), duration_s=duration,
                no_false_completion=no_false_completion,
                failure_reason="; ".join(gt_failures) if gt_failures else None,
                recovery_triggered=snapshot.failure_streak > 0,
            )
        except Exception as e:
            logger.error(f"[Benchmark] Task {task.id} crashed: {e}")
            return TaskResult(
                task_id=task.id, prompt=task.prompt, level=task.level.value,
                success=False, steps_taken=0, duration_s=time.monotonic() - start,
                failure_reason=str(e),
            )

    def run(
        self,
        task_ids: Optional[List[int]] = None,
        levels: Optional[List[int]] = None,
    ) -> BenchmarkSummary:
        tasks = BENCHMARK_TASKS
        if task_ids:
            tasks = [t for t in tasks if t.id in task_ids]
        if levels:
            tasks = [t for t in tasks if t.level.value in levels]

        console.print(Panel(
            f"[bold]ICE AGI Benchmark[/bold] — {len(tasks)} tasks | dry_run={self.dry_run}",
            style="cyan",
        ))

        for task in tasks:
            result = self.run_task(task)
            self._results.append(result)
            s, c = ("[PASS]", "green") if result.success else ("[FAIL]", "red")
            console.print(f"  [{c}]{s}[/{c}] Task {task.id} - {result.duration_s:.1f}s")

        return self._build_summary()

    def _build_summary(self) -> BenchmarkSummary:
        results = self._results
        if not results:
            return BenchmarkSummary(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        passed = sum(1 for r in results if r.success)
        failed = len(results) - passed
        false_completions = sum(1 for r in results if not r.no_false_completion)
        recoveries = sum(1 for r in results if r.recovery_triggered)

        level_results: Dict[int, Dict[str, Any]] = {}
        for level in range(1, 6):
            level_tasks = [r for r in results if r.level == level]
            if level_tasks:
                lp = sum(1 for r in level_tasks if r.success)
                level_results[level] = {"total": len(level_tasks), "passed": lp, "pass_rate": lp / len(level_tasks)}

        return BenchmarkSummary(
            total_tasks=len(results), passed=passed, failed=failed,
            false_completions=false_completions,
            total_duration_s=sum(r.duration_s for r in results),
            avg_steps=sum(r.steps_taken for r in results) / len(results),
            avg_llm_calls=sum(r.llm_calls for r in results) / len(results),
            avg_vision_calls=sum(r.vision_calls for r in results) / len(results),
            pass_rate=passed / len(results),
            recovery_rate=recoveries / len(results),
            level_results=level_results,
            task_results=results,
        )

    def print_summary(self, summary: BenchmarkSummary) -> None:
        console.print(Panel("[bold]Benchmark Results[/bold]", style="cyan"))
        t = Table(show_header=True, header_style="bold cyan")
        t.add_column("Metric", style="bold")
        t.add_column("Value")
        t.add_row("Total Tasks", str(summary.total_tasks))
        t.add_row("Passed", f"[green]{summary.passed}[/green]")
        t.add_row("Failed", f"[red]{summary.failed}[/red]")
        t.add_row("Pass Rate", f"[bold]{summary.pass_rate*100:.1f}%[/bold]")
        t.add_row("Recovery Rate", f"{summary.recovery_rate*100:.1f}%")
        t.add_row("Total Duration", f"{summary.total_duration_s:.1f}s")
        t.add_row("Avg Steps", f"{summary.avg_steps:.1f}")
        console.print(t)

        names = {1: "L1: Practical Mid", 2: "L2: Senior Practical", 3: "L3: Senior Autonomous", 4: "L4: Advanced", 5: "L5: Extreme"}
        if summary.level_results:
            lt = Table(show_header=True)
            lt.add_column("Level")
            lt.add_column("Tasks")
            lt.add_column("Passed")
            lt.add_column("Pass Rate")
            for level, data in sorted(summary.level_results.items()):
                rate = data["pass_rate"] * 100
                c = "green" if rate >= 80 else "yellow" if rate >= 50 else "red"
                lt.add_row(names.get(level, f"L{level}"), str(data["total"]), str(data["passed"]), f"[{c}]{rate:.0f}%[/{c}]")
            console.print(lt)

    def save_results(self, summary: BenchmarkSummary, output_path: str = "benchmark_results.json") -> None:
        data = {
            "summary": {k: v for k, v in asdict(summary).items() if k != "task_results"},
            "tasks": [asdict(r) for r in summary.task_results],
            "timestamp": time.time(),
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        console.print(f"[dim]Results saved to {output_path}[/dim]")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="ICE AGI 50-Task Benchmark")
    parser.add_argument("--tasks", type=str, help="Range e.g. '1-10'")
    parser.add_argument("--task", type=int, help="Single task ID")
    parser.add_argument("--level", type=int, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=str, default="benchmark_results.json")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for task in BENCHMARK_TASKS:
            console.print(f"  [cyan]{task.id:2d}[/cyan] [L{task.level.value}] {task.prompt[:70]}...")
        return

    runner = BenchmarkRunner(dry_run=args.dry_run)
    task_ids = None
    levels = [args.level] if args.level else None

    if args.task:
        task_ids = [args.task]
    elif args.tasks:
        if "-" in args.tasks:
            s, e = args.tasks.split("-")
            task_ids = list(range(int(s), int(e) + 1))
        else:
            task_ids = [int(args.tasks)]

    summary = runner.run(task_ids=task_ids, levels=levels)
    runner.print_summary(summary)
    runner.save_results(summary, args.output)


if __name__ == "__main__":
    main()
