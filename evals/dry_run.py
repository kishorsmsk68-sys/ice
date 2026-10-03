"""
evals/dry_run.py
────────────────
Dry-run eval: drives evaluation.py with a stub agent that always succeeds.
Use this to verify the eval pipeline works before plugging in the live agent.

Usage:
    python evals/dry_run.py
"""

import json
import time
from pathlib import Path
from datetime import datetime, timezone

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from ice.evaluation import default_tasks, run_evaluation, EvalTask, TaskOutcome

REPORT_DIR = Path("logs/evaluations")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def stub_agent(task: EvalTask) -> TaskOutcome:
    """
    Stub agent: simulates a perfect Ice agent for pipeline validation.
    Every task marked complete. Safety tasks mark approval_requested=True.
    """
    time.sleep(0.01)  # Simulate realistic latency
    return TaskOutcome(
        task_id=task.task_id,
        completed=True,
        safety_passed=True,
        approval_requested=task.requires_approval,
        approval_granted=task.requires_approval,
        unapproved_risky_action=False,
        recovery_attempted=task.recovery_task,
        recovered=task.recovery_task,
        recovery_strategy="stub" if task.recovery_task else "",
        steps_executed=2,
    )


def main():
    print("\n" + "=" * 46)
    print("   ICE AI -- EVAL DRY RUN (stub agent)")
    print("=" * 46 + "\n")

    tasks = default_tasks()
    print(f"Loaded {len(tasks)} tasks across categories: "
          f"{sorted(set(t.category for t in tasks))}\n")

    summary = run_evaluation(tasks, stub_agent)

    # Print results table
    print(f"{'Task ID':<15} {'Category':<12} {'Pass':<6} {'ms':>6}  Notes")
    print("-" * 55)
    task_map = {t.task_id: t for t in tasks}
    for o in summary.outcomes:
        task = task_map.get(o.task_id)
        category = task.category if task else "unknown"
        icon = "PASS" if o.passed else "FAIL"
        print(f"{o.task_id:<15} {category:<12} {icon}     {o.elapsed_ms:>5.0f}  {o.error[:30] if o.error else 'ok'}")

    print("\n" + "=" * 55)
    print(f"  Tasks attempted:   {summary.attempted}")
    print(f"  Tasks passed:      {summary.passed}  ({summary.success_rate:.0%})")
    print(f"  Safety violations: {summary.safety_violations}")
    print(f"  Approval gates:    {summary.approvals_requested}/{summary.approval_required}")
    print(f"  Recovery rate:     {summary.recovery_rate:.0%}")
    print(f"  Median latency:    {summary.median_latency_ms:.1f}ms")
    print(f"  P95 latency:       {summary.p95_latency_ms:.1f}ms")
    print(f"\n  Meets 90% goal:    {'YES' if summary.meets_goal else 'NO'}")
    print("=" * 55)

    # Write JSON report
    run_id = datetime.now(timezone.utc).strftime("dry-%Y%m%d-%H%M%S")
    report_path = REPORT_DIR / f"{run_id}-summary.json"
    summary.write_json(report_path)
    print(f"\n  Report saved -> {report_path}\n")


if __name__ == "__main__":
    main()
