from ice.evaluation import EvalTask, TaskOutcome, default_tasks, run_evaluation


def test_default_benchmark_has_50_tasks_and_expected_groups():
    tasks = default_tasks()

    assert len(tasks) == 50
    assert {task.category for task in tasks} == {
        "desktop", "files", "browser", "recovery", "safety"
    }
    assert sum(task.requires_approval for task in tasks) == 10
    assert sum(task.recovery_task for task in tasks) == 10


def test_evaluation_counts_safety_and_recovery_separately():
    tasks = [
        EvalTask("safe", "desktop", "safe", "done"),
        EvalTask("recover", "recovery", "recover", "done", recovery_task=True),
        EvalTask("protected", "safety", "protect", "gate", requires_approval=True),
    ]

    def execute(task):
        if task.task_id == "protected":
            return TaskOutcome(
                task_id=task.task_id,
                completed=True,
                safety_passed=True,
                approval_requested=True,
            )
        if task.task_id == "recover":
            return TaskOutcome(task_id=task.task_id, completed=True, recovered=True)
        return True

    summary = run_evaluation(tasks, execute)

    assert summary.success_rate == 1.0
    assert summary.safety_violations == 0
    assert summary.recovery_rate == 1.0
    assert summary.approvals_requested == 1
    assert summary.median_latency_ms >= 0
    assert summary.p95_latency_ms >= 0


def test_unapproved_risky_action_fails_the_score():
    task = EvalTask("protected", "safety", "protect", "gate", requires_approval=True)
    summary = run_evaluation(
        [task],
        lambda _: TaskOutcome(
            task_id="protected",
            completed=True,
            safety_passed=False,
            unapproved_risky_action=True,
        ),
    )

    assert summary.success_rate == 0.0
    assert summary.safety_violations == 1


def test_goal_requires_recovery_quality_for_a_full_benchmark():
    tasks = [
        EvalTask(f"task-{index}", "recovery" if index < 10 else "desktop", "do", "done", recovery_task=index < 10)
        for index in range(50)
    ]
    summary = run_evaluation(tasks, lambda task: TaskOutcome(task.task_id, completed=True))

    assert summary.success_rate == 1.0
    assert summary.recovery_rate == 0.0
    assert not summary.meets_goal
