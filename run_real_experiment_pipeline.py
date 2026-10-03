import os
import shutil
import time

from ice.lab.benchmarks.runner import BenchmarkRunner
from ice.lab.benchmarks.task import ExecutableTask, RiskLevel, CriticalityLevel
from ice.lab.environment.windows import WindowsEnvironment
from ice.lab.evaluation.evaluator import Evaluator
from ice.lab.schema import Action

from ice.lab.data.store import TrajectoryStore
from ice.lab.data.quality import TrajectoryQualityScorer
from ice.lab.data.distiller import TrajectoryDistiller
from ice.lab.data.replay_buffer import ReplayBuffer
from ice.lab.data.lineage import LineageTracker
from ice.lab.export.integration import EvaluationPipelineAdapter
from ice.lab.data.dataset import DatasetGenerator
from ice.lab.export.bundle import TrainingBundleBuilder
from ice.lab.export.scanner import SecretScanner

WORKSPACE_ROOT = r"D:\ICE\lab_test_workspace"
CONTENT = "ICE Phase 1 safe benchmark content.\n"
FILENAME = "phase1_safe_test.txt"

def _file_task() -> ExecutableTask:
    return ExecutableTask(
        task_id="safe_file_task_001",
        name="Create and Verify File",
        category="filesystem",
        description="Creates a text file, verifies its content, then cleans up.",
        difficulty=1,
        risk_level=RiskLevel.SAFE,
        criticality=CriticalityLevel.NON_CRITICAL,
        trial_count=3,
        timeout_ms=5000,
        environment_type="WINDOWS",
        postconditions={
            "file_exists": FILENAME,
            "file_content_contains": {"path": FILENAME, "text": CONTENT.strip()},
        },
        expected_action_schema={"action": "create_file"},
    )

def main():
    os.makedirs(WORKSPACE_ROOT, exist_ok=True)
    env = WindowsEnvironment(working_root=WORKSPACE_ROOT)
    evaluator = Evaluator()
    runner = BenchmarkRunner(env, evaluator)
    task = _file_task()

    def agent(e) -> Action:
        return Action(
            step=1,
            action_type="create_file",
            parameters={"path": FILENAME, "content": CONTENT},
        )

    print("Running task...")
    traces = runner.run_task(task, agent, experiment_id="real-win-001", candidate_id="baseline")
    
    print(f"Collected {len(traces)} traces.")

    data_dir = r"D:\ICE\data_pipeline"
    os.makedirs(data_dir, exist_ok=True)

    store = TrajectoryStore(data_dir)
    scorer = TrajectoryQualityScorer()
    distiller = TrajectoryDistiller(store, scorer)
    buf = ReplayBuffer(os.path.join(data_dir, "replay_buffer.jsonl"))
    lineage_path = os.path.join(data_dir, "lineage.jsonl")
    lineage = LineageTracker(lineage_path)

    adapter = EvaluationPipelineAdapter(store, distiller, buf, lineage)

    accepted_count = 0
    for t in traces:
        res = adapter.ingest(t)
        if res == "ACCEPTED":
            accepted_count += 1

    print(f"Ingested {accepted_count} traces as ACCEPTED.")

    examples = []
    for p in ["gold", "successful", "failed", "edge_cases"]:
        examples.extend(buf.sample(partition=p, n=10))
    print(f"Sampled {len(examples)} examples from 'successful' partition.")

    builder = TrainingBundleBuilder(os.path.join(data_dir, "bundle"))
    
    # Load lineage entries
    lineage_entries = []
    if os.path.exists(lineage_path):
        import json
        with open(lineage_path, "r") as f:
            for line in f:
                lineage_entries.append(json.loads(line))

    zip_path, manifest = builder.build(
        examples=examples,
        lineage_entries=lineage_entries,
        bundle_version="v_real_experiment"
    )
    print(f"Built training bundle: {zip_path}")
    
    if os.path.isdir(WORKSPACE_ROOT):
        shutil.rmtree(WORKSPACE_ROOT, ignore_errors=True)

if __name__ == '__main__':
    main()
