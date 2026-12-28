"""
tests/test_dag_scheduler.py
───────────────────────────
Sandbox verification for DAA DAG Scheduler:
  - Kahn's Algorithm topological sort
  - Cycle detection & automatic sanitization
  - Critical path priority calculation
  - Cascading failure reachability pruning
"""

from ice.dag_scheduler import DAGScheduler
from ice.world_model import TaskNode, TaskState


def test_topological_sort_valid_dag():
    # Linear and branched DAG:
    #   A -> B -> D
    #   A -> C -> D
    graph = {
        "A": TaskNode(id="A", action="Action A", depends_on=[]),
        "B": TaskNode(id="B", action="Action B", depends_on=["A"]),
        "C": TaskNode(id="C", action="Action C", depends_on=["A"]),
        "D": TaskNode(id="D", action="Action D", depends_on=["B", "C"]),
    }

    is_valid, topo_order, cyclic = DAGScheduler.validate_and_order(graph)
    assert is_valid is True
    assert cyclic == []
    # A must come before B and C; B and C must come before D
    assert topo_order.index("A") < topo_order.index("B")
    assert topo_order.index("A") < topo_order.index("C")
    assert topo_order.index("B") < topo_order.index("D")
    assert topo_order.index("C") < topo_order.index("D")
    print("test_topological_sort_valid_dag PASSED")


def test_cycle_detection_and_sanitization():
    # Cyclic graph:
    #   X -> Y -> Z -> X
    graph = {
        "X": TaskNode(id="X", action="Action X", depends_on=["Z"]),
        "Y": TaskNode(id="Y", action="Action Y", depends_on=["X"]),
        "Z": TaskNode(id="Z", action="Action Z", depends_on=["Y"]),
    }

    is_valid, _, cyclic = DAGScheduler.validate_and_order(graph)
    assert is_valid is False
    assert set(cyclic) == {"X", "Y", "Z"}

    # Automatic sanitization must break cycle and restore a runnable DAG
    sanitized = DAGScheduler.sanitize_cycles(graph)
    is_now_valid, new_topo, new_cyclic = DAGScheduler.validate_and_order(sanitized)
    assert is_now_valid is True
    assert len(new_topo) == 3
    print("test_cycle_detection_and_sanitization PASSED")


def test_critical_path_priority():
    # Chain 1: A -> B -> C -> D (length 4)
    # Chain 2: E -> D           (length 2)
    graph = {
        "A": TaskNode(id="A", action="A", depends_on=[]),
        "B": TaskNode(id="B", action="B", depends_on=["A"]),
        "C": TaskNode(id="C", action="C", depends_on=["B"]),
        "D": TaskNode(id="D", action="D", depends_on=["C", "E"]),
        "E": TaskNode(id="E", action="E", depends_on=[]),
    }

    critical_paths = DAGScheduler.compute_critical_path(graph)
    # A has path length 4 (A -> B -> C -> D)
    # E has path length 2 (E -> D)
    assert critical_paths["A"] == 4
    assert critical_paths["B"] == 3
    assert critical_paths["C"] == 2
    assert critical_paths["E"] == 2
    assert critical_paths["D"] == 1

    # Runnable tasks at start: A and E
    runnable = DAGScheduler.get_next_runnable_tasks(graph)
    # A must be ranked before E due to critical path length
    assert [n.id for n in runnable] == ["A", "E"]
    print("test_critical_path_priority PASSED")


def test_cascading_failure_pruning():
    # Tree:
    #        Parent (fails)
    #        /    \
    #     Child1  Child2
    #       |
    #    Grandchild
    graph = {
        "parent": TaskNode(id="parent", action="Parent", depends_on=[]),
        "child1": TaskNode(id="child1", action="Child 1", depends_on=["parent"]),
        "child2": TaskNode(id="child2", action="Child 2", depends_on=["parent"]),
        "grandchild": TaskNode(id="grandchild", action="Grandchild", depends_on=["child1"]),
        "unrelated": TaskNode(id="unrelated", action="Unrelated", depends_on=[]),
    }

    # Simulate parent failure
    graph["parent"].state = TaskState.FAILED
    pruned = DAGScheduler.prune_failed_descendants(graph, "parent")

    assert set(pruned) == {"child1", "child2", "grandchild"}
    assert graph["child1"].state == TaskState.FAILED
    assert graph["child2"].state == TaskState.FAILED
    assert graph["grandchild"].state == TaskState.FAILED
    # Unrelated node must stay PENDING
    assert graph["unrelated"].state == TaskState.PENDING
    print("test_cascading_failure_pruning PASSED")


if __name__ == "__main__":
    test_topological_sort_valid_dag()
    test_cycle_detection_and_sanitization()
    test_critical_path_priority()
    test_cascading_failure_pruning()
    print("ALL DAA DAG SCHEDULER TESTS PASSED!")
