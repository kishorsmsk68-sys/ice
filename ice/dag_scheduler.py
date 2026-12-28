"""
ice/dag_scheduler.py
────────────────────
Design and Analysis of Algorithms (DAA) — DAG Scheduler & Deadlock Prevention.

Algorithmic Foundations:
  1. Kahn's Algorithm (Topological Sort & Cycle Detection):
     - Time Complexity: O(V + E)
     - Space Complexity: O(V + E)
     - Detects cyclic dependencies at plan time before runtime execution.
     - Automatically breaks or isolates cycles to guarantee deadlock-free execution.

  2. Cascading Failure Pruning (Transitive Dependency Reachability):
     - If task u fails and is unrecoverable, all reachable descendants in G_dep(u)
       are immediately pruned (marked FAILED with failure reason).
     - Eliminates agent hangs waiting for unreachable prerequisite conditions.

  3. Critical Path Method (CPM) Scheduling Priority:
     - Computes longest remaining dependency chain for each node.
     - Prioritizes bottleneck nodes that unblock the maximum number of downstream tasks.
"""

from __future__ import annotations

from collections import deque, defaultdict
from typing import Any, Optional
from loguru import logger

from ice.world_model import TaskNode, TaskState


class DAGScheduler:
    """
    Validates, prioritizes, and orchestrates task graph execution using
    formal graph theory algorithms.
    """

    @staticmethod
    def validate_and_order(graph: dict[str, TaskNode]) -> tuple[bool, list[str], list[str]]:
        """
        Validate graph using Kahn's algorithm.

        Returns:
            (is_valid_dag, topological_order, cyclic_nodes)
        """
        if not graph:
            return True, [], []

        in_degree: dict[str, int] = {node_id: 0 for node_id in graph}
        dependents: dict[str, list[str]] = defaultdict(list)

        # Build graph adjacency
        for node_id, node in graph.items():
            for dep_id in node.depends_on:
                if dep_id in graph:
                    in_degree[node_id] += 1
                    dependents[dep_id].append(node_id)
                else:
                    logger.warning(
                        f"[DAGScheduler] Node '{node_id}' references unknown dependency '{dep_id}'."
                    )

        # Kahn's algorithm: queue nodes with in_degree == 0
        queue = deque([node_id for node_id, deg in in_degree.items() if deg == 0])
        topo_order: list[str] = []

        while queue:
            curr = queue.popleft()
            topo_order.append(curr)

            for child in dependents[curr]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        is_valid_dag = len(topo_order) == len(graph)
        cyclic_nodes = [node_id for node_id in graph if node_id not in topo_order]

        if not is_valid_dag:
            logger.error(
                f"[DAGScheduler] Cyclic dependency detected! Problematic nodes: {cyclic_nodes}"
            )

        return is_valid_dag, topo_order, cyclic_nodes

    @staticmethod
    def sanitize_cycles(graph: dict[str, TaskNode]) -> dict[str, TaskNode]:
        """
        If the planner generates a graph with cycles, break the cyclic edges
        so the graph can still execute safely without deadlocking.
        """
        is_valid, topo_order, cyclic = DAGScheduler.validate_and_order(graph)
        if is_valid:
            return graph

        logger.warning(f"[DAGScheduler] Breaking cyclic dependency edges for nodes: {cyclic}")
        # Strip dependencies from cyclic nodes to restore a valid DAG
        for node_id in cyclic:
            if node_id in graph:
                graph[node_id].depends_on = [
                    dep for dep in graph[node_id].depends_on if dep not in cyclic
                ]

        # Verify sanitized graph
        is_now_valid, _, _ = DAGScheduler.validate_and_order(graph)
        if not is_now_valid:
            # Fallback: linearize all remaining cyclic nodes
            for node_id in cyclic:
                if node_id in graph:
                    graph[node_id].depends_on = []

        return graph

    @staticmethod
    def compute_critical_path(graph: dict[str, TaskNode]) -> dict[str, int]:
        """
        Compute longest remaining path length (height) for each node using dynamic programming.
        Nodes with higher height should be scheduled first.
        """
        is_valid, topo_order, _ = DAGScheduler.validate_and_order(graph)
        if not is_valid:
            return {node_id: 1 for node_id in graph}

        dependents: dict[str, list[str]] = defaultdict(list)
        for node_id, node in graph.items():
            for dep_id in node.depends_on:
                if dep_id in graph:
                    dependents[dep_id].append(node_id)

        # Process in reverse topological order
        path_len: dict[str, int] = {}
        for node_id in reversed(topo_order):
            children = dependents.get(node_id, [])
            if not children:
                path_len[node_id] = 1
            else:
                path_len[node_id] = 1 + max(path_len.get(child, 1) for child in children)

        return path_len

    @staticmethod
    def prune_failed_descendants(graph: dict[str, TaskNode], failed_node_id: str) -> list[str]:
        """
        Cascading failure pruning:
        When failed_node_id fails, find all nodes that directly or indirectly depend on it.
        Mark them FAILED immediately to prevent deadlocks and unblock replanning.

        Returns:
            list of newly pruned node IDs.
        """
        dependents: dict[str, list[str]] = defaultdict(list)
        for node_id, node in graph.items():
            for dep_id in node.depends_on:
                if dep_id in graph:
                    dependents[dep_id].append(node_id)

        pruned: list[str] = []
        queue = deque(dependents.get(failed_node_id, []))
        visited = set(queue)

        while queue:
            curr_id = queue.popleft()
            node = graph.get(curr_id)
            if node and node.state not in (TaskState.COMPLETED, TaskState.FAILED):
                node.state = TaskState.FAILED
                node.metadata["pruned_due_to"] = failed_node_id
                pruned.append(curr_id)

            for next_dep in dependents.get(curr_id, []):
                if next_dep not in visited:
                    visited.add(next_dep)
                    queue.append(next_dep)

        if pruned:
            logger.warning(
                f"[DAGScheduler] Pruned {len(pruned)} tasks dependent on failed node '{failed_node_id}': {pruned}"
            )
        return pruned

    @staticmethod
    def get_next_runnable_tasks(graph: dict[str, TaskNode]) -> list[TaskNode]:
        """
        Find runnable tasks (all dependencies COMPLETED) sorted by critical path priority.
        """
        critical_paths = DAGScheduler.compute_critical_path(graph)
        runnable: list[TaskNode] = []

        for node in graph.values():
            if node.state == TaskState.PENDING:
                all_deps_completed = True
                for dep_id in node.depends_on:
                    dep = graph.get(dep_id)
                    if not dep or dep.state != TaskState.COMPLETED:
                        all_deps_completed = False
                        break
                if all_deps_completed:
                    runnable.append(node)

        # Sort by critical path priority descending (bottlenecks first)
        runnable.sort(key=lambda n: critical_paths.get(n.id, 0), reverse=True)
        return runnable
