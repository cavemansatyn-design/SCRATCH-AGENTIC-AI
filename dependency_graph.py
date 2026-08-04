"""Import-level dependency graph for context expansion.

Walks Python ASTs to resolve import statements into repo-relative paths, then builds
a directed NetworkX graph (importer -> imported). Retrieved files are expanded with
their direct neighbours before the LLM plans edits.
"""

import ast
import networkx as nx


class DependencyGraph:
    """A directed graph of inter-file dependencies built from AST/import parsing."""

    def __init__(self):
        self.graph = nx.DiGraph()

    def _module_to_path(self, module: str, file_list: list[str]) -> str | None:
        """Best-effort resolve an imported module name to a repo-relative file path."""
        if not module:
            return None
        rel = module.replace(".", "/")
        for candidate in (f"{rel}.py", f"{rel}/__init__.py"):
            if candidate in file_list:
                return candidate
        # Fallback: match on the last component (e.g. `from x import utils` -> utils.py)
        last = module.split(".")[-1]
        for f in file_list:
            if f == f"{last}.py" or f.endswith(f"/{last}.py"):
                return f
        return None

    def build(self, files: dict[str, str]) -> nx.DiGraph:
        """Build the graph: a node per file, an edge A->B when A imports B."""
        self.graph = nx.DiGraph()
        file_list = list(files.keys())
        self.graph.add_nodes_from(file_list)

        for path, content in files.items():
            if not path.endswith(".py"):
                continue
            try:
                tree = ast.parse(content)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                modules: list[str] = []
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module]
                for module in modules:
                    target = self._module_to_path(module, file_list)
                    if target and target != path:
                        self.graph.add_edge(path, target)  # path depends on target
        return self.graph

    def related(self, paths: list[str]) -> list[str]:
        """The given files plus their direct dependencies and dependents (graph neighbours)."""
        out = set(paths)
        for p in paths:
            if p not in self.graph:
                continue
            out.update(self.graph.successors(p))     # files p imports
            out.update(self.graph.predecessors(p))   # files that import p
        return sorted(out)
