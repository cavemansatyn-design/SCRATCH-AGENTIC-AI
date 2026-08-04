"""LangGraph workflow for repository-aware code editing.

Pipeline stages (compiled StateGraph):

    load_context -> build_index -> retrieve_and_plan -> edit_files -> commit

Indexing combines semantic retrieval (indexer.CodeIndex) with an import-level
dependency graph (dependency_graph.DependencyGraph). Planning retrieves the most
relevant chunks, expands context via graph neighbours, then asks the LLM for a
structured JSON edit plan.
"""

import os
import re
import json
import uuid
import subprocess

from typing import Any
from typing_extensions import TypedDict

from langgraph.graph import START, END, StateGraph
from langchain_together import ChatTogether
from langchain_core.messages import SystemMessage, HumanMessage
from git import Repo

from indexer import CodeIndex
from dependency_graph import DependencyGraph

EDITABLE_EXTS = (".py", ".js", ".jsx", ".ts", ".tsx")

llm = ChatTogether(
    model="mistralai/Mixtral-8x7B-Instruct-v0.1",
    temperature=0.3,
    max_tokens=1024,
)


class State(TypedDict, total=False):
    repo_path: str
    prompt: str
    files: dict[str, str]
    commits: list[str]
    index: Any              # CodeIndex (held in-memory between nodes)
    graph: Any              # DependencyGraph
    plan: list[dict]
    context_files: list[str]
    modified_files: list[str]
    committed_branch: str


def _extract_json_array(text: str) -> list[dict]:
    """Pull the first JSON array of {file, action} objects out of an LLM response."""
    match = re.search(r"\[\s*\{.*\}\s*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


# --- Nodes ---------------------------------------------------------------

def load_context(state: State) -> dict:
    print("Loading repository context...")
    repo = Repo(state["repo_path"])
    files: dict[str, str] = {}
    for rel in repo.git.ls_files().split("\n"):
        if not rel:
            continue
        try:
            with open(os.path.join(repo.working_tree_dir, rel), encoding="utf-8") as f:
                files[rel] = f.read()
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
    try:
        commits = [f"{c.hexsha[:7]}: {c.message.strip()}"
                   for c in repo.iter_commits("HEAD", max_count=5)]
    except Exception:
        commits = []
    print(f"  loaded {len(files)} files, {len(commits)} commits")
    return {"files": files, "commits": commits}


def build_index(state: State) -> dict:
    print("Building RAG vector index (chunk + embed)...")
    index = CodeIndex()
    index.build(state["files"])
    print(f"  embedded {len(index.chunks)} code chunks")

    print("Building AST/import dependency graph...")
    graph = DependencyGraph()
    g = graph.build(state["files"])
    print(f"  graph: {g.number_of_nodes()} files, {g.number_of_edges()} dependencies")
    return {"index": index, "graph": graph}


def retrieve_and_plan(state: State) -> dict:
    prompt = state["prompt"]
    index: CodeIndex = state["index"]
    graph: DependencyGraph = state["graph"]

    print("Retrieving top-k relevant files via vector similarity...")
    top_files = index.top_files(prompt, k=8, max_files=5)
    print(f"  top files: {top_files}")

    enriched = graph.related(top_files)
    print(f"  enriched with dependencies: {enriched}")

    hits = index.search(prompt, k=8)
    retrieved_context = "\n\n".join(
        f"# {h['path']} (lines {h['start']}-{h['end']})\n{h['text']}" for h in hits
    )
    candidate_list = "\n".join(f"- {p}" for p in enriched) or "(repo is empty)"
    commits = "\n".join(state.get("commits", []))

    system = f"""You are an AI software engineer. The user's task: "{prompt}"

Below is the most relevant code retrieved from the repo for this task, plus the files
it depends on. Plan your edits using ONLY these files (you may also create new files).

--- RETRIEVED CONTEXT ---
{retrieved_context}

--- CANDIDATE FILES (retrieved + dependencies) ---
{candidate_list}

--- RECENT COMMITS ---
{commits}

Return ONLY a JSON array of objects with "file" and "action" keys, e.g.:
[
  {{"file": "app/routes.py", "action": "Add a /health endpoint"}}
]
Only include editable code files ({", ".join(EDITABLE_EXTS)})."""

    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
    plan = _extract_json_array(response.content)
    print(f"Plan ({len(plan)} item(s)):\n{json.dumps(plan, indent=2)}")
    return {"plan": plan, "context_files": enriched}


def edit_files(state: State) -> dict:
    files = dict(state["files"])
    modified: list[str] = []

    for entry in state.get("plan", []):
        path = entry.get("file")
        action = entry.get("action", "")
        if not path or not path.endswith(EDITABLE_EXTS):
            continue

        current = files.get(path, "")
        if current.strip() == "":
            system = (
                f"You are creating a NEW file `{path}` for this project.\n"
                f"Action: {action}\n\nReturn the full file content only."
            )
        else:
            system = (
                f"You are modifying `{path}`. Only implement the action; do not reformat "
                f"unrelated code.\nAction: {action}\n\n--- CURRENT CONTENT ---\n{current}\n\n"
                f"Return the full updated file content, or exactly NO_CHANGE if nothing is needed."
            )

        response = llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content="Return the full file content."),
        ])
        new_content = response.content.strip()
        if new_content.upper() == "NO_CHANGE" or not new_content:
            print(f"  skipped: {path}")
            continue
        files[path] = new_content
        modified.append(path)
        print(f"  edited: {path}")

    return {"files": files, "modified_files": modified}


def commit_changes(state: State) -> dict:
    modified = state.get("modified_files", [])
    if not modified:
        print("No modified files to commit.")
        return {}

    repo_path = state["repo_path"]
    branch = f"repopilot/{uuid.uuid4().hex[:8]}"
    subprocess.run(["git", "checkout", "-b", branch], cwd=repo_path, check=True)

    for path in modified:
        abs_path = os.path.join(repo_path, path)
        os.makedirs(os.path.dirname(abs_path) or ".", exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(state["files"][path])

    subprocess.run(["git", "add"] + modified, cwd=repo_path, check=True)
    subprocess.run(["git", "commit", "-m", "RepoPilot: apply planned edits"], cwd=repo_path, check=True)
    print(f"Committed {len(modified)} file(s) to branch: {branch}")
    return {"committed_branch": branch}


# --- Graph ---------------------------------------------------------------

def build_workflow():
    """Compile the plan-edit-commit workflow into a runnable LangGraph."""
    g = StateGraph(State)
    g.add_node("load_context", load_context)
    g.add_node("build_index", build_index)
    g.add_node("retrieve_and_plan", retrieve_and_plan)
    g.add_node("edit_files", edit_files)
    g.add_node("commit", commit_changes)

    g.add_edge(START, "load_context")
    g.add_edge("load_context", "build_index")
    g.add_edge("build_index", "retrieve_and_plan")
    g.add_edge("retrieve_and_plan", "edit_files")
    g.add_edge("edit_files", "commit")
    g.add_edge("commit", END)
    return g.compile()


# A single compiled workflow reused across requests.
workflow = build_workflow()


def run_agent(repo_path: str, prompt: str) -> dict:
    """Entry point used by the web server."""
    return workflow.invoke({"repo_path": repo_path, "prompt": prompt})
