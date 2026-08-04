"""Web UI for RepoPilot — Flask server with Server-Sent Events streaming.

POST /execute kicks off the LangGraph workflow on a background thread.
GET /stream delivers live progress to the browser. The target repo comes from the
request body or the TARGET_REPO_PATH environment variable.
"""

import os
import json
import queue
import threading
import builtins

from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS
from dotenv import load_dotenv

from agent import run_agent

load_dotenv()

app = Flask(__name__)
CORS(app)

# Live progress stream shared between the worker thread and the SSE endpoint.
output_queue: "queue.Queue[str]" = queue.Queue()


def stream_print(*args, **kwargs):
    """Replacement for print() that forwards every line to the SSE queue."""
    output_queue.put(" ".join(map(str, args)))


def execute_workflow(repo_path: str, prompt: str):
    original_print = builtins.print
    builtins.print = stream_print
    try:
        result = run_agent(repo_path, prompt)
        branch = result.get("committed_branch")
        if branch:
            stream_print(f"Done. Changes committed to branch: {branch}")
        else:
            stream_print("Done. No changes were committed.")
    except Exception as exc:  # surface errors to the UI instead of dying silently
        stream_print(f"Error: {exc}")
    finally:
        builtins.print = original_print
        output_queue.put("DONE")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/execute", methods=["POST"])
def execute():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    repo_path = (data.get("repo_path") or os.getenv("TARGET_REPO_PATH") or "").strip()

    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400
    if not repo_path:
        return jsonify({"error": "No repo_path provided (set TARGET_REPO_PATH or send repo_path)"}), 400

    while not output_queue.empty():
        output_queue.get()

    thread = threading.Thread(target=execute_workflow, args=(repo_path, prompt), daemon=True)
    thread.start()
    return jsonify({"success": True, "message": "Workflow started"})


@app.route("/stream")
def stream():
    def generate():
        while True:
            try:
                message = output_queue.get(timeout=1)
                if message == "DONE":
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    break
                yield f"data: {json.dumps({'type': 'output', 'message': message})}\n\n"
            except queue.Empty:
                yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"

    return Response(generate(), mimetype="text/event-stream")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
