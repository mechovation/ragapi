"""
Multi-namespace file watcher.
Reads WATCH_CONFIG env var — JSON array of {path, namespace} objects.

Example WATCH_CONFIG:
[
  {"path": "/watch/van-systems",  "namespace": "van-systems"},
  {"path": "/watch/dev-docs",     "namespace": "dev-docs"},
  {"path": "/watch/homelab",      "namespace": "homelab"}
]
"""

import os
import json
import time
import httpx
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

RAGAPI_URL   = os.environ.get("RAGAPI_URL", "http://ragapi:8000")
WATCH_CONFIG = json.loads(os.environ.get("WATCH_CONFIG", "[]"))
EXTENSIONS   = {".pdf", ".txt", ".md", ".csv", ".json"}

def ingest_file(path: Path, namespace: str):
    print(f"[watcher] {path.name} → {namespace}")
    try:
        with open(path, "rb") as f:
            r = httpx.post(
                f"{RAGAPI_URL}/ingest/file",
                files={"file": (path.name, f, "application/octet-stream")},
                data={"namespace": namespace, "source": path.name},
                timeout=120
            )
            r.raise_for_status()
            result = r.json()
            print(f"  ✓ {result['chunks']} chunks")
    except Exception as e:
        print(f"  ✗ {path.name}: {e}")

class NamespacedHandler(FileSystemEventHandler):
    def __init__(self, namespace: str):
        self.namespace = namespace

    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() in EXTENSIONS:
            time.sleep(1)  # wait for write to complete
            ingest_file(path, self.namespace)

    def on_modified(self, event):
        # Re-ingest on modification (idempotent)
        self.on_created(event)

if __name__ == "__main__":
    if not WATCH_CONFIG:
        print("No WATCH_CONFIG set — nothing to watch")
        exit(1)

    observer = Observer()
    for entry in WATCH_CONFIG:
        path = Path(entry["path"])
        namespace = entry["namespace"]
        path.mkdir(parents=True, exist_ok=True)

        # Ingest existing files on startup
        for f in path.iterdir():
            if f.is_file() and f.suffix.lower() in EXTENSIONS:
                ingest_file(f, namespace)

        observer.schedule(NamespacedHandler(namespace), str(path), recursive=False)
        print(f"[watcher] Watching {path} → {namespace}")

    observer.start()
    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
