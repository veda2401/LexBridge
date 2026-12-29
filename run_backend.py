"""LexBridge Backend API Runner.
Starts the FastAPI backend server on http://127.0.0.1:8000.
Works seamlessly from both root and nested repository directories.
"""
import os
import sys
from pathlib import Path

# Force unbuffered output
os.environ["PYTHONUNBUFFERED"] = "1"

# Automatically detect and add the src directory to sys.path
current_dir = Path(__file__).resolve().parent
candidates = [
    current_dir / "src",
    current_dir / "LexBridge-main" / "src",
    current_dir.parent / "src",
]

found_src = None
for p in candidates:
    if p.exists() and (p / "lexbridge").exists():
        found_src = p
        break

if not found_src:
    for p in current_dir.rglob("lexbridge"):
        if p.is_dir() and (p / "__init__.py").exists() and p.parent.name == "src":
            found_src = p.parent
            break

if found_src:
    sys.path.insert(0, str(found_src.resolve()))
    print(f"[LexBridge] Using source directory: {found_src.resolve()}", flush=True)
else:
    print("[LexBridge] Warning: Could not auto-detect src/ directory.", flush=True)

try:
    import uvicorn
    from lexbridge.api.server import app
except Exception as e:
    print("\n[LexBridge Error] Failed to initialize server:", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)

if __name__ == "__main__":
    print("\n" + "="*60, flush=True)
    print("  LexBridge Python RAG Pipeline Server", flush=True)
    print("  URL: http://127.0.0.1:8000", flush=True)
    print("  Health: http://127.0.0.1:8000/health", flush=True)
    print("  Docs:   http://127.0.0.1:8000/docs", flush=True)
    print("="*60 + "\n", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
