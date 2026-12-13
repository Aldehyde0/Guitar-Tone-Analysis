from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

if __name__ == "__main__":
    raw_port = os.environ.get("TONECRAFT_PORT", "8765").strip()
    try:
        port = int(raw_port)
        if not (1024 <= port <= 65535):
            port = 8765
    except ValueError:
        port = 8765
    # Always bind strictly to loopback 127.0.0.1 (never expose to LAN/0.0.0.0)
    uvicorn.run("app.server:app", host="127.0.0.1", port=port, reload=False, log_level="warning")
