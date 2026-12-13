from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.audio.previewer import TonePreviewRequest

_PRESETS_LOCK = threading.Lock()
MAX_USER_PRESETS = 60


class SavePresetRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=48)
    song_hint: Optional[str] = Field(None, max_length=80)
    params: TonePreviewRequest


def _presets_file(data_dir: Path) -> Path:
    return data_dir / "user_tone_presets.json"


def _load_unlocked(data_dir: Path) -> List[Dict[str, Any]]:
    fp = _presets_file(data_dir)
    if not fp.exists():
        return []
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return raw
    except Exception:
        pass
    return []


def _save_unlocked(data_dir: Path, items: List[Dict[str, Any]]) -> None:
    fp = _presets_file(data_dir)
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


def list_user_presets(data_dir: Path) -> List[Dict[str, Any]]:
    with _PRESETS_LOCK:
        return _load_unlocked(data_dir)


def save_user_preset(data_dir: Path, req: SavePresetRequest) -> Dict[str, Any]:
    clean_name = re.sub(r"\s+", " ", req.name).strip()[:48]
    if not clean_name:
        raise ValueError("预设名称不能为空")
    with _PRESETS_LOCK:
        items = _load_unlocked(data_dir)
        entry: Dict[str, Any] = {
            "id": f"preset_{uuid.uuid4().hex[:8]}",
            "name": clean_name,
            "song_hint": (req.song_hint or "").strip()[:80] or None,
            "created_at": int(time.time()),
            "params": req.params.model_dump(exclude={"result_id", "segment_start_sec", "segment_end_sec"}),
        }
        items.insert(0, entry)
        items = items[:MAX_USER_PRESETS]
        _save_unlocked(data_dir, items)
        return entry


def delete_user_preset(data_dir: Path, preset_id: str) -> bool:
    if not re.fullmatch(r"preset_[0-9a-f]{8}", preset_id):
        raise ValueError("无效的预设 ID")
    with _PRESETS_LOCK:
        items = _load_unlocked(data_dir)
        kept = [it for it in items if it.get("id") != preset_id]
        if len(kept) == len(items):
            return False
        _save_unlocked(data_dir, kept)
        return True
