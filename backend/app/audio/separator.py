from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import soundfile as sf

SeparationMode = Literal["roformer_cascade", "bs_roformer_sw", "htdemucs_6s"]

ROFORMER_MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "models" / "audio_separator"
VOCAL_ROFORMER_CKPT = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
GUITAR_ROFORMER_CKPT = "BS-Roformer-SW.ckpt"

MODE_LABELS: dict[str, str] = {
    "roformer_cascade": "高精级联 (BS-RoFormer 去人声 → BS-RoFormer-SW 提吉他)",
    "bs_roformer_sw": "高精单阶段 (BS-RoFormer-SW 6轨)",
    "htdemucs_6s": "极速兼容 (Demucs htdemucs_6s)",
}


@dataclass
class SeparationOutput:
    guitar_wav: Path
    backing_no_guitar_wav: Path
    sample_rate: int
    device_used: str
    elapsed_sec: float
    from_cache: bool
    separation_mode: str = "roformer_cascade"
    model_label: str = MODE_LABELS["roformer_cascade"]


def _ensure_ffmpeg_in_path() -> None:
    """Guarantee bundled ffmpeg.exe in venv Scripts (or imageio_ffmpeg) is visible to audio-separator."""
    scripts_dir = str(Path(sys.executable).parent)
    cur_path = os.environ.get("PATH", "")
    if scripts_dir.lower() not in cur_path.lower():
        os.environ["PATH"] = scripts_dir + os.pathsep + cur_path


def _read_stereo_float(wav_path: Path) -> tuple[np.ndarray, int]:
    arr, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    ch_first = arr.T
    if ch_first.shape[0] == 1:
        ch_first = np.repeat(ch_first, 2, axis=0)
    elif ch_first.shape[0] > 2:
        ch_first = ch_first[:2, :]
    return ch_first, sr


def _write_guitar_and_residual_backing(
    mix_path: Path,
    guitar_raw_path: Path,
    out_guitar_path: Path,
    out_backing_path: Path,
) -> int:
    """Write normalized guitar stem and exact phase-coherent guitar-free backing (mix - guitar)."""
    mix, sr_mix = _read_stereo_float(mix_path)
    gtr, sr_gtr = _read_stereo_float(guitar_raw_path)

    if sr_gtr != sr_mix:
        import librosa

        gtr = np.stack(
            [librosa.resample(gtr[c], orig_sr=sr_gtr, target_sr=sr_mix) for c in range(2)],
            axis=0,
        ).astype(np.float32)

    n = min(mix.shape[1], gtr.shape[1])
    mix = mix[:, :n]
    gtr = gtr[:, :n]
    backing = mix - gtr

    for arr in (gtr, backing):
        peak = float(np.max(np.abs(arr)))
        if peak > 0.99:
            arr *= 0.99 / peak

    sf.write(str(out_guitar_path), gtr.T, sr_mix, subtype="PCM_16")
    sf.write(str(out_backing_path), backing.T, sr_mix, subtype="PCM_16")
    return sr_mix


ALL_STEM_IDS: tuple[str, ...] = ("vocals", "drums", "bass", "guitar", "piano", "other")
STEM_LABELS_ZH: dict[str, str] = {
    "vocals": "人声",
    "drums": "鼓组",
    "bass": "贝斯",
    "guitar": "吉他",
    "piano": "钢琴",
    "other": "其他",
}


def compute_stem_peaks(wav_path: Path, n_bins: int = 260) -> tuple[list[float], float]:
    """Compute normalized visual waveform peaks (0..1) and RMS energy for a stem WAV."""
    try:
        arr, _sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = np.mean(arr, axis=1)
        rms = float(np.sqrt(np.mean(mono ** 2)))
        if len(mono) < n_bins:
            return [0.05] * n_bins, rms
        chunk = len(mono) // n_bins
        trimmed = np.abs(mono[: chunk * n_bins]).reshape(n_bins, chunk)
        peaks = np.max(trimmed, axis=1)
        mx = float(np.max(peaks))
        if mx > 1e-6:
            # Preserve quiet stems' relative visibility gently while capping loud stems at 1.0
            scale = max(mx, 0.25)
            peaks = np.clip(peaks / scale, 0.0, 1.0)
        else:
            peaks = np.zeros(n_bins, dtype=np.float32)
        return [round(float(v), 3) for v in peaks], rms
    except Exception:
        return [0.05] * n_bins, 0.0


def _save_all_stems_and_peaks(
    cache_dir: Path,
    stem_sources: dict[str, Path | np.ndarray],
    target_sr: int,
) -> dict[str, dict[str, object]]:
    """Persist all 6 aligned stereo stems to cache_dir/stems/*.wav and cache waveform peaks."""
    stems_dir = cache_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    raw_meta: dict[str, dict[str, object]] = {}
    rms_map: dict[str, float] = {}

    for sid in ALL_STEM_IDS:
        src = stem_sources.get(sid)
        if src is None:
            continue
        out_wav = stems_dir / f"{sid}.wav"
        if isinstance(src, Path):
            arr, sr = _read_stereo_float(src)
            if sr != target_sr:
                import librosa

                arr = np.stack(
                    [librosa.resample(arr[c], orig_sr=sr, target_sr=target_sr) for c in range(2)],
                    axis=0,
                ).astype(np.float32)
        else:
            arr = src.astype(np.float32)
        pk = float(np.max(np.abs(arr)))
        if pk > 0.99:
            arr = arr * (0.99 / pk)
        sf.write(str(out_wav), arr.T, target_sr, subtype="PCM_16")
        peaks, rms = compute_stem_peaks(out_wav, n_bins=260)
        rms_map[sid] = rms
        raw_meta[sid] = {
            "id": sid,
            "label_zh": STEM_LABELS_ZH.get(sid, sid),
            "path": str(out_wav),
            "peaks": peaks,
            "rms": round(rms, 5),
        }

    total_rms = sum(rms_map.values()) + 1e-8
    for sid, info in raw_meta.items():
        info["energy_pct"] = int(round((rms_map.get(sid, 0.0) / total_rms) * 100.0))

    (cache_dir / "stems_peaks.json").write_text(
        json.dumps(raw_meta, ensure_ascii=False), encoding="utf-8"
    )
    return raw_meta


def _run_roformer_stage_all(
    input_wav: Path,
    tmp_out_dir: Path,
    model_filename: str,
    mdxc_overlap: int = 2,
) -> dict[str, Path]:
    """Execute one RoFormer MDXC pass and return a lowercase-stem-name -> Path map for ALL outputs."""
    import torch
    from audio_separator.separator import Separator

    _ensure_ffmpeg_in_path()
    ROFORMER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp_out_dir.mkdir(parents=True, exist_ok=True)

    sep = None
    try:
        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(ROFORMER_MODEL_DIR),
            output_dir=str(tmp_out_dir),
            output_format="WAV",
            normalization_threshold=0.98,
            use_autocast=torch.cuda.is_available(),
            mdxc_params={
                "segment_size": 256,
                "override_model_segment_size": False,
                "batch_size": 1,
                "overlap": mdxc_overlap,
                "pitch_shift": 0,
            },
        )
        sep.load_model(model_filename=model_filename)
        out_files = sep.separate(str(input_wav))
    finally:
        if sep is not None:
            del sep
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stem_map: dict[str, Path] = {}
    for f in out_files:
        p = Path(f)
        if not p.is_absolute():
            p = tmp_out_dir / p
        if not p.exists():
            continue
        low = p.name.lower()
        for key in ("vocals", "instrumental", "drums", "bass", "guitar", "piano", "other"):
            if f"({key})" in low:
                stem_map[key] = p
    return stem_map


def _separate_with_roformer(
    input_wav: Path,
    cache_dir: Path,
    mode: SeparationMode,
    guitar_path: Path,
    backing_path: Path,
) -> tuple[int, str]:
    """Run BS-RoFormer-SW (single stage) or Two-Stage Cascade and persist ALL 6 stems."""
    import torch

    device_used = "cuda" if torch.cuda.is_available() else "cpu"
    tmp_dir = cache_dir / f"_tmp_{mode}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        collected_stems: dict[str, Path | np.ndarray] = {}
        if mode == "roformer_cascade":
            # Stage 1: Strip vocals cleanly (SDR ~12.98 dB) -> save ultra-clean Vocals & feed Instrumental to Stage 2
            stage1_map = _run_roformer_stage_all(
                input_wav=input_wav,
                tmp_out_dir=tmp_dir / "stage1_vocals",
                model_filename=VOCAL_ROFORMER_CKPT,
                mdxc_overlap=2,
            )
            inst_wav = stage1_map.get("instrumental")
            if inst_wav is None:
                raise RuntimeError(f"Stage 1 人声模型未输出 Instrumental，实际: {list(stage1_map.keys())}")
            if "vocals" in stage1_map:
                collected_stems["vocals"] = stage1_map["vocals"]

            # Stage 2: Extract Drums, Bass, Guitar, Piano, Other from vocal-free instrumental!
            stage2_map = _run_roformer_stage_all(
                input_wav=inst_wav,
                tmp_out_dir=tmp_dir / "stage2_guitar",
                model_filename=GUITAR_ROFORMER_CKPT,
                mdxc_overlap=2,
            )
            for sid in ("drums", "bass", "guitar", "piano", "other"):
                if sid in stage2_map:
                    collected_stems[sid] = stage2_map[sid]
            raw_guitar_wav = stage2_map.get("guitar")
        else:
            # Single-stage BS-RoFormer-SW 6-stem directly
            sw_map = _run_roformer_stage_all(
                input_wav=input_wav,
                tmp_out_dir=tmp_dir / "stage_sw",
                model_filename=GUITAR_ROFORMER_CKPT,
                mdxc_overlap=2,
            )
            for sid in ALL_STEM_IDS:
                if sid in sw_map:
                    collected_stems[sid] = sw_map[sid]
            raw_guitar_wav = sw_map.get("guitar")

        if raw_guitar_wav is None:
            raise RuntimeError(f"BS-RoFormer-SW 未输出 Guitar 音轨")

        sr = _write_guitar_and_residual_backing(
            mix_path=input_wav,
            guitar_raw_path=raw_guitar_wav,
            out_guitar_path=guitar_path,
            out_backing_path=backing_path,
        )
        _save_all_stems_and_peaks(cache_dir, collected_stems, target_sr=sr)
        return sr, device_used
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _separate_with_demucs(
    input_wav: Path,
    guitar_path: Path,
    backing_path: Path,
    model_name: str = "htdemucs_6s",
    device: Optional[str] = None,
) -> tuple[int, str]:
    """Legacy fast Demucs 6-stem separation."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    low_mem_segment: Optional[float] = None
    if os.environ.get("TONECRAFT_LOW_MEM") == "1" or resolved_device == "cpu":
        low_mem_segment = 7.8
    elif resolved_device == "cuda":
        try:
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_vram_gb <= 6.5:
                low_mem_segment = 7.8
        except Exception:
            pass

    audio_ch_first, sr = _read_stereo_float(input_wav)
    model = None
    wav_tensor = None
    wav_norm = None
    sources = None
    try:
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            model = get_model(model_name)
        except Exception:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
            model = get_model(model_name)
        model_sr = model.samplerate

        if sr != model_sr:
            import librosa

            audio_ch_first = np.stack(
                [librosa.resample(audio_ch_first[c], orig_sr=sr, target_sr=model_sr) for c in range(2)],
                axis=0,
            ).astype(np.float32)
            sr = model_sr

        model.to(resolved_device)
        model.eval()

        wav_tensor = torch.from_numpy(audio_ch_first).unsqueeze(0).to(resolved_device)
        ref = wav_tensor.mean(dim=1)
        ref_mean = ref.mean()
        ref_std = ref.std().clamp_min(1e-8)
        wav_norm = (wav_tensor - ref_mean) / ref_std

        apply_kwargs = dict(
            device=resolved_device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=True,
        )
        if low_mem_segment is not None:
            apply_kwargs["segment"] = low_mem_segment

        with torch.no_grad():
            sources = apply_model(model, wav_norm, **apply_kwargs)
        sources = sources * ref_std + ref_mean
        sources_np = sources.squeeze(0).cpu().numpy()
        source_names = list(model.sources)
    finally:
        del sources, wav_norm, wav_tensor, model
        gc.collect()
        if resolved_device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "guitar" not in source_names:
        raise ValueError(f"模型 {model_name} 不含 guitar 轨道，实际轨道为: {source_names}")

    guitar_idx = source_names.index("guitar")
    guitar_audio = sources_np[guitar_idx]
    backing_audio = np.zeros_like(guitar_audio)
    for idx, _name in enumerate(source_names):
        if idx != guitar_idx:
            backing_audio += sources_np[idx]

    for arr in (guitar_audio, backing_audio):
        peak = float(np.max(np.abs(arr)))
        if peak > 0.99:
            arr *= 0.99 / peak

    sf.write(str(guitar_path), guitar_audio.T, sr, subtype="PCM_16")
    sf.write(str(backing_path), backing_audio.T, sr, subtype="PCM_16")
    # Also persist all 6 stems for Multi-Track DAW Mixer view
    demucs_stems: dict[str, Path | np.ndarray] = {}
    for idx, sname in enumerate(source_names):
        if sname in ALL_STEM_IDS:
            demucs_stems[sname] = sources_np[idx]
    _save_all_stems_and_peaks(guitar_path.parent, demucs_stems, target_sr=sr)
    del sources_np, guitar_audio, backing_audio, audio_ch_first, demucs_stems
    gc.collect()
    return sr, resolved_device


def available_separation_modes() -> list[dict[str, object]]:
    """Report installed local separation modes & whether their weights are cached offline."""
    has_sw = (ROFORMER_MODEL_DIR / GUITAR_ROFORMER_CKPT).exists()
    has_voc = (ROFORMER_MODEL_DIR / VOCAL_ROFORMER_CKPT).exists()
    return [
        {
            "id": "roformer_cascade",
            "label": MODE_LABELS["roformer_cascade"],
            "short": "高精级联 (最强抗人声)",
            "ready_offline": has_sw and has_voc,
            "recommended": True,
        },
        {
            "id": "bs_roformer_sw",
            "label": MODE_LABELS["bs_roformer_sw"],
            "short": "BS-RoFormer-SW (均衡高精)",
            "ready_offline": has_sw,
            "recommended": False,
        },
        {
            "id": "htdemucs_6s",
            "label": MODE_LABELS["htdemucs_6s"],
            "short": "Demucs 6轨 (极速兼容)",
            "ready_offline": True,
            "recommended": False,
        },
    ]


def separate_guitar_stem(
    input_wav: Path,
    cache_dir: Path,
    model_name: str = "htdemucs_6s",
    separation_mode: SeparationMode = "roformer_cascade",
    device: Optional[str] = None,
    force: bool = False,
) -> SeparationOutput:
    """
    Separate an electric/acoustic guitar stem and a guitar-free backing track.

    Supports three modes:
      - 'roformer_cascade' (Default SOTA): BS-RoFormer-Viperx-1297 vocal removal -> BS-RoFormer-SW guitar extraction
      - 'bs_roformer_sw': Single-stage BS-RoFormer-SW 6-stem guitar extraction
      - 'htdemucs_6s': Fast legacy Demucs 6-stem separation
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    guitar_path = cache_dir / "guitar.wav"
    backing_path = cache_dir / "backing_no_guitar.wav"
    meta_path = cache_dir / "separation_meta.json"

    cached_mode: Optional[str] = None
    if meta_path.exists():
        try:
            cached_mode = json.loads(meta_path.read_text(encoding="utf-8")).get("separation_mode")
        except Exception:
            cached_mode = None
    elif guitar_path.exists() and backing_path.exists():
        # Existing legacy caches without metadata were produced by htdemucs_6s
        cached_mode = "htdemucs_6s"

    # Reuse cache ONLY if files exist, not forced, and cached mode matches requested mode
    if not force and guitar_path.exists() and backing_path.exists() and cached_mode == separation_mode:
        info = sf.info(str(guitar_path))
        return SeparationOutput(
            guitar_wav=guitar_path,
            backing_no_guitar_wav=backing_path,
            sample_rate=info.samplerate,
            device_used="cache",
            elapsed_sec=0.0,
            from_cache=True,
            separation_mode=separation_mode,
            model_label=MODE_LABELS.get(separation_mode, separation_mode),
        )

    t0 = time.perf_counter()
    if separation_mode in ("roformer_cascade", "bs_roformer_sw"):
        sr, device_used = _separate_with_roformer(
            input_wav=input_wav,
            cache_dir=cache_dir,
            mode=separation_mode,
            guitar_path=guitar_path,
            backing_path=backing_path,
        )
    else:
        sr, device_used = _separate_with_demucs(
            input_wav=input_wav,
            guitar_path=guitar_path,
            backing_path=backing_path,
            model_name=model_name,
            device=device,
        )

    elapsed = time.perf_counter() - t0
    meta_payload = {
        "separation_mode": separation_mode,
        "model_label": MODE_LABELS.get(separation_mode, separation_mode),
        "device_used": device_used,
        "elapsed_sec": round(elapsed, 2),
        "sample_rate": sr,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return SeparationOutput(
        guitar_wav=guitar_path,
        backing_no_guitar_wav=backing_path,
        sample_rate=sr,
        device_used=device_used,
        elapsed_sec=elapsed,
        from_cache=False,
        separation_mode=separation_mode,
        model_label=MODE_LABELS.get(separation_mode, separation_mode),
    )
