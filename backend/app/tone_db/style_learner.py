from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np

from app.schemas.tone import DSPFeatures

# 8 Major Popular Electric Guitar Styles (used for Library Catalog & Bilibili Dataset)
STYLE_META: Dict[str, Dict[str, object]] = {
    "01_pop_ballad_clean": {
        "name_zh": "华语流行 / 抒情清音",
        "short_zh": "抒情清音",
        "anchors": ["jrock_warm_ballad_clean", "fender_glassy_clean", "jazz_warm_neck_clean"],
    },
    "02_jrock_anime": {
        "name_zh": "日系摇滚 / 二次元摇滚",
        "short_zh": "日系摇滚",
        "anchors": ["vox_indie_jrock_crunch", "jrock_mild_overdrive", "ts_boosted_rock_rhythm"],
    },
    "03_classic_rock_solo": {
        "name_zh": "经典摇滚 / 歌唱感 Solo",
        "short_zh": "经典 Solo",
        "anchors": ["singing_lead_solo_delay", "smooth_neck_liquid_solo", "british_classic_rock_crunch"],
    },
    "04_funk_citypop": {
        "name_zh": "Funk / City Pop 律动",
        "short_zh": "Funk 律动",
        "anchors": ["funk_tight_comp_clean", "chorus_80s_dream_clean", "fender_glassy_clean"],
    },
    "05_blues_neosoul": {
        "name_zh": "布鲁斯 / Neo-Soul",
        "short_zh": "布鲁斯",
        "anchors": ["blues_edge_of_breakup", "jazz_warm_neck_clean", "jrock_mild_overdrive"],
    },
    "06_classic_rock_punk": {
        "name_zh": "经典英伦摇滚 / 流行朋克",
        "short_zh": "英伦 / 朋克",
        "anchors": ["british_classic_rock_crunch", "ts_boosted_rock_rhythm", "shoegaze_wall_fuzz"],
    },
    "07_modern_metal": {
        "name_zh": "现代金属 / 硬摇滚",
        "short_zh": "现代金属",
        "anchors": ["modern_high_gain_tight", "scooped_mid_thrash_metal", "ts_boosted_rock_rhythm"],
    },
    "08_ambient_postrock": {
        "name_zh": "氛围 / 后摇 / Shoegaze",
        "short_zh": "氛围 / 后摇",
        "anchors": ["ambient_dotted8_clean", "chorus_80s_dream_clean", "shoegaze_wall_fuzz"],
    },
}

# 5 Physically Separable Acoustic Tone Families (learned from real Bilibili separated stems)
TONE_FAMILY_META: Dict[str, Dict[str, object]] = {
    "clean": {
        "name_zh": "清音 / 抒情 / Funk / Neo-Soul",
        "anchors": [
            "fender_glassy_clean",
            "jrock_warm_ballad_clean",
            "funk_tight_comp_clean",
            "jazz_warm_neck_clean",
            "vintage_spring_tremolo_clean",
        ],
    },
    "ambient_fx": {
        "name_zh": "氛围空间 / 合唱延迟清音",
        "anchors": [
            "ambient_dotted8_clean",
            "chorus_80s_dream_clean",
        ],
    },
    "crunch_rock": {
        "name_zh": "日摇轻过载 / 布鲁斯 / 英伦 Crunch",
        "anchors": [
            "blues_edge_of_breakup",
            "jrock_mild_overdrive",
            "vox_indie_jrock_crunch",
            "british_classic_rock_crunch",
            "ts_boosted_rock_rhythm",
        ],
    },
    "lead_solo": {
        "name_zh": "高把位歌唱感 Solo 主音",
        "anchors": [
            "singing_lead_solo_delay",
            "smooth_neck_liquid_solo",
        ],
    },
    "high_gain_metal": {
        "name_zh": "现代高增益金属 / 音墙失真",
        "anchors": [
            "modern_high_gain_tight",
            "scooped_mid_thrash_metal",
            "shoegaze_wall_fuzz",
        ],
    },
}

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "models" / "style_model_v1.joblib"
)


def infer_window_tone_family(f: DSPFeatures, style_hint: Optional[str] = None) -> str:
    """Assign a physically consistent acoustic tone-family label to a real separated guitar window.

    Real songs contain dynamic sections (e.g., clean verse + distorted chorus + high-register solo).
    Combining song-level style metadata with physical acoustic regimes prevents mislabeling a
    high-gain chorus solo inside a pop ballad as 'clean'.
    """
    high_reg = f.median_f0_hz >= 255.0
    is_wet_space = (
        f.chorus_score >= 0.34
        or f.delay_detected
        or (f.rt60_proxy_sec >= 1.55 and f.stereo_width >= 0.24)
    )

    # 1. Extreme distortion / heavy metal regime
    if f.gain_score >= 6.9 or (style_hint == "07_modern_metal" and f.gain_score >= 5.6):
        if high_reg and style_hint in ("03_classic_rock_solo", "01_pop_ballad_clean"):
            return "lead_solo"
        return "high_gain_metal"

    # 2. High-register saturated singing solo regime
    if high_reg and f.gain_score >= 4.8 and style_hint in (
        "03_classic_rock_solo",
        "01_pop_ballad_clean",
        "02_jrock_anime",
        "04_funk_citypop",
    ):
        return "lead_solo"
    if high_reg and f.gain_score >= 5.6:
        return "lead_solo"

    # 3. Clean & Ambient-FX regimes
    if f.gain_score < 3.65:
        if is_wet_space or (style_hint == "08_ambient_postrock" and f.rt60_proxy_sec >= 1.1):
            return "ambient_fx"
        return "clean"

    # 4. Borderline 3.65 .. 4.35 resolved by style hint + dynamics
    if f.gain_score < 4.35:
        if style_hint in ("01_pop_ballad_clean", "04_funk_citypop", "05_blues_neosoul"):
            return "ambient_fx" if is_wet_space else "clean"
        if style_hint == "08_ambient_postrock":
            return "ambient_fx"
        return "crunch_rock"

    # 5. Mid-gain Crunch / J-Rock / Classic Rock Overdrive regime (4.35 .. 6.9)
    return "crunch_rock"


def dsp_features_to_ml_vector(f: DSPFeatures) -> np.ndarray:
    """19-dimensional physical feature vector for the learned tone-family classifier."""
    return np.array(
        [
            f.gain_score,
            f.crest_factor_db,
            f.onset_attack_slope,
            min(f.onset_peak_iqr_db, 30.0),
            f.spectral_contrast_mean,
            f.spectral_contrast_midhigh,
            np.log10(max(f.spectral_flatness_midhigh, 1e-6)),
            np.clip(f.sustain_decay_db_per_sec, -40.0, 5.0),
            f.ltas_bands_db.get("low_80_250", 0.0),
            f.ltas_bands_db.get("low_mid_250_700", 0.0),
            f.ltas_bands_db.get("high_mid_700_2000", 0.0),
            f.ltas_bands_db.get("high_2000_5000", 0.0),
            f.ltas_bands_db.get("presence_5000_8000", -20.0),
            f.mid_hump_ratio_db,
            f.low_tightness_db,
            np.log2(max(f.median_f0_hz, 75.0) / 110.0),
            min(f.rt60_proxy_sec, 4.5),
            f.stereo_width,
            f.chorus_score,
        ],
        dtype=np.float64,
    )


class LearnedStyleModel:
    """Data-driven 5-Tone-Family ensemble trained on real Bilibili 8-style separated guitar stems."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.pipeline = None
        self.classes_: List[str] = []
        self.metrics: Dict[str, object] = {}
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if self.model_path.exists():
            try:
                bundle = joblib.load(str(self.model_path))
                self.pipeline = bundle["pipeline"]
                self.classes_ = list(bundle["classes"])
                self.metrics = bundle.get("metrics", {})
            except Exception:
                self.pipeline = None

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None and len(self.classes_) > 0

    def train_and_save(
        self,
        X: np.ndarray,
        y: List[str],
        song_groups: List[str],
        n_styles_covered: int = 8,
    ) -> Dict[str, object]:
        """Train soft-voting ensemble (ExtraTrees + MLP + LogisticRegression) with strict song-grouped CV."""
        from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import RobustScaler

        y_arr = np.array(y)
        g_arr = np.array(song_groups)
        unique_classes = sorted(list(set(y)))

        def _make_pipe() -> Pipeline:
            clf_et = ExtraTreesClassifier(
                n_estimators=260,
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            )
            clf_mlp = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1.0,
                max_iter=800,
                early_stopping=False,
                random_state=42,
            )
            clf_lr = LogisticRegression(
                C=0.8,
                max_iter=800,
                class_weight="balanced",
                random_state=42,
            )
            ens = VotingClassifier(
                estimators=[("et", clf_et), ("mlp", clf_mlp), ("lr", clf_lr)],
                voting="soft",
                weights=[2.2, 1.4, 1.0],
            )
            return Pipeline([("scaler", RobustScaler()), ("clf", ens)])

        # Song-level grouped cross-validation (no windows from same song leak across train/val folds!)
        n_groups = len(set(song_groups))
        n_splits = min(5, max(2, n_groups // 4))
        oof_preds = np.empty_like(y_arr)
        oof_top2_hits = 0

        sgkf = StratifiedGroupKFold(n_splits=n_splits)
        for tr_idx, va_idx in sgkf.split(X, y_arr, g_arr):
            p_fold = _make_pipe()
            p_fold.fit(X[tr_idx], y_arr[tr_idx])
            oof_preds[va_idx] = p_fold.predict(X[va_idx])
            probs = p_fold.predict_proba(X[va_idx])
            fold_classes = list(p_fold.classes_)
            for k, vi in enumerate(va_idx):
                top2 = [fold_classes[c] for c in np.argsort(probs[k])[-2:]]
                if y_arr[vi] in top2:
                    oof_top2_hits += 1

        # Song-level majority accuracy on real Bilibili songs
        song_true: Dict[str, List[str]] = {}
        song_pred: Dict[str, List[str]] = {}
        for grp, yt, yp in zip(song_groups, y_arr, oof_preds):
            if not grp.startswith("real_"):
                continue
            song_true.setdefault(grp, []).append(str(yt))
            song_pred.setdefault(grp, []).append(str(yp))

        real_song_correct = 0
        for grp in song_true:
            t_maj = max(set(song_true[grp]), key=song_true[grp].count)
            p_maj = max(set(song_pred[grp]), key=song_pred[grp].count)
            if t_maj == p_maj:
                real_song_correct += 1
        real_song_acc = real_song_correct / max(len(song_true), 1)

        window_acc = float(accuracy_score(y_arr, oof_preds))
        window_top2 = oof_top2_hits / max(len(y_arr), 1)
        macro_f1 = float(f1_score(y_arr, oof_preds, average="macro", zero_division=0))

        # Fit final production model on all harvested real-song windows
        final_pipe = _make_pipe()
        final_pipe.fit(X, y_arr)
        self.pipeline = final_pipe
        self.classes_ = list(final_pipe.classes_)

        per_class_f1 = {}
        for cls in unique_classes:
            f1_c = float(f1_score(y_arr == cls, oof_preds == cls, zero_division=0))
            per_class_f1[cls] = round(f1_c, 3)

        self.metrics = {
            "target_type": "5_tone_families_from_8_styles",
            "n_samples": int(len(y_arr)),
            "n_unique_songs": int(len(song_true)),
            "n_styles": int(n_styles_covered),
            "n_families": len(unique_classes),
            "cv_folds": n_splits,
            "window_oof_top1_acc": round(window_acc, 4),
            "window_oof_top2_acc": round(window_top2, 4),
            "window_oof_macro_f1": round(macro_f1, 4),
            "real_song_majority_acc": round(real_song_acc, 4),
            "per_family_f1": per_class_f1,
        }

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "classes": self.classes_,
                "metrics": self.metrics,
            },
            str(self.model_path),
        )
        metrics_json = self.model_path.with_suffix(".metrics.json")
        metrics_json.write_text(json.dumps(self.metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.metrics

    def predict_style_probs(self, f: DSPFeatures) -> Dict[str, float]:
        if not self.is_ready or self.pipeline is None:
            return {}
        vec = dsp_features_to_ml_vector(f).reshape(1, -1)
        probs = self.pipeline.predict_proba(vec)[0]
        return {cls: round(float(p), 4) for cls, p in zip(self.classes_, probs)}

    def anchor_prior_bonus(self, anchor_id: str, family_probs: Dict[str, float]) -> float:
        """Return a gentle calibrated tie-breaker bonus (0..0.32) for high-confidence learned tone families.

        Keeps physical Demucs-calibrated Real-IR DSP matching primary while breaking close ties cleanly.
        """
        if not family_probs:
            return 0.0
        best_p = 0.0
        for fam_id, prob in family_probs.items():
            meta = TONE_FAMILY_META.get(fam_id) or STYLE_META.get(fam_id)
            if meta and anchor_id in meta["anchors"]:  # type: ignore
                best_p = max(best_p, prob)
        if best_p < 0.55:
            return 0.0
        return float((best_p - 0.50) * 0.65)


_SINGLETON_MODEL: Optional[LearnedStyleModel] = None


def get_learned_style_model(reload: bool = False) -> LearnedStyleModel:
    global _SINGLETON_MODEL
    if _SINGLETON_MODEL is None or reload:
        _SINGLETON_MODEL = LearnedStyleModel()
    return _SINGLETON_MODEL
