from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.audio.previewer import TonePreviewRequest, render_preview_wav_bytes


def _analyze_wav(wav_bytes: bytes) -> dict:
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    mono = np.mean(data, axis=1)
    fft = np.abs(np.fft.rfft(mono)) + 1e-10
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    p = fft ** 2

    def band_db(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        return float(10.0 * np.log10(np.mean(p[m]) + 1e-12))

    centroid = float(np.sum(freqs * fft) / np.sum(fft))
    rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-9)
    peak = float(np.max(np.abs(mono)) + 1e-9)
    crest_db = float(20.0 * np.log10(peak / rms))
    # Tail energy (last 0.9s) for delay/reverb check
    tail_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(mono[-int(sr * 0.9) :] ** 2)) + 1e-9))
    # Stereo difference for chorus/reverb width
    side_rms = float(np.sqrt(np.mean((data[:, 0] - data[:, 1]) ** 2)))
    mid_rms = float(np.sqrt(np.mean((data[:, 0] + data[:, 1]) ** 2)) + 1e-9)
    stereo_ratio = side_rms / mid_rms

    return {
        "low_db": band_db(70, 240),
        "mid_db": band_db(500, 1400),
        "high_db": band_db(2000, 6000),
        "centroid_hz": centroid,
        "crest_db": crest_db,
        "tail_db": tail_rms_db,
        "stereo_ratio": stereo_ratio,
        "rms_db": float(20.0 * np.log10(rms)),
        "dur_s": len(mono) / sr,
    }


def main() -> None:
    print("=== ToneCraft Previewer Responsiveness & Acoustic Verification ===")

    # 1. Verify all 6 clips render cleanly & fast
    for clip in ("arpeggio_and_chords", "clean_funk", "blues_crunch", "rock_riff", "metal_chug", "lead_solo"):
        t0 = time.perf_counter()
        wav = render_preview_wav_bytes(TonePreviewRequest(riff_style=clip))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        m = _analyze_wav(wav)
        print(f"  [CLIP] {clip:20s}: {len(wav)//1024:4d} KB | {m['dur_s']:.2f}s | render={dt_ms:5.1f} ms | centroid={m['centroid_hz']:6.0f} Hz")
        assert len(wav) > 100_000

    # 2. Pickup Position: Neck vs Middle vs Bridge
    m_neck = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(pickup_position="neck", amp_gain=3.0, reverb_enabled=False)))
    m_mid = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(pickup_position="middle", amp_gain=3.0, reverb_enabled=False)))
    m_bridge = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(pickup_position="bridge", amp_gain=3.0, reverb_enabled=False)))
    d_pick_hi = m_bridge["high_db"] - m_neck["high_db"]
    d_pick_cent = m_bridge["centroid_hz"] - m_neck["centroid_hz"]
    print(f"  [PICKUP] Neck vs Bridge: high_db={d_pick_hi:+.1f} dB, centroid={m_neck['centroid_hz']:.0f}->{m_bridge['centroid_hz']:.0f} Hz ({d_pick_cent:+.0f} Hz), mid_pos={m_mid['centroid_hz']:.0f} Hz")
    assert d_pick_hi > 8.0 and d_pick_cent > 400.0, "Pickup difference too weak!"

    # 3. Guitar Tone Pot: 1 vs 10
    m_t1 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(guitar_tone=1.0, amp_gain=3.0, reverb_enabled=False)))
    m_t10 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(guitar_tone=10.0, amp_gain=3.0, reverb_enabled=False)))
    print(f"  [GTR TONE] 1 vs 10: high_db={m_t10['high_db']-m_t1['high_db']:+.1f} dB, centroid={m_t1['centroid_hz']:.0f}->{m_t10['centroid_hz']:.0f} Hz")
    assert (m_t10["high_db"] - m_t1["high_db"]) > 10.0

    # 4. Amp Gain: 1 vs 9
    m_g1 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="rock_riff", amp_gain=1.0, reverb_enabled=False)))
    m_g9 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="rock_riff", amp_gain=9.0, reverb_enabled=False)))
    print(f"  [AMP GAIN] 1 vs 9: high_db={m_g9['high_db']-m_g1['high_db']:+.1f} dB, crest={m_g1['crest_db']:.1f}->{m_g9['crest_db']:.1f} dB, centroid={m_g1['centroid_hz']:.0f}->{m_g9['centroid_hz']:.0f} Hz")
    assert (m_g1["crest_db"] - m_g9["crest_db"]) > 2.5 or (m_g9["high_db"] - m_g1["high_db"]) > 6.0

    # 5. 3-Band Tone Stack: Bass 1 vs 9, Mid 1 vs 9, Treble 1 vs 9
    m_b1 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="rock_riff", bass=1.0, reverb_enabled=False)))
    m_b9 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="rock_riff", bass=9.0, reverb_enabled=False)))
    print(f"  [EQ BASS]   1 vs 9: low_db={m_b9['low_db']-m_b1['low_db']:+.1f} dB")
    assert (m_b9["low_db"] - m_b1["low_db"]) > 9.0

    m_m1 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="rock_riff", mid=1.0, reverb_enabled=False)))
    m_m9 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="rock_riff", mid=9.0, reverb_enabled=False)))
    print(f"  [EQ MID]    1 vs 9: mid_db={m_m9['mid_db']-m_m1['mid_db']:+.1f} dB")
    assert (m_m9["mid_db"] - m_m1["mid_db"]) > 9.0

    m_tr1 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="rock_riff", treble=1.0, reverb_enabled=False)))
    m_tr9 = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="rock_riff", treble=9.0, reverb_enabled=False)))
    print(f"  [EQ TREBLE] 1 vs 9: high_db={m_tr9['high_db']-m_tr1['high_db']:+.1f} dB")
    assert (m_tr9["high_db"] - m_tr1["high_db"]) > 9.5

    # 6. Boost OFF vs ON, Comp OFF vs ON
    m_boff = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="blues_crunch", amp_gain=3.5, boost_enabled=False, reverb_enabled=False)))
    m_bon = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="blues_crunch", amp_gain=3.5, boost_enabled=True, boost_drive=6.0, boost_level=8.5, reverb_enabled=False)))
    print(f"  [BOOST TS]  OFF vs ON: mid_db={m_bon['mid_db']-m_boff['mid_db']:+.1f} dB, crest={m_boff['crest_db']:.1f}->{m_bon['crest_db']:.1f} dB")
    assert abs(m_bon["mid_db"] - m_boff["mid_db"]) > 2.0 or abs(m_boff["crest_db"] - m_bon["crest_db"]) > 1.5

    m_coff = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="clean_funk", comp_enabled=False, amp_gain=1.5, reverb_enabled=False)))
    m_con = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="clean_funk", comp_enabled=True, comp_amount=8.5, amp_gain=1.5, reverb_enabled=False)))
    print(f"  [COMP]      OFF vs ON: crest={m_coff['crest_db']:.1f}->{m_con['crest_db']:.1f} dB")
    assert (m_coff["crest_db"] - m_con["crest_db"]) > 1.5

    # 7. Space FX: Chorus / Delay / Reverb
    m_dry = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="lead_solo", chorus_enabled=False, delay_enabled=False, reverb_enabled=False)))
    m_cho = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="lead_solo", chorus_enabled=True, delay_enabled=False, reverb_enabled=False)))
    m_dly = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="lead_solo", delay_enabled=True, delay_ms=360, delay_mix=6.5, reverb_enabled=False)))
    m_rev = _analyze_wav(render_preview_wav_bytes(TonePreviewRequest(riff_style="lead_solo", delay_enabled=False, reverb_enabled=True, reverb_mix=7.0)))
    print(f"  [CHORUS]    stereo_ratio={m_dry['stereo_ratio']:.3f} -> {m_cho['stereo_ratio']:.3f}")
    print(f"  [DELAY]     tail_db={m_dry['tail_db']:.1f} -> {m_dly['tail_db']:.1f} dB")
    print(f"  [REVERB]    tail_db={m_dry['tail_db']:.1f} -> {m_rev['tail_db']:.1f} dB, stereo={m_rev['stereo_ratio']:.3f}")
    assert m_cho["stereo_ratio"] > 0.15
    assert (m_dly["tail_db"] - m_dry["tail_db"]) > 10.0
    assert (m_rev["tail_db"] - m_dry["tail_db"]) > 10.0

    print("\n>>> ALL 12 ACOUSTIC RESPONSIVENESS CHECKS PASSED!")


if __name__ == "__main__":
    main()
