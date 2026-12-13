from __future__ import annotations

import json
import os
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastapi.testclient import TestClient

from app.server import _sanitize_upload_filename, app


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"SECURITY TEST FAILED: {msg}")
    print(f"  [PASS] {msg}")


def run_security_audit() -> dict:
    results = {"passed": 0, "checks": []}
    client = TestClient(app)

    def check(cond: bool, name: str) -> None:
        _assert(cond, name)
        results["passed"] += 1
        results["checks"].append(name)

    print("=== 1. Path Traversal & Arbitrary File Read Defense (/api/media/file) ===")
    forbidden_media_paths = [
        r"C:\Windows\win.ini",
        str(BACKEND_ROOT / "app" / "server.py"),
        str(BACKEND_ROOT / "data" / ".." / ".." / "backend" / "app" / "server.py"),
        r"\\127.0.0.1\c$\Windows\win.ini",
        "//evil-share/secret/file.wav",
        str(BACKEND_ROOT / "data" / "models" / "style_model_v1.joblib"),
        str(BACKEND_ROOT / "data" / "models" / "style_model_v1.metrics.json"),
        str(BACKEND_ROOT / "data" / "outputs" / "fake.wav:ads_stream"),
        "f:/guitar/backend/data/outputs/test.wav\x00.png",
    ]
    for bad in forbidden_media_paths:
        resp = client.get("/api/media/file", params={"path": bad})
        check(resp.status_code in (400, 403), f"Blocked forbidden media path ({resp.status_code}): {bad[:60]}")

    # Verify legitimate media file inside DATA_DIR is still readable
    lib = client.get("/api/library").json()
    first_thumb = next((x["tab_thumb_url"] for x in lib["analyzed"] if x.get("tab_thumb_url")), None)
    check(first_thumb is not None, "Library exposes legitimate synced TAB thumbnail URL")
    ok_resp = client.get(first_thumb)
    check(ok_resp.status_code == 200 and len(ok_resp.content) > 500, "Legitimate TAB PNG inside DATA_DIR serves HTTP 200")

    print("\n=== 2. Result ID Path Traversal Defense (/api/results/*) ===")
    bad_ids = [
        "../../app/server.py",
        "..\\..\\Windows\\win.ini",
        "C:/Windows/win.ini",
        "eight_styles/../../../app",
    ]
    for bid in bad_ids:
        r1 = client.get(f"/api/results/{bid}")
        check(r1.status_code in (400, 404), f"Blocked result_id traversal GET ({r1.status_code}): {bid}")
        r2 = client.post(
            f"/api/results/{bid}/retranslate",
            json={"guitar_pickup_config": "SSS", "gear_type": "practice_amp"},
        )
        check(r2.status_code in (400, 404), f"Blocked result_id traversal POST ({r2.status_code}): {bid}")
        r3 = client.post("/api/favorites/toggle", json={"result_id": bid})
        check(r3.status_code in (400, 404), f"Blocked favorite toggle traversal ({r3.status_code}): {bid}")

    print("\n=== 3. Local File Sandbox & Upload Sanitization Defense ===")
    r_win = client.post("/api/analyze/local", json={"file_path": r"C:\Windows\win.ini"})
    check(r_win.status_code == 403, f"Blocked /api/analyze/local on C:\\Windows\\win.ini ({r_win.status_code})")

    r_py = client.post("/api/analyze/local", json={"file_path": str(BACKEND_ROOT / "app" / "server.py")})
    check(r_py.status_code == 403, f"Blocked /api/analyze/local on server.py ({r_py.status_code})")

    metrics_json = BACKEND_ROOT / "data" / "models" / "style_model_v1.metrics.json"
    if metrics_json.exists():
        r_ext = client.post("/api/analyze/local", json={"file_path": str(metrics_json)})
        check(r_ext.status_code == 400, f"Blocked /api/analyze/local non-media .json ({r_ext.status_code})")

    # Malicious upload extensions
    for bad_name in ("malware.exe", "exploit.py", "xss.html", "script.bat"):
        r_up = client.post("/api/analyze/upload", files={"file": (bad_name, b"dummy", "application/octet-stream")})
        check(r_up.status_code == 400, f"Blocked disallowed upload extension {bad_name} ({r_up.status_code})")

    # Filename traversal & Windows reserved device name sanitization
    s1 = _sanitize_upload_filename("../../evil/..\\track.mp3")
    check("/" not in s1 and "\\" not in s1 and ".." not in s1 and s1.endswith(".mp3"), f"Sanitized traversal upload name -> {s1}")
    s2 = _sanitize_upload_filename("CON.mp3")
    check(not s2.upper().startswith("CON."), f"Neutralized Windows reserved device name CON.mp3 -> {s2}")

    print("\n=== 4. CORS Lock-down, Anti-DNS-Rebinding & Security Headers ===")
    r_evil_cors = client.get("/api/health", headers={"Origin": "https://evil-attacker.example"})
    check(
        "access-control-allow-origin" not in {k.lower() for k in r_evil_cors.headers},
        "CORS blocks untrusted external origin https://evil-attacker.example",
    )
    r_tauri_cors = client.get("/api/health", headers={"Origin": "http://tauri.localhost"})
    check(
        r_tauri_cors.headers.get("access-control-allow-origin") == "http://tauri.localhost",
        "CORS allows trusted Tauri desktop origin http://tauri.localhost",
    )
    r_rebind = client.get("/api/health", headers={"Host": "evil-dns-rebind.com:8765"})
    check(r_rebind.status_code == 403, f"Anti-DNS-Rebinding blocks foreign Host header ({r_rebind.status_code})")
    check(r_tauri_cors.headers.get("x-content-type-options") == "nosniff", "Header X-Content-Type-Options: nosniff present")
    check(r_tauri_cors.headers.get("x-frame-options") == "DENY", "Header X-Frame-Options: DENY present")
    check(r_tauri_cors.headers.get("referrer-policy") == "no-referrer", "Header Referrer-Policy: no-referrer present")

    print("\n=== 5. Per-Session Desktop Auth Token Enforcement ===")
    prev_tok = os.environ.get("TONECRAFT_API_TOKEN")
    test_tok = "unit_test_secret_token_9f2a8c4e1b"
    try:
        os.environ["TONECRAFT_API_TOKEN"] = test_tok
        r_h = client.get("/api/health")
        check(r_h.status_code == 200 and r_h.json().get("token_protected") is True, "/api/health reports token_protected=True")
        r_no_tok = client.get("/api/library")
        check(r_no_tok.status_code == 401, f"Blocked unauthenticated /api/library ({r_no_tok.status_code})")
        r_bad_tok = client.get("/api/library", headers={"X-ToneCraft-Token": "wrong_token"})
        check(r_bad_tok.status_code == 401, f"Blocked wrong-token /api/library ({r_bad_tok.status_code})")
        r_ok_tok = client.get("/api/library", headers={"X-ToneCraft-Token": test_tok})
        check(r_ok_tok.status_code == 200, "Allowed valid X-ToneCraft-Token on /api/library")
        r_media_no = client.get(first_thumb)
        check(r_media_no.status_code == 401, "Blocked unauthenticated /api/media/file")
        r_media_ok = client.get(f"{first_thumb}&token={test_tok}")
        check(r_media_ok.status_code == 200, "Allowed valid query token on /api/media/file stream")
    finally:
        if prev_tok is None:
            os.environ.pop("TONECRAFT_API_TOKEN", None)
        else:
            os.environ["TONECRAFT_API_TOKEN"] = prev_tok

    print("\n=== 6. Tauri 2 Desktop Manifest CSP & Least-Privilege Capability Audit ===")
    tauri_conf = PROJECT_ROOT / "frontend" / "src-tauri" / "tauri.conf.json"
    cap_file = PROJECT_ROOT / "frontend" / "src-tauri" / "capabilities" / "default.json"
    if tauri_conf.exists() and cap_file.exists():
        conf = json.loads(tauri_conf.read_text(encoding="utf-8"))
        csp = str((conf.get("app") or {}).get("security", {}).get("csp", ""))
        check("default-src 'self'" in csp, "Tauri CSP enforces default-src 'self'")
        check("unsafe-eval" not in csp and "http://*" not in csp and "https://*" not in csp, "Tauri CSP forbids unsafe-eval and wildcard external network")
        check("127.0.0.1:8765" in csp, "Tauri CSP scopes connect-src strictly to localhost backend")

        cap = json.loads(cap_file.read_text(encoding="utf-8"))
        perms = [str(p) for p in cap.get("permissions", [])]
        forbidden_caps = ("fs:allow-read-all", "fs:allow-write-all", "shell:allow-execute", "shell:allow-open", "http:default")
        for fc in forbidden_caps:
            check(all(fc not in p for p in perms), f"Tauri capability excludes over-privileged permission '{fc}'")
    else:
        print("  [INFO] Tauri config not yet scaffolded; skipping static manifest check for now.")

    # 8. PDF / GP5 Export endpoints & Local VLM hardware probe security
    r_vlm = client.get("/api/vlm/hardware")
    check(r_vlm.status_code == 200 and "model_id" in r_vlm.json(), "GET /api/vlm/hardware exposes safe local hardware plan")
    for bad_id in ("../../Windows", "..%2F..%2FUsers", "C:/Windows/System32"):
        r_pdf_bad = client.get(f"/api/results/{bad_id}/export/pdf")
        check(r_pdf_bad.status_code in (400, 403, 404), f"Blocked path traversal on export/pdf ({bad_id}): {r_pdf_bad.status_code}")
        r_gp5_bad = client.post(f"/api/results/{bad_id}/export/gp5", json={"max_pages": 2})
        check(r_gp5_bad.status_code in (400, 403, 404), f"Blocked path traversal on export/gp5 ({bad_id}): {r_gp5_bad.status_code}")
        r_dl_bad = client.get(f"/api/results/{bad_id}/download/gp5")
        check(r_dl_bad.status_code in (400, 403, 404), f"Blocked path traversal on download/gp5 ({bad_id}): {r_dl_bad.status_code}")

    r_prev_bad = client.post(
        "/api/preview/tone",
        json={"riff_style": "song_guitar", "result_id": "../../Windows/System32"},
    )
    check(r_prev_bad.status_code in (400, 403, 404), f"Blocked path traversal on preview/tone song_guitar: {r_prev_bad.status_code}")

    r_sep_modes = client.get("/api/separation/modes")
    check(r_sep_modes.status_code == 200 and len(r_sep_modes.json().get("modes", [])) >= 3, "GET /api/separation/modes lists installed SOTA separation engines")
    r_resep_bad = client.post("/api/results/..%2F..%2FWindows/reseparate", json={"separation_mode": "roformer_cascade"})
    check(r_resep_bad.status_code in (400, 403, 404), f"Blocked path traversal on reseparate: {r_resep_bad.status_code}")
    r_stem_bad = client.get("/api/results/..%2F..%2FWindows/stems/drums/download")
    check(r_stem_bad.status_code in (400, 403, 404), f"Blocked path traversal on stem download: {r_stem_bad.status_code}")
    r_stem_inv = client.get("/api/results/synthetic_3section_demo/stems/..%5Cserver.py/download")
    check(r_stem_inv.status_code in (400, 403, 404), f"Blocked invalid stem_id on stem download: {r_stem_inv.status_code}")

    # 9. Presets, Async GP5 & Audio-to-TAB security checks
    r_pr_list = client.get("/api/presets")
    check(r_pr_list.status_code == 200 and isinstance(r_pr_list.json().get("presets"), list), "GET /api/presets serves user preset list")
    r_pr_del_bad = client.delete("/api/presets/../../etc/passwd")
    check(r_pr_del_bad.status_code in (400, 404), f"Blocked invalid preset_id delete: {r_pr_del_bad.status_code}")
    r_gp5_async_bad = client.post("/api/results/..%2F..%2FWindows/export/gp5/async", json={})
    check(r_gp5_async_bad.status_code in (400, 403, 404), f"Blocked traversal on export/gp5/async: {r_gp5_async_bad.status_code}")
    r_atab_bad = client.post("/api/results/..%2F..%2FWindows/audio-tab", json={})
    check(r_atab_bad.status_code in (400, 403, 404), f"Blocked traversal on audio-tab: {r_atab_bad.status_code}")
    r_atab_dl_bad = client.get("/api/results/..%2F..%2FWindows/download/audio-tab/gp5")
    check(r_atab_dl_bad.status_code in (400, 403, 404), f"Blocked traversal on download/audio-tab/gp5: {r_atab_dl_bad.status_code}")

    lib_items = client.get("/api/library").json().get("items", [])
    tab_item = next((it for it in lib_items if it.get("has_tab_sync")), None)
    if tab_item:
        r_pdf_ok = client.get(f"/api/results/{tab_item['result_id']}/export/pdf")
        check(
            r_pdf_ok.status_code == 200 and r_pdf_ok.content[:4] == b"%PDF",
            f"Valid TAB PDF export serves HTTP 200 %PDF ({len(r_pdf_ok.content)} bytes)",
        )

    print(f"\n>>> SECURITY AUDIT COMPLETE: {results['passed']} / {results['passed']} CHECKS PASSED!")
    return results


if __name__ == "__main__":
    run_security_audit()
