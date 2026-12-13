import type {
  AudioTabPreview,
  GearProfile,
  HealthInfo,
  JobStatus,
  LibraryResponse,
  ResultPayload,
  SeparationMode,
  TonePreviewPayload,
  UserTonePreset,
} from "./types";

interface DesktopRuntimeConfig {
  api_base: string;
  api_token: string;
}

declare global {
  interface Window {
    __TAURI_INTERNALS__?: {
      invoke: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
    };
  }
}

let runtimeReadyPromise: Promise<DesktopRuntimeConfig> | null = null;
let cachedRuntime: DesktopRuntimeConfig = { api_base: "", api_token: "" };

export function isTauriDesktop(): boolean {
  return typeof window !== "undefined" && Boolean(window.__TAURI_INTERNALS__);
}

export async function ensureRuntimeConfig(): Promise<DesktopRuntimeConfig> {
  if (runtimeReadyPromise) return runtimeReadyPromise;

  runtimeReadyPromise = (async () => {
    if (isTauriDesktop() && window.__TAURI_INTERNALS__) {
      try {
        const cfg = await window.__TAURI_INTERNALS__.invoke<DesktopRuntimeConfig>("get_runtime_config");
        if (cfg && typeof cfg.api_base === "string") {
          cachedRuntime = {
            api_base: cfg.api_base.replace(/\/+$/, ""),
            api_token: cfg.api_token || "",
          };
          return cachedRuntime;
        }
      } catch {
        // Fallback to local backend default if IPC unavailable
        cachedRuntime = { api_base: "http://127.0.0.1:8765", api_token: "" };
        return cachedRuntime;
      }
    }
    cachedRuntime = { api_base: "", api_token: "" };
    return cachedRuntime;
  })();

  return runtimeReadyPromise;
}

export function resolveMediaUrl(url: string | null | undefined): string {
  if (!url) return "";
  const { api_base, api_token } = cachedRuntime;
  let full = url;
  if (url.startsWith("/") && api_base) {
    full = `${api_base}${url}`;
  }
  if (api_token && full.includes("/api/media/file") && !full.includes("token=")) {
    full += (full.includes("?") ? "&" : "?") + `token=${encodeURIComponent(api_token)}`;
  }
  return full;
}

function decorateLibraryUrls(lib: LibraryResponse): LibraryResponse {
  return {
    ...lib,
    analyzed: lib.analyzed.map((item) => ({
      ...item,
      tab_thumb_url: item.tab_thumb_url ? resolveMediaUrl(item.tab_thumb_url) : null,
    })),
  };
}

function decorateResultUrls(payload: ResultPayload): ResultPayload {
  return {
    ...payload,
    media: {
      original_audio_url: resolveMediaUrl(payload.media.original_audio_url),
      guitar_audio_url: resolveMediaUrl(payload.media.guitar_audio_url),
      backing_audio_url: resolveMediaUrl(payload.media.backing_audio_url),
      source_video_url: payload.media.source_video_url
        ? resolveMediaUrl(payload.media.source_video_url)
        : null,
      diagnostic_plot_url: payload.media.diagnostic_plot_url
        ? resolveMediaUrl(payload.media.diagnostic_plot_url)
        : null,
    },
    stems: (payload.stems || []).map((st) => ({
      ...st,
      audio_url: resolveMediaUrl(st.audio_url),
    })),
    tabs: payload.tabs
      ? {
          ...payload.tabs,
          contact_sheet_url: payload.tabs.contact_sheet_url
            ? resolveMediaUrl(payload.tabs.contact_sheet_url)
            : undefined,
          pages: payload.tabs.pages.map((p) => ({
            ...p,
            image_url: resolveMediaUrl(p.image_url),
          })),
        }
      : null,
  };
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const { api_base, api_token } = await ensureRuntimeConfig();
  const headers = new Headers(init?.headers || {});
  if (api_token) {
    headers.set("X-ToneCraft-Token", api_token);
  }
  const res = await fetch(`${api_base}${url}`, { ...init, headers });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `请求失败 (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export function fetchHealth(): Promise<HealthInfo> {
  return requestJson<HealthInfo>("/api/health");
}

export async function fetchLibrary(query?: string): Promise<LibraryResponse> {
  const qs = query && query.trim() ? `?q=${encodeURIComponent(query.trim())}` : "";
  const raw = await requestJson<LibraryResponse>(`/api/library${qs}`);
  return decorateLibraryUrls(raw);
}

export function fetchFavorites(): Promise<{ favorites: string[] }> {
  return requestJson<{ favorites: string[] }>("/api/favorites");
}

export function fetchUserPresets(): Promise<{ presets: UserTonePreset[] }> {
  return requestJson<{ presets: UserTonePreset[] }>("/api/presets");
}

export function saveUserPresetApi(
  name: string,
  params: TonePreviewPayload,
  songHint?: string
): Promise<{ preset: UserTonePreset; presets: UserTonePreset[] }> {
  return requestJson("/api/presets", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, params, song_hint: songHint || null }),
  });
}

export function deleteUserPresetApi(
  presetId: string
): Promise<{ deleted: string; presets: UserTonePreset[] }> {
  return requestJson(`/api/presets/${encodeURIComponent(presetId)}`, {
    method: "DELETE",
  });
}

export function toggleFavoriteApi(
  resultId: string
): Promise<{ result_id: string; is_favorite: boolean; favorites: string[] }> {
  return requestJson("/api/favorites/toggle", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ result_id: resultId }),
  });
}

export async function fetchResult(resultId: string): Promise<ResultPayload> {
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  const raw = await requestJson<ResultPayload>(`/api/results/${encoded}`);
  return decorateResultUrls(raw);
}

export async function retranslateGear(resultId: string, gear: GearProfile): Promise<ResultPayload> {
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  const raw = await requestJson<ResultPayload>(`/api/results/${encoded}/retranslate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(gear),
  });
  return decorateResultUrls(raw);
}

export async function uploadAndAnalyze(
  file: File,
  gear: GearProfile,
  extractTabs = true,
  separationMode: SeparationMode = "roformer_cascade"
): Promise<{ job_id: string; result_id: string }> {
  const form = new FormData();
  form.append("file", file);
  form.append("pickup", gear.guitar_pickup_config);
  form.append("gear_type", gear.gear_type);
  if (gear.gear_model_hint) {
    form.append("gear_model_hint", gear.gear_model_hint);
  }
  form.append("extract_tabs", String(extractTabs));
  form.append("separation_mode", separationMode);
  return requestJson("/api/analyze/upload", { method: "POST", body: form });
}

export function analyzeLocalFile(
  filePath: string,
  gear: GearProfile,
  extractTabs = true,
  separationMode: SeparationMode = "roformer_cascade"
): Promise<{ job_id: string; result_id: string }> {
  return requestJson("/api/analyze/local", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      file_path: filePath,
      pickup: gear.guitar_pickup_config,
      gear_type: gear.gear_type,
      gear_model_hint: gear.gear_model_hint || null,
      extract_tabs: extractTabs,
      separation_mode: separationMode,
    }),
  });
}

export function reseparateResult(
  resultId: string,
  separationMode: SeparationMode
): Promise<{ job_id: string; result_id: string }> {
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  return requestJson(`/api/results/${encoded}/reseparate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ separation_mode: separationMode }),
  });
}

export async function downloadStemWav(downloadUrl: string, fallbackName: string): Promise<void> {
  const { api_base, api_token } = await ensureRuntimeConfig();
  const headers = new Headers();
  if (api_token) {
    headers.set("X-ToneCraft-Token", api_token);
  }
  const fullUrl = downloadUrl.startsWith("/") && api_base ? `${api_base}${downloadUrl}` : downloadUrl;
  const res = await fetch(fullUrl, { headers });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `下载音轨失败 (${res.status})`);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fallbackName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export function fetchJobStatus(jobId: string): Promise<JobStatus> {
  return requestJson<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export async function fetchTonePreviewBlob(payload: TonePreviewPayload): Promise<Blob> {
  const { api_base, api_token } = await ensureRuntimeConfig();
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (api_token) {
    headers["X-ToneCraft-Token"] = api_token;
  }
  const res = await fetch(`${api_base}/api/preview/tone`, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`试听渲染失败 (${res.status})`);
  }
  return res.blob();
}

export async function downloadTabPdfBlob(resultId: string): Promise<Blob> {
  const { api_base, api_token } = await ensureRuntimeConfig();
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  const headers: Record<string, string> = {};
  if (api_token) headers["X-ToneCraft-Token"] = api_token;
  const res = await fetch(`${api_base}/api/results/${encoded}/export/pdf`, { headers });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `PDF 导出失败 (${res.status})`);
  }
  return res.blob();
}

export async function startAsyncGp5Export(
  resultId: string,
  maxPages: number | null = null,
  force = false
): Promise<{ job_id: string; result_id: string; download_url: string }> {
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  return requestJson(`/api/results/${encoded}/export/gp5/async`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ max_pages: maxPages, force }),
  });
}

export async function downloadGp5Blob(resultId: string): Promise<Blob> {
  const { api_base, api_token } = await ensureRuntimeConfig();
  const headers = new Headers();
  if (api_token) headers.set("X-ToneCraft-Token", api_token);
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  const dlRes = await fetch(`${api_base}/api/results/${encoded}/download/gp5`, { headers });
  if (!dlRes.ok) {
    const text = await dlRes.text();
    throw new Error(text || `下载 GP5 失败 (${dlRes.status})`);
  }
  return dlRes.blob();
}

export function fetchCachedAudioTab(
  resultId: string
): Promise<{ available: boolean; preview: AudioTabPreview | null }> {
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  return requestJson(`/api/results/${encoded}/audio-tab`);
}

export function generateAudioTabApi(
  resultId: string,
  force = false
): Promise<{ available: boolean; preview: AudioTabPreview }> {
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  return requestJson(`/api/results/${encoded}/audio-tab`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ force }),
  });
}

export async function downloadAudioTabGp5Blob(resultId: string): Promise<Blob> {
  const { api_base, api_token } = await ensureRuntimeConfig();
  const headers = new Headers();
  if (api_token) headers.set("X-ToneCraft-Token", api_token);
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  const dlRes = await fetch(`${api_base}/api/results/${encoded}/download/audio-tab/gp5`, { headers });
  if (!dlRes.ok) {
    const text = await dlRes.text();
    throw new Error(text || `下载音频扒谱 GP5 失败 (${dlRes.status})`);
  }
  return dlRes.blob();
}

export async function exportAndDownloadGp5(
  resultId: string,
  maxPages = 8
): Promise<{ blob: Blob; measures: number; notes: number; model: string }> {
  const { api_base, api_token } = await ensureRuntimeConfig();
  const encoded = resultId.split("/").map(encodeURIComponent).join("/");
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (api_token) headers["X-ToneCraft-Token"] = api_token;

  const metaRes = await fetch(`${api_base}/api/results/${encoded}/export/gp5`, {
    method: "POST",
    headers,
    body: JSON.stringify({ max_pages: maxPages, force: false }),
  });
  if (!metaRes.ok) {
    const txt = await metaRes.text();
    throw new Error(txt || `本地视觉模型识别失败 (${metaRes.status})`);
  }
  const meta = await metaRes.json();

  const dlHeaders: Record<string, string> = {};
  if (api_token) dlHeaders["X-ToneCraft-Token"] = api_token;
  const fileRes = await fetch(`${api_base}/api/results/${encoded}/download/gp5`, { headers: dlHeaders });
  if (!fileRes.ok) {
    throw new Error(`GP5 下载失败 (${fileRes.status})`);
  }
  return {
    blob: await fileRes.blob(),
    measures: Number(meta.measures_exported || 0),
    notes: Number(meta.notes_recognized || 0),
    model: String(meta.model_id || "Qwen2.5-VL-3B"),
  };
}
