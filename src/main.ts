import "./styles/main.css";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  renderClassDistributionChart,
  renderModelComparisonChart,
  renderVarSmoothingChart,
  renderRocCurvesChart,
  renderPcaScatterChart,
  renderLiveTimelineChart,
  renderSampleProbabilityChart,
  renderSampleLogLikelihoodChart,
  renderMobileNetFeatureChart,
  renderHsvCompositionChart,
  renderHistorySummaryChart,
  buildConfusionMatrixHtml,
  destroyEvalCharts,
  destroyChartsByPrefix,
  destroyChart,
  type TimelinePoint,
} from "./charts";
import type {
  ClassificationOutput,
  EvaluationReport,
  HistoryEntry,
  ModelStatusInfo,
} from "./types";

type NavPage = "inspect" | "history" | "evaluation" | "model";
type InputMode = "photo" | "video" | "camera";
type SampleChartTab = "nb" | "mobilenet" | "cm" | "timeline";
type EvalSubTab = "overview" | "matrix" | "curves";

const DISEASE_NOTES: Record<string, string> = {
  Bercak:
    "Bercak coklat (Brown Spot) disebabkan oleh jamur Bipolaris oryzae. Perhatikan drainase, pemupukan kalium seimbang, dan sanitasi gulma.",
  Blas:
    "Penyakit Blas disebabkan oleh Pyricularia oryzae dengan lesi berbentuk belah ketupat abu-abu kecoklatan. Hindari pemupukan nitrogen berlebih.",
  "Hawar Daun":
    "Hawar Daun Bakteri (Xanthomonas oryzae) ditandai mengeringnya tepi daun berwarna kuning jerami hingga kelabu.",
  "Hawar Pelepah":
    "Hawar Pelepah (Rhizoctonia solani) menyerang pelepah hingga helai daun bawah terutama pada kelembapan tinggi dan jarak tanam rapat.",
  Tungro:
    "Penyakit virus Tungro ditularkan wereng hijau, ditandai daun menguning jingga dari ujung dan pertumbuhan tanaman terhambat.",
  Sehat:
    "Daun padi terklasifikasi sehat tanpa gejala dominan penyakit. Pertahankan pemantauan berkala dan pemupukan berimbang.",
};

interface AppState {
  page: NavPage;
  inputMode: InputMode;
  sampleChartTab: SampleChartTab;
  evalSubTab: EvalSubTab;
  cmNormalized: boolean;
  oodEnabled: boolean;
  showHsvOverlay: boolean;
  showMathTable: boolean;
  modelStatus: ModelStatusInfo | null;
  report: EvaluationReport | null;
  history: HistoryEntry[];
  selectedHistoryId: string | null;
  historyFilterClass: string;
  historyShowOverlay: boolean;
  lastResult: ClassificationOutput | null;
  photoDataUrl: string | null;
  photoFilename: string | null;
  videoObjectUrl: string | null;
  videoFilename: string | null;
  cameraActive: boolean;
  streamingBusy: boolean;
  liveHistory: TimelinePoint[];
  streamStats: {
    totalFrames: number;
    riceFrames: number;
    rejectedFrames: number;
    classVotes: Record<string, number>;
    avgLatencyMs: number;
  };
  toastMessage: string | null;
  toastError: boolean;
}

const state: AppState = {
  page: "inspect",
  inputMode: "photo",
  sampleChartTab: "nb",
  evalSubTab: "overview",
  cmNormalized: true,
  oodEnabled: true,
  showHsvOverlay: false,
  showMathTable: true,
  modelStatus: null,
  report: null,
  history: [],
  selectedHistoryId: null,
  historyFilterClass: "Semua",
  historyShowOverlay: false,
  lastResult: null,
  photoDataUrl: null,
  photoFilename: null,
  videoObjectUrl: null,
  videoFilename: null,
  cameraActive: false,
  streamingBusy: false,
  liveHistory: [],
  streamStats: {
    totalFrames: 0,
    riceFrames: 0,
    rejectedFrames: 0,
    classVotes: {},
    avgLatencyMs: 0,
  },
  toastMessage: null,
  toastError: false,
};

let mediaStream: MediaStream | null = null;
let streamTimer: number | null = null;
let toastTimer: number | null = null;

// Reusable offscreen 224x224 canvas for ultra-fast frame extraction (Video & Camera)
const grabCanvas = document.createElement("canvas");
grabCanvas.width = 224;
grabCanvas.height = 224;
const grabCtx = grabCanvas.getContext("2d", { willReadFrequently: true });

// Reusable thumbnail canvas (max 420px JPEG) for compact persistent history storage
const thumbCanvas = document.createElement("canvas");
const thumbCtx = thumbCanvas.getContext("2d");

function formatNowLabel(): string {
  const now = new Date();
  return now.toLocaleString("id-ID", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function makeThumbnailFromImage(dataUrl: string): Promise<string> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const maxSide = 420;
      const scale = Math.min(1, maxSide / Math.max(img.width, img.height, 1));
      const w = Math.max(1, Math.round(img.width * scale));
      const h = Math.max(1, Math.round(img.height * scale));
      thumbCanvas.width = w;
      thumbCanvas.height = h;
      thumbCtx?.drawImage(img, 0, 0, w, h);
      resolve(thumbCanvas.toDataURL("image/jpeg", 0.82));
    };
    img.onerror = () => resolve(dataUrl);
    img.src = dataUrl;
  });
}

function makeThumbnailFromVideo(videoEl: HTMLVideoElement): string {
  const maxSide = 420;
  const vw = videoEl.videoWidth || 224;
  const vh = videoEl.videoHeight || 224;
  const scale = Math.min(1, maxSide / Math.max(vw, vh, 1));
  const w = Math.max(1, Math.round(vw * scale));
  const h = Math.max(1, Math.round(vh * scale));
  thumbCanvas.width = w;
  thumbCanvas.height = h;
  thumbCtx?.drawImage(videoEl, 0, 0, w, h);
  return thumbCanvas.toDataURL("image/jpeg", 0.84);
}

function showToast(msg: string, isError = false): void {
  state.toastMessage = msg;
  state.toastError = isError;
  renderToast();
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    state.toastMessage = null;
    renderToast();
  }, 4000);
}

function renderToast(): void {
  const existing = document.getElementById("oryza-toast");
  if (!state.toastMessage) {
    existing?.remove();
    return;
  }
  const el = existing ?? document.createElement("div");
  el.id = "oryza-toast";
  el.className = `toast${state.toastError ? " error" : ""}`;
  el.textContent = state.toastMessage;
  if (!existing) document.body.appendChild(el);
}

function resetInspectionSession(): void {
  stopMediaLoops();
  resetStreamStats();
  destroyChart("live_timeline");
  destroyChartsByPrefix("sample_");

  if (state.videoObjectUrl) {
    URL.revokeObjectURL(state.videoObjectUrl);
  }
  state.photoDataUrl = null;
  state.photoFilename = null;
  state.videoObjectUrl = null;
  state.videoFilename = null;
  state.lastResult = null;
  state.showHsvOverlay = false;

  renderInspectPage();
  showToast("Sesi inspeksi telah direset.");
}

function resetStreamStats(): void {
  state.liveHistory = [];
  state.streamStats = {
    totalFrames: 0,
    riceFrames: 0,
    rejectedFrames: 0,
    classVotes: {},
    avgLatencyMs: 0,
  };
}

function stopMediaLoops(): void {
  if (streamTimer !== null) {
    window.clearInterval(streamTimer);
    streamTimer = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  state.cameraActive = false;
  state.streamingBusy = false;
}

function updateRailHistoryBadge(): void {
  const badge = document.getElementById("rail-history-count");
  if (badge) {
    badge.textContent = String(state.history.length);
  }
}

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

async function initBackend(): Promise<void> {
  if (!isTauriRuntime()) {
    showToast(
      "Anda membuka di browser biasa. Jalankan 'pnpm tauri dev' (atau klik jalankan_desktop.bat) lalu pakai jendela desktop OryzaLab.",
      true
    );
    renderApp();
    return;
  }
  try {
    state.modelStatus = await invoke<ModelStatusInfo>("get_model_status");
    state.report = await invoke<EvaluationReport | null>("get_evaluation_report");
    state.history = await invoke<HistoryEntry[]>("list_history_entries");
    if (state.history.length > 0 && !state.selectedHistoryId) {
      state.selectedHistoryId = state.history[0].id;
    }
  } catch (err) {
    showToast(`Gagal membaca status backend: ${String(err)}`, true);
  }
  renderApp();
}

async function persistHistoryEntry(
  sourceMode: string,
  sourceName: string,
  thumbnailDataUrl: string,
  result: ClassificationOutput,
  notify = false
): Promise<void> {
  try {
    const saved = await invoke<HistoryEntry>("save_history_entry", {
      sourceMode,
      sourceName,
      timestampLabel: formatNowLabel(),
      thumbnailDataUrl,
      result,
    });
    state.history = [saved, ...state.history.filter((h) => h.id !== saved.id)].slice(0, 120);
    state.selectedHistoryId = saved.id;
    updateRailHistoryBadge();
    if (notify) {
      showToast(`Tersimpan ke historis (${result.predicted_class}).`);
    }
  } catch (err) {
    console.error("Gagal menyimpan historis:", err);
  }
}

async function handleImportBundle(): Promise<void> {
  try {
    const selected = await open({
      multiple: false,
      title: "Pilih rust_desktop_bundle.zip dari Google Colab",
      filters: [{ name: "Arsip Model ZIP", extensions: ["zip"] }],
    });
    if (!selected || typeof selected !== "string") return;

    showToast("Memuat ulang model ONNX & parameter Naive Bayes...");
    state.modelStatus = await invoke<ModelStatusInfo>("import_bundle_zip", {
      zipPath: selected,
    });
    state.report = await invoke<EvaluationReport | null>("get_evaluation_report");
    state.lastResult = null;
    showToast("Bundle model berhasil dimuat.");
    renderApp();
  } catch (err) {
    showToast(`Import bundle gagal: ${String(err)}`, true);
  }
}

async function runPhotoClassification(
  dataUrl: string,
  filename: string,
  saveToHistory = true
): Promise<void> {
  state.photoDataUrl = dataUrl;
  state.photoFilename = filename;
  renderStageAndDossier();

  if (!isTauriRuntime()) {
    showToast(
      "Backend Rust tidak aktif di browser biasa. Buka jendela aplikasi desktop melalui 'pnpm tauri dev' atau jalankan_desktop.bat.",
      true
    );
    return;
  }

  try {
    const result = await invoke<ClassificationOutput>("classify_image_base64", {
      imageBase64: dataUrl,
      includeOverlay: true,
      oodEnabled: state.oodEnabled,
    });
    state.lastResult = result;
    renderStageAndDossier();

    if (saveToHistory) {
      const thumb = await makeThumbnailFromImage(dataUrl);
      await persistHistoryEntry("Foto", filename, thumb, result, false);
    }
  } catch (err) {
    showToast(`Klasifikasi gagal: ${String(err)}`, true);
  }
}

async function reclassifyCurrentPhoto(): Promise<void> {
  if (state.inputMode === "photo" && state.photoDataUrl && state.photoFilename) {
    await runPhotoClassification(state.photoDataUrl, state.photoFilename, false);
  }
}

async function captureCurrentStreamSnapshot(): Promise<void> {
  const videoId = state.inputMode === "camera" ? "camera-video" : "uploaded-video";
  const videoEl = document.getElementById(videoId) as HTMLVideoElement | null;
  if (!videoEl || videoEl.readyState < 2) {
    showToast("Belum ada frame aktif untuk disimpan.", true);
    return;
  }

  try {
    const thumb = makeThumbnailFromVideo(videoEl);
    // Re-classify with overlay enabled so the saved snapshot also preserves HSV overlay!
    const res = await invoke<ClassificationOutput>("classify_image_base64", {
      imageBase64: thumb,
      includeOverlay: true,
      oodEnabled: state.oodEnabled,
    });
    state.lastResult = res;
    const modeLabel = state.inputMode === "camera" ? "Kamera" : "Video";
    const nameLabel =
      state.inputMode === "camera"
        ? "Snapshot Kamera"
        : `${state.videoFilename ?? "Video"} @ ${videoEl.currentTime.toFixed(1)}s`;
    await persistHistoryEntry(modeLabel, nameLabel, thumb, res, true);
    updateLiveDossierOnly();
  } catch (err) {
    showToast(`Gagal menyimpan snapshot: ${String(err)}`, true);
  }
}

async function processVideoElementFrame(
  videoEl: HTMLVideoElement,
  labelPrefix: string
): Promise<void> {
  if (state.streamingBusy || !grabCtx) return;
  if (videoEl.readyState < 2 || videoEl.videoWidth === 0 || videoEl.videoHeight === 0) return;

  state.streamingBusy = true;
  try {
    grabCtx.drawImage(videoEl, 0, 0, 224, 224);
    const imgData = grabCtx.getImageData(0, 0, 224, 224);
    const rgbaBytes = Array.from(imgData.data);

    const res = await invoke<ClassificationOutput>("classify_rgba_frame", {
      width: 224,
      height: 224,
      rgbaBytes,
      includeOverlay: state.showHsvOverlay,
      oodEnabled: state.oodEnabled,
    });

    state.lastResult = res;

    const st = state.streamStats;
    st.totalFrames += 1;
    st.avgLatencyMs =
      st.totalFrames === 1
        ? res.timing_ms.total_ms
        : st.avgLatencyMs * 0.8 + res.timing_ms.total_ms * 0.2;

    if (res.is_rice_leaf) {
      st.riceFrames += 1;
      st.classVotes[res.predicted_class] = (st.classVotes[res.predicted_class] ?? 0) + 1;
    } else {
      st.rejectedFrames += 1;
    }

    const probsMap: Record<string, number> = {};
    for (const c of res.class_calculations) {
      probsMap[c.class_name] = c.probability_pct;
    }

    const timeLabel =
      labelPrefix === "video" ? `${videoEl.currentTime.toFixed(1)}s` : `#${st.totalFrames}`;
    state.liveHistory.push({ label: timeLabel, probs: probsMap, isRice: res.is_rice_leaf });
    if (state.liveHistory.length > 40) {
      state.liveHistory.shift();
    }

    updateLiveDossierOnly();
  } catch (err) {
    console.error("Frame inference error:", err);
  } finally {
    state.streamingBusy = false;
  }
}

async function startCamera(): Promise<void> {
  stopMediaLoops();
  resetStreamStats();
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "environment" },
      audio: false,
    });
    state.cameraActive = true;
    renderStageAndDossier();

    const videoEl = document.getElementById("camera-video") as HTMLVideoElement | null;
    if (videoEl) {
      videoEl.srcObject = mediaStream;
      await videoEl.play();
      streamTimer = window.setInterval(() => {
        if (state.cameraActive && videoEl) {
          void processVideoElementFrame(videoEl, "camera");
        }
      }, 200);
    }
  } catch (err) {
    state.cameraActive = false;
    showToast(`Tidak dapat mengakses kamera: ${String(err)}`, true);
    renderStageAndDossier();
  }
}

function attachVideoLoop(): void {
  const videoEl = document.getElementById("uploaded-video") as HTMLVideoElement | null;
  if (!videoEl) return;

  videoEl.onplay = () => {
    if (streamTimer !== null) window.clearInterval(streamTimer);
    streamTimer = window.setInterval(() => {
      if (!videoEl.paused && !videoEl.ended) {
        void processVideoElementFrame(videoEl, "video");
      }
    }, 240);
  };
  videoEl.onpause = () => {
    if (streamTimer !== null) {
      window.clearInterval(streamTimer);
      streamTimer = null;
    }
  };
  videoEl.onended = () => {
    if (streamTimer !== null) {
      window.clearInterval(streamTimer);
      streamTimer = null;
    }
  };
  videoEl.onseeked = () => {
    void processVideoElementFrame(videoEl, "video");
  };
}

/* ============================================================================
 * APP SHELL RENDERING
 * ============================================================================ */

function renderApp(): void {
  destroyEvalCharts();
  destroyChartsByPrefix("sample_");
  destroyChartsByPrefix("hist_");
  destroyChart("history_summary");

  const root = document.getElementById("app");
  if (!root) return;

  const status = state.modelStatus;
  const loaded = status?.loaded ?? false;

  root.innerHTML = `
    <div class="app-shell">
      <aside class="rail">
        <div>
          <div class="rail-brand">
            <div class="rail-logo" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="20" height="20" fill="none">
                <path d="M5 19C6.5 11.5 11.5 6.5 19 5C17.5 12.5 12.5 17.5 5 19Z" fill="#2ea06a" stroke="#b9e9d0" stroke-width="1.3"/>
                <path d="M5.5 18.5L18 6" stroke="#eaf7ef" stroke-width="1.2" stroke-linecap="round"/>
                <circle cx="8" cy="7.5" r="2.2" fill="#d49b2a"/>
              </svg>
            </div>
            <div>
              <div class="rail-brand-title">OryzaLab</div>
              <div class="rail-brand-sub">Diagnostik Daun Padi</div>
            </div>
          </div>

          <nav class="rail-nav" aria-label="Navigasi utama">
            <button class="rail-btn ${state.page === "inspect" ? "active" : ""}" data-nav="inspect">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="12" cy="12" r="3"/><path d="M3 9h4M17 9h4"/></svg>
              <span>Inspeksi langsung</span>
            </button>
            <button class="rail-btn ${state.page === "history" ? "active" : ""}" data-nav="history">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15.5 14"/></svg>
              <span>Historis analisis</span>
              <span class="rail-badge" id="rail-history-count">${state.history.length}</span>
            </button>
            <button class="rail-btn ${state.page === "evaluation" ? "active" : ""}" data-nav="evaluation">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3v18h18"/><path d="M7 16l4-5 4 3 5-7"/></svg>
              <span>Evaluasi dan grafik</span>
            </button>
            <button class="rail-btn ${state.page === "model" ? "active" : ""}" data-nav="model">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
              <span>Arsitektur dan model</span>
            </button>
          </nav>
        </div>

        <div class="rail-footer">
          <div class="rail-status-box">
            <div class="rail-status-row">
              <span class="status-dot ${loaded ? "" : "offline"}"></span>
              <span>${loaded ? "Model aktif (Offline)" : "Model belum dimuat"}</span>
            </div>
            <div class="rail-status-meta">
              ${
                loaded && status
                  ? `${escapeHtml(status.model_name)}<br/>${status.classes.length} kelas • OOD ${status.has_ood_detector ? "Aktif" : "Nonaktif"}`
                  : "Klik tombol di bawah untuk mengimpor rust_desktop_bundle.zip"
              }
            </div>
          </div>
          <button class="btn-rail-action" id="btn-import-bundle-rail">
            Muat bundle ZIP
          </button>
        </div>
      </aside>

      <main class="workspace">
        <header class="topbar" id="topbar"></header>
        <div id="sub-tabs-slot"></div>
        <section class="workspace-body" id="workspace-body"></section>
      </main>
    </div>
  `;

  root.querySelectorAll<HTMLButtonElement>("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.nav as NavPage;
      if (target !== state.page) {
        stopMediaLoops();
        destroyChart("live_timeline");
        state.page = target;
        renderApp();
      }
    });
  });

  document
    .getElementById("btn-import-bundle-rail")
    ?.addEventListener("click", () => void handleImportBundle());

  if (state.page === "inspect") {
    renderInspectPage();
  } else if (state.page === "history") {
    renderHistoryPage();
  } else if (state.page === "evaluation") {
    renderEvaluationPage();
  } else {
    renderModelPage();
  }
}

/* ============================================================================
 * PAGE 1: INSPEKSI LANGSUNG (FOTO / VIDEO / KAMERA + GRAFIK ANALISIS PER UPLOAD)
 * ============================================================================ */

function renderInspectPage(): void {
  const topbar = document.getElementById("topbar");
  const subTabsSlot = document.getElementById("sub-tabs-slot");
  const body = document.getElementById("workspace-body");
  if (!topbar || !subTabsSlot || !body) return;

  const hasSessionData = Boolean(
    state.photoDataUrl || state.videoObjectUrl || state.cameraActive || state.lastResult
  );

  topbar.innerHTML = `
    <div class="topbar-title-group">
      <h1 class="topbar-title">Inspeksi penyakit daun padi</h1>
      <p class="topbar-subtitle">MobileNetV2 ONNX, Gaussian Naive Bayes, dan grafik analisis per spesimen</p>
    </div>
    <div class="topbar-actions">
      <button class="btn" id="btn-reset-session" ${hasSessionData ? "" : "disabled"} title="Hapus gambar, video, dan hasil analisis pada sesi saat ini">
        <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>
        Reset sesi
      </button>
    </div>
  `;

  subTabsSlot.innerHTML = `
    <div class="sub-tabs-bar">
      <div class="tab-strip" role="tablist" aria-label="Mode input inspeksi">
        <button class="tab-btn ${state.inputMode === "photo" ? "active" : ""}" data-mode="photo">
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>
          Foto
        </button>
        <button class="tab-btn ${state.inputMode === "video" ? "active" : ""}" data-mode="video">
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
          Video
        </button>
        <button class="tab-btn ${state.inputMode === "camera" ? "active" : ""}" data-mode="camera">
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>
          Kamera real-time
        </button>
      </div>
      <div class="tab-bar-right">
        <label class="toggle-chip ${state.oodEnabled ? "active" : ""}" title="Tolak objek non-daun padi secara otomatis">
          <input type="checkbox" id="chk-ood" ${state.oodEnabled ? "checked" : ""} />
          Filter daun padi (OOD)
        </label>
        <label class="toggle-chip ${state.showHsvOverlay ? "active" : ""}" title="Tampilkan masker area bercak/lesi HSV warna merah">
          <input type="checkbox" id="chk-overlay" ${state.showHsvOverlay ? "checked" : ""} />
          Overlay bercak HSV
        </label>
      </div>
    </div>
  `;

  body.innerHTML = `
    <div class="inspect-grid">
      <div class="left-stack" id="inspect-stage-col"></div>
      <div class="right-stack" id="inspect-dossier-col"></div>
    </div>
  `;

  document
    .getElementById("btn-reset-session")
    ?.addEventListener("click", () => resetInspectionSession());

  subTabsSlot.querySelectorAll<HTMLButtonElement>("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = btn.dataset.mode as InputMode;
      if (m !== state.inputMode) {
        stopMediaLoops();
        resetStreamStats();
        destroyChart("live_timeline");
        destroyChartsByPrefix("sample_");
        state.inputMode = m;
        if (m === "photo" && state.sampleChartTab === "timeline") {
          state.sampleChartTab = "nb";
        }
        state.lastResult = null;
        renderInspectPage();
      }
    });
  });

  document.getElementById("chk-ood")?.addEventListener("change", (e) => {
    state.oodEnabled = (e.target as HTMLInputElement).checked;
    const chip = (e.target as HTMLInputElement).closest(".toggle-chip");
    chip?.classList.toggle("active", state.oodEnabled);
    void reclassifyCurrentPhoto();
  });

  document.getElementById("chk-overlay")?.addEventListener("change", (e) => {
    state.showHsvOverlay = (e.target as HTMLInputElement).checked;
    const chip = (e.target as HTMLInputElement).closest(".toggle-chip");
    chip?.classList.toggle("active", state.showHsvOverlay);
    renderStageAndDossier();
  });

  renderStageAndDossier();
}

function syncResetButtonState(): void {
  const btn = document.getElementById("btn-reset-session") as HTMLButtonElement | null;
  if (!btn) return;
  const hasSessionData = Boolean(
    state.photoDataUrl || state.videoObjectUrl || state.cameraActive || state.lastResult
  );
  btn.disabled = !hasSessionData;
}

function buildSampleAnalysisPanelShell(): string {
  const isStream = state.inputMode === "video" || state.inputMode === "camera";
  return `
    <div class="panel" id="sample-analysis-panel">
      <div class="panel-header" style="margin-bottom:8px;">
        <div>
          <h2 class="panel-title">Grafik analisis MobileNetV2 dan Naive Bayes</h2>
          <p class="panel-desc">Probabilitas, log-likelihood, spektrum fitur MobileNetV2, dan konteks Confusion Matrix</p>
        </div>
      </div>
      <div class="tab-strip panel-tabs" role="tablist">
        <button class="tab-btn ${state.sampleChartTab === "nb" ? "active" : ""}" data-sample-tab="nb">Naive Bayes</button>
        <button class="tab-btn ${state.sampleChartTab === "mobilenet" ? "active" : ""}" data-sample-tab="mobilenet">MobileNetV2 &amp; HSV</button>
        <button class="tab-btn ${state.sampleChartTab === "cm" ? "active" : ""}" data-sample-tab="cm">Confusion Matrix</button>
        ${
          isStream
            ? `<button class="tab-btn ${state.sampleChartTab === "timeline" ? "active" : ""}" data-sample-tab="timeline">Timeline Live</button>`
            : ""
        }
      </div>
      <div id="sample-analysis-body"></div>
    </div>
  `;
}

function renderSampleAnalysisCharts(): void {
  const container = document.getElementById("sample-analysis-body");
  if (!container) return;

  const res = state.lastResult;
  const rep = state.report;

  if (state.sampleChartTab === "timeline") {
    destroyChartsByPrefix("sample_");
    container.innerHTML = `
      <div class="sub-chart-card">
        <h3 class="sub-chart-title">Grafik pergerakan probabilitas 40 frame terakhir</h3>
        <div class="chart-canvas-box mini">
          <canvas id="live-timeline-canvas"></canvas>
        </div>
      </div>
    `;
    const canvas = document.getElementById("live-timeline-canvas") as HTMLCanvasElement | null;
    if (canvas && state.modelStatus?.classes.length && state.liveHistory.length > 0) {
      renderLiveTimelineChart(canvas, state.modelStatus.classes, state.liveHistory);
    }
    return;
  }

  destroyChart("live_timeline");

  if (!res) {
    destroyChartsByPrefix("sample_");
    container.innerHTML = `
      <div class="empty-state" style="padding:24px 12px;">
        Unggah foto, putar video, atau aktifkan kamera untuk menampilkan grafik analisis Naive Bayes, spektrum fitur MobileNetV2, dan konteks Confusion Matrix di sini.
      </div>
    `;
    return;
  }

  if (state.sampleChartTab === "nb") {
    destroyChartsByPrefix("sample_");
    container.innerHTML = `
      <div class="sample-chart-grid">
        <div class="sub-chart-card">
          <h3 class="sub-chart-title">Distribusi probabilitas Naive Bayes (%)</h3>
          <div class="chart-canvas-box mini"><canvas id="sample-prob-canvas"></canvas></div>
        </div>
        <div class="sub-chart-card">
          <h3 class="sub-chart-title">Skor Log-Likelihood vs Joint Log-Posterior</h3>
          <div class="chart-canvas-box mini"><canvas id="sample-ll-canvas"></canvas></div>
        </div>
      </div>
    `;
    renderSampleProbabilityChart(
      "sample_prob",
      document.getElementById("sample-prob-canvas") as HTMLCanvasElement,
      res
    );
    renderSampleLogLikelihoodChart(
      "sample_ll",
      document.getElementById("sample-ll-canvas") as HTMLCanvasElement,
      res
    );
  } else if (state.sampleChartTab === "mobilenet") {
    destroyChartsByPrefix("sample_");
    const topChips = (res.feature_summary.top_channels ?? [])
      .map(
        (ch) => `<span class="channel-chip">Ch #${ch.channel_idx}: ${ch.value.toFixed(2)}</span>`
      )
      .join("");

    container.innerHTML = `
      <div class="sample-chart-grid">
        <div class="sub-chart-card">
          <h3 class="sub-chart-title">Spektrum aktivasi 1.280 fitur MobileNetV2 (16 grup)</h3>
          <div class="chart-canvas-box mini"><canvas id="sample-mn-canvas"></canvas></div>
          <div class="top-channels-strip" title="8 kanal MobileNetV2 dengan aktivasi tertinggi">
            ${topChips}
          </div>
        </div>
        <div class="sub-chart-card">
          <h3 class="sub-chart-title">Komposisi area piksel daun (HSV Citra Digital)</h3>
          <div class="chart-canvas-box mini"><canvas id="sample-hsv-canvas"></canvas></div>
          <div style="margin-top:8px;font-size:11.5px;color:var(--ink-secondary);">
            Fitur aktif: <strong>${res.feature_summary.active_nonzero}/${res.feature_summary.raw_dim}</strong> • L2 Norm: <strong>${res.feature_summary.l2_norm.toFixed(2)}</strong> • Reduksi PCA: <strong>${res.feature_summary.transformed_dim}</strong>
          </div>
        </div>
      </div>
    `;
    renderMobileNetFeatureChart(
      "sample_mn",
      document.getElementById("sample-mn-canvas") as HTMLCanvasElement,
      res
    );
    renderHsvCompositionChart(
      "sample_hsv",
      document.getElementById("sample-hsv-canvas") as HTMLCanvasElement,
      res
    );
  } else {
    destroyChartsByPrefix("sample_");
    if (!rep) {
      container.innerHTML = `<div class="empty-state">Data <code>evaluation_report.json</code> tidak tersedia.</div>`;
      return;
    }
    const hlClass = res.is_rice_leaf ? res.predicted_class : null;
    const clsMetric = hlClass
      ? rep.final_test_evaluation.per_class_metrics.find((m) => m.class_name === hlClass)
      : null;

    container.innerHTML = `
      ${
        clsMetric
          ? `
        <div class="severity-grid" style="grid-template-columns:repeat(4,1fr);margin-bottom:12px;">
          <div class="metric-tile">
            <div class="metric-label">Precision (${escapeHtml(clsMetric.class_name)})</div>
            <div class="metric-val">${(clsMetric.precision * 100).toFixed(1)}%</div>
          </div>
          <div class="metric-tile">
            <div class="metric-label">Recall (${escapeHtml(clsMetric.class_name)})</div>
            <div class="metric-val">${(clsMetric.recall * 100).toFixed(1)}%</div>
          </div>
          <div class="metric-tile">
            <div class="metric-label">F1-Score</div>
            <div class="metric-val">${(clsMetric.f1_score * 100).toFixed(1)}%</div>
          </div>
          <div class="metric-tile">
            <div class="metric-label">ROC-AUC Kelas</div>
            <div class="metric-val">${clsMetric.roc_auc.toFixed(4)}</div>
          </div>
        </div>
      `
          : ""
      }
      <div class="data-table-wrap">
        ${buildConfusionMatrixHtml(rep, true, hlClass)}
      </div>
      <p style="margin:8px 0 0;font-size:11.5px;color:var(--ink-muted);">
        Confusion Matrix hasil evaluasi Test Set (${rep.dataset_summary.split_counts.test.toLocaleString("id-ID")} citra) dengan sorotan pada kelas prediksi aktif${hlClass ? ` (<strong>${escapeHtml(hlClass)}</strong>)` : ""}.
      </p>
    `;
  }
}

function bindSampleChartTabs(): void {
  document.querySelectorAll<HTMLButtonElement>("[data-sample-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.sampleChartTab = btn.dataset.sampleTab as SampleChartTab;
      document
        .querySelectorAll<HTMLButtonElement>("[data-sample-tab]")
        .forEach((b) => b.classList.toggle("active", b === btn));
      renderSampleAnalysisCharts();
    });
  });
}

function renderStageAndDossier(): void {
  const stageCol = document.getElementById("inspect-stage-col");
  if (!stageCol) return;

  if (state.inputMode === "photo") {
    const res = state.lastResult;
    const displaySrc =
      state.showHsvOverlay && res?.severity.overlay_png_base64
        ? res.severity.overlay_png_base64
        : state.photoDataUrl;

    const pillHtml = res ? buildStageStatusPill(res, false) : "";

    stageCol.innerHTML = `
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Spesimen foto daun</h2>
            <p class="panel-desc">${state.photoFilename ? `${escapeHtml(state.photoFilename)} • Otomatis tersimpan ke historis` : "Unggah berkas JPG, PNG, WebP, atau BMP"}</p>
          </div>
          <div style="display:flex;gap:8px;">
            <input type="file" id="file-photo-input" accept="image/*" class="hidden" />
            <button class="btn btn-primary" id="btn-choose-photo">Pilih foto</button>
          </div>
        </div>
        ${
          displaySrc
            ? `
          <div class="stage-frame">
            <img class="stage-media" src="${displaySrc}" alt="Spesimen daun padi" />
            ${pillHtml}
            ${res ? `<div class="stage-fps-pill">${res.timing_ms.total_ms.toFixed(1)} ms</div>` : ""}
          </div>
        `
            : `
          <div class="stage-dropzone" id="photo-dropzone">
            <div class="stage-dropzone-icon">
              <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            </div>
            <h3>Tarik foto daun padi ke sini atau klik untuk memilih</h3>
            <p>Sistem memeriksa objek daun padi, menampilkan grafik Naive Bayes &amp; MobileNetV2, konteks Confusion Matrix, dan otomatis menyimpan ke historis.</p>
          </div>
        `
        }
      </div>
      ${buildSampleAnalysisPanelShell()}
    `;

    const fileInput = document.getElementById("file-photo-input") as HTMLInputElement | null;
    const triggerChoose = () => fileInput?.click();
    document.getElementById("btn-choose-photo")?.addEventListener("click", triggerChoose);

    const dropzone = document.getElementById("photo-dropzone");
    if (dropzone) {
      dropzone.addEventListener("click", triggerChoose);
      dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
        const file = e.dataTransfer?.files?.[0];
        if (file) readPhotoFile(file);
      });
    }

    fileInput?.addEventListener("change", () => {
      const file = fileInput.files?.[0];
      if (file) readPhotoFile(file);
    });
  } else if (state.inputMode === "video") {
    stageCol.innerHTML = `
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Analisis video real-time</h2>
            <p class="panel-desc">${state.videoFilename ? escapeHtml(state.videoFilename) : "Putar video MP4 atau WebM untuk klasifikasi setiap frame secara langsung"}</p>
          </div>
          <div style="display:flex;gap:8px;">
            <input type="file" id="file-video-input" accept="video/*" class="hidden" />
            ${
              state.videoObjectUrl
                ? `<button class="btn" id="btn-save-snapshot">Simpan snapshot ke historis</button>`
                : ""
            }
            <button class="btn btn-primary" id="btn-choose-video">Pilih video</button>
          </div>
        </div>
        ${
          state.videoObjectUrl
            ? `
          <div class="stage-frame">
            <video id="uploaded-video" class="stage-media" src="${state.videoObjectUrl}" controls playsinline></video>
            <div id="live-stage-pill-slot"></div>
            <div id="live-fps-slot"></div>
          </div>
          <div class="video-summary-strip" id="stream-summary-strip"></div>
        `
            : `
          <div class="stage-dropzone" id="video-dropzone">
            <div class="stage-dropzone-icon">
              <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
            </div>
            <h3>Pilih berkas video tanaman padi</h3>
            <p>Saat video diputar, setiap frame dianalisis langsung oleh MobileNetV2 + Naive Bayes lengkap dengan grafik analisis &amp; tombol simpan snapshot ke historis.</p>
          </div>
        `
        }
      </div>
      ${buildSampleAnalysisPanelShell()}
    `;

    const videoInput = document.getElementById("file-video-input") as HTMLInputElement | null;
    document.getElementById("btn-choose-video")?.addEventListener("click", () => videoInput?.click());
    document.getElementById("video-dropzone")?.addEventListener("click", () => videoInput?.click());
    document
      .getElementById("btn-save-snapshot")
      ?.addEventListener("click", () => void captureCurrentStreamSnapshot());
    videoInput?.addEventListener("change", () => {
      const file = videoInput.files?.[0];
      if (!file) return;
      stopMediaLoops();
      resetStreamStats();
      if (state.videoObjectUrl) URL.revokeObjectURL(state.videoObjectUrl);
      state.videoObjectUrl = URL.createObjectURL(file);
      state.videoFilename = file.name;
      state.lastResult = null;
      renderStageAndDossier();
    });

    if (state.videoObjectUrl) {
      attachVideoLoop();
    }
  } else {
    stageCol.innerHTML = `
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Kamera real-time</h2>
            <p class="panel-desc">Arahkan kamera ke daun padi; klik Simpan snapshot kapan saja untuk mencatat ke historis</p>
          </div>
          <div style="display:flex;gap:8px;">
            ${
              state.cameraActive
                ? `<button class="btn" id="btn-save-snapshot">Simpan snapshot ke historis</button>
                   <button class="btn btn-danger" id="btn-stop-camera">Hentikan kamera</button>`
                : `<button class="btn btn-primary" id="btn-start-camera">Aktifkan kamera</button>`
            }
          </div>
        </div>
        <div class="stage-frame">
          <video id="camera-video" class="stage-media ${state.cameraActive ? "" : "hidden"}" autoplay muted playsinline></video>
          ${
            state.cameraActive
              ? `<div id="live-stage-pill-slot"></div><div id="live-fps-slot"></div>`
              : `<div style="color:#9db2a5;text-align:center;padding:30px;">Kamera belum aktif. Klik <strong>Aktifkan kamera</strong> untuk memulai deteksi langsung.</div>`
          }
        </div>
        <div class="video-summary-strip" id="stream-summary-strip"></div>
      </div>
      ${buildSampleAnalysisPanelShell()}
    `;

    document.getElementById("btn-start-camera")?.addEventListener("click", () => void startCamera());
    document.getElementById("btn-stop-camera")?.addEventListener("click", () => {
      stopMediaLoops();
      renderStageAndDossier();
    });
    document
      .getElementById("btn-save-snapshot")
      ?.addEventListener("click", () => void captureCurrentStreamSnapshot());
  }

  bindSampleChartTabs();
  syncResetButtonState();
  updateLiveDossierOnly();
}

function readPhotoFile(file: File): void {
  const reader = new FileReader();
  reader.onload = () => {
    if (typeof reader.result === "string") {
      void runPhotoClassification(reader.result, file.name, true);
    }
  };
  reader.readAsDataURL(file);
}

function buildStageStatusPill(res: ClassificationOutput, isLive: boolean): string {
  const dot = isLive ? `<span class="live-pulse"></span>` : "";
  if (!res.is_rice_leaf) {
    return `<div class="stage-overlay-pill rejected">${dot}<span>Bukan Daun Padi (Ditolak)</span></div>`;
  }
  const cls = res.is_healthy ? "valid-healthy" : "valid-disease";
  return `<div class="stage-overlay-pill ${cls}">${dot}<span>${escapeHtml(res.predicted_class)} — ${res.top_probability_pct.toFixed(1)}%</span></div>`;
}

function buildDossierHtml(
  res: ClassificationOutput,
  showMathTable: boolean,
  showMiniOverlay: boolean,
  toggleBtnId: string
): string {
  const verdictClass = !res.is_rice_leaf ? "rejected" : res.is_healthy ? "healthy" : "disease";
  const noteText = !res.is_rice_leaf
    ? "Objek pada frame tidak memenuhi kriteria fitur daun padi. Arahkan fokus pada helai daun padi."
    : DISEASE_NOTES[res.predicted_class] ?? "";

  const probBarsHtml = res.class_calculations
    .map((c, idx) => {
      const isTop = idx === 0 && res.is_rice_leaf;
      const barTone = c.class_name.toLowerCase() === "sehat" ? "healthy-bar" : "disease-bar";
      return `
        <div class="prob-item ${isTop ? `top ${barTone}` : ""}">
          <div class="prob-name" title="${escapeHtml(c.class_name)}">${escapeHtml(c.class_name)}</div>
          <div class="prob-track">
            <div class="prob-fill" style="width:${Math.max(0, Math.min(100, c.probability_pct)).toFixed(2)}%"></div>
          </div>
          <div class="prob-value">${c.probability_pct.toFixed(1)}%</div>
        </div>
      `;
    })
    .join("");

  const sevLevelLower = res.severity.level.toLowerCase();
  const sevDisplayLabel = !res.is_rice_leaf
    ? "Tidak berlaku"
    : res.is_healthy
      ? "Sehat"
      : res.severity.level;
  const sevBadgeClass = !res.is_rice_leaf || res.is_healthy ? "ringan" : sevLevelLower;

  const ood = res.ood;
  const cosPass = ood.max_cosine_sim >= ood.min_cosine_threshold;
  const llPass = ood.max_log_likelihood >= ood.min_log_likelihood_threshold;
  const mahaPass = ood.min_mahalanobis_rms <= ood.max_mahalanobis_threshold;
  const leafPass = ood.leaf_pixel_ratio >= ood.min_leaf_ratio_threshold;

  const mathRowsHtml = res.class_calculations
    .map(
      (c, idx) => `
      <tr class="${idx === 0 && res.is_rice_leaf ? "highlight-row" : ""}">
        <td>${escapeHtml(c.class_name)}</td>
        <td class="num">${c.prior.toFixed(4)}</td>
        <td class="num">${c.log_prior.toFixed(3)}</td>
        <td class="num">${c.log_likelihood.toFixed(2)}</td>
        <td class="num">${c.joint_log_posterior.toFixed(2)}</td>
        <td class="num">${c.probability_pct.toFixed(2)}%</td>
      </tr>
    `
    )
    .join("");

  return `
    <div class="panel">
      <div class="verdict-banner ${verdictClass}">
        <div class="verdict-top">
          <div class="verdict-class">${escapeHtml(res.predicted_class)}</div>
          <div class="verdict-pct">${res.is_rice_leaf ? `${res.top_probability_pct.toFixed(1)}%` : "Ditolak"}</div>
        </div>
        <p class="verdict-note">${escapeHtml(noteText)}</p>
        ${
          !res.is_rice_leaf && ood.reject_reasons.length > 0
            ? `<ul class="reject-list">${ood.reject_reasons.map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>`
            : ""
        }
      </div>

      <div style="margin-top:16px;">
        <div class="panel-header" style="margin-bottom:10px;">
          <h3 class="panel-title">Persentase seluruh kelas (Naive Bayes)</h3>
          <span style="font-family:var(--font-mono);font-size:11.5px;color:var(--ink-muted);">Total 100%</span>
        </div>
        <div class="prob-list" style="${!res.is_rice_leaf ? "opacity:0.48;" : ""}">
          ${probBarsHtml}
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header" style="margin-bottom:10px;">
        <div>
          <h3 class="panel-title">Estimasi tingkat keparahan daun (HSV)</h3>
          <p class="panel-desc">Rasio piksel bercak/kuning/nekrosis terhadap luas total daun</p>
        </div>
        <span class="severity-badge ${sevBadgeClass}">${escapeHtml(sevDisplayLabel)}</span>
      </div>
      <div class="severity-grid">
        <div class="metric-tile">
          <div class="metric-label">Luas bercak</div>
          <div class="metric-val">${res.severity.severity_pct.toFixed(1)}%</div>
        </div>
        <div class="metric-tile">
          <div class="metric-label">Proporsi daun</div>
          <div class="metric-val">${(res.severity.leaf_pixel_ratio * 100).toFixed(1)}%</div>
        </div>
        <div class="metric-tile">
          <div class="metric-label">Waktu inferensi</div>
          <div class="metric-val">${res.timing_ms.total_ms.toFixed(1)} ms</div>
        </div>
      </div>
      ${
        showMiniOverlay && res.severity.overlay_png_base64
          ? `<div style="margin-top:10px;display:flex;align-items:center;gap:12px;">
               <img src="${res.severity.overlay_png_base64}" alt="Masker HSV" style="width:92px;height:92px;border-radius:6px;border:1px solid var(--border-hairline);object-fit:cover;" />
               <div style="font-size:12px;color:var(--ink-secondary);">
                 Overlay masker lesi HSV frame aktif (merah = area bercak/lesi).<br/>
                 Piksel lesi: <strong>${res.severity.lesion_pixels.toLocaleString("id-ID")}</strong> dari <strong>${res.severity.leaf_pixels.toLocaleString("id-ID")}</strong> piksel daun.
               </div>
             </div>`
          : ""
      }
    </div>

    <div class="panel">
      <div class="panel-header" style="margin-bottom:10px;">
        <div>
          <h3 class="panel-title">Perhitungan Gaussian Naive Bayes dan OOD Gate</h3>
          <p class="panel-desc">
            MobileNetV2: ${res.feature_summary.raw_dim} → PCA ${res.feature_summary.transformed_dim} fitur • ONNX ${res.timing_ms.mobilenet_onnx_ms.toFixed(1)} ms • GNB ${res.timing_ms.naive_bayes_ms.toFixed(2)} ms
          </p>
        </div>
        <button class="btn" id="${toggleBtnId}" style="padding:5px 10px;font-size:12px;">
          ${showMathTable ? "Sembunyikan tabel" : "Tampilkan tabel"}
        </button>
      </div>

      <div class="ood-grid" style="margin-bottom:${showMathTable ? "12px" : "0"};">
        <div class="ood-pill ${!ood.enabled || cosPass ? "pass" : "fail"}">
          <span class="ood-pill-name">Cosine similarity daun padi</span>
          <span class="ood-pill-val">${ood.max_cosine_sim.toFixed(4)}</span>
          <span class="ood-pill-th">Batas: >= ${ood.min_cosine_threshold.toFixed(3)}</span>
        </div>
        <div class="ood-pill ${!ood.enabled || llPass ? "pass" : "fail"}">
          <span class="ood-pill-name">Max log-likelihood</span>
          <span class="ood-pill-val">${ood.max_log_likelihood.toFixed(2)}</span>
          <span class="ood-pill-th">Batas: >= ${ood.min_log_likelihood_threshold.toFixed(1)}</span>
        </div>
        <div class="ood-pill ${!ood.enabled || mahaPass ? "pass" : "fail"}">
          <span class="ood-pill-name">RMS Mahalanobis</span>
          <span class="ood-pill-val">${ood.min_mahalanobis_rms.toFixed(3)}</span>
          <span class="ood-pill-th">Batas: <= ${ood.max_mahalanobis_threshold.toFixed(2)}</span>
        </div>
        <div class="ood-pill ${!ood.enabled || leafPass ? "pass" : "fail"}">
          <span class="ood-pill-name">Proporsi piksel daun (HSV)</span>
          <span class="ood-pill-val">${(ood.leaf_pixel_ratio * 100).toFixed(1)}%</span>
          <span class="ood-pill-th">Batas: >= ${(ood.min_leaf_ratio_threshold * 100).toFixed(1)}%</span>
        </div>
      </div>

      ${
        showMathTable
          ? `
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Kelas</th>
                <th class="num">Prior P(C)</th>
                <th class="num">Log-Prior</th>
                <th class="num">Log-Likelihood</th>
                <th class="num">Posterior (Log)</th>
                <th class="num">Probabilitas</th>
              </tr>
            </thead>
            <tbody>${mathRowsHtml}</tbody>
          </table>
        </div>
      `
          : ""
      }
    </div>
  `;
}

function updateLiveDossierOnly(): void {
  syncResetButtonState();
  const res = state.lastResult;

  const pillSlot = document.getElementById("live-stage-pill-slot");
  const fpsSlot = document.getElementById("live-fps-slot");
  if (pillSlot && res) {
    pillSlot.innerHTML = buildStageStatusPill(res, state.cameraActive || state.inputMode === "video");
  }
  if (fpsSlot && res) {
    const fps = res.timing_ms.total_ms > 0 ? Math.min(60, 1000 / res.timing_ms.total_ms) : 0;
    fpsSlot.innerHTML = `<div class="stage-fps-pill">${res.timing_ms.total_ms.toFixed(1)} ms (${fps.toFixed(1)} FPS)</div>`;
  }

  const strip = document.getElementById("stream-summary-strip");
  if (strip) {
    const st = state.streamStats;
    const dominantEntry = Object.entries(st.classVotes).sort((a, b) => b[1] - a[1])[0];
    strip.innerHTML = `
      <div class="metric-tile">
        <div class="metric-label">Frame dianalisis</div>
        <div class="metric-val">${st.totalFrames}</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">Daun padi valid</div>
        <div class="metric-val">${st.riceFrames}</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">Non-padi ditolak</div>
        <div class="metric-val">${st.rejectedFrames}</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">Dominan terdeteksi</div>
        <div class="metric-val" style="font-size:13.5px;">${dominantEntry ? escapeHtml(dominantEntry[0]) : "-"}</div>
      </div>
    `;
  }

  renderSampleAnalysisCharts();

  const dossierCol = document.getElementById("inspect-dossier-col");
  if (!dossierCol) return;

  if (!res) {
    dossierCol.innerHTML = `
      <div class="panel">
        <div class="empty-state">
          Belum ada hasil klasifikasi. Pilih foto, putar video, atau aktifkan kamera untuk melihat persentase seluruh penyakit, tingkat keparahan HSV, grafik analisis MobileNetV2 &amp; Naive Bayes, serta tabel perhitungannya.
        </div>
      </div>
    `;
    return;
  }

  dossierCol.innerHTML = buildDossierHtml(
    res,
    state.showMathTable,
    state.showHsvOverlay && state.inputMode !== "photo",
    "btn-toggle-math"
  );

  document.getElementById("btn-toggle-math")?.addEventListener("click", () => {
    state.showMathTable = !state.showMathTable;
    updateLiveDossierOnly();
  });
}

/* ============================================================================
 * PAGE 2: HISTORIS ANALISIS (PERSISTEN DI DISK — LIHAT GAMBAR & ANALISA SEBELUMNYA)
 * ============================================================================ */

function renderHistoryPage(): void {
  destroyChartsByPrefix("hist_");
  destroyChart("history_summary");

  const topbar = document.getElementById("topbar");
  const subTabsSlot = document.getElementById("sub-tabs-slot");
  const body = document.getElementById("workspace-body");
  if (!topbar || !body) return;
  if (subTabsSlot) subTabsSlot.innerHTML = "";

  topbar.innerHTML = `
    <div>
      <h1 class="topbar-title">Historis gambar dan hasil analisis</h1>
      <p class="topbar-subtitle">Semua foto yang diunggah dan snapshot video/kamera tersimpan permanen di laptop Anda</p>
    </div>
    <div class="topbar-actions">
      ${
        state.history.length > 0
          ? `<button class="btn btn-danger" id="btn-clear-history">Hapus semua historis</button>`
          : ""
      }
    </div>
  `;

  document.getElementById("btn-clear-history")?.addEventListener("click", async () => {
    try {
      await invoke("clear_history");
      state.history = [];
      state.selectedHistoryId = null;
      updateRailHistoryBadge();
      showToast("Semua historis berhasil dibersihkan.");
      renderHistoryPage();
    } catch (err) {
      showToast(`Gagal menghapus historis: ${String(err)}`, true);
    }
  });

  if (state.history.length === 0) {
    body.innerHTML = `
      <div class="panel">
        <div class="empty-state">
          Belum ada historis tersimpan. Unggah foto di halaman <strong>Inspeksi langsung</strong> (tersimpan otomatis) atau klik <strong>Simpan snapshot ke historis</strong> saat memutar video / kamera real-time.
        </div>
      </div>
    `;
    return;
  }

  const allClasses = Array.from(
    new Set(["Semua", ...state.history.map((h) => h.result.predicted_class)])
  );
  if (!allClasses.includes(state.historyFilterClass)) {
    state.historyFilterClass = "Semua";
  }

  const filtered =
    state.historyFilterClass === "Semua"
      ? state.history
      : state.history.filter((h) => h.result.predicted_class === state.historyFilterClass);

  const selected =
    filtered.find((h) => h.id === state.selectedHistoryId) ?? filtered[0] ?? null;
  if (selected) {
    state.selectedHistoryId = selected.id;
  }

  const validCount = state.history.filter((h) => h.result.is_rice_leaf).length;
  const rejectedCount = state.history.length - validCount;
  const healthyCount = state.history.filter((h) => h.result.is_healthy).length;
  const diseasedCount = validCount - healthyCount;

  const filterPillsHtml = allClasses
    .map(
      (cls) =>
        `<button class="filter-pill ${state.historyFilterClass === cls ? "active" : ""}" data-hfilter="${escapeHtml(cls)}">${escapeHtml(cls)}</button>`
    )
    .join("");

  const cardsHtml = filtered
    .map((entry) => {
      const isSelected = selected?.id === entry.id;
      const r = entry.result;
      const pctText = r.is_rice_leaf ? `${r.top_probability_pct.toFixed(1)}%` : "Ditolak";
      return `
        <div class="history-card ${isSelected ? "active" : ""}" data-hid="${escapeHtml(entry.id)}">
          <img class="history-thumb" src="${entry.thumbnail_data_url}" alt="${escapeHtml(entry.source_name)}" />
          <div style="min-width:0;">
            <div class="history-meta-title">${escapeHtml(r.predicted_class)} (${pctText})</div>
            <div class="history-meta-sub" title="${escapeHtml(entry.source_name)}">${escapeHtml(entry.source_name)}</div>
            <div class="history-meta-tags">
              <span class="mode-tag">${escapeHtml(entry.source_mode)}</span>
              <span style="font-size:11px;color:var(--ink-muted);">${escapeHtml(entry.timestamp_label)}</span>
            </div>
          </div>
          <button class="btn-icon-del" data-hdel="${escapeHtml(entry.id)}" title="Hapus item ini">✕</button>
        </div>
      `;
    })
    .join("");

  body.innerHTML = `
    <div class="eval-grid-2" style="margin-bottom:18px;grid-template-columns:1.1fr 1.4fr;">
      <div class="panel">
        <div class="panel-header" style="margin-bottom:10px;">
          <h2 class="panel-title">Ringkasan historis inspeksi</h2>
        </div>
        <div class="severity-grid" style="grid-template-columns:repeat(2,1fr);">
          <div class="metric-tile">
            <div class="metric-label">Total tersimpan</div>
            <div class="metric-val">${state.history.length}</div>
          </div>
          <div class="metric-tile">
            <div class="metric-label">Terdeteksi penyakit</div>
            <div class="metric-val">${diseasedCount}</div>
          </div>
          <div class="metric-tile">
            <div class="metric-label">Daun sehat</div>
            <div class="metric-val">${healthyCount}</div>
          </div>
          <div class="metric-tile">
            <div class="metric-label">Non-padi ditolak (OOD)</div>
            <div class="metric-val">${rejectedCount}</div>
          </div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header" style="margin-bottom:8px;">
          <h2 class="panel-title">Distribusi hasil klasifikasi historis</h2>
        </div>
        <div class="chart-canvas-box compact" style="height:150px;">
          <canvas id="history-summary-canvas"></canvas>
        </div>
      </div>
    </div>

    <div class="filter-pills">${filterPillsHtml}</div>

    <div class="history-layout">
      <div class="history-list">${cardsHtml}</div>
      <div class="right-stack" id="history-detail-col"></div>
    </div>
  `;

  renderHistorySummaryChart(
    document.getElementById("history-summary-canvas") as HTMLCanvasElement,
    state.history
  );

  body.querySelectorAll<HTMLButtonElement>("[data-hfilter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.historyFilterClass = btn.dataset.hfilter ?? "Semua";
      renderHistoryPage();
    });
  });

  body.querySelectorAll<HTMLElement>("[data-hid]").forEach((card) => {
    card.addEventListener("click", (e) => {
      const target = e.target as HTMLElement;
      if (target.closest("[data-hdel]")) return;
      state.selectedHistoryId = card.dataset.hid ?? null;
      state.historyShowOverlay = false;
      renderHistoryPage();
    });
  });

  body.querySelectorAll<HTMLButtonElement>("[data-hdel]").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const id = btn.dataset.hdel;
      if (!id) return;
      try {
        state.history = await invoke<HistoryEntry[]>("delete_history_entry", { id });
        if (state.selectedHistoryId === id) {
          state.selectedHistoryId = state.history[0]?.id ?? null;
        }
        updateRailHistoryBadge();
        renderHistoryPage();
      } catch (err) {
        showToast(`Gagal menghapus item: ${String(err)}`, true);
      }
    });
  });

  if (selected) {
    renderHistoryDetail(selected);
  }
}

function renderHistoryDetail(entry: HistoryEntry): void {
  destroyChartsByPrefix("hist_");
  const detailCol = document.getElementById("history-detail-col");
  if (!detailCol) return;

  const res = entry.result;
  const hasOverlay = Boolean(res.severity.overlay_png_base64);
  const imgSrc =
    state.historyShowOverlay && res.severity.overlay_png_base64
      ? res.severity.overlay_png_base64
      : entry.thumbnail_data_url;

  const rep = state.report;
  const hlClass = res.is_rice_leaf ? res.predicted_class : null;

  detailCol.innerHTML = `
    <div class="panel">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">${escapeHtml(entry.source_name)}</h2>
          <p class="panel-desc">${escapeHtml(entry.source_mode)} • ${escapeHtml(entry.timestamp_label)}</p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
          ${
            hasOverlay
              ? `<label class="toggle-chip ${state.historyShowOverlay ? "active" : ""}">
                   <input type="checkbox" id="chk-hist-overlay" ${state.historyShowOverlay ? "checked" : ""} />
                   Overlay HSV
                 </label>`
              : ""
          }
          <button class="btn btn-primary" id="btn-reopen-inspect">Buka di Inspeksi</button>
        </div>
      </div>
      <div class="stage-frame" style="min-height:260px;max-height:340px;">
        <img class="stage-media" src="${imgSrc}" alt="${escapeHtml(entry.source_name)}" style="max-height:340px;" />
        ${buildStageStatusPill(res, false)}
        <div class="stage-fps-pill">${res.timing_ms.total_ms.toFixed(1)} ms</div>
      </div>
    </div>

    ${buildDossierHtml(res, state.showMathTable, false, "btn-toggle-math-hist")}

    <div class="panel">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">Grafik analisis tersimpan (Naive Bayes &amp; MobileNetV2)</h2>
          <p class="panel-desc">Rekonstruksi lengkap grafik probabilitas, aktivasi fitur MobileNetV2, komposisi HSV, dan Confusion Matrix</p>
        </div>
      </div>
      <div class="sample-chart-grid" style="margin-bottom:14px;">
        <div class="sub-chart-card">
          <h3 class="sub-chart-title">Probabilitas Naive Bayes (%)</h3>
          <div class="chart-canvas-box mini"><canvas id="hist-prob-canvas"></canvas></div>
        </div>
        <div class="sub-chart-card">
          <h3 class="sub-chart-title">Log-Likelihood vs Joint Log-Posterior</h3>
          <div class="chart-canvas-box mini"><canvas id="hist-ll-canvas"></canvas></div>
        </div>
        <div class="sub-chart-card">
          <h3 class="sub-chart-title">Spektrum 1.280 fitur MobileNetV2</h3>
          <div class="chart-canvas-box mini"><canvas id="hist-mn-canvas"></canvas></div>
        </div>
        <div class="sub-chart-card">
          <h3 class="sub-chart-title">Komposisi area daun HSV</h3>
          <div class="chart-canvas-box mini"><canvas id="hist-hsv-canvas"></canvas></div>
        </div>
      </div>
      ${
        rep
          ? `
        <div class="sub-chart-card">
          <h3 class="sub-chart-title">Konteks Confusion Matrix model${hlClass ? ` (sorotan: ${escapeHtml(hlClass)})` : ""}</h3>
          <div class="data-table-wrap">${buildConfusionMatrixHtml(rep, true, hlClass)}</div>
        </div>
      `
          : ""
      }
    </div>
  `;

  renderSampleProbabilityChart(
    "hist_prob",
    document.getElementById("hist-prob-canvas") as HTMLCanvasElement,
    res
  );
  renderSampleLogLikelihoodChart(
    "hist_ll",
    document.getElementById("hist-ll-canvas") as HTMLCanvasElement,
    res
  );
  renderMobileNetFeatureChart(
    "hist_mn",
    document.getElementById("hist-mn-canvas") as HTMLCanvasElement,
    res
  );
  renderHsvCompositionChart(
    "hist_hsv",
    document.getElementById("hist-hsv-canvas") as HTMLCanvasElement,
    res
  );

  document.getElementById("chk-hist-overlay")?.addEventListener("change", (e) => {
    state.historyShowOverlay = (e.target as HTMLInputElement).checked;
    renderHistoryDetail(entry);
  });

  document.getElementById("btn-toggle-math-hist")?.addEventListener("click", () => {
    state.showMathTable = !state.showMathTable;
    renderHistoryDetail(entry);
  });

  document.getElementById("btn-reopen-inspect")?.addEventListener("click", () => {
    state.page = "inspect";
    state.inputMode = "photo";
    state.photoDataUrl = entry.thumbnail_data_url;
    state.photoFilename = entry.source_name;
    state.lastResult = entry.result;
    renderApp();
  });
}

/* ============================================================================
 * PAGE 3: EVALUASI & GRAFIK (DARI evaluation_report.json HASIL GOOGLE COLAB)
 * ============================================================================ */

function renderEvaluationPage(): void {
  destroyEvalCharts();
  const topbar = document.getElementById("topbar");
  const subTabsSlot = document.getElementById("sub-tabs-slot");
  const body = document.getElementById("workspace-body");
  if (!topbar || !subTabsSlot || !body) return;

  const rep = state.report;
  topbar.innerHTML = `
    <div class="topbar-title-group">
      <h1 class="topbar-title">Evaluasi dataset dan grafik analisis</h1>
      <p class="topbar-subtitle">Hasil pelatihan dan pengujian Google Colab (siap tampil tanpa analisis ulang)</p>
    </div>
  `;

  subTabsSlot.innerHTML = `
    <div class="sub-tabs-bar">
      <div class="tab-strip" role="tablist" aria-label="Tab evaluasi model">
        <button class="tab-btn ${state.evalSubTab === "overview" ? "active" : ""}" data-eval-tab="overview">Ringkasan dan model</button>
        <button class="tab-btn ${state.evalSubTab === "matrix" ? "active" : ""}" data-eval-tab="matrix">Confusion matrix</button>
        <button class="tab-btn ${state.evalSubTab === "curves" ? "active" : ""}" data-eval-tab="curves">ROC, PCA 2D, dan OOD</button>
      </div>
    </div>
  `;

  subTabsSlot.querySelectorAll<HTMLButtonElement>("[data-eval-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.evalSubTab = btn.dataset.evalTab as EvalSubTab;
      renderEvaluationPage();
    });
  });

  if (!rep) {
    body.innerHTML = `
      <div class="panel">
        <div class="empty-state">
          Berkas <code>evaluation_report.json</code> belum ditemukan. Gunakan tombol <strong>Muat bundle ZIP</strong> di bilah kiri untuk memuat hasil Google Colab.
        </div>
      </div>
    `;
    return;
  }

  const ft = rep.final_test_evaluation;
  const cv = rep.cross_validation;
  const ood = rep.ood_detector_evaluation;

  const kpiHtml = `
    <div class="kpi-strip">
      <div class="kpi-box">
        <div class="kpi-box-label">Total dataset citra</div>
        <div class="kpi-box-value">${rep.dataset_summary.total_images.toLocaleString("id-ID")}</div>
        <div class="kpi-box-sub">Train ${rep.dataset_summary.split_counts.train.toLocaleString("id-ID")} / Test ${rep.dataset_summary.split_counts.test.toLocaleString("id-ID")}</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-box-label">Akurasi Test Set</div>
        <div class="kpi-box-value">${(ft.accuracy * 100).toFixed(2)}%</div>
        <div class="kpi-box-sub">95% CI: ${(ft.accuracy_ci_95[0] * 100).toFixed(1)}–${(ft.accuracy_ci_95[1] * 100).toFixed(1)}%</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-box-label">Macro F1-Score</div>
        <div class="kpi-box-value">${(ft.macro_f1 * 100).toFixed(2)}%</div>
        <div class="kpi-box-sub">Weighted F1: ${(ft.weighted_f1 * 100).toFixed(2)}%</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-box-label">Macro ROC-AUC</div>
        <div class="kpi-box-value">${ft.macro_roc_auc.toFixed(4)}</div>
        <div class="kpi-box-sub">One-vs-Rest 6 kelas</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-box-label">${cv.n_folds}-Fold CV Akurasi</div>
        <div class="kpi-box-value">${(cv.accuracy_mean * 100).toFixed(2)}%</div>
        <div class="kpi-box-sub">± ${(cv.accuracy_std * 100).toFixed(2)}% (stabil)</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-box-label">Penolakan Non-Padi (OOD)</div>
        <div class="kpi-box-value">${(ood.synthetic_ood_rejection_rate * 100).toFixed(0)}%</div>
        <div class="kpi-box-sub">Padi asli diterima: ${(ood.id_test_acceptance_rate * 100).toFixed(1)}%</div>
      </div>
    </div>
  `;

  if (state.evalSubTab === "overview") {
    const compRows = rep.model_comparison
      .map(
        (r) => `
      <tr class="${ft.selected_model.startsWith(r.model) ? "highlight-row" : ""}">
        <td>${escapeHtml(r.model)}</td>
        <td class="num">${(r.train_acc * 100).toFixed(2)}%</td>
        <td class="num">${(r.val_acc * 100).toFixed(2)}%</td>
        <td class="num">${(r.val_macro_f1 * 100).toFixed(2)}%</td>
        <td class="num">${(r.val_weighted_f1 * 100).toFixed(2)}%</td>
        <td class="num">${(r.overfit_gap * 100).toFixed(2)}%</td>
        <td class="num">${r.fit_time_s.toFixed(3)} s</td>
      </tr>
    `
      )
      .join("");

    body.innerHTML = `
      ${kpiHtml}
      <div class="eval-grid-2">
        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Distribusi jumlah citra per kelas</h2>
              <p class="panel-desc">Total ${rep.dataset_summary.total_images.toLocaleString("id-ID")} citra dari hasil_seleksi.zip</p>
            </div>
          </div>
          <div class="chart-canvas-box"><canvas id="chart-dist"></canvas></div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Perbandingan varian Gaussian Naive Bayes</h2>
              <p class="panel-desc">Model terpilih: ${escapeHtml(ft.selected_model)}</p>
            </div>
          </div>
          <div class="chart-canvas-box"><canvas id="chart-comp"></canvas></div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Kurva tuning regularisasi var_smoothing</h2>
              <p class="panel-desc">Pengaruh smoothing varians terhadap Macro F1 pada Train vs Validation</p>
            </div>
          </div>
          <div class="chart-canvas-box"><canvas id="chart-vs"></canvas></div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Tabel perbandingan lengkap (Validation Set)</h2>
              <p class="panel-desc">Baris hijau adalah arsitektur terbaik yang diekspor ke desktop</p>
            </div>
          </div>
          <div class="data-table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Varian model</th>
                  <th class="num">Train Acc</th>
                  <th class="num">Val Acc</th>
                  <th class="num">Macro F1</th>
                  <th class="num">Weighted F1</th>
                  <th class="num">Gap</th>
                  <th class="num">Waktu</th>
                </tr>
              </thead>
              <tbody>${compRows}</tbody>
            </table>
          </div>
        </div>
      </div>
    `;

    renderClassDistributionChart(document.getElementById("chart-dist") as HTMLCanvasElement, rep);
    renderModelComparisonChart(document.getElementById("chart-comp") as HTMLCanvasElement, rep);
    renderVarSmoothingChart(document.getElementById("chart-vs") as HTMLCanvasElement, rep);
  } else if (state.evalSubTab === "matrix") {
    const perClassRows = ft.per_class_metrics
      .map(
        (m) => `
      <tr>
        <td><strong>${escapeHtml(m.class_name)}</strong></td>
        <td class="num">${(m.precision * 100).toFixed(2)}%</td>
        <td class="num">${(m.recall * 100).toFixed(2)}%</td>
        <td class="num">${(m.f1_score * 100).toFixed(2)}%</td>
        <td class="num">${m.roc_auc.toFixed(4)}</td>
        <td class="num">${m.support.toLocaleString("id-ID")}</td>
      </tr>
    `
      )
      .join("");

    const hsvRows = rep.dataset_summary.hsv_severity_by_class
      .map(
        (s) => `
      <tr>
        <td><strong>${escapeHtml(s.Kelas)}</strong></td>
        <td class="num">${s["Mean_Keparahan_%"].toFixed(2)}%</td>
        <td class="num">${s["Median_Keparahan_%"].toFixed(2)}%</td>
        <td class="num">${s["Mean_Leaf_Ratio_%"].toFixed(2)}%</td>
      </tr>
    `
      )
      .join("");

    body.innerHTML = `
      ${kpiHtml}
      <div class="panel" style="margin-bottom:18px;">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Heatmap Confusion Matrix (Test Set — ${rep.dataset_summary.split_counts.test.toLocaleString("id-ID")} citra)</h2>
            <p class="panel-desc">Diagonal hijau menunjukkan prediksi benar; sel merah menunjukkan pasangan kelas yang tertukar</p>
          </div>
          <div class="segmented">
            <button class="seg-btn ${state.cmNormalized ? "active" : ""}" id="btn-cm-pct">Persentase (%)</button>
            <button class="seg-btn ${!state.cmNormalized ? "active" : ""}" id="btn-cm-raw">Jumlah sampel</button>
          </div>
        </div>
        <div class="data-table-wrap">
          ${buildConfusionMatrixHtml(rep, state.cmNormalized)}
        </div>
      </div>

      <div class="eval-grid-2">
        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Metrik klasifikasi per kelas (Test Set)</h2>
          </div>
          <div class="data-table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Kelas</th>
                  <th class="num">Precision</th>
                  <th class="num">Recall</th>
                  <th class="num">F1-Score</th>
                  <th class="num">ROC-AUC</th>
                  <th class="num">Support</th>
                </tr>
              </thead>
              <tbody>${perClassRows}</tbody>
            </table>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Ringkasan kalibrasi keparahan HSV per kelas</h2>
          </div>
          <div class="data-table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Kelas</th>
                  <th class="num">Rata-rata lesi</th>
                  <th class="num">Median lesi</th>
                  <th class="num">Rata-rata area daun</th>
                </tr>
              </thead>
              <tbody>${hsvRows}</tbody>
            </table>
          </div>
        </div>
      </div>
    `;

    document.getElementById("btn-cm-pct")?.addEventListener("click", () => {
      state.cmNormalized = true;
      renderEvaluationPage();
    });
    document.getElementById("btn-cm-raw")?.addEventListener("click", () => {
      state.cmNormalized = false;
      renderEvaluationPage();
    });
  } else {
    body.innerHTML = `
      ${kpiHtml}
      <div class="eval-grid-2">
        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Kurva ROC-AUC multi-kelas (One-vs-Rest)</h2>
              <p class="panel-desc">Macro ROC-AUC: ${ft.macro_roc_auc.toFixed(4)}</p>
            </div>
          </div>
          <div class="chart-canvas-box"><canvas id="chart-roc"></canvas></div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Proyeksi ruang fitur 2D PCA (MobileNetV2)</h2>
              <p class="panel-desc">Visualisasi sebaran sampel Test Set di dua komponen utama</p>
            </div>
          </div>
          <div class="chart-canvas-box"><canvas id="chart-pca"></canvas></div>
        </div>
      </div>

      <div class="panel" style="margin-top:18px;">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Kalibrasi OOD Detector (filter penolak bukan daun padi)</h2>
            <p class="panel-desc">Dikalibrasi pada persentil ke-${ood.val_percentile_used}% Validation Set tanpa model tambahan</p>
          </div>
        </div>
        <div class="severity-grid" style="grid-template-columns:repeat(4,1fr);">
          <div class="metric-tile">
            <div class="metric-label">Min Cosine Similarity</div>
            <div class="metric-val">${ood.min_cosine_similarity.toFixed(4)}</div>
          </div>
          <div class="metric-tile">
            <div class="metric-label">Min Log-Likelihood</div>
            <div class="metric-val">${ood.min_log_likelihood.toFixed(2)}</div>
          </div>
          <div class="metric-tile">
            <div class="metric-label">Max RMS Mahalanobis</div>
            <div class="metric-val">${ood.max_mahalanobis_rms.toFixed(4)}</div>
          </div>
          <div class="metric-tile">
            <div class="metric-label">Min Rasio Area Daun HSV</div>
            <div class="metric-val">${(ood.min_leaf_pixel_ratio * 100).toFixed(1)}%</div>
          </div>
        </div>
      </div>
    `;

    renderRocCurvesChart(document.getElementById("chart-roc") as HTMLCanvasElement, rep);
    renderPcaScatterChart(document.getElementById("chart-pca") as HTMLCanvasElement, rep);
  }
}

/* ============================================================================
 * PAGE 4: ARSITEKTUR & MANAJEMEN BUNDLE MODEL
 * ============================================================================ */

function renderModelPage(): void {
  const topbar = document.getElementById("topbar");
  const subTabsSlot = document.getElementById("sub-tabs-slot");
  const body = document.getElementById("workspace-body");
  if (!topbar || !body) return;
  if (subTabsSlot) subTabsSlot.innerHTML = "";

  const st = state.modelStatus;
  const rep = state.report;

  topbar.innerHTML = `
    <div>
      <h1 class="topbar-title">Arsitektur model dan bundle artefak</h1>
      <p class="topbar-subtitle">Konfigurasi inferensi lokal Rust dan pembaruan bundle dari Google Colab</p>
    </div>
    <div class="topbar-actions">
      <button class="btn btn-primary" id="btn-import-bundle-main">Muat rust_desktop_bundle.zip baru</button>
    </div>
  `;

  body.innerHTML = `
    <div class="eval-grid-2">
      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Status artefak aktif</h2>
        </div>
        <div class="data-table-wrap">
          <table class="data-table">
            <tbody>
              <tr><td>Status</td><td><strong>${st?.loaded ? "Aktif dan siap inferensi" : "Belum dimuat"}</strong></td></tr>
              <tr><td>Model terpilih</td><td class="num">${escapeHtml(st?.model_name ?? "-")}</td></tr>
              <tr><td>Runtime inferensi</td><td class="num">${escapeHtml(st?.runtime_backend ?? "-")}</td></tr>
              <tr><td>Ukuran input MobileNetV2</td><td class="num">${st ? `${st.input_size[0]} × ${st.input_size[1]} RGB (NCHW)` : "-"}</td></tr>
              <tr><td>Reduksi dimensi PCA</td><td class="num">${st?.pca_dim ? `1.280 → ${st.pca_dim} komponen` : "Nonaktif"}</td></tr>
              <tr><td>Jumlah kelas</td><td class="num">${st?.classes.join(", ") ?? "-"}</td></tr>
              <tr><td>Filter OOD bukan daun padi</td><td class="num">${st?.has_ood_detector ? "Aktif (3 sinyal + HSV)" : "Nonaktif"}</td></tr>
              <tr><td>Selisih verifikasi PyTorch vs ONNX</td><td class="num">${rep ? rep.feature_extraction.onnx_max_abs_diff.toExponential(2) : "-"}</td></tr>
              <tr><td>Direktori model aktif</td><td style="font-family:var(--font-mono);font-size:11.5px;white-space:normal;">${escapeHtml(st?.model_dir ?? "-")}</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Rumus klasifikasi dan alur inferensi Rust</h2>
        </div>
        <div class="formula-box">
          1. Resize Bilinear 224×224 → Normalisasi ImageNet (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])<br/>
          2. MobileNetV2 ONNX (tract-onnx) → Vektor fitur x ∈ R^1280<br/>
          3. StandardScaler &amp; PCA: z = ((x - μ_s) / σ_s - μ_pca) · W_pca^T ∈ R^${st?.pca_dim ?? 64}<br/>
          4. Gaussian Naive Bayes:<br/>
             log P(C_k | z) ∝ log P(C_k) - 0.5 Σ [ log(2π σ²_{k,j}) + (z_j - μ_{k,j})² / σ²_{k,j} ]<br/>
          5. Normalisasi probabilitas seluruh kelas via Log-Sum-Exp (total = 100%)<br/>
          6. OOD Gate: tolak jika Cosine Sim, Log-Likelihood, Mahalanobis RMS, atau Leaf Ratio HSV di luar ambang batas
        </div>
        <p style="font-size:12.5px;color:var(--ink-secondary);margin:0;">
          Seluruh perhitungan di atas dijalankan langsung secara lokal oleh backend Rust tanpa koneksi internet dan tanpa dependensi Python. Jika Anda melatih ulang notebook Google Colab dengan parameter baru, cukup klik <strong>Muat rust_desktop_bundle.zip baru</strong> di kanan atas untuk langsung memperbarui model dan dashboard grafik.
        </p>
      </div>
    </div>
  `;

  document
    .getElementById("btn-import-bundle-main")
    ?.addEventListener("click", () => void handleImportBundle());
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

void initBackend();
