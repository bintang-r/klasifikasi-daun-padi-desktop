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
  buildConfusionMatrixHtml,
  destroyEvalCharts,
  destroyChart,
  type TimelinePoint,
} from "./charts";
import type {
  ClassificationOutput,
  EvaluationReport,
  ModelStatusInfo,
} from "./types";

type NavPage = "inspect" | "evaluation" | "model";
type InputMode = "photo" | "video" | "camera";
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
  evalSubTab: EvalSubTab;
  cmNormalized: boolean;
  oodEnabled: boolean;
  showHsvOverlay: boolean;
  showMathTable: boolean;
  modelStatus: ModelStatusInfo | null;
  report: EvaluationReport | null;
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
  evalSubTab: "overview",
  cmNormalized: true,
  oodEnabled: true,
  showHsvOverlay: false,
  showMathTable: true,
  modelStatus: null,
  report: null,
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

function showToast(msg: string, isError = false): void {
  state.toastMessage = msg;
  state.toastError = isError;
  renderToast();
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    state.toastMessage = null;
    renderToast();
  }, 4200);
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

async function initBackend(): Promise<void> {
  try {
    state.modelStatus = await invoke<ModelStatusInfo>("get_model_status");
    state.report = await invoke<EvaluationReport | null>("get_evaluation_report");
  } catch (err) {
    showToast(`Gagal membaca status backend: ${String(err)}`, true);
  }
  renderApp();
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

async function runPhotoClassification(dataUrl: string, filename: string): Promise<void> {
  state.photoDataUrl = dataUrl;
  state.photoFilename = filename;
  renderStageAndDossier();

  try {
    const result = await invoke<ClassificationOutput>("classify_image_base64", {
      imageBase64: dataUrl,
      includeOverlay: true,
      oodEnabled: state.oodEnabled,
    });
    state.lastResult = result;
    renderStageAndDossier();
  } catch (err) {
    showToast(`Klasifikasi gagal: ${String(err)}`, true);
  }
}

async function reclassifyCurrentPhoto(): Promise<void> {
  if (state.inputMode === "photo" && state.photoDataUrl && state.photoFilename) {
    await runPhotoClassification(state.photoDataUrl, state.photoFilename);
  }
}

async function processVideoElementFrame(videoEl: HTMLVideoElement, labelPrefix: string): Promise<void> {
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

    // Update live statistics & timeline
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
      labelPrefix === "video"
        ? `${videoEl.currentTime.toFixed(1)}s`
        : `#${st.totalFrames}`;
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
      }, 180);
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
    }, 220);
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
 * RENDERING
 * ============================================================================ */

function renderApp(): void {
  destroyEvalCharts();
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
              Inspeksi langsung
            </button>
            <button class="rail-btn ${state.page === "evaluation" ? "active" : ""}" data-nav="evaluation">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3v18h18"/><path d="M7 16l4-5 4 3 5-7"/></svg>
              Evaluasi dan grafik
            </button>
            <button class="rail-btn ${state.page === "model" ? "active" : ""}" data-nav="model">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>
              Arsitektur dan model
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
        <section class="workspace-body" id="workspace-body"></section>
      </main>
    </div>
  `;

  // Bind navigation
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
  } else if (state.page === "evaluation") {
    renderEvaluationPage();
  } else {
    renderModelPage();
  }
}

/* ============================================================================
 * PAGE 1: INSPEKSI LANGSUNG (FOTO / VIDEO / KAMERA REAL-TIME)
 * ============================================================================ */

function renderInspectPage(): void {
  const topbar = document.getElementById("topbar");
  const body = document.getElementById("workspace-body");
  if (!topbar || !body) return;

  topbar.innerHTML = `
    <div>
      <h1 class="topbar-title">Inspeksi penyakit daun padi</h1>
      <p class="topbar-subtitle">Ekstraksi fitur MobileNetV2 ONNX dan klasifikasi Gaussian Naive Bayes secara lokal</p>
    </div>
    <div class="topbar-actions">
      <div class="segmented" role="tablist">
        <button class="seg-btn ${state.inputMode === "photo" ? "active" : ""}" data-mode="photo">Foto</button>
        <button class="seg-btn ${state.inputMode === "video" ? "active" : ""}" data-mode="video">Video</button>
        <button class="seg-btn ${state.inputMode === "camera" ? "active" : ""}" data-mode="camera">Kamera real-time</button>
      </div>
      <label class="toggle-chip ${state.oodEnabled ? "active" : ""}" title="Tolak objek non-daun padi secara otomatis">
        <input type="checkbox" id="chk-ood" ${state.oodEnabled ? "checked" : ""} />
        Filter hanya daun padi
      </label>
      <label class="toggle-chip ${state.showHsvOverlay ? "active" : ""}" title="Tampilkan masker area bercak/lesi HSV warna merah">
        <input type="checkbox" id="chk-overlay" ${state.showHsvOverlay ? "checked" : ""} />
        Overlay bercak HSV
      </label>
    </div>
  `;

  body.innerHTML = `
    <div class="inspect-grid">
      <div class="left-stack" id="inspect-stage-col"></div>
      <div class="right-stack" id="inspect-dossier-col"></div>
    </div>
  `;

  topbar.querySelectorAll<HTMLButtonElement>("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const m = btn.dataset.mode as InputMode;
      if (m !== state.inputMode) {
        stopMediaLoops();
        resetStreamStats();
        destroyChart("live_timeline");
        state.inputMode = m;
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
            <p class="panel-desc">${state.photoFilename ? escapeHtml(state.photoFilename) : "Unggah berkas JPG, PNG, WebP, atau BMP"}</p>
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
            <p>Sistem akan memeriksa apakah objek adalah daun padi, menghitung probabilitas ke-6 kelas, dan mengukur luas bercak HSV.</p>
          </div>
        `
        }
      </div>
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
            <p>Saat video diputar, setiap frame diekstrak langsung ke Rust MobileNetV2 + Naive Bayes dengan filter penolak non-daun padi.</p>
          </div>
        `
        }
      </div>
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Grafik probabilitas sepanjang video</h2>
            <p class="panel-desc">Pergerakan persentase tiap kelas secara real-time (0% saat frame ditolak bukan daun padi)</p>
          </div>
        </div>
        <div class="chart-canvas-box compact">
          <canvas id="live-timeline-canvas"></canvas>
        </div>
      </div>
    `;

    const videoInput = document.getElementById("file-video-input") as HTMLInputElement | null;
    document.getElementById("btn-choose-video")?.addEventListener("click", () => videoInput?.click());
    document.getElementById("video-dropzone")?.addEventListener("click", () => videoInput?.click());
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
    // Camera Real-time Mode
    stageCol.innerHTML = `
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Kamera real-time</h2>
            <p class="panel-desc">Arahkan kamera ke daun padi; objek selain daun padi otomatis ditolak oleh OOD Gate</p>
          </div>
          <div style="display:flex;gap:8px;">
            ${
              state.cameraActive
                ? `<button class="btn btn-danger" id="btn-stop-camera">Hentikan kamera</button>`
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
      <div class="panel">
        <div class="panel-header">
          <div>
            <h2 class="panel-title">Grafik probabilitas live</h2>
            <p class="panel-desc">Rekam jejak probabilitas kelas pada 40 frame terakhir</p>
          </div>
        </div>
        <div class="chart-canvas-box compact">
          <canvas id="live-timeline-canvas"></canvas>
        </div>
      </div>
    `;

    document.getElementById("btn-start-camera")?.addEventListener("click", () => void startCamera());
    document.getElementById("btn-stop-camera")?.addEventListener("click", () => {
      stopMediaLoops();
      renderStageAndDossier();
    });
  }

  updateLiveDossierOnly();
}

function readPhotoFile(file: File): void {
  const reader = new FileReader();
  reader.onload = () => {
    if (typeof reader.result === "string") {
      void runPhotoClassification(reader.result, file.name);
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

function updateLiveDossierOnly(): void {
  const res = state.lastResult;

  // Update live overlay pills on Video/Camera stage without re-mounting <video>
  const pillSlot = document.getElementById("live-stage-pill-slot");
  const fpsSlot = document.getElementById("live-fps-slot");
  if (pillSlot && res) {
    pillSlot.innerHTML = buildStageStatusPill(res, state.cameraActive || state.inputMode === "video");
  }
  if (fpsSlot && res) {
    const fps = res.timing_ms.total_ms > 0 ? Math.min(60, 1000 / res.timing_ms.total_ms) : 0;
    fpsSlot.innerHTML = `<div class="stage-fps-pill">${res.timing_ms.total_ms.toFixed(1)} ms (${fps.toFixed(1)} FPS)</div>`;
  }

  // Update stream summary bar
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

  // Update live timeline chart
  const timelineCanvas = document.getElementById("live-timeline-canvas") as HTMLCanvasElement | null;
  if (timelineCanvas && state.modelStatus?.classes.length && state.liveHistory.length > 0) {
    renderLiveTimelineChart(timelineCanvas, state.modelStatus.classes, state.liveHistory);
  }

  // Render Diagnostic Dossier (Right column)
  const dossierCol = document.getElementById("inspect-dossier-col");
  if (!dossierCol) return;

  if (!res) {
    dossierCol.innerHTML = `
      <div class="panel">
        <div class="empty-state">
          Belum ada hasil klasifikasi. Pilih foto, putar video, atau aktifkan kamera untuk melihat persentase seluruh penyakit, tingkat keparahan HSV, dan rincian perhitungan Naive Bayes.
        </div>
      </div>
    `;
    return;
  }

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
  const sevDisplayLabel =
    !res.is_rice_leaf
      ? "Tidak berlaku"
      : res.is_healthy
        ? "Sehat"
        : res.severity.level;
  const sevBadgeClass =
    !res.is_rice_leaf || res.is_healthy ? "ringan" : sevLevelLower;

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

  dossierCol.innerHTML = `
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
        state.showHsvOverlay && res.severity.overlay_png_base64 && state.inputMode !== "photo"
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
        <button class="btn" id="btn-toggle-math" style="padding:5px 10px;font-size:12px;">
          ${state.showMathTable ? "Sembunyikan tabel" : "Tampilkan tabel"}
        </button>
      </div>

      <div class="ood-grid" style="margin-bottom:${state.showMathTable ? "12px" : "0"};">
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
        state.showMathTable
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

  document.getElementById("btn-toggle-math")?.addEventListener("click", () => {
    state.showMathTable = !state.showMathTable;
    updateLiveDossierOnly();
  });
}

/* ============================================================================
 * PAGE 2: EVALUASI & GRAFIK (DARI evaluation_report.json HASIL GOOGLE COLAB)
 * ============================================================================ */

function renderEvaluationPage(): void {
  destroyEvalCharts();
  const topbar = document.getElementById("topbar");
  const body = document.getElementById("workspace-body");
  if (!topbar || !body) return;

  const rep = state.report;
  topbar.innerHTML = `
    <div>
      <h1 class="topbar-title">Evaluasi dataset dan grafik analisis</h1>
      <p class="topbar-subtitle">Hasil pelatihan dan pengujian Google Colab (siap tampil tanpa analisis ulang)</p>
    </div>
    <div class="topbar-actions">
      <div class="segmented" role="tablist">
        <button class="seg-btn ${state.evalSubTab === "overview" ? "active" : ""}" data-eval-tab="overview">Ringkasan dan model</button>
        <button class="seg-btn ${state.evalSubTab === "matrix" ? "active" : ""}" data-eval-tab="matrix">Confusion matrix</button>
        <button class="seg-btn ${state.evalSubTab === "curves" ? "active" : ""}" data-eval-tab="curves">ROC, PCA 2D, dan OOD</button>
      </div>
    </div>
  `;

  topbar.querySelectorAll<HTMLButtonElement>("[data-eval-tab]").forEach((btn) => {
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
 * PAGE 3: ARSITEKTUR & MANAJEMEN BUNDLE MODEL
 * ============================================================================ */

function renderModelPage(): void {
  const topbar = document.getElementById("topbar");
  const body = document.getElementById("workspace-body");
  if (!topbar || !body) return;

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
