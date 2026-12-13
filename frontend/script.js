/**
 * FireSense | Fire & Smoke Command Center
 * Sidebar multi-view controller for Overview, Live Camera, Image Upload,
 * Video Simulation, Incident Logs, Telemetry, and YOLOv8 Model Analytics.
 */

const DEFAULT_HF_API = "https://givaro-fire-smoke-detector.hf.space";
const STORAGE_KEY_API = "firesense_api_url";
const STORAGE_KEY_THEME = "firesense_theme";
const ALARM_SOUND_URL = new URL("./assets/fire-bell-alarm.mp3", import.meta.url).href;

const VIEW_METADATA = {
    overview: {
        title: "Ringkasan",
        subtitle: "Pantau deteksi api, asap, dan status sistem peringatan dini secara real-time.",
    },
    "detect-camera": {
        title: "Live Camera",
        subtitle: "Pemantauan kamera langsung dengan deteksi titik api dan gumpalan asap secara real-time.",
    },
    "detect-image": {
        title: "Upload Gambar",
        subtitle: "Unggah foto untuk analisis deteksi api dan asap instan beserta ekspor gambar beranotasi.",
    },
    "detect-video": {
        title: "Upload Video",
        subtitle: "Simulasi feed CCTV dari rekaman video dengan inferensi YOLOv8 frame-by-frame.",
    },
    incidents: {
        title: "Log Insiden",
        subtitle: "Riwayat kejadian deteksi api dan asap beserta snapshot bukti serta ekspor laporan.",
    },
    telemetry: {
        title: "Telemetri",
        subtitle: "Pantau statistik sesi pemantauan dan grafik deteksi secara real-time.",
    },
    analytics: {
        title: "Evaluasi Model",
        subtitle: "Metrik evaluasi performa YOLOv8n, kurva training, dan normalized confusion matrix.",
    },
};

const FALLBACK_MODEL_METRICS = {
    source: "baseline_local",
    architecture: "YOLOv8n (Nano)",
    input_size: 640,
    classes: ["fire", "smoke"],
    dataset: {
        train_images: 1596,
        val_images: 400,
        total_images: 1996,
        preprocessing: "CLAHE (LAB L-channel) + 640x640 Letterbox",
    },
    training: {
        epochs_completed: 74,
        epochs_target: 100,
        best_epoch: 66,
    },
    metrics: {
        map50: 0.6433,
        map50_95: 0.3538,
        precision: 0.6909,
        precision_peak: 0.7228,
        recall: 0.5849,
        recall_peak: 0.5852,
    },
    confusion_matrix_normalized: {
        labels: ["fire", "smoke", "background"],
        matrix: [
            [0.61, 0.0, 0.68],
            [0.0, 0.62, 0.32],
            [0.39, 0.38, 0.0],
        ],
    },
    history: [
        { epoch: 1, map50: 0.2284, map50_95: 0.0969 },
        { epoch: 6, map50: 0.4959, map50_95: 0.2206 },
        { epoch: 11, map50: 0.5237, map50_95: 0.2487 },
        { epoch: 17, map50: 0.5385, map50_95: 0.2649 },
        { epoch: 20, map50: 0.5757, map50_95: 0.2947 },
        { epoch: 29, map50: 0.5906, map50_95: 0.2979 },
        { epoch: 35, map50: 0.6045, map50_95: 0.3108 },
        { epoch: 41, map50: 0.6067, map50_95: 0.3205 },
        { epoch: 45, map50: 0.6209, map50_95: 0.3294 },
        { epoch: 50, map50: 0.6309, map50_95: 0.3326 },
        { epoch: 57, map50: 0.6386, map50_95: 0.3387 },
        { epoch: 63, map50: 0.6391, map50_95: 0.3472 },
        { epoch: 64, map50: 0.6366, map50_95: 0.3538 },
        { epoch: 66, map50: 0.6433, map50_95: 0.3498 },
        { epoch: 74, map50: 0.6262, map50_95: 0.3474 },
    ],
};

// ========================
// APPLICATION STATE
// ========================
const state = {
    apiUrl: loadSavedApiUrl(),
    activeView: "overview",
    mode: "camera", // 'camera' | 'image' | 'video'
    incidentFilter: "ALL",

    // Detection parameters
    confThreshold: 0.25,
    samplingIntervalMs: 150,
    useClahe: true,
    alarmEnabled: false,
    autoSnapshot: true,

    // Camera state
    cameraStream: null,
    cameraFacingMode: "environment",
    cameraRunning: false,

    // Image state
    currentImageFile: null,
    currentImageUrl: null,

    // Video state
    currentVideoUrl: null,
    videoScanning: false,
    videoSeeking: false,
    videoTimeline: [], // Array of { time: number, data: object }
    lastSyncedTimelineIdx: -1,
    videoOverlayRafId: null,

    // Concurrency & loops
    sessionToken: 0,
    inFlight: false,
    loopTimerId: null,
    reanalyzeTimerId: null,

    // Last rendered detection
    lastDetections: [],
    lastImageSize: { width: 0, height: 0 },
    lastAlertLevel: "SAFE",

    // Telemetry & counters
    framesInSecond: 0,
    lastFpsTick: performance.now(),
    sessionFrames: 0,
    peakFire: 0,
    peakSmoke: 0,
    latencySum: 0,
    telemetrySeries: [],

    // Incidents & alerts
    incidents: [],
    lastAutoSnapshotAt: 0,
    lastAlarmAt: 0,
    alarmAudio: null,
    alarmPlaying: false,

    modelMetrics: FALLBACK_MODEL_METRICS,
};

const dom = {};

// ========================
// INITIALIZATION
// ========================
document.addEventListener("DOMContentLoaded", () => {
    cacheDom();
    initTheme();
    bindEvents();
    updateEndpointUi();
    updateHudConfig();
    startClock();
    renderConfusionMatrix(state.modelMetrics);
    checkApiConnection();
});

function loadSavedApiUrl() {
    try {
        const saved = localStorage.getItem(STORAGE_KEY_API);
        if (saved && /^https?:\/\//i.test(saved.trim())) {
            return saved.trim().replace(/\/+$/, "");
        }
    } catch {
        // Ignore storage errors
    }
    return DEFAULT_HF_API;
}

function saveApiUrl(url) {
    const cleaned = url.trim().replace(/\/+$/, "");
    state.apiUrl = cleaned;
    try {
        localStorage.setItem(STORAGE_KEY_API, cleaned);
    } catch {
        // Ignore storage errors
    }
}

function cacheDom() {
    const ids = [
        "sidebar", "sidebarBackdrop", "mobileMenuBtn", "mobileThreatPill",
        "navDetectGroup", "navDetectToggle", "navDetectSublist", "incidentCountBadge",
        "sidebarStatusDot", "endpointShortLabel", "sidebarStatusText", "endpointModalBtn",
        "pageTitle", "pageSubtitle", "threatBanner", "threatLabel", "themeToggleBtn", "themeToggleLabel", "refreshConnectionBtn",
        "fallbackNotice", "fallbackNoticeText",
        "view-overview", "view-detect", "view-incidents", "view-telemetry", "view-analytics",
        "ovFireCard", "ovSmokeCard", "ovPeakFire", "ovPeakSmoke", "ovTotalIncidents",
        "overviewModelChip", "ovCameraStatus", "ovImageStatus", "ovVideoStatus",
        "ovMetricsSummary", "overviewIncidentsBody",
        "sourceStateBadge", "hudResolution", "hudConfig", "liveClock", "stageFrame",
        "webcamVideo", "uploadedImage", "uploadedVideo", "overlayCanvas", "captureCanvas",
        "cameraPrompt", "imageDropzone", "videoDropzone", "stageLoader",
        "stageAlertStrip", "stageAlertText",
        "cameraToolbar", "imageToolbar", "videoToolbar",
        "startCameraBtn", "stopCameraBtn", "switchCameraBtn", "cameraSnapshotBtn", "fullscreenBtn",
        "selectImageBtn", "changeImageBtn", "imageFileInput", "reanalyzeImageBtn",
        "downloadImageBtn", "clearImageBtn", "imageFileName",
        "selectVideoBtn", "changeVideoBtn", "videoFileInput", "detectVideoBtn",
        "detectVideoIcon", "detectVideoLabel", "videoDetectProgress", "videoProgressText",
        "videoProgressPct", "videoProgressFill", "videoStepSelect", "playPauseVideoBtn",
        "playPauseIcon", "playPauseLabel", "videoSeekBar", "videoTimeReadout",
        "videoSpeedSelect", "videoLoopCheck", "videoSnapshotBtn", "clearVideoBtn", "videoFileName",
        "kpiFireCard", "kpiSmokeCard", "fireCount", "smokeCount", "latencyValue", "fpsCounter",
        "maxConfValue", "confSlider", "confValueLabel", "intervalControlWrap",
        "intervalSlider", "intervalValueLabel", "claheToggle", "alarmToggle",
        "autoSnapshotToggle", "testAlarmBtn", "totalDetectionsPill", "detectionList",
        "exportCsvBtn", "exportJsonBtn", "clearIncidentsBtn", "incidentTableBody",
        "statFramesAnalyzed", "statPeakFire", "statPeakSmoke", "statAvgLatency", "telemetryChart",
        "metricMap50", "metricMap95", "metricPrecision", "metricPrecisionNote",
        "metricRecall", "metricRecallNote", "trainingCurveChart", "confusionMatrixContainer",
        "footerModelPath", "specArch", "specInput", "specDataset", "specEpochs", "specPreproc",
        "endpointModal", "closeEndpointModalBtn", "cancelEndpointBtn", "saveEndpointBtn", "customApiUrlInput",
        "snapshotModal", "closeSnapshotModalBtn", "closeSnapshotFooterBtn",
        "snapshotModalImg", "snapshotModalMeta", "downloadSnapshotLink",
    ];
    ids.forEach((id) => {
        dom[id] = document.getElementById(id);
    });

    dom.overlayCtx = dom.overlayCanvas.getContext("2d");
    dom.captureCtx = dom.captureCanvas.getContext("2d", { willReadFrequently: true });
    dom.navViewButtons = Array.from(document.querySelectorAll("[data-view]"));
    dom.jumpViewTriggers = Array.from(document.querySelectorAll("[data-jump-view]"));
    dom.filterPills = Array.from(document.querySelectorAll(".filter-pill"));
    dom.presetCards = Array.from(document.querySelectorAll(".preset-card"));
}

function bindEvents() {
    // Sidebar navigation
    dom.navViewButtons.forEach((btn) => {
        btn.addEventListener("click", () => {
            navigateTo(btn.dataset.view);
            closeMobileSidebar();
        });
    });

    dom.jumpViewTriggers.forEach((el) => {
        el.addEventListener("click", () => navigateTo(el.dataset.jumpView));
        if (el.tagName !== "BUTTON" && el.tagName !== "A") {
            el.addEventListener("keydown", (e) => {
                if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    navigateTo(el.dataset.jumpView);
                }
            });
        }
    });

    dom.navDetectToggle.addEventListener("click", () => {
        const isOpen = dom.navDetectGroup.classList.toggle("open");
        dom.navDetectToggle.setAttribute("aria-expanded", String(isOpen));
    });

    // Mobile drawer
    dom.mobileMenuBtn.addEventListener("click", openMobileSidebar);
    dom.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

    // Header & API modal
    if (dom.themeToggleBtn) {
        dom.themeToggleBtn.addEventListener("click", toggleTheme);
    }
    dom.refreshConnectionBtn.addEventListener("click", checkApiConnection);
    dom.endpointModalBtn.addEventListener("click", openEndpointModal);
    dom.closeEndpointModalBtn.addEventListener("click", closeEndpointModal);
    dom.cancelEndpointBtn.addEventListener("click", closeEndpointModal);
    dom.saveEndpointBtn.addEventListener("click", handleSaveEndpoint);
    dom.endpointModal.addEventListener("click", (e) => {
        if (e.target === dom.endpointModal) closeEndpointModal();
    });

    dom.presetCards.forEach((card) => {
        card.addEventListener("click", () => {
            dom.customApiUrlInput.value = card.dataset.presetUrl || "";
            highlightActivePreset(dom.customApiUrlInput.value);
        });
    });

    // Snapshot modal
    dom.closeSnapshotModalBtn.addEventListener("click", closeSnapshotModal);
    dom.closeSnapshotFooterBtn.addEventListener("click", closeSnapshotModal);
    dom.snapshotModal.addEventListener("click", (e) => {
        if (e.target === dom.snapshotModal) closeSnapshotModal();
    });

    // Camera controls
    dom.startCameraBtn.addEventListener("click", startCamera);
    dom.stopCameraBtn.addEventListener("click", stopCamera);
    dom.switchCameraBtn.addEventListener("click", toggleCameraFacing);
    dom.cameraSnapshotBtn.addEventListener("click", () => captureManualSnapshot("Live Camera"));
    dom.fullscreenBtn.addEventListener("click", toggleFullscreenStage);

    // Image controls
    dom.selectImageBtn.addEventListener("click", () => dom.imageFileInput.click());
    dom.changeImageBtn.addEventListener("click", () => dom.imageFileInput.click());
    dom.imageFileInput.addEventListener("change", (e) => {
        const file = e.target.files?.[0];
        if (file) handleImageSelected(file);
        e.target.value = "";
    });
    setupDropzone(dom.imageDropzone, (file) => {
        if (file.type.startsWith("image/")) handleImageSelected(file);
    });
    dom.reanalyzeImageBtn.addEventListener("click", () => {
        if (state.currentImageFile) analyzeUploadedImage();
    });
    dom.downloadImageBtn.addEventListener("click", downloadAnnotatedImage);
    dom.clearImageBtn.addEventListener("click", clearUploadedImage);

    // Video controls
    dom.selectVideoBtn.addEventListener("click", () => dom.videoFileInput.click());
    dom.changeVideoBtn.addEventListener("click", () => dom.videoFileInput.click());
    dom.videoFileInput.addEventListener("change", (e) => {
        const file = e.target.files?.[0];
        if (file) handleVideoSelected(file);
        e.target.value = "";
    });
    setupDropzone(dom.videoDropzone, (file) => {
        if (file.type.startsWith("video/")) handleVideoSelected(file);
    });
    dom.detectVideoBtn.addEventListener("click", toggleVideoDetectionPass);
    dom.playPauseVideoBtn.addEventListener("click", toggleVideoPlayback);
    dom.videoSpeedSelect.addEventListener("change", () => {
        dom.uploadedVideo.playbackRate = Number(dom.videoSpeedSelect.value) || 1;
    });
    dom.videoLoopCheck.addEventListener("change", () => {
        dom.uploadedVideo.loop = dom.videoLoopCheck.checked;
    });
    dom.videoSeekBar.addEventListener("input", () => {
        state.videoSeeking = true;
        const duration = dom.uploadedVideo.duration || 0;
        if (duration > 0) {
            dom.uploadedVideo.currentTime = (Number(dom.videoSeekBar.value) / 100) * duration;
            updateVideoTimeReadout();
            syncVideoOverlayToTime(dom.uploadedVideo.currentTime, true);
        }
    });
    dom.videoSeekBar.addEventListener("change", () => {
        state.videoSeeking = false;
        syncVideoOverlayToTime(dom.uploadedVideo.currentTime, true);
    });
    dom.videoSnapshotBtn.addEventListener("click", () => captureManualSnapshot("Upload Video"));
    dom.clearVideoBtn.addEventListener("click", clearUploadedVideo);

    dom.uploadedVideo.addEventListener("timeupdate", () => {
        if (!state.videoSeeking && !state.videoScanning && dom.uploadedVideo.duration > 0) {
            dom.videoSeekBar.value = String((dom.uploadedVideo.currentTime / dom.uploadedVideo.duration) * 100);
            updateVideoTimeReadout();
        }
    });
    dom.uploadedVideo.addEventListener("play", () => {
        updatePlayPauseButton(true);
        startVideoOverlaySync();
    });
    dom.uploadedVideo.addEventListener("pause", () => {
        updatePlayPauseButton(false);
        stopVideoOverlaySync();
    });
    dom.uploadedVideo.addEventListener("ended", () => {
        if (!dom.uploadedVideo.loop) {
            updatePlayPauseButton(false);
            stopVideoOverlaySync();
        }
    });

    // Calibration sliders & toggles
    dom.confSlider.addEventListener("input", () => {
        state.confThreshold = Number(dom.confSlider.value);
        dom.confValueLabel.textContent = `${Math.round(state.confThreshold * 100)}%`;
        updateHudConfig();
        scheduleImageReanalysis();
    });

    dom.intervalSlider.addEventListener("input", () => {
        state.samplingIntervalMs = Number(dom.intervalSlider.value);
        dom.intervalValueLabel.textContent = `${state.samplingIntervalMs} ms`;
    });

    dom.claheToggle.addEventListener("change", () => {
        state.useClahe = dom.claheToggle.checked;
        updateHudConfig();
        scheduleImageReanalysis();
    });

    dom.alarmToggle.addEventListener("change", () => {
        state.alarmEnabled = dom.alarmToggle.checked;
        if (state.alarmEnabled) {
            primeAlarmAudio();
        } else {
            stopAlarmAudio();
        }
    });

    dom.autoSnapshotToggle.addEventListener("change", () => {
        state.autoSnapshot = dom.autoSnapshotToggle.checked;
    });

    dom.testAlarmBtn.addEventListener("click", () => {
        playAlarmTone("CRITICAL", true);
    });

    // Incidents controls
    dom.filterPills.forEach((pill) => {
        pill.addEventListener("click", () => {
            state.incidentFilter = pill.dataset.filter || "ALL";
            dom.filterPills.forEach((p) => p.classList.toggle("active", p === pill));
            renderIncidentTable();
        });
    });
    dom.exportCsvBtn.addEventListener("click", exportIncidentsCsv);
    dom.exportJsonBtn.addEventListener("click", exportIncidentsJson);
    dom.clearIncidentsBtn.addEventListener("click", clearIncidents);

    // Resize & Escape
    window.addEventListener("resize", handleViewportResize);
    document.addEventListener("fullscreenchange", handleViewportResize);
    window.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
            closeEndpointModal();
            closeSnapshotModal();
            closeMobileSidebar();
        }
    });
}

function openMobileSidebar() {
    dom.sidebar.classList.add("open");
    dom.sidebarBackdrop.classList.remove("hidden");
}

function closeMobileSidebar() {
    dom.sidebar.classList.remove("open");
    dom.sidebarBackdrop.classList.add("hidden");
}

function setupDropzone(el, onFile) {
    ["dragenter", "dragover"].forEach((evt) => {
        el.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            el.classList.add("drag-over");
        });
    });
    ["dragleave", "drop"].forEach((evt) => {
        el.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            el.classList.remove("drag-over");
        });
    });
    el.addEventListener("drop", (e) => {
        const file = e.dataTransfer?.files?.[0];
        if (file) onFile(file);
    });
}

function startClock() {
    const tick = () => {
        dom.liveClock.textContent = new Date().toLocaleTimeString("id-ID", { hour12: false });
    };
    tick();
    setInterval(tick, 1000);
}

// ========================
// VIEW NAVIGATION
// ========================
function navigateTo(viewId) {
    if (!VIEW_METADATA[viewId]) return;

    const prevView = state.activeView;
    const isDetectView = viewId.startsWith("detect-");

    // Stop active streams when leaving their respective detection view
    if (prevView === "detect-camera" && viewId !== "detect-camera") {
        stopCamera();
    }
    if (prevView === "detect-video" && viewId !== "detect-video") {
        abortVideoDetectionPass();
        stopVideoOverlaySync();
        if (!dom.uploadedVideo.paused) dom.uploadedVideo.pause();
        stopDetectionLoop();
    }

    state.activeView = viewId;

    // Update page header copy
    dom.pageTitle.textContent = VIEW_METADATA[viewId].title;
    dom.pageSubtitle.textContent = VIEW_METADATA[viewId].subtitle;

    // Update sidebar active state
    dom.navViewButtons.forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.view === viewId);
    });
    if (isDetectView) {
        dom.navDetectGroup.classList.add("open");
        dom.navDetectToggle.setAttribute("aria-expanded", "true");
    }

    // Show/hide view containers
    dom["view-overview"].classList.toggle("hidden", viewId !== "overview");
    dom["view-detect"].classList.toggle("hidden", !isDetectView);
    dom["view-incidents"].classList.toggle("hidden", viewId !== "incidents");
    dom["view-telemetry"].classList.toggle("hidden", viewId !== "telemetry");
    dom["view-analytics"].classList.toggle("hidden", viewId !== "analytics");

    if (isDetectView) {
        const targetMode = viewId.replace("detect-", "");
        configureDetectMode(targetMode);
    } else if (viewId === "telemetry") {
        requestAnimationFrame(drawTelemetryChart);
    } else if (viewId === "analytics") {
        requestAnimationFrame(drawTrainingCurveChart);
    }
}

function configureDetectMode(targetMode) {
    stopDetectionLoop();
    state.sessionToken += 1;
    state.mode = targetMode;

    // Toggle toolbars
    dom.cameraToolbar.classList.toggle("hidden", targetMode !== "camera");
    dom.imageToolbar.classList.toggle("hidden", targetMode !== "image");
    dom.videoToolbar.classList.toggle("hidden", targetMode !== "video");
    dom.intervalControlWrap.classList.toggle("hidden", targetMode !== "camera");

    // Hide all media & placeholders
    dom.webcamVideo.classList.add("hidden");
    dom.uploadedImage.classList.add("hidden");
    dom.uploadedVideo.classList.add("hidden");
    dom.cameraPrompt.classList.add("hidden");
    dom.imageDropzone.classList.add("hidden");
    dom.videoDropzone.classList.add("hidden");

    clearOverlay();
    resetCurrentReadouts();

    if (targetMode === "camera") {
        dom.cameraPrompt.classList.remove("hidden");
        setSourceBadge("STANDBY", false);
        updateResolutionHud(0, 0);
    } else if (targetMode === "image") {
        if (state.currentImageUrl) {
            dom.uploadedImage.classList.remove("hidden");
            setSourceBadge("IMAGE READY", true);
            updateResolutionHud(dom.uploadedImage.naturalWidth, dom.uploadedImage.naturalHeight);
            requestAnimationFrame(() => analyzeUploadedImage());
        } else {
            dom.imageDropzone.classList.remove("hidden");
            setSourceBadge("IMAGE MODE", false);
            updateResolutionHud(0, 0);
        }
    } else if (targetMode === "video") {
        if (state.currentVideoUrl) {
            dom.uploadedVideo.classList.remove("hidden");
            const hasCache = state.videoTimeline.length > 0;
            setSourceBadge(hasCache ? `TERDETEKSI (${state.videoTimeline.length} FRAME)` : "SIAP DETEKSI", hasCache);
            updateResolutionHud(dom.uploadedVideo.videoWidth, dom.uploadedVideo.videoHeight);
            if (hasCache) {
                requestAnimationFrame(() => syncVideoOverlayToTime(dom.uploadedVideo.currentTime, true));
            }
        } else {
            dom.videoDropzone.classList.remove("hidden");
            setSourceBadge("VIDEO MODE", false);
            updateResolutionHud(0, 0);
        }
    }
}

// ========================
// API CONNECTION & METRICS
// ========================
async function checkApiConnection() {
    dom.sidebarStatusDot.classList.remove("connected", "error");
    dom.sidebarStatusText.textContent = "Menghubungkan...";

    try {
        const t0 = performance.now();
        const res = await fetch(`${state.apiUrl}/health`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const pingMs = Math.round(performance.now() - t0);

        if (data.status === "healthy") {
            dom.sidebarStatusDot.classList.add("connected");
            dom.sidebarStatusText.textContent = `Aktif · ${pingMs} ms`;

            if (data.is_fallback) {
                dom.fallbackNotice.classList.remove("hidden");
                dom.fallbackNoticeText.textContent =
                    "Backend sedang memakai model fallback yolov8n.pt (kelas COCO). Pastikan model/best.pt tersedia.";
            } else {
                dom.fallbackNotice.classList.add("hidden");
            }

            fetchModelInfo();
            fetchModelMetrics();
        } else {
            throw new Error("Unhealthy");
        }
    } catch {
        dom.sidebarStatusDot.classList.add("error");
        dom.sidebarStatusText.textContent = "Offline";
        dom.fallbackNotice.classList.remove("hidden");
        if (state.apiUrl.includes("localhost") || state.apiUrl.includes("127.0.0.1")) {
            dom.fallbackNoticeText.textContent =
                `Server API lokal (${state.apiUrl}) belum berjalan. Jalankan backend lokal terlebih dahulu (bash run_local.sh) atau beralih ke Hugging Face Cloud lewat Atur API.`;
        } else {
            dom.fallbackNoticeText.textContent =
                `Tidak dapat terhubung ke ${state.apiUrl}. Periksa koneksi internet atau cek konfigurasi di Atur API.`;
        }
    }
}

async function fetchModelInfo() {
    try {
        const res = await fetch(`${state.apiUrl}/model-info`);
        if (!res.ok) return;
        const data = await res.json();
        if (data.loaded) {
            const names = data.names ? Object.values(data.names).join(", ") : "fire, smoke";
            const fileName = (data.model_path || "best.pt").split(/[\\/]/).pop();
            dom.footerModelPath.textContent = `${fileName} (${names})`;
            dom.overviewModelChip.textContent = `${fileName} · ${data.imgsz || 640}x${data.imgsz || 640}`;
        }
    } catch {
        // Keep default labels
    }
}

async function fetchModelMetrics() {
    try {
        const res = await fetch(`${state.apiUrl}/metrics`);
        if (!res.ok) throw new Error("Endpoint /metrics unavailable");
        const data = await res.json();
        if (data && data.metrics) {
            state.modelMetrics = data;
            applyMetricsToDom(data);
            return;
        }
    } catch {
        // Fallback to verified baseline summary
    }
    applyMetricsToDom(state.modelMetrics);
}

function applyMetricsToDom(data) {
    const m = data.metrics || FALLBACK_MODEL_METRICS.metrics;
    const t = data.training || FALLBACK_MODEL_METRICS.training;
    const d = data.dataset || FALLBACK_MODEL_METRICS.dataset;

    dom.specArch.textContent = data.architecture || "YOLOv8n (Nano)";
    dom.specInput.textContent = `${data.input_size || 640} x ${data.input_size || 640}`;
    dom.specDataset.textContent = `${(d.train_images || 1596).toLocaleString("id-ID")} / ${(d.val_images || 400).toLocaleString("id-ID")} gambar`;
    dom.specEpochs.textContent = `${t.epochs_completed || 74} / ${t.epochs_target || 100} (Best: ${t.best_epoch || 66})`;
    dom.specPreproc.textContent = d.preprocessing || "CLAHE + Letterbox";

    dom.metricMap50.textContent = `${(m.map50 * 100).toFixed(1)}%`;
    dom.metricMap95.textContent = `${(m.map50_95 * 100).toFixed(1)}%`;
    dom.metricPrecision.textContent = `${(m.precision * 100).toFixed(1)}%`;
    dom.metricPrecisionNote.textContent = `Precision (puncak ${((m.precision_peak || m.precision) * 100).toFixed(1)}%)`;
    dom.metricRecall.textContent = `${(m.recall * 100).toFixed(1)}%`;
    dom.metricRecallNote.textContent = `Recall (puncak ${((m.recall_peak || m.recall) * 100).toFixed(1)}%)`;
    dom.ovMetricsSummary.textContent = `mAP@50 ${(m.map50 * 100).toFixed(1)}%`;

    renderConfusionMatrix(data);
    if (state.activeView === "analytics") {
        drawTrainingCurveChart();
    }
}

// ========================
// ENDPOINT MODAL
// ========================
function updateEndpointUi() {
    if (state.apiUrl.includes("localhost") || state.apiUrl.includes("127.0.0.1")) {
        dom.endpointShortLabel.textContent = "Localhost";
    } else if (state.apiUrl.includes(".hf.space")) {
        dom.endpointShortLabel.textContent = "HF Cloud";
    } else {
        try {
            dom.endpointShortLabel.textContent = new URL(state.apiUrl).hostname;
        } catch {
            dom.endpointShortLabel.textContent = "Custom API";
        }
    }
}

function openEndpointModal() {
    dom.customApiUrlInput.value = state.apiUrl;
    highlightActivePreset(state.apiUrl);
    dom.endpointModal.classList.remove("hidden");
}

function closeEndpointModal() {
    dom.endpointModal.classList.add("hidden");
}

function highlightActivePreset(url) {
    const normalized = (url || "").trim().replace(/\/+$/, "");
    dom.presetCards.forEach((card) => {
        card.classList.toggle("selected", card.dataset.presetUrl === normalized);
    });
}

function handleSaveEndpoint() {
    const val = dom.customApiUrlInput.value.trim();
    if (!/^https?:\/\//i.test(val)) {
        dom.customApiUrlInput.focus();
        return;
    }
    saveApiUrl(val);
    updateEndpointUi();
    closeEndpointModal();
    checkApiConnection();
}

function setSourceBadge(text, isLive) {
    dom.sourceStateBadge.textContent = text;
    dom.sourceStateBadge.classList.toggle("live", Boolean(isLive));
}

function updateHudConfig() {
    const confPct = Math.round(state.confThreshold * 100);
    const claheTxt = state.useClahe ? "CLAHE ON" : "CLAHE OFF";
    dom.hudConfig.textContent = `CONF ${confPct}% · ${claheTxt}`;
}

function updateResolutionHud(w, h) {
    dom.hudResolution.textContent = w && h ? `RES ${w}x${h}` : "RES --x--";
}

// ========================
// MODE 1: LIVE CAMERA
// ========================
async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert("Browser tidak mendukung akses kamera. Gunakan Chrome, Edge, atau Firefox melalui HTTPS atau localhost.");
        return;
    }

    dom.startCameraBtn.disabled = true;
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: state.cameraFacingMode,
                width: { ideal: 1280 },
                height: { ideal: 720 },
            },
            audio: false,
        });

        state.cameraStream = stream;
        state.cameraRunning = true;
        state.sessionToken += 1;

        dom.webcamVideo.srcObject = stream;
        dom.webcamVideo.classList.remove("hidden");
        dom.cameraPrompt.classList.add("hidden");

        await new Promise((resolve) => {
            dom.webcamVideo.onloadedmetadata = resolve;
        });
        await dom.webcamVideo.play();

        dom.stopCameraBtn.classList.remove("hidden");
        dom.switchCameraBtn.disabled = false;
        dom.cameraSnapshotBtn.disabled = false;
        setSourceBadge("LIVE FEED", true);
        dom.ovCameraStatus.textContent = "Aktif";
        dom.ovCameraStatus.classList.add("active");
        updateResolutionHud(dom.webcamVideo.videoWidth, dom.webcamVideo.videoHeight);

        startStreamDetectionLoop(dom.webcamVideo, "Live Camera");
    } catch (err) {
        console.error("[FireSense] Camera error:", err);
        alert("Gagal mengakses kamera. Pastikan izin kamera diberikan dan tidak sedang dipakai aplikasi lain.");
        stopCamera();
    } finally {
        dom.startCameraBtn.disabled = false;
    }
}

function stopCamera() {
    stopDetectionLoop();
    state.cameraRunning = false;
    state.sessionToken += 1;

    if (state.cameraStream) {
        state.cameraStream.getTracks().forEach((track) => track.stop());
        state.cameraStream = null;
    }

    dom.webcamVideo.srcObject = null;
    dom.webcamVideo.classList.add("hidden");
    dom.stopCameraBtn.classList.add("hidden");
    dom.switchCameraBtn.disabled = true;
    dom.cameraSnapshotBtn.disabled = true;
    dom.ovCameraStatus.textContent = "Siap";
    dom.ovCameraStatus.classList.remove("active");

    if (state.activeView === "detect-camera") {
        dom.cameraPrompt.classList.remove("hidden");
        setSourceBadge("STANDBY", false);
        updateResolutionHud(0, 0);
    }

    clearOverlay();
    resetCurrentReadouts();
}

async function toggleCameraFacing() {
    if (!state.cameraRunning) return;
    state.cameraFacingMode = state.cameraFacingMode === "environment" ? "user" : "environment";
    stopCamera();
    await startCamera();
}

function toggleFullscreenStage() {
    if (!document.fullscreenElement) {
        dom.stageFrame.requestFullscreen?.().catch(() => {});
    } else {
        document.exitFullscreen?.().catch(() => {});
    }
}

// ========================
// MODE 2: UPLOAD IMAGE
// ========================
function handleImageSelected(file) {
    if (state.currentImageUrl) {
        URL.revokeObjectURL(state.currentImageUrl);
    }

    state.currentImageFile = file;
    state.currentImageUrl = URL.createObjectURL(file);
    state.sessionToken += 1;

    dom.imageFileName.textContent = file.name;
    dom.imageFileName.title = file.name;
    dom.imageDropzone.classList.add("hidden");
    dom.uploadedImage.classList.remove("hidden");
    dom.reanalyzeImageBtn.disabled = false;
    dom.downloadImageBtn.disabled = false;
    dom.clearImageBtn.disabled = false;
    dom.ovImageStatus.textContent = "Termuat";
    dom.ovImageStatus.classList.add("active");

    dom.uploadedImage.onload = () => {
        updateResolutionHud(dom.uploadedImage.naturalWidth, dom.uploadedImage.naturalHeight);
        setSourceBadge("IMAGE ANALYSIS", true);
        analyzeUploadedImage();
    };
    dom.uploadedImage.src = state.currentImageUrl;
}

function scheduleImageReanalysis() {
    if (state.activeView !== "detect-image" || !state.currentImageFile) return;
    clearTimeout(state.reanalyzeTimerId);
    state.reanalyzeTimerId = setTimeout(() => {
        analyzeUploadedImage();
    }, 260);
}

async function analyzeUploadedImage() {
    if (!state.currentImageFile) return;
    const token = ++state.sessionToken;

    dom.stageLoader.classList.remove("hidden");
    clearOverlay();

    try {
        const result = await sendDetectionRequest(state.currentImageFile, state.currentImageFile.name, false);
        if (token !== state.sessionToken || state.activeView !== "detect-image") return;

        applyDetectionResult(result, dom.uploadedImage, "Upload Gambar", true);
    } catch (err) {
        console.error("[FireSense] Image analysis error:", err);
        dom.sidebarStatusDot.classList.add("error");
        dom.sidebarStatusText.textContent = "Gagal analisis";
    } finally {
        if (token === state.sessionToken) {
            dom.stageLoader.classList.add("hidden");
        }
    }
}

function clearUploadedImage() {
    state.sessionToken += 1;
    if (state.currentImageUrl) {
        URL.revokeObjectURL(state.currentImageUrl);
    }
    state.currentImageFile = null;
    state.currentImageUrl = null;

    dom.uploadedImage.removeAttribute("src");
    dom.uploadedImage.classList.add("hidden");
    dom.imageDropzone.classList.remove("hidden");
    dom.imageFileName.textContent = "Belum ada file";
    dom.reanalyzeImageBtn.disabled = true;
    dom.downloadImageBtn.disabled = true;
    dom.clearImageBtn.disabled = true;
    dom.ovImageStatus.textContent = "Siap";
    dom.ovImageStatus.classList.remove("active");

    setSourceBadge("IMAGE MODE", false);
    updateResolutionHud(0, 0);
    clearOverlay();
    resetCurrentReadouts();
}

function downloadAnnotatedImage() {
    if (!state.currentImageUrl || !dom.uploadedImage.naturalWidth) return;
    const dataUrl = renderAnnotatedDataUrl(
        dom.uploadedImage,
        dom.uploadedImage.naturalWidth,
        dom.uploadedImage.naturalHeight,
        state.lastDetections,
        1920
    );
    if (!dataUrl) return;

    const a = document.createElement("a");
    const baseName = (state.currentImageFile?.name || "firesense").replace(/\.[^.]+$/, "");
    a.href = dataUrl;
    a.download = `${baseName}-detected.jpg`;
    a.click();
}

// ========================
// MODE 3: UPLOAD VIDEO (SYNCHRONIZED DETECTION PASS)
// ========================
function handleVideoSelected(file) {
    abortVideoDetectionPass();
    stopVideoOverlaySync();
    stopDetectionLoop();

    if (state.currentVideoUrl) {
        URL.revokeObjectURL(state.currentVideoUrl);
    }

    state.currentVideoUrl = URL.createObjectURL(file);
    state.videoTimeline = [];
    state.lastSyncedTimelineIdx = -1;
    state.sessionToken += 1;

    dom.videoFileName.textContent = file.name;
    dom.videoFileName.title = file.name;
    dom.videoDropzone.classList.add("hidden");
    dom.uploadedVideo.classList.remove("hidden");

    dom.uploadedVideo.pause();
    dom.uploadedVideo.preload = "auto";
    dom.uploadedVideo.src = state.currentVideoUrl;
    dom.uploadedVideo.loop = dom.videoLoopCheck.checked;
    dom.uploadedVideo.playbackRate = Number(dom.videoSpeedSelect.value) || 1;
    dom.uploadedVideo.muted = true;
    dom.uploadedVideo.load();

    dom.uploadedVideo.onloadeddata = () => {
        dom.uploadedVideo.onloadeddata = null;
        dom.uploadedVideo.pause();
        dom.uploadedVideo.currentTime = 0;

        dom.detectVideoBtn.disabled = false;
        dom.playPauseVideoBtn.disabled = false;
        dom.videoSeekBar.disabled = false;
        dom.videoStepSelect.disabled = false;
        dom.videoSpeedSelect.disabled = false;
        dom.videoSnapshotBtn.disabled = false;
        dom.clearVideoBtn.disabled = false;

        setDetectVideoButtonState("idle");
        updatePlayPauseButton(false);
        dom.videoDetectProgress.classList.add("hidden");
        dom.videoSeekBar.value = "0";

        dom.ovVideoStatus.textContent = "Siap Deteksi";
        dom.ovVideoStatus.classList.add("active");

        updateResolutionHud(dom.uploadedVideo.videoWidth, dom.uploadedVideo.videoHeight);
        updateVideoTimeReadout();
        setSourceBadge("SIAP DETEKSI", false);
        clearOverlay();
        resetCurrentReadouts();
    };
}

function setDetectVideoButtonState(mode) {
    dom.detectVideoBtn.classList.remove("btn-primary", "btn-danger");
    if (mode === "scanning") {
        dom.detectVideoBtn.classList.add("btn-danger");
        dom.detectVideoLabel.textContent = "Hentikan Deteksi";
        dom.detectVideoIcon.innerHTML = '<rect x="6" y="6" width="12" height="12" rx="1"></rect>';
    } else if (mode === "done") {
        dom.detectVideoBtn.classList.add("btn-primary");
        dom.detectVideoLabel.textContent = "Deteksi Ulang";
        dom.detectVideoIcon.innerHTML =
            '<path d="M21 12a9 9 0 1 1-2.64-6.36"></path><polyline points="21 3 21 9 15 9"></polyline>';
    } else {
        dom.detectVideoBtn.classList.add("btn-primary");
        dom.detectVideoLabel.textContent = "Deteksi Video";
        dom.detectVideoIcon.innerHTML =
            '<circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line>';
    }
}

function toggleVideoDetectionPass() {
    if (!state.currentVideoUrl) return;
    if (state.videoScanning) {
        abortVideoDetectionPass();
    } else {
        startVideoDetectionPass();
    }
}

function seekVideoTo(videoEl, targetTime) {
    return new Promise((resolve) => {
        const clamped = Math.max(0, Math.min(targetTime, Math.max(0, (videoEl.duration || 0) - 0.02)));
        if (Math.abs(videoEl.currentTime - clamped) < 0.02) {
            requestAnimationFrame(() => resolve());
            return;
        }
        let settled = false;
        const finish = () => {
            if (settled) return;
            settled = true;
            videoEl.removeEventListener("seeked", finish);
            clearTimeout(timer);
            requestAnimationFrame(() => resolve());
        };
        const timer = setTimeout(finish, 2000);
        videoEl.addEventListener("seeked", finish, { once: true });
        videoEl.currentTime = clamped;
    });
}

async function startVideoDetectionPass() {
    if (!state.currentVideoUrl || !dom.uploadedVideo.duration) return;

    stopVideoOverlaySync();
    stopDetectionLoop();
    dom.uploadedVideo.pause();

    const token = ++state.sessionToken;
    state.videoScanning = true;
    state.videoTimeline = [];
    state.lastSyncedTimelineIdx = -1;

    setDetectVideoButtonState("scanning");
    dom.playPauseVideoBtn.disabled = true;
    dom.videoSeekBar.disabled = true;
    dom.videoStepSelect.disabled = true;
    dom.videoDetectProgress.classList.remove("hidden");
    dom.videoProgressFill.style.width = "0%";
    dom.videoProgressPct.textContent = "0%";

    clearOverlay();
    resetCurrentReadouts();

    const duration = dom.uploadedVideo.duration;
    const stepSec = Number(dom.videoStepSelect.value) || 1.0;

    // Build timestamps strictly starting at 00:00
    const timestamps = [0];
    for (let t = stepSec; t < duration - 0.15; t += stepSec) {
        timestamps.push(Number(t.toFixed(2)));
    }
    if (duration > 0.4 && duration - timestamps[timestamps.length - 1] > stepSec * 0.45) {
        timestamps.push(Number(Math.max(0, duration - 0.1).toFixed(2)));
    }

    const total = timestamps.length;
    setSourceBadge("MENDETEKSI 0%", true);
    dom.videoProgressText.textContent = `Mendeteksi dari 00:00: 0 / ${total} frame`;

    let completedAll = false;
    try {
        for (let i = 0; i < total; i++) {
            if (!state.videoScanning || token !== state.sessionToken) break;

            const tSec = timestamps[i];
            await seekVideoTo(dom.uploadedVideo, tSec);
            if (!state.videoScanning || token !== state.sessionToken) break;

            dom.videoSeekBar.value = String((tSec / Math.max(0.01, duration)) * 100);
            updateVideoTimeReadout();

            const blob = await captureVideoFrameBlob(dom.uploadedVideo, 640);
            if (!blob || !state.videoScanning || token !== state.sessionToken) break;

            const result = await sendDetectionRequest(blob, "frame.jpg", false);
            if (!state.videoScanning || token !== state.sessionToken) break;

            state.videoTimeline.push({ time: tSec, data: result });
            applyDetectionResult(result, dom.uploadedVideo, "Upload Video", false, true);

            const pct = Math.round(((i + 1) / total) * 100);
            dom.videoProgressFill.style.width = `${pct}%`;
            dom.videoProgressPct.textContent = `${pct}%`;
            dom.videoProgressText.textContent = `Mendeteksi dari 00:00: ${i + 1} / ${total} frame (${formatDuration(tSec)})`;
            setSourceBadge(`MENDETEKSI ${pct}%`, true);
        }
        completedAll = state.videoScanning && token === state.sessionToken && state.videoTimeline.length === total;
    } catch (err) {
        console.error("[FireSense] Video detection pass error:", err);
        dom.sidebarStatusDot.classList.add("error");
        dom.sidebarStatusText.textContent = "Gagal deteksi";
    } finally {
        if (token === state.sessionToken) {
            state.videoScanning = false;
            dom.playPauseVideoBtn.disabled = false;
            dom.videoSeekBar.disabled = false;
            dom.videoStepSelect.disabled = false;
            dom.videoDetectProgress.classList.add("hidden");

            const hasResults = state.videoTimeline.length > 0;
            setDetectVideoButtonState(hasResults ? "done" : "idle");

            if (hasResults) {
                setSourceBadge(`TERDETEKSI (${state.videoTimeline.length} FRAME)`, true);
                dom.ovVideoStatus.textContent = "Terdeteksi";
            } else {
                setSourceBadge("SIAP DETEKSI", false);
            }
        }
    }

    // Play smoothly from 00:00 with fully synced cached bounding boxes
    if (completedAll && state.activeView === "detect-video" && state.videoTimeline.length > 0) {
        await seekVideoTo(dom.uploadedVideo, 0);
        dom.videoSeekBar.value = "0";
        updateVideoTimeReadout();
        syncVideoOverlayToTime(0, true);
        dom.uploadedVideo.play().catch(() => {
            updatePlayPauseButton(false);
        });
    }
}

function abortVideoDetectionPass() {
    if (!state.videoScanning) return;
    state.videoScanning = false;
    state.sessionToken += 1;
    dom.videoDetectProgress.classList.add("hidden");
    dom.playPauseVideoBtn.disabled = !state.currentVideoUrl;
    dom.videoSeekBar.disabled = !state.currentVideoUrl;
    dom.videoStepSelect.disabled = !state.currentVideoUrl;
    setDetectVideoButtonState(state.videoTimeline.length > 0 ? "done" : "idle");
    if (state.videoTimeline.length > 0) {
        setSourceBadge(`TERDETEKSI (${state.videoTimeline.length} FRAME)`, true);
    } else if (state.currentVideoUrl) {
        setSourceBadge("SIAP DETEKSI", false);
    }
}

function startVideoOverlaySync() {
    stopVideoOverlaySync();
    if (!state.videoTimeline.length) {
        setSourceBadge("PRATINJAU (KLIK DETEKSI)", false);
        return;
    }

    state.lastSyncedTimelineIdx = -1;
    const tick = () => {
        if (state.activeView !== "detect-video" || dom.uploadedVideo.paused || dom.uploadedVideo.ended) {
            state.videoOverlayRafId = null;
            return;
        }
        syncVideoOverlayToTime(dom.uploadedVideo.currentTime, false);
        state.videoOverlayRafId = requestAnimationFrame(tick);
    };
    tick();
}

function stopVideoOverlaySync() {
    if (state.videoOverlayRafId !== null) {
        cancelAnimationFrame(state.videoOverlayRafId);
        state.videoOverlayRafId = null;
    }
}

function syncVideoOverlayToTime(currentTime, forceRender) {
    if (!state.videoTimeline.length) return;

    const stepSec = Number(dom.videoStepSelect.value) || 1.0;
    let matchedIdx = 0;
    for (let i = 0; i < state.videoTimeline.length; i++) {
        if (state.videoTimeline[i].time <= currentTime + stepSec * 0.45) {
            matchedIdx = i;
        } else {
            break;
        }
    }

    if (!forceRender && matchedIdx === state.lastSyncedTimelineIdx) return;
    state.lastSyncedTimelineIdx = matchedIdx;

    const entry = state.videoTimeline[matchedIdx];
    if (entry && entry.data) {
        applyDetectionResult(entry.data, dom.uploadedVideo, "Upload Video", false, false);
    }
}

function toggleVideoPlayback() {
    if (!state.currentVideoUrl || state.videoScanning) return;
    if (dom.uploadedVideo.paused) {
        if (dom.uploadedVideo.ended) {
            dom.uploadedVideo.currentTime = 0;
        }
        dom.uploadedVideo.play().catch(() => {});
    } else {
        dom.uploadedVideo.pause();
    }
}

function updatePlayPauseButton(isPlaying) {
    dom.playPauseLabel.textContent = isPlaying ? "Jeda" : "Putar";
    dom.playPauseIcon.innerHTML = isPlaying
        ? '<rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect>'
        : '<polygon points="6 3 20 12 6 21 6 3"></polygon>';
}

function updateVideoTimeReadout() {
    const cur = formatDuration(dom.uploadedVideo.currentTime || 0);
    const total = formatDuration(dom.uploadedVideo.duration || 0);
    dom.videoTimeReadout.textContent = `${cur} / ${total}`;
}

function formatDuration(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "00:00";
    const mins = Math.floor(sec / 60);
    const secs = Math.floor(sec % 60);
    return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function clearUploadedVideo() {
    abortVideoDetectionPass();
    stopVideoOverlaySync();
    stopDetectionLoop();
    state.videoTimeline = [];
    state.lastSyncedTimelineIdx = -1;
    state.sessionToken += 1;

    dom.uploadedVideo.pause();
    dom.uploadedVideo.removeAttribute("src");
    dom.uploadedVideo.load();

    if (state.currentVideoUrl) {
        URL.revokeObjectURL(state.currentVideoUrl);
        state.currentVideoUrl = null;
    }

    dom.uploadedVideo.classList.add("hidden");
    dom.videoDropzone.classList.remove("hidden");
    dom.videoDetectProgress.classList.add("hidden");
    dom.videoFileName.textContent = "Belum ada video";
    dom.videoSeekBar.value = "0";
    dom.videoTimeReadout.textContent = "00:00 / 00:00";

    dom.detectVideoBtn.disabled = true;
    setDetectVideoButtonState("idle");
    dom.playPauseVideoBtn.disabled = true;
    dom.videoSeekBar.disabled = true;
    dom.videoStepSelect.disabled = true;
    dom.videoSpeedSelect.disabled = true;
    dom.videoSnapshotBtn.disabled = true;
    dom.clearVideoBtn.disabled = true;
    dom.ovVideoStatus.textContent = "Siap";
    dom.ovVideoStatus.classList.remove("active");
    updatePlayPauseButton(false);

    setSourceBadge("VIDEO MODE", false);
    updateResolutionHud(0, 0);
    clearOverlay();
    resetCurrentReadouts();
}

function captureVideoFrameBlob(videoEl, maxWidth = 640) {
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    if (!vw || !vh) return Promise.resolve(null);

    const scale = Math.min(1, maxWidth / vw);
    const cw = Math.max(1, Math.round(vw * scale));
    const ch = Math.max(1, Math.round(vh * scale));

    if (dom.captureCanvas.width !== cw || dom.captureCanvas.height !== ch) {
        dom.captureCanvas.width = cw;
        dom.captureCanvas.height = ch;
    }
    dom.captureCtx.drawImage(videoEl, 0, 0, cw, ch);

    return new Promise((resolve) => dom.captureCanvas.toBlob(resolve, "image/jpeg", 0.78));
}

// ========================
// STREAM INFERENCE LOOP (LIVE CAMERA)
// ========================
function startStreamDetectionLoop(videoEl, sourceLabel) {
    stopDetectionLoop();
    const token = state.sessionToken;
    state.framesInSecond = 0;
    state.lastFpsTick = performance.now();

    const step = async () => {
        if (token !== state.sessionToken) return;
        const isActiveCamera = state.activeView === "detect-camera" && state.cameraRunning;
        if (!isActiveCamera) return;

        await detectSingleMediaFrame(videoEl, sourceLabel, token);

        if (token === state.sessionToken) {
            state.loopTimerId = setTimeout(step, state.samplingIntervalMs);
        }
    };

    step();
}

function stopDetectionLoop() {
    if (state.loopTimerId) {
        clearTimeout(state.loopTimerId);
        state.loopTimerId = null;
    }
    state.inFlight = false;
}

async function detectSingleMediaFrame(videoEl, sourceLabel, expectedToken = state.sessionToken) {
    if (state.inFlight) return;

    state.inFlight = true;
    try {
        const blob = await captureVideoFrameBlob(videoEl, 640);
        if (!blob || expectedToken !== state.sessionToken) return;

        const result = await sendDetectionRequest(blob, "frame.jpg", false);
        if (expectedToken !== state.sessionToken) return;

        state.framesInSecond += 1;
        const now = performance.now();
        if (now - state.lastFpsTick >= 1000) {
            dom.fpsCounter.textContent = String(state.framesInSecond);
            state.framesInSecond = 0;
            state.lastFpsTick = now;
        }

        applyDetectionResult(result, videoEl, sourceLabel, false, true);
    } catch (err) {
        console.error("[FireSense] Frame detection error:", err);
    } finally {
        state.inFlight = false;
    }
}

async function sendDetectionRequest(fileOrBlob, filename, returnImage) {
    const params = new URLSearchParams({
        conf_threshold: state.confThreshold.toFixed(2),
        use_clahe: String(state.useClahe),
        return_image: String(returnImage),
    });

    const formData = new FormData();
    formData.append("file", fileOrBlob, filename);

    const t0 = performance.now();
    const res = await fetch(`${state.apiUrl}/detect?${params.toString()}`, {
        method: "POST",
        body: formData,
    });
    const rttMs = Math.round(performance.now() - t0);

    if (!res.ok) {
        const text = await res.text();
        throw new Error(`API error ${res.status}: ${text}`);
    }

    const data = await res.json();
    data._rttMs = rttMs;
    return data;
}

// ========================
// RESULT PROCESSING & UI
// ========================
function applyDetectionResult(data, mediaEl, sourceLabel, immediateIncidentLog, recordAnalytics = true) {
    if (!data || !data.success) return;

    const detections = Array.isArray(data.detections) ? data.detections : [];
    const summary = data.class_summary || {};
    const fire = summary.fire || 0;
    const smoke = summary.smoke || 0;

    const alertLevel = data.alert_level || (fire > 0 ? "CRITICAL" : smoke > 0 ? "WARNING" : "SAFE");
    const maxConf =
        typeof data.max_confidence === "number"
            ? data.max_confidence
            : detections.reduce((acc, d) => Math.max(acc, d.confidence || 0), 0);

    const latency = typeof data.inference_ms === "number" ? Math.round(data.inference_ms) : data._rttMs || 0;

    state.lastDetections = detections;
    state.lastImageSize = data.image_size || getMediaDimensions(mediaEl);
    state.lastAlertLevel = alertLevel;

    // Update detection sidebar KPIs
    dom.fireCount.textContent = String(fire);
    dom.smokeCount.textContent = String(smoke);
    dom.latencyValue.textContent = String(latency);
    dom.maxConfValue.textContent = `Maks ${Math.round(maxConf * 100)}%`;

    dom.kpiFireCard.classList.toggle("active-fire", fire > 0);
    dom.kpiSmokeCard.classList.toggle("active-smoke", smoke > 0);

    drawOverlayDetections(mediaEl, detections, state.lastImageSize);
    updateThreatIndicators(alertLevel, fire, smoke, maxConf);
    renderActiveDetections(detections, state.lastImageSize);

    if (recordAnalytics) {
        recordTelemetryPoint(fire, smoke, latency);
    }

    if (alertLevel === "CRITICAL" || alertLevel === "WARNING") {
        if (state.alarmEnabled) {
            playAlarmTone(alertLevel, false);
        }

        if (recordAnalytics) {
            const now = Date.now();
            const cooldownElapsed = now - state.lastAutoSnapshotAt >= 4000;
            if (state.autoSnapshot && (immediateIncidentLog || cooldownElapsed)) {
                state.lastAutoSnapshotAt = now;
                recordIncident({
                    source: sourceLabel,
                    level: alertLevel,
                    fire,
                    smoke,
                    maxConf,
                    latency,
                    mediaEl,
                    detections,
                });
            }
        }
    } else if (state.alarmPlaying) {
        stopAlarmAudio();
    }
}

function updateThreatIndicators(level, fire, smoke, maxConf) {
    const classes = ["state-safe", "state-warning", "state-critical"];
    dom.threatBanner.classList.remove(...classes);
    dom.mobileThreatPill.classList.remove(...classes);
    dom.stageFrame.classList.remove(...classes);
    dom.stageAlertStrip.classList.remove("level-warning", "level-critical");

    if (level === "CRITICAL") {
        dom.threatBanner.classList.add("state-critical");
        dom.mobileThreatPill.classList.add("state-critical");
        dom.mobileThreatPill.textContent = "Bahaya";
        dom.stageFrame.classList.add("state-critical");
        dom.threatLabel.textContent = `Bahaya Kebakaran: ${fire} Api${smoke > 0 ? `, ${smoke} Asap` : ""}`;
        dom.stageAlertStrip.classList.remove("hidden");
        dom.stageAlertStrip.classList.add("level-critical");
        dom.stageAlertText.textContent = `BAHAYA: ${fire} TITIK API TERDETEKSI (CONF ${Math.round(maxConf * 100)}%)`;
    } else if (level === "WARNING") {
        dom.threatBanner.classList.add("state-warning");
        dom.mobileThreatPill.classList.add("state-warning");
        dom.mobileThreatPill.textContent = "Waspada";
        dom.stageFrame.classList.add("state-warning");
        dom.threatLabel.textContent = `Waspada: ${smoke} Asap Terdeteksi`;
        dom.stageAlertStrip.classList.remove("hidden");
        dom.stageAlertStrip.classList.add("level-warning");
        dom.stageAlertText.textContent = `WASPADA: ${smoke} OBJEK ASAP TERDETEKSI (CONF ${Math.round(maxConf * 100)}%)`;
    } else {
        dom.threatBanner.classList.add("state-safe");
        dom.mobileThreatPill.classList.add("state-safe");
        dom.mobileThreatPill.textContent = "Aman";
        dom.stageFrame.classList.add("state-safe");
        dom.threatLabel.textContent = "Aman: Tidak ada ancaman";
        dom.stageAlertStrip.classList.add("hidden");
    }
}

function resetCurrentReadouts() {
    stopAlarmAudio();
    state.lastDetections = [];
    state.lastAlertLevel = "SAFE";
    dom.fireCount.textContent = "0";
    dom.smokeCount.textContent = "0";
    dom.latencyValue.textContent = "0";
    dom.fpsCounter.textContent = "0";
    dom.maxConfValue.textContent = "Maks 0%";
    dom.kpiFireCard.classList.remove("active-fire");
    dom.kpiSmokeCard.classList.remove("active-smoke");
    updateThreatIndicators("SAFE", 0, 0, 0);
    renderActiveDetections([], { width: 0, height: 0 });
}

function renderActiveDetections(detections, imgSize) {
    dom.totalDetectionsPill.textContent = String(detections.length);

    if (!detections.length) {
        dom.detectionList.innerHTML =
            '<div class="empty-state-compact">Belum ada objek api atau asap yang terdeteksi.</div>';
        return;
    }

    const totalArea = Math.max(1, (imgSize.width || 1) * (imgSize.height || 1));
    dom.detectionList.innerHTML = detections
        .map((det) => {
            const cls = (det.class || "other").toLowerCase();
            const tagClass = cls === "fire" ? "fire" : cls === "smoke" ? "smoke" : "other";
            const confPct = Math.round((det.confidence || 0) * 100);
            const b = det.bbox || { x1: 0, y1: 0, x2: 0, y2: 0 };
            const areaPct =
                typeof det.area_ratio === "number"
                    ? (det.area_ratio * 100).toFixed(1)
                    : ((((b.x2 - b.x1) * (b.y2 - b.y1)) / totalArea) * 100).toFixed(1);

            return `
                <div class="det-item">
                    <div class="det-item-top">
                        <span class="class-tag ${tagClass}">${escapeHtml(cls)}</span>
                        <span class="det-conf mono">${confPct}%</span>
                    </div>
                    <div class="det-bar-bg">
                        <div class="det-bar-fill ${tagClass}" style="width: ${Math.min(100, confPct)}%"></div>
                    </div>
                    <div class="det-coords">
                        <span>Cakupan area</span>
                        <span class="mono">${areaPct}%</span>
                    </div>
                </div>
            `;
        })
        .join("");
}

// ========================
// EXACT BOUNDING BOX OVERLAY
// ========================
function getMediaDimensions(mediaEl) {
    if (!mediaEl) return { width: 0, height: 0 };
    if (mediaEl.tagName === "VIDEO") {
        return { width: mediaEl.videoWidth || 0, height: mediaEl.videoHeight || 0 };
    }
    return { width: mediaEl.naturalWidth || 0, height: mediaEl.naturalHeight || 0 };
}

function computeContainedRect(boxW, boxH, mediaW, mediaH) {
    if (!boxW || !boxH || !mediaW || !mediaH) {
        return { x: 0, y: 0, width: boxW, height: boxH };
    }
    const boxAspect = boxW / boxH;
    const mediaAspect = mediaW / mediaH;

    let renderW;
    let renderH;
    let offsetX;
    let offsetY;

    if (mediaAspect > boxAspect) {
        renderW = boxW;
        renderH = boxW / mediaAspect;
        offsetX = 0;
        offsetY = (boxH - renderH) / 2;
    } else {
        renderH = boxH;
        renderW = boxH * mediaAspect;
        offsetX = (boxW - renderW) / 2;
        offsetY = 0;
    }
    return { x: offsetX, y: offsetY, width: renderW, height: renderH };
}

function syncOverlayCanvasSize() {
    const rect = dom.stageFrame.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));

    if (dom.overlayCanvas.width !== Math.round(w * dpr) || dom.overlayCanvas.height !== Math.round(h * dpr)) {
        dom.overlayCanvas.width = Math.round(w * dpr);
        dom.overlayCanvas.height = Math.round(h * dpr);
    }
    dom.overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { width: w, height: h };
}

function clearOverlay() {
    const { width, height } = syncOverlayCanvasSize();
    dom.overlayCtx.clearRect(0, 0, width, height);
}

function drawOverlayDetections(mediaEl, detections, imageSize) {
    const { width: boxW, height: boxH } = syncOverlayCanvasSize();
    const ctx = dom.overlayCtx;
    ctx.clearRect(0, 0, boxW, boxH);

    if (!detections || !detections.length) return;

    const mediaDims = getMediaDimensions(mediaEl);
    const srcW = imageSize?.width || mediaDims.width;
    const srcH = imageSize?.height || mediaDims.height;
    if (!srcW || !srcH) return;

    const rendered = computeContainedRect(boxW, boxH, mediaDims.width || srcW, mediaDims.height || srcH);
    drawBoxesOnContext(ctx, detections, srcW, srcH, rendered);
}

function drawBoxesOnContext(ctx, detections, srcW, srcH, targetRect) {
    const scaleX = targetRect.width / srcW;
    const scaleY = targetRect.height / srcH;

    detections.forEach((det) => {
        const cls = (det.class || "object").toLowerCase();
        const isFire = cls === "fire";
        const isSmoke = cls === "smoke";

        const strokeColor = isFire ? "#d9381e" : isSmoke ? "#387899" : "#1b6b4a";
        const fillColor = isFire
            ? "rgba(217, 56, 30, 0.14)"
            : isSmoke
              ? "rgba(56, 120, 153, 0.14)"
              : "rgba(27, 107, 74, 0.14)";

        const x = targetRect.x + det.bbox.x1 * scaleX;
        const y = targetRect.y + det.bbox.y1 * scaleY;
        const w = (det.bbox.x2 - det.bbox.x1) * scaleX;
        const h = (det.bbox.y2 - det.bbox.y1) * scaleY;

        ctx.fillStyle = fillColor;
        ctx.fillRect(x, y, w, h);

        ctx.lineWidth = 2.2;
        ctx.strokeStyle = strokeColor;
        ctx.strokeRect(x, y, w, h);

        const label = cls.toUpperCase();
        ctx.font = '700 12px "IBM Plex Mono", monospace';
        const metrics = ctx.measureText(label);
        const padX = 8;
        const pillH = 22;
        const pillW = metrics.width + padX * 2;

        const pillX = Math.max(targetRect.x, Math.min(targetRect.x + targetRect.width - pillW, x));
        const pillY = y - pillH - 4 >= targetRect.y ? y - pillH - 4 : y + 4;

        ctx.fillStyle = strokeColor;
        ctx.fillRect(pillX, pillY, pillW, pillH);

        ctx.fillStyle = "#ffffff";
        ctx.textBaseline = "middle";
        ctx.fillText(label, pillX + padX, pillY + pillH / 2 + 0.5);
    });
}

function handleViewportResize() {
    if (state.activeView.startsWith("detect-")) {
        const activeMedia =
            state.mode === "camera"
                ? dom.webcamVideo
                : state.mode === "image"
                  ? dom.uploadedImage
                  : dom.uploadedVideo;

        if (state.lastDetections.length) {
            drawOverlayDetections(activeMedia, state.lastDetections, state.lastImageSize);
        } else {
            clearOverlay();
        }
    } else if (state.activeView === "telemetry") {
        drawTelemetryChart();
    } else if (state.activeView === "analytics") {
        drawTrainingCurveChart();
    }
}

// ========================
// AUDIO ALARM
// ========================
function syncAlarmButtonState() {
    if (!dom.testAlarmBtn) return;
    dom.testAlarmBtn.textContent = state.alarmPlaying ? "Hentikan Suara Alarm" : "Uji Suara Alarm";
}

function ensureAlarmAudio() {
    if (!state.alarmAudio) {
        const audio = new Audio(ALARM_SOUND_URL);
        audio.preload = "auto";
        audio.addEventListener("ended", () => {
            state.alarmPlaying = false;
            syncAlarmButtonState();
        });
        audio.addEventListener("pause", () => {
            state.alarmPlaying = false;
            syncAlarmButtonState();
        });
        state.alarmAudio = audio;
    }
    return state.alarmAudio;
}

function primeAlarmAudio() {
    const audio = ensureAlarmAudio();
    if (!audio.paused || state.alarmPlaying) return;
    audio.muted = true;
    const playPromise = audio.play();
    if (playPromise && typeof playPromise.then === "function") {
        playPromise
            .then(() => {
                if (!state.alarmPlaying) {
                    audio.pause();
                    audio.currentTime = 0;
                }
                audio.muted = false;
            })
            .catch(() => {
                audio.muted = false;
            });
    } else {
        audio.muted = false;
    }
}

function stopAlarmAudio() {
    const audio = state.alarmAudio;
    if (audio) {
        audio.pause();
        audio.currentTime = 0;
    }
    state.alarmPlaying = false;
    syncAlarmButtonState();
}

function playAlarmTone(level, isManualTest) {
    const audio = ensureAlarmAudio();

    if (isManualTest && state.alarmPlaying && !audio.paused) {
        stopAlarmAudio();
        return;
    }

    const targetVolume = level === "CRITICAL" ? 1.0 : 0.7;
    audio.volume = targetVolume;

    if (!isManualTest) {
        if (!audio.paused && !audio.ended) return;
        const nowMs = Date.now();
        if (nowMs - state.lastAlarmAt < 1500) return;
        state.lastAlarmAt = nowMs;
    }

    audio.muted = false;
    audio.currentTime = 0;
    const playPromise = audio.play();
    if (playPromise && typeof playPromise.then === "function") {
        playPromise
            .then(() => {
                state.alarmPlaying = true;
                syncAlarmButtonState();
            })
            .catch(() => {
                state.alarmPlaying = false;
                syncAlarmButtonState();
            });
    } else {
        state.alarmPlaying = true;
        syncAlarmButtonState();
    }
}

// ========================
// SNAPSHOTS & INCIDENT LOG
// ========================
function renderAnnotatedDataUrl(mediaEl, srcW, srcH, detections, maxWidth = 720) {
    if (!mediaEl || !srcW || !srcH) return null;
    const scale = Math.min(1, maxWidth / srcW);
    const outW = Math.max(1, Math.round(srcW * scale));
    const outH = Math.max(1, Math.round(srcH * scale));

    const canvas = document.createElement("canvas");
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(mediaEl, 0, 0, outW, outH);

    if (detections && detections.length) {
        const detSrcW = state.lastImageSize.width || srcW;
        const detSrcH = state.lastImageSize.height || srcH;
        drawBoxesOnContext(ctx, detections, detSrcW, detSrcH, {
            x: 0,
            y: 0,
            width: outW,
            height: outH,
        });
    }
    return canvas.toDataURL("image/jpeg", 0.84);
}

function captureManualSnapshot(sourceLabel) {
    const mediaEl = state.mode === "camera" ? dom.webcamVideo : dom.uploadedVideo;
    const dims = getMediaDimensions(mediaEl);
    if (!dims.width || !dims.height) return;

    const fire = Number(dom.fireCount.textContent) || 0;
    const smoke = Number(dom.smokeCount.textContent) || 0;
    const maxConf = state.lastDetections.reduce((m, d) => Math.max(m, d.confidence || 0), 0);
    const latency = Number(dom.latencyValue.textContent) || 0;

    const entry = recordIncident({
        source: `${sourceLabel} (Manual)`,
        level: state.lastAlertLevel,
        fire,
        smoke,
        maxConf,
        latency,
        mediaEl,
        detections: state.lastDetections,
        maxWidth: 1280,
    });

    if (entry && entry.snapshot) {
        openSnapshotModal(entry);
    }
}

function recordIncident({ source, level, fire, smoke, maxConf, latency, mediaEl, detections, maxWidth = 760 }) {
    const dims = getMediaDimensions(mediaEl);
    const snapshot = dims.width && dims.height
        ? renderAnnotatedDataUrl(mediaEl, dims.width, dims.height, detections, maxWidth)
        : null;

    const now = new Date();
    const entry = {
        id: `${now.getTime()}-${Math.random().toString(36).slice(2, 6)}`,
        timestampIso: now.toISOString(),
        timestampLocal: now.toLocaleTimeString("id-ID", { hour12: false }),
        source,
        level,
        fire,
        smoke,
        maxConf: Number(maxConf.toFixed(4)),
        latencyMs: latency,
        snapshot,
    };

    state.incidents.unshift(entry);
    if (state.incidents.length > 100) {
        state.incidents.pop();
    }

    dom.incidentCountBadge.textContent = String(state.incidents.length);
    dom.ovTotalIncidents.textContent = String(state.incidents.length);
    renderIncidentTable();
    renderOverviewIncidents();
    return entry;
}

function renderIncidentTable() {
    const filtered = state.incidents.filter((item) => {
        if (state.incidentFilter === "ALL") return true;
        return item.level === state.incidentFilter;
    });

    if (!filtered.length) {
        dom.incidentTableBody.innerHTML =
            '<tr class="empty-row"><td colspan="8">Belum ada insiden yang sesuai filter saat ini.</td></tr>';
        return;
    }

    dom.incidentTableBody.innerHTML = filtered
        .map((item) => {
            const levelText =
                item.level === "CRITICAL"
                    ? "BAHAYA API"
                    : item.level === "WARNING"
                      ? "WASPADA ASAP"
                      : "AMAN";
            const thumbCell = item.snapshot
                ? `<button type="button" class="snap-thumb-btn" data-incident-id="${item.id}" title="Lihat snapshot">
                        <img src="${item.snapshot}" alt="Snapshot ${item.timestampLocal}">
                   </button>`
                : '<span class="mono">-</span>';

            return `
                <tr>
                    <td class="mono">${escapeHtml(item.timestampLocal)}</td>
                    <td><strong>${escapeHtml(item.source)}</strong></td>
                    <td><span class="level-badge ${item.level}">${levelText}</span></td>
                    <td class="mono text-fire">${item.fire}</td>
                    <td class="mono text-smoke">${item.smoke}</td>
                    <td class="mono">${Math.round(item.maxConf * 100)}%</td>
                    <td class="mono text-muted-cell">${item.latencyMs} ms</td>
                    <td class="col-action">${thumbCell}</td>
                </tr>
            `;
        })
        .join("");

    bindSnapshotThumbHandlers(dom.incidentTableBody);
}

function renderOverviewIncidents() {
    const recent = state.incidents.slice(0, 5);
    if (!recent.length) {
        dom.overviewIncidentsBody.innerHTML =
            '<tr class="empty-row"><td colspan="6">Belum ada insiden terekam. Buka Live Camera, Upload Gambar, atau Upload Video untuk memulai deteksi.</td></tr>';
        return;
    }

    dom.overviewIncidentsBody.innerHTML = recent
        .map((item) => {
            const levelText =
                item.level === "CRITICAL"
                    ? "BAHAYA API"
                    : item.level === "WARNING"
                      ? "WASPADA ASAP"
                      : "AMAN";
            const thumbCell = item.snapshot
                ? `<button type="button" class="snap-thumb-btn" data-incident-id="${item.id}" title="Lihat snapshot">
                        <img src="${item.snapshot}" alt="Snapshot ${item.timestampLocal}">
                   </button>`
                : '<span class="mono">-</span>';

            return `
                <tr>
                    <td class="mono">${escapeHtml(item.timestampLocal)}</td>
                    <td><strong>${escapeHtml(item.source)}</strong></td>
                    <td><span class="level-badge ${item.level}">${levelText}</span></td>
                    <td class="mono"><span class="text-fire">${item.fire}</span> / <span class="text-smoke">${item.smoke}</span></td>
                    <td class="mono">${Math.round(item.maxConf * 100)}%</td>
                    <td class="col-action">${thumbCell}</td>
                </tr>
            `;
        })
        .join("");

    bindSnapshotThumbHandlers(dom.overviewIncidentsBody);
}

function bindSnapshotThumbHandlers(container) {
    container.querySelectorAll(".snap-thumb-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            const incident = state.incidents.find((x) => x.id === btn.dataset.incidentId);
            if (incident && incident.snapshot) openSnapshotModal(incident);
        });
    });
}

function openSnapshotModal(incident) {
    dom.snapshotModalImg.src = incident.snapshot;
    dom.snapshotModalMeta.textContent =
        `Waktu: ${incident.timestampLocal} | Sumber: ${incident.source} | Level: ${incident.level} | Api: ${incident.fire} | Asap: ${incident.smoke} | Conf: ${Math.round(incident.maxConf * 100)}%`;
    dom.downloadSnapshotLink.href = incident.snapshot;
    dom.downloadSnapshotLink.download = `firesense-${incident.timestampLocal.replace(/[:.]/g, "-")}.jpg`;
    dom.snapshotModal.classList.remove("hidden");
}

function closeSnapshotModal() {
    dom.snapshotModal.classList.add("hidden");
}

function exportIncidentsCsv() {
    if (!state.incidents.length) return;
    const headers = ["timestamp_iso", "time_local", "source", "alert_level", "fire_count", "smoke_count", "max_confidence", "latency_ms"];
    const rows = state.incidents.map((i) => [
        i.timestampIso,
        i.timestampLocal,
        `"${String(i.source).replace(/"/g, '""')}"`,
        i.level,
        i.fire,
        i.smoke,
        i.maxConf,
        i.latencyMs,
    ]);
    const csv = [headers.join(","), ...rows.map((r) => r.join(","))].join("\n");
    downloadTextFile(csv, "firesense-incident-log.csv", "text/csv;charset=utf-8;");
}

function exportIncidentsJson() {
    if (!state.incidents.length) return;
    const clean = state.incidents.map(({ snapshot, ...rest }) => rest);
    downloadTextFile(JSON.stringify(clean, null, 2), "firesense-incident-log.json", "application/json");
}

function downloadTextFile(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 500);
}

function clearIncidents() {
    state.incidents = [];
    dom.incidentCountBadge.textContent = "0";
    dom.ovTotalIncidents.textContent = "0";
    renderIncidentTable();
    renderOverviewIncidents();
}

// ========================
// TELEMETRY & ANALYTICS CHARTS
// ========================
function recordTelemetryPoint(fire, smoke, latencyMs) {
    state.sessionFrames += 1;
    state.peakFire = Math.max(state.peakFire, fire);
    state.peakSmoke = Math.max(state.peakSmoke, smoke);
    state.latencySum += latencyMs;

    const label = new Date().toLocaleTimeString("id-ID", {
        hour12: false,
        minute: "2-digit",
        second: "2-digit",
    });

    state.telemetrySeries.push({ label, fire, smoke });
    if (state.telemetrySeries.length > 30) {
        state.telemetrySeries.shift();
    }

    dom.statFramesAnalyzed.textContent = String(state.sessionFrames);
    dom.statPeakFire.textContent = String(state.peakFire);
    dom.statPeakSmoke.textContent = String(state.peakSmoke);
    dom.statAvgLatency.textContent = `${Math.round(state.latencySum / state.sessionFrames)} ms`;

    // Sync overview KPI cards
    dom.ovPeakFire.textContent = String(state.peakFire);
    dom.ovPeakSmoke.textContent = String(state.peakSmoke);
    dom.ovFireCard.classList.toggle("highlight-fire", state.peakFire > 0);
    dom.ovSmokeCard.classList.toggle("highlight-smoke", state.peakSmoke > 0);

    if (state.activeView === "telemetry") {
        drawTelemetryChart();
    }
}

function getThemeTokens() {
    const styles = getComputedStyle(document.documentElement);
    const read = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    return {
        isDark,
        grid: read("--chart-grid", isDark ? "rgba(190, 184, 172, 0.16)" : "rgba(94, 90, 81, 0.2)"),
        axis: read("--chart-axis", isDark ? "#9e978a" : "#5e5a51"),
        fire: read("--chart-fire", isDark ? "#e85d42" : "#b8321a"),
        fireFill: read("--chart-fire-fill", isDark ? "rgba(232, 93, 66, 0.16)" : "rgba(184, 50, 26, 0.12)"),
        smoke: read("--chart-smoke", isDark ? "#7bb8d6" : "#285e7a"),
        smokeFill: read("--chart-smoke-fill", isDark ? "rgba(123, 184, 214, 0.14)" : "rgba(40, 94, 122, 0.13)"),
    };
}

function applyTheme(theme, persist = false) {
    const isDark = theme === "dark";
    if (isDark) {
        document.documentElement.setAttribute("data-theme", "dark");
    } else {
        document.documentElement.removeAttribute("data-theme");
    }

    if (dom.themeToggleBtn) {
        dom.themeToggleBtn.setAttribute("aria-pressed", String(isDark));
        dom.themeToggleBtn.setAttribute("aria-label", isDark ? "Ubah ke mode terang" : "Ubah ke mode gelap");
    }
    if (dom.themeToggleLabel) {
        dom.themeToggleLabel.textContent = isDark ? "Terang" : "Gelap";
    }

    if (persist) {
        try {
            localStorage.setItem(STORAGE_KEY_THEME, isDark ? "dark" : "light");
        } catch {
            // Ignore storage errors
        }
    }

    if (dom.confusionMatrixContainer) {
        renderConfusionMatrix(state.modelMetrics);
    }
    if (state.activeView === "telemetry") {
        drawTelemetryChart();
    } else if (state.activeView === "analytics") {
        drawTrainingCurveChart();
    }
}

function initTheme() {
    let saved = "light";
    try {
        if (localStorage.getItem(STORAGE_KEY_THEME) === "dark") {
            saved = "dark";
        }
    } catch {
        // Ignore storage errors
    }
    applyTheme(saved, false);
}

function toggleTheme() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    applyTheme(isDark ? "light" : "dark", true);
}

function drawTelemetryChart() {
    const canvas = dom.telemetryChart;
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(rect.width);
    const h = Math.round(rect.height);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const theme = getThemeTokens();
    const pad = { top: 16, right: 18, bottom: 32, left: 42 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    const data = state.telemetrySeries;
    const maxVal = Math.max(4, ...data.map((d) => Math.max(d.fire, d.smoke)));

    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const steps = 4;
    for (let i = 0; i <= steps; i++) {
        const y = pad.top + (plotH / steps) * i;
        const val = Math.round(maxVal - (maxVal / steps) * i);
        ctx.strokeStyle = theme.grid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(w - pad.right, y);
        ctx.stroke();

        ctx.fillStyle = theme.axis;
        ctx.fillText(String(val), pad.left - 10, y);
    }

    if (!data.length) {
        ctx.textAlign = "center";
        ctx.fillStyle = theme.axis;
        ctx.font = '500 13.5px "IBM Plex Sans", sans-serif';
        ctx.fillText(
            "Menunggu sampel inferensi dari Live Camera, Upload Gambar, atau Upload Video...",
            pad.left + plotW / 2,
            pad.top + plotH / 2
        );
        return;
    }

    const drawSeries = (key, stroke, fill) => {
        const points = data.map((d, idx) => {
            const x =
                data.length === 1
                    ? pad.left + plotW / 2
                    : pad.left + (idx / (data.length - 1)) * plotW;
            const y = pad.top + plotH - (d[key] / maxVal) * plotH;
            return { x, y };
        });

        ctx.beginPath();
        ctx.moveTo(points[0].x, pad.top + plotH);
        points.forEach((pt) => ctx.lineTo(pt.x, pt.y));
        ctx.lineTo(points[points.length - 1].x, pad.top + plotH);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();

        ctx.beginPath();
        points.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.fillStyle = stroke;
        points.forEach((pt) => {
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 2.8, 0, Math.PI * 2);
            ctx.fill();
        });
    };

    drawSeries("smoke", theme.smoke, theme.smokeFill);
    drawSeries("fire", theme.fire, theme.fireFill);

    ctx.fillStyle = theme.axis;
    ctx.font = '500 11.5px "IBM Plex Mono", monospace';
    ctx.textBaseline = "top";
    const labelIndices = data.length <= 2 ? [0, data.length - 1] : [0, Math.floor(data.length / 2), data.length - 1];
    labelIndices.forEach((idx) => {
        const x = data.length === 1 ? pad.left + plotW / 2 : pad.left + (idx / (data.length - 1)) * plotW;
        ctx.textAlign = idx === 0 ? "left" : idx === data.length - 1 ? "right" : "center";
        ctx.fillText(data[idx].label, x, pad.top + plotH + 10);
    });
}

function drawTrainingCurveChart() {
    const canvas = dom.trainingCurveChart;
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(rect.width);
    const h = Math.round(rect.height);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const theme = getThemeTokens();
    const history = state.modelMetrics?.history || FALLBACK_MODEL_METRICS.history;
    const pad = { top: 16, right: 18, bottom: 32, left: 48 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;
    const maxEpoch = history[history.length - 1]?.epoch || 74;

    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const maxY = 0.8;
    for (let i = 0; i <= 4; i++) {
        const val = maxY - (maxY / 4) * i;
        const y = pad.top + (plotH / 4) * i;
        ctx.strokeStyle = theme.grid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(w - pad.right, y);
        ctx.stroke();

        ctx.fillStyle = theme.axis;
        ctx.fillText(`${Math.round(val * 100)}%`, pad.left - 10, y);
    }

    const plotCurve = (key, color, fill) => {
        const pts = history.map((row) => ({
            x: pad.left + ((row.epoch - 1) / Math.max(1, maxEpoch - 1)) * plotW,
            y: pad.top + plotH - (Math.min(maxY, row[key] || 0) / maxY) * plotH,
        }));

        ctx.beginPath();
        ctx.moveTo(pts[0].x, pad.top + plotH);
        pts.forEach((p) => ctx.lineTo(p.x, p.y));
        ctx.lineTo(pts[pts.length - 1].x, pad.top + plotH);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();

        ctx.beginPath();
        pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.stroke();
    };

    plotCurve("map50", theme.fire, theme.fireFill);
    plotCurve("map50_95", theme.smoke, theme.smokeFill);

    ctx.fillStyle = theme.axis;
    ctx.font = '500 11.5px "IBM Plex Mono", monospace';
    ctx.textBaseline = "top";
    [1, Math.round(maxEpoch / 2), maxEpoch].forEach((ep, i) => {
        const x = pad.left + ((ep - 1) / Math.max(1, maxEpoch - 1)) * plotW;
        ctx.textAlign = i === 0 ? "left" : i === 2 ? "right" : "center";
        ctx.fillText(`Ep ${ep}`, x, pad.top + plotH + 10);
    });
}

function renderConfusionMatrix(data) {
    const cm = data?.confusion_matrix_normalized || FALLBACK_MODEL_METRICS.confusion_matrix_normalized;
    const labels = cm.labels || ["fire", "smoke", "background"];
    const matrix = cm.matrix || [];
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";

    const cellsHtml = [];
    cellsHtml.push('<div class="cm-head-cell">Pred \\ True</div>');
    labels.forEach((lbl) => {
        cellsHtml.push(`<div class="cm-head-cell">${escapeHtml(lbl)}</div>`);
    });

    matrix.forEach((row, rIdx) => {
        cellsHtml.push(`<div class="cm-row-label">${escapeHtml(labels[rIdx] || "")}</div>`);
        row.forEach((val, cIdx) => {
            const isDiagonal = rIdx === cIdx && rIdx < 2;
            let bg;
            let textColor;

            if (val <= 0) {
                bg = isDark ? "#24221f" : "#f2efe8";
                textColor = isDark ? "#beb8ac" : "#4a4740";
            } else if (isDiagonal) {
                if (val >= 0.45) {
                    bg = isDark ? "#1e5c41" : "#1b6b4a";
                    textColor = "#ffffff";
                } else {
                    bg = isDark ? "#162921" : "#e6f4ed";
                    textColor = isDark ? "#86d9b1" : "#15573c";
                }
            } else if (val >= 0.5) {
                bg = isDark ? "#9e2d18" : "#b8321a";
                textColor = "#ffffff";
            } else {
                bg = isDark ? "#3d211b" : "#faebe7";
                textColor = isDark ? "#f5b4a8" : "#911b12";
            }

            cellsHtml.push(
                `<div class="cm-cell" style="background:${bg}; color:${textColor}">${val.toFixed(2)}</div>`
            );
        });
    });

    dom.confusionMatrixContainer.innerHTML = `
        <div class="cm-grid">${cellsHtml.join("")}</div>
        <div class="cm-axis-note">
            <span>Diagonal hijau: akurasi prediksi benar per kelas</span>
            <span>Validasi best.pt (400 gambar)</span>
        </div>
    `;
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}
