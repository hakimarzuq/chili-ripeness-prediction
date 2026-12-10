const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB

const elements = {
  apiUrlInput: document.getElementById("apiUrlInput"),
  testConnBtn: document.getElementById("testConnBtn"),
  connTestStatus: document.getElementById("connTestStatus"),
  mockModeToggle: document.getElementById("mockModeToggle"),
  modeBadge: document.getElementById("modeBadge"),
  modeBadgeText: document.getElementById("modeBadgeText"),
  connectionHint: document.getElementById("connectionHint"),
  dropzone: document.getElementById("dropzone"),
  dropzoneEmpty: document.getElementById("dropzoneEmpty"),
  fileInput: document.getElementById("fileInput"),
  previewContainer: document.getElementById("previewContainer"),
  previewImage: document.getElementById("previewImage"),
  fileName: document.getElementById("fileName"),
  fileSpecs: document.getElementById("fileSpecs"),
  uploadAlert: document.getElementById("uploadAlert"),
  predictBtn: document.getElementById("predictBtn"),
  predictBtnText: document.getElementById("predictBtnText"),
  predictSpinner: document.getElementById("predictSpinner"),
  resetBtn: document.getElementById("resetBtn"),
  resultTiming: document.getElementById("resultTiming"),
  resultEmpty: document.getElementById("resultEmpty"),
  resultError: document.getElementById("resultError"),
  errorMessage: document.getElementById("errorMessage"),
  resultContent: document.getElementById("resultContent"),
  predictionBanner: document.getElementById("predictionBanner"),
  predictionLabel: document.getElementById("predictionLabel"),
  statusPill: document.getElementById("statusPill"),
  confidenceValue: document.getElementById("confidenceValue"),
  confidenceBar: document.getElementById("confidenceBar"),
  probabilitiesBlock: document.getElementById("probabilitiesBlock"),
  probabilitiesList: document.getElementById("probabilitiesList"),
  resultSource: document.getElementById("resultSource"),
};

let selectedFile = null;
let previewObjectUrl = null;
let isLoading = false;

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function normalizePercentage(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 0;
  const scaled = numeric <= 1 && numeric >= 0 ? numeric * 100 : numeric;
  return Math.min(Math.max(scaled, 0), 100);
}

function classifyLabelStyle(label) {
  const normalized = String(label || "").toLowerCase();
  if (
    normalized.includes("tidak matang") ||
    normalized.includes("belum matang") ||
    normalized.includes("mentah") ||
    normalized.includes("unripe")
  ) {
    return { bannerClass: "status-unripe", barClass: "is-unripe", pill: "Belum Siap Panen" };
  }
  if (normalized.includes("matang") || normalized.includes("ripe")) {
    return { bannerClass: "status-ripe", barClass: "is-ripe", pill: "Siap Panen" };
  }
  return { bannerClass: "status-neutral", barClass: "is-neutral", pill: "Hasil Model" };
}

function showUploadAlert(message) {
  elements.uploadAlert.textContent = message;
  elements.uploadAlert.classList.remove("hidden");
}

function hideUploadAlert() {
  elements.uploadAlert.textContent = "";
  elements.uploadAlert.classList.add("hidden");
}

function normalizePredictEndpoint(rawUrl) {
  const cleaned = String(rawUrl || "").trim().replace(/\/+$/, "");
  if (!cleaned) return "";
  try {
    const parsed = new URL(cleaned);
    if (parsed.pathname === "" || parsed.pathname === "/") {
      parsed.pathname = "/predict";
    } else if (parsed.pathname.endsWith("/health")) {
      parsed.pathname = parsed.pathname.replace(/\/health$/, "/predict");
    }
    return parsed.toString();
  } catch {
    return cleaned;
  }
}

function buildHealthEndpoint(rawUrl) {
  const predictUrl = normalizePredictEndpoint(rawUrl);
  if (!predictUrl) return "";
  try {
    const parsed = new URL(predictUrl);
    parsed.pathname = parsed.pathname.endsWith("/predict")
      ? parsed.pathname.replace(/\/predict$/, "/health")
      : "/health";
    return parsed.toString();
  } catch {
    return "";
  }
}

function buildFetchHeaders(url) {
  if (String(url).toLowerCase().includes("ngrok")) {
    return { "ngrok-skip-browser-warning": "true" };
  }
  return undefined;
}

function setConnTestStatus(message, statusClass) {
  if (!message) {
    elements.connTestStatus.textContent = "";
    elements.connTestStatus.className = "conn-status hidden";
    return;
  }
  elements.connTestStatus.textContent = message;
  elements.connTestStatus.className = `conn-status ${statusClass}`;
}

function updateConnectionUI() {
  const isMock = elements.mockModeToggle.checked;
  const normalizedUrl = normalizePredictEndpoint(elements.apiUrlInput.value);
  elements.apiUrlInput.disabled = isMock;
  elements.testConnBtn.disabled = isMock;

  if (isMock) {
    setConnTestStatus("", "");
  }

  elements.modeBadge.classList.toggle("is-mock", isMock);
  elements.modeBadge.classList.toggle("is-api", !isMock);
  elements.modeBadgeText.textContent = isMock
    ? "Mode Simulasi (Mock)"
    : "Mode API Backend";

  elements.connectionHint.textContent = isMock
    ? "Mode simulasi aktif untuk uji coba UI tanpa server. Matikan toggle di atas lalu isi URL backend lokal (http://localhost:8000/predict) atau URL Colab."
    : `Gambar akan dikirim ke ${normalizedUrl || "endpoint API"} melalui POST multipart/form-data (field: image).`;
}

function setResultView(state) {
  elements.resultEmpty.classList.toggle("hidden", state !== "empty");
  elements.resultError.classList.toggle("hidden", state !== "error");
  elements.resultContent.classList.toggle("hidden", state !== "result");
}

function setLoadingState(loading) {
  isLoading = loading;
  elements.predictSpinner.classList.toggle("hidden", !loading);
  elements.predictBtnText.textContent = loading ? "Memproses..." : "Prediksi Kematangan";
  elements.predictBtn.disabled = loading || !selectedFile;
  elements.resetBtn.disabled = loading || !selectedFile;
}

function clearPreviewObjectUrl() {
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }
}

function handleFileSelect(file) {
  hideUploadAlert();
  if (!file) return;

  if (!file.type || !file.type.startsWith("image/")) {
    showUploadAlert("Format file tidak didukung. Pilih file gambar (JPG, PNG, atau WebP).");
    return;
  }

  if (file.size > MAX_FILE_SIZE_BYTES) {
    showUploadAlert("Ukuran gambar melebihi batas 10 MB. Pilih gambar yang lebih kecil.");
    return;
  }

  clearPreviewObjectUrl();
  selectedFile = file;
  previewObjectUrl = URL.createObjectURL(file);

  elements.fileName.textContent = file.name;
  elements.fileSpecs.textContent = formatBytes(file.size);
  elements.previewImage.src = previewObjectUrl;

  elements.previewImage.onload = () => {
    const { naturalWidth, naturalHeight } = elements.previewImage;
    elements.fileSpecs.textContent = `${formatBytes(file.size)} • ${naturalWidth}×${naturalHeight} px`;
  };

  elements.dropzone.classList.add("has-image");
  elements.dropzoneEmpty.classList.add("hidden");
  elements.previewContainer.classList.remove("hidden");

  elements.predictBtn.disabled = false;
  elements.resetBtn.disabled = false;
  elements.resultTiming.textContent = "Siap diprediksi";
  setResultView("empty");
}

function resetAll() {
  if (isLoading) return;
  clearPreviewObjectUrl();
  selectedFile = null;
  elements.fileInput.value = "";
  elements.previewImage.removeAttribute("src");

  elements.dropzone.classList.remove("has-image");
  elements.dropzoneEmpty.classList.remove("hidden");
  elements.previewContainer.classList.add("hidden");

  hideUploadAlert();
  elements.predictBtn.disabled = true;
  elements.resetBtn.disabled = true;
  elements.resultTiming.textContent = "Menunggu input";
  setResultView("empty");
}

async function runMockPrediction(file) {
  const start = performance.now();
  await new Promise((resolve) => setTimeout(resolve, 450));

  // Estimasi demo sederhana dari warna gambar di canvas agar simulasi responsif terhadap foto
  let ripeScore = 78.5;
  try {
    const bitmap = await createImageBitmap(file);
    const canvas = document.createElement("canvas");
    const size = 32;
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap, 0, 0, size, size);
    bitmap.close();

    const { data } = ctx.getImageData(0, 0, size, size);
    let sumR = 0;
    let sumG = 0;
    const pixelCount = data.length / 4;
    for (let i = 0; i < data.length; i += 4) {
      sumR += data[i];
      sumG += data[i + 1];
    }
    const ratio = (sumR / pixelCount + 1) / (sumR / pixelCount + sumG / pixelCount + 2);
    ripeScore = Number(Math.min(Math.max(ratio * 100, 8), 96).toFixed(1));
  } catch {
    ripeScore = 84.2;
  }

  const unripeScore = Number((100 - ripeScore).toFixed(1));
  const isRipe = ripeScore >= 50;
  const elapsedMs = Math.round(performance.now() - start);

  return {
    prediction: isRipe ? "Matang" : "Tidak Matang",
    confidence: isRipe ? ripeScore : unripeScore,
    probabilities: {
      Matang: ripeScore,
      "Tidak Matang": unripeScore,
    },
    processing_time_ms: elapsedMs,
    sourceText: "Sumber: Mode Simulasi (Mock UI — bukan hasil model algoritma asli).",
  };
}

async function runApiPrediction(file, rawEndpoint) {
  const endpoint = normalizePredictEndpoint(rawEndpoint);
  const formData = new FormData();
  formData.append("image", file);

  const start = performance.now();
  const headers = buildFetchHeaders(endpoint);
  const response = await fetch(endpoint, {
    method: "POST",
    body: formData,
    ...(headers ? { headers } : {}),
  });

  if (!response.ok) {
    let serverDetail = "";
    try {
      const errJson = await response.json();
      serverDetail = errJson.detail || errJson.message || "";
    } catch {
      serverDetail = await response.text().catch(() => "");
    }
    throw new Error(
      `Server mengembalikan status ${response.status}${serverDetail ? `: ${serverDetail}` : ""}`
    );
  }

  const data = await response.json();
  const prediction = data.prediction ?? data.label ?? data.class;
  if (!prediction) {
    throw new Error("Respons JSON backend tidak memiliki field 'prediction'.");
  }

  const elapsedMs =
    typeof data.processing_time_ms === "number"
      ? Math.round(data.processing_time_ms)
      : Math.round(performance.now() - start);

  return {
    prediction: String(prediction),
    confidence: normalizePercentage(data.confidence ?? data.score ?? 0),
    probabilities: data.probabilities || data.scores || null,
    processing_time_ms: elapsedMs,
    sourceText: `Sumber: API Backend (${endpoint})`,
  };
}

function renderPredictionResult(result) {
  const style = classifyLabelStyle(result.prediction);
  const confidencePct = normalizePercentage(result.confidence);

  elements.predictionBanner.className = `prediction-banner ${style.bannerClass}`;
  elements.predictionLabel.textContent = result.prediction;
  elements.statusPill.textContent = style.pill;

  elements.confidenceValue.textContent = `${confidencePct.toFixed(1)}%`;
  elements.confidenceBar.className = `progress-fill ${style.barClass}`;
  elements.confidenceBar.style.width = `${confidencePct.toFixed(1)}%`;

  elements.probabilitiesList.replaceChildren();
  if (result.probabilities && typeof result.probabilities === "object") {
    const entries = Object.entries(result.probabilities).sort(
      (a, b) => normalizePercentage(b[1]) - normalizePercentage(a[1])
    );

    if (entries.length > 0) {
      for (const [label, rawValue] of entries) {
        const pct = normalizePercentage(rawValue);
        const li = document.createElement("li");
        li.className = "prob-item";

        const topRow = document.createElement("div");
        topRow.className = "prob-item-top";

        const nameSpan = document.createElement("span");
        nameSpan.textContent = label;

        const valSpan = document.createElement("span");
        valSpan.textContent = `${pct.toFixed(1)}%`;

        topRow.append(nameSpan, valSpan);

        const track = document.createElement("div");
        track.className = "prob-mini-track";

        const fill = document.createElement("div");
        fill.className = "prob-mini-fill";
        fill.style.width = `${pct.toFixed(1)}%`;
        track.appendChild(fill);

        li.append(topRow, track);
        elements.probabilitiesList.appendChild(li);
      }
      elements.probabilitiesBlock.classList.remove("hidden");
    } else {
      elements.probabilitiesBlock.classList.add("hidden");
    }
  } else {
    elements.probabilitiesBlock.classList.add("hidden");
  }

  elements.resultTiming.textContent = `Selesai dalam ${result.processing_time_ms} ms`;
  elements.resultSource.textContent = result.sourceText;
  setResultView("result");
}

async function testBackendConnection() {
  if (elements.mockModeToggle.checked) return;

  const healthUrl = buildHealthEndpoint(elements.apiUrlInput.value);
  if (!healthUrl || !/^https?:\/\//i.test(healthUrl)) {
    setConnTestStatus(
      "Masukkan URL valid yang diawali http:// atau https:// (contoh: http://localhost:8000/predict atau https://xxxx.trycloudflare.com/predict).",
      "is-fail"
    );
    return;
  }

  elements.testConnBtn.disabled = true;
  setConnTestStatus(`Menguji koneksi ke ${healthUrl}...`, "is-checking");

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 10000);

  try {
    const headers = buildFetchHeaders(healthUrl);
    const response = await fetch(healthUrl, {
      method: "GET",
      signal: controller.signal,
      ...(headers ? { headers } : {}),
    });

    if (!response.ok) {
      setConnTestStatus(
        `Server merespons status ${response.status} pada ${healthUrl}.`,
        "is-fail"
      );
      return;
    }

    const data = await response.json().catch(() => ({}));
    const runtimeLabel = data.runtime ? ` (${data.runtime})` : "";
    setConnTestStatus(
      `Terhubung${runtimeLabel}! Server siap menerima prediksi.`,
      "is-ok"
    );
  } catch (error) {
    const reason =
      error.name === "AbortError"
        ? "Waktu koneksi habis (timeout)."
        : "Pastikan backend lokal sudah berjalan (uvicorn) atau Cell 7 di Google Colab sedang berjalan, dan URL sudah benar.";
    setConnTestStatus(`Gagal terhubung ke ${healthUrl}. ${reason}`, "is-fail");
  } finally {
    clearTimeout(timeoutId);
    elements.testConnBtn.disabled = elements.mockModeToggle.checked;
  }
}

async function handlePredictClick() {
  if (!selectedFile || isLoading) return;

  const isMock = elements.mockModeToggle.checked;
  const endpoint = normalizePredictEndpoint(elements.apiUrlInput.value);

  if (!isMock && !endpoint) {
    elements.errorMessage.textContent =
      "URL endpoint API tidak boleh kosong saat Mode Simulasi dimatikan.";
    setResultView("error");
    return;
  }

  setLoadingState(true);
  elements.resultTiming.textContent = "Sedang menganalisis...";

  try {
    const result = isMock
      ? await runMockPrediction(selectedFile)
      : await runApiPrediction(selectedFile, endpoint);
    renderPredictionResult(result);
  } catch (error) {
    const isNetworkError = error instanceof TypeError;
    elements.errorMessage.textContent = isNetworkError
      ? `Tidak dapat terhubung ke server API (${endpoint}).\nPastikan backend lokal / Google Colab sudah berjalan dan mengaktifkan CORS, atau aktifkan Mode Simulasi (Mock) untuk menguji tampilan.`
      : error.message;
    elements.resultTiming.textContent = "Prediksi gagal";
    setResultView("error");
  } finally {
    setLoadingState(false);
  }
}

// Event Listeners
elements.mockModeToggle.addEventListener("change", updateConnectionUI);
elements.apiUrlInput.addEventListener("input", () => {
  setConnTestStatus("", "");
  updateConnectionUI();
});
elements.testConnBtn.addEventListener("click", testBackendConnection);

elements.dropzone.addEventListener("click", () => {
  elements.fileInput.click();
});

elements.dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    elements.fileInput.click();
  }
});

elements.fileInput.addEventListener("change", (event) => {
  const [file] = event.target.files || [];
  handleFileSelect(file);
});

elements.dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  elements.dropzone.classList.add("is-dragover");
});

elements.dropzone.addEventListener("dragleave", () => {
  elements.dropzone.classList.remove("is-dragover");
});

elements.dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  elements.dropzone.classList.remove("is-dragover");
  const [file] = event.dataTransfer.files || [];
  handleFileSelect(file);
});

elements.predictBtn.addEventListener("click", handlePredictClick);
elements.resetBtn.addEventListener("click", resetAll);

updateConnectionUI();
