(() => {
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  const navLinkItems = document.querySelectorAll(".nav-link");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const previewStage = document.getElementById("previewStage");
  const previewImage = document.getElementById("previewImage");
  const fileMeta = document.getElementById("fileMeta");
  const scanOverlay = document.getElementById("scanOverlay");
  const scanStatusText = document.getElementById("scanStatusText");

  const sampleNormalBtn = document.getElementById("sampleNormalBtn");
  const samplePneumoniaBtn = document.getElementById("samplePneumoniaBtn");

  const uploadForm = document.getElementById("uploadForm");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const btnSpinner = document.getElementById("btnSpinner");
  const changeFileBtn = document.getElementById("changeFileBtn");
  const clearBtn = document.getElementById("clearBtn");

  const errorBanner = document.getElementById("errorBanner");
  const errorText = document.getElementById("errorText");

  const resultPlaceholder = document.getElementById("resultPlaceholder");
  const resultLoading = document.getElementById("resultLoading");
  const resultContent = document.getElementById("resultContent");
  const stepValidate = document.getElementById("stepValidate");
  const stepScreen = document.getElementById("stepScreen");
  const stepInfer = document.getElementById("stepInfer");

  const diagnosisBanner = document.getElementById("diagnosisBanner");
  const diagnosisTitle = document.getElementById("diagnosisTitle");
  const confidencePill = document.getElementById("confidencePill");
  const uncertaintyBox = document.getElementById("uncertaintyBox");
  const uncertaintyLabel = document.getElementById("uncertaintyLabel");
  const uncertaintyMessage = document.getElementById("uncertaintyMessage");
  const pneumoniaProbText = document.getElementById("pneumoniaProbText");
  const normalProbText = document.getElementById("normalProbText");
  const pneumoniaMeter = document.getElementById("pneumoniaMeter");
  const rawResultText = document.getElementById("rawResultText");
  const analyzedFilename = document.getElementById("analyzedFilename");
  const screenedTimestamp = document.getElementById("screenedTimestamp");
  const dbSavedText = document.getElementById("dbSavedText");

  const downloadReportBtn = document.getElementById("downloadReportBtn");
  const printReportBtn = document.getElementById("printReportBtn");

  const modelStatusPill = document.getElementById("modelStatusPill");
  const dbStatusPill = document.getElementById("dbStatusPill");
  const historyList = document.getElementById("historyList");
  const refreshHistoryBtn = document.getElementById("refreshHistoryBtn");

  let selectedFile = null;
  let selectedSource = "upload";
  let currentObjectUrl = null;
  let lastResultPayload = null;
  let loadingStepTimer = null;

  const ALLOWED_EXT = new Set(["png", "jpg", "jpeg", "bmp", "webp"]);
  const MAX_BYTES = 16 * 1024 * 1024;

  const SAMPLE_CONFIG = {
    normal: {
      url: "/static/samples/sample_normal.jpg",
      filename: "sample_normal_pa_xray.jpg",
      credit: "CC0 Public Domain (Wikimedia Commons — Mikael Häggström)",
    },
    pneumonia: {
      url: "/static/samples/sample_pneumonia.jpg",
      filename: "sample_pneumonia_viral_xray.jpg",
      credit: "CC0 Public Domain (Wikimedia Commons — Jmarchn)",
    },
  };

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatDateTime(isoString) {
    if (!isoString) return "Just now";
    const dt = new Date(isoString);
    if (Number.isNaN(dt.getTime())) return "Unknown time";
    return dt.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function showError(message) {
    errorText.textContent = message;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.hidden = true;
    errorText.textContent = "";
  }

  function setStatusPill(pill, dotClass, label) {
    pill.innerHTML = `<span class="dot ${dotClass}"></span><span>${escapeHtml(label)}</span>`;
  }

  async function checkHealth() {
    try {
      const res = await fetch("/health", { credentials: "same-origin" });
      const data = await res.json();
      if (data.model_loaded) {
        setStatusPill(modelStatusPill, "dot-ok", "CNN Model Ready");
      } else {
        setStatusPill(modelStatusPill, "dot-err", "Model Unavailable");
      }

      if (data.database_connected) {
        setStatusPill(dbStatusPill, "dot-ok", "MongoDB Connected");
      } else if (data.database_configured) {
        setStatusPill(dbStatusPill, "dot-warn", "MongoDB Offline");
      } else {
        setStatusPill(dbStatusPill, "dot-warn", "DB Offline Mode");
      }
    } catch {
      setStatusPill(modelStatusPill, "dot-err", "Backend Unreachable");
      setStatusPill(dbStatusPill, "dot-err", "Status Unknown");
    }
  }

  function renderHistory(items) {
    if (!items || items.length === 0) {
      historyList.innerHTML = `<li class="history-empty">No screenings recorded in this session yet.</li>`;
      return;
    }

    historyList.innerHTML = "";
    items.forEach((item) => {
      const li = document.createElement("li");
      li.className = "history-item";
      const isPositive = String(item.result || "").startsWith("Pneumonia Detected");

      const metaDiv = document.createElement("div");
      metaDiv.className = "history-meta";

      const nameSpan = document.createElement("span");
      nameSpan.className = "history-file mono";
      const prefix = item.source === "sample" ? "[Demo] " : "";
      nameSpan.textContent = `${prefix}${item.filename || "xray-image"}`;
      nameSpan.title = item.filename || "";

      const timeSpan = document.createElement("span");
      timeSpan.className = "history-time";
      timeSpan.textContent = formatDateTime(item.created_at);

      metaDiv.appendChild(nameSpan);
      metaDiv.appendChild(timeSpan);

      const badgeSpan = document.createElement("span");
      badgeSpan.className = `history-badge ${isPositive ? "positive" : "negative"}`;
      badgeSpan.textContent = item.result || "Unknown";

      li.appendChild(metaDiv);
      li.appendChild(badgeSpan);
      historyList.appendChild(li);
    });
  }

  async function loadHistory() {
    try {
      const res = await fetch("/history", { credentials: "same-origin" });
      const data = await res.json();
      renderHistory(Array.isArray(data.items) ? data.items : []);
    } catch {
      renderHistory([]);
    }
  }

  function resetSelection() {
    selectedFile = null;
    selectedSource = "upload";
    lastResultPayload = null;
    fileInput.value = "";
    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
      currentObjectUrl = null;
    }
    previewImage.removeAttribute("src");
    fileMeta.textContent = "";
    dropzoneEmpty.hidden = false;
    previewStage.hidden = true;
    changeFileBtn.hidden = true;
    clearBtn.hidden = true;
    analyzeBtn.disabled = true;
    clearError();

    resultLoading.hidden = true;
    resultContent.hidden = true;
    resultPlaceholder.hidden = false;
  }

  function handleFile(file, source = "upload", extraCredit = "") {
    clearError();
    if (!file) return false;

    const ext = file.name.includes(".") ? file.name.split(".").pop().toLowerCase() : "";
    if (!ALLOWED_EXT.has(ext)) {
      showError("Unsupported file format. Please select a PNG, JPG, JPEG, BMP, or WEBP image.");
      return false;
    }
    if (file.size > MAX_BYTES) {
      showError("File exceeds the 16 MB limit. Please upload a smaller radiograph.");
      return false;
    }

    selectedFile = file;
    selectedSource = source;
    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
    }
    currentObjectUrl = URL.createObjectURL(file);

    previewImage.onload = () => {
      const ratio = previewImage.naturalHeight
        ? (previewImage.naturalWidth / previewImage.naturalHeight).toFixed(2)
        : "—";
      const creditHtml = extraCredit
        ? `<span><strong>License:</strong> ${escapeHtml(extraCredit)}</span>`
        : "";
      fileMeta.innerHTML = `
        <span><strong>File:</strong> <span class="mono">${escapeHtml(file.name)}</span></span>
        <span><strong>Size:</strong> ${formatBytes(file.size)}</span>
        <span><strong>Dimensions:</strong> ${previewImage.naturalWidth} × ${previewImage.naturalHeight}px (Ratio ${ratio})</span>
        ${creditHtml}
      `;
    };
    previewImage.src = currentObjectUrl;

    dropzoneEmpty.hidden = true;
    previewStage.hidden = false;
    changeFileBtn.hidden = false;
    clearBtn.hidden = false;
    analyzeBtn.disabled = false;
    return true;
  }

  function startLoadingStages() {
    const stages = [
      { el: stepValidate, text: "Validating image integrity..." },
      { el: stepScreen, text: "Checking radiograph heuristics..." },
      { el: stepInfer, text: "Running ResNet50 CNN inference..." },
    ];
    let idx = 0;
    stages.forEach((s, i) => s.el.classList.toggle("active", i === 0));
    scanStatusText.textContent = stages[0].text;

    clearInterval(loadingStepTimer);
    loadingStepTimer = setInterval(() => {
      idx = Math.min(idx + 1, stages.length - 1);
      stages.forEach((s, i) => s.el.classList.toggle("active", i <= idx));
      scanStatusText.textContent = stages[idx].text;
    }, 650);
  }

  function setLoadingState(isLoading) {
    analyzeBtn.disabled = isLoading;
    changeFileBtn.disabled = isLoading;
    clearBtn.disabled = isLoading;
    sampleNormalBtn.disabled = isLoading;
    samplePneumoniaBtn.disabled = isLoading;
    scanOverlay.hidden = !isLoading;
    btnSpinner.hidden = !isLoading;
    analyzeBtn.querySelector(".btn-label").textContent = isLoading
      ? "Analyzing..."
      : "Run Pneumonia Screening";

    if (isLoading) {
      resultPlaceholder.hidden = true;
      resultContent.hidden = true;
      resultLoading.hidden = false;
      startLoadingStages();
    } else {
      clearInterval(loadingStepTimer);
      resultLoading.hidden = true;
    }
  }

  function showResult(data) {
    lastResultPayload = data;
    const isPositive = String(data.predicted_label || data.result || "").startsWith("Pneumonia Detected");
    const prob = typeof data.pneumonia_probability === "number" ? data.pneumonia_probability : 0;
    const normalProb = typeof data.normal_probability === "number" ? data.normal_probability : (100 - prob);
    const conf = typeof data.confidence === "number" ? data.confidence : (isPositive ? prob : normalProb);

    diagnosisBanner.className = `diagnosis-banner ${isPositive ? "positive" : "negative"}`;
    diagnosisTitle.textContent = data.predicted_label || (isPositive ? "Pneumonia Detected" : "No Pneumonia Detected");
    confidencePill.textContent = `${conf.toFixed(2)}%`;

    uncertaintyBox.className = `uncertainty-box ${data.uncertainty_level || "moderate"}`;
    uncertaintyLabel.textContent = data.uncertainty_label || "Model Confidence";
    uncertaintyMessage.textContent =
      data.uncertainty_message ||
      "Deep-learning outputs are screening signals only and must be reviewed by a qualified clinician.";

    pneumoniaProbText.textContent = `${prob.toFixed(2)}%`;
    normalProbText.textContent = `${normalProb.toFixed(2)}%`;
    pneumoniaMeter.className = `meter-fill ${isPositive ? "positive" : "negative"}`;
    pneumoniaMeter.style.width = `${Math.max(0, Math.min(100, prob))}%`;

    rawResultText.textContent = data.result || "—";
    analyzedFilename.textContent = data.filename || (selectedFile ? selectedFile.name : "—");
    screenedTimestamp.textContent = formatDateTime(data.created_at);
    dbSavedText.textContent = data.db_saved
      ? "Saved (Session-Scoped MongoDB)"
      : "Session Only (MongoDB Offline)";

    if (data.image_url && !currentObjectUrl) {
      previewImage.src = data.image_url;
    }

    resultPlaceholder.hidden = true;
    resultContent.hidden = false;
    loadHistory();
  }

  async function runPrediction() {
    clearError();
    if (!selectedFile) {
      showError("Please select a chest X-ray image first.");
      return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("source", selectedSource);

    setLoadingState(true);
    try {
      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
        credentials: "same-origin",
      });
      const payload = await response.json();

      if (!response.ok) {
        showError(payload.error || "Unable to process image.");
        resultPlaceholder.hidden = false;
        return;
      }

      showResult(payload);
    } catch {
      showError("Network error while communicating with the prediction server.");
      resultPlaceholder.hidden = false;
    } finally {
      setLoadingState(false);
    }
  }

  async function runSampleDemo(sampleKey) {
    const cfg = SAMPLE_CONFIG[sampleKey];
    if (!cfg) return;
    clearError();

    try {
      const res = await fetch(cfg.url);
      if (!res.ok) throw new Error("Sample image could not be loaded.");
      const blob = await res.blob();
      const sampleFile = new File([blob], cfg.filename, { type: blob.type || "image/jpeg" });
      if (handleFile(sampleFile, "sample", cfg.credit)) {
        await runPrediction();
      }
    } catch {
      showError("Failed to load the demonstration radiograph. Please try uploading a local image.");
    }
  }

  function downloadEducationalReport() {
    if (!lastResultPayload) return;
    const d = lastResultPayload;
    const isPositive = String(d.predicted_label || "").startsWith("Pneumonia Detected");
    const prob = typeof d.pneumonia_probability === "number" ? d.pneumonia_probability.toFixed(2) : "0.00";
    const norm = typeof d.normal_probability === "number" ? d.normal_probability.toFixed(2) : (100 - Number(prob)).toFixed(2);
    const formattedDate = formatDateTime(d.created_at);

    const reportHtml = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>PulmoScan AI — Educational Screening Report</title>
  <style>
    body { font-family: Arial, sans-serif; color: #0f172a; max-width: 760px; margin: 32px auto; padding: 0 20px; line-height: 1.55; }
    .header { background: #0f172a; color: #fff; padding: 20px 24px; border-radius: 10px; }
    .header h1 { margin: 0 0 4px; font-size: 20px; }
    .header p { margin: 0; font-size: 13px; color: #cbd5e1; }
    .section { border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px 20px; margin-top: 18px; }
    .badge { display: inline-block; padding: 6px 12px; border-radius: 999px; font-weight: 700; font-size: 14px;
      background: ${isPositive ? "#fef2f2" : "#ecfdf5"}; color: ${isPositive ? "#991b1b" : "#065f46"};
      border: 1px solid ${isPositive ? "#fecaca" : "#a7f3d0"}; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 14px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }
    th { color: #475569; width: 40%; }
    .disclaimer { background: #fffbeb; border: 1px solid #fde68a; color: #92400e; padding: 14px 16px; border-radius: 10px; margin-top: 18px; font-size: 13px; }
  </style>
</head>
<body>
  <div class="header">
    <h1>PulmoScan AI — Educational Chest X-Ray Screening Report</h1>
    <p>Generated ${escapeHtml(formattedDate)}</p>
  </div>
  <div class="section">
    <p><strong>Screening Classification:</strong></p>
    <span class="badge">${escapeHtml(d.result || d.predicted_label)}</span>
    <table>
      <tr><th>Analyzed File</th><td>${escapeHtml(d.filename)}</td></tr>
      <tr><th>Input Source</th><td>${escapeHtml(d.source === "sample" ? "Licensed CC0 Demo Radiograph" : "User Upload")}</td></tr>
      <tr><th>Pneumonia Score</th><td>${prob}%</td></tr>
      <tr><th>No Pneumonia Score</th><td>${norm}%</td></tr>
      <tr><th>Confidence Tier</th><td>${escapeHtml(d.uncertainty_label || "N/A")}</td></tr>
      <tr><th>Model File &amp; Architecture</th><td>lung_detection_1.keras (ResNet50 CNN, 512 × 512 RGB)</td></tr>
    </table>
  </div>
  <div class="section">
    <p><strong>Uncertainty &amp; Interpretation Note:</strong></p>
    <p>${escapeHtml(d.uncertainty_message || "")}</p>
  </div>
  <div class="disclaimer">
    <strong>Medical &amp; Educational Disclaimer:</strong> This report is generated by an experimental deep-learning screening tool for educational and portfolio demonstration only. It does not constitute medical advice, diagnosis, or clinical validation. Always consult a qualified physician or radiologist for clinical radiograph interpretation.
  </div>
</body>
</html>`;

    const blob = new Blob([reportHtml], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    link.href = url;
    link.download = `PulmoScan_Educational_Report_${stamp}.html`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  // Navigation events
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", (e) => {
      e.stopPropagation();
      const open = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(open));
    });
    navLinkItems.forEach((item) => {
      item.addEventListener("click", () => {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
        navLinkItems.forEach((l) => l.classList.remove("active"));
        item.classList.add("active");
      });
    });
    document.addEventListener("click", (e) => {
      if (navLinks.classList.contains("open") && !navLinks.contains(e.target) && e.target !== navToggle) {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      }
    });
  }

  // Highlight active navigation link on scroll
  const sections = document.querySelectorAll("section[id]");
  if ("IntersectionObserver" in window && sections.length > 0) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = entry.target.getAttribute("id");
            navLinkItems.forEach((link) => {
              link.classList.toggle("active", link.getAttribute("href") === `#${id}`);
            });
          }
        });
      },
      { rootMargin: "-30% 0px -55% 0px" }
    );
    sections.forEach((sec) => observer.observe(sec));
  }

  // Upload & Demo events
  dropzone.addEventListener("click", (e) => {
    if (!previewStage.hidden && e.target !== dropzone) return;
    fileInput.click();
  });

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  changeFileBtn.addEventListener("click", () => fileInput.click());
  clearBtn.addEventListener("click", resetSelection);
  refreshHistoryBtn.addEventListener("click", loadHistory);
  sampleNormalBtn.addEventListener("click", () => runSampleDemo("normal"));
  samplePneumoniaBtn.addEventListener("click", () => runSampleDemo("pneumonia"));
  downloadReportBtn.addEventListener("click", downloadEducationalReport);
  printReportBtn.addEventListener("click", () => window.print());

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0], "upload");
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files[0]) {
      handleFile(dt.files[0], "upload");
    }
  });

  uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    await runPrediction();
  });

  checkHealth();
  loadHistory();
})();
