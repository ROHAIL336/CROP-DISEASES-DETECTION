(() => {
  "use strict";

const DEFAULT_API_BASE =
  window.location.protocol === "file:"
    ? "http://127.0.0.1:8000"
    : window.location.origin;

const state = {
  apiBase: localStorage.getItem("crop_api_base") || DEFAULT_API_BASE,
  backendReady: false,
  browserAiReady: false,
  selectedFile: null,
  originalPreviewUrl: null,
  gradcamDataUri: null,
  cameraStream: null,
  cameraFacingMode: "environment",
  diseases: [],
  activeCropFilter: "all",
  searchQuery: "",
  catalogVisibleCount: 48,
  lastRemedy: null,
  lastDisplayName: "",
  modalRemedy: null,
  abortController: null,
  deferredInstallPrompt: null,
};

const el = {
  brandHomeBtn: document.getElementById("brand-home-btn"),
  installAppBtn: document.getElementById("install-app-btn"),
  apiStatusPill: document.getElementById("api-status-pill"),
  apiStatusText: document.getElementById("api-status-text"),
  toggleApiConfig: document.getElementById("toggle-api-config"),
  apiConfigBar: document.getElementById("api-config-bar"),
  apiBaseInput: document.getElementById("api-base-input"),
  saveApiBase: document.getElementById("save-api-base"),
  resetApiBase: document.getElementById("reset-api-base"),
  closeApiConfig: document.getElementById("close-api-config"),

  modelMissingBanner: document.getElementById("model-missing-banner"),
  modelMissingDetail: document.getElementById("model-missing-detail"),
  dismissModelBanner: document.getElementById("dismiss-model-banner"),
  trainCmdSnippet: document.getElementById("train-cmd-snippet"),
  copyTrainCmd: document.getElementById("copy-train-cmd"),
  bannerOpenCatalog: document.getElementById("banner-open-catalog"),
  bannerRetryHealth: document.getElementById("banner-retry-health"),

  tabDiagnose: document.getElementById("tab-diagnose"),
  tabCatalog: document.getElementById("tab-catalog"),
  tabButtons: document.querySelectorAll(".tab-btn"),
  viewSections: document.querySelectorAll(".view-section"),

  modeUploadBtn: document.getElementById("mode-upload-btn"),
  modeCameraBtn: document.getElementById("mode-camera-btn"),
  uploadPane: document.getElementById("upload-pane"),
  cameraPane: document.getElementById("camera-pane"),
  dropZone: document.getElementById("drop-zone"),
  fileInput: document.getElementById("file-input"),
  browseFileBtn: document.getElementById("browse-file-btn"),
  selectedThumbCard: document.getElementById("selected-thumb-card"),
  selectedThumbImg: document.getElementById("selected-thumb-img"),
  selectedFileName: document.getElementById("selected-file-name"),
  selectedFileSize: document.getElementById("selected-file-size"),
  removeFileBtn: document.getElementById("remove-file-btn"),

  cameraVideo: document.getElementById("camera-video"),
  cameraCanvas: document.getElementById("camera-canvas"),
  captureBtn: document.getElementById("capture-btn"),
  retakeBtn: document.getElementById("retake-btn"),
  switchCameraBtn: document.getElementById("switch-camera-btn"),
  retryCameraBtn: document.getElementById("retry-camera-btn"),
  cameraError: document.getElementById("camera-error"),

  resetSettingsBtn: document.getElementById("reset-settings-btn"),
  vegetableSelect: document.getElementById("vegetable-select"),
  thresholdSlider: document.getElementById("threshold-slider"),
  thresholdValue: document.getElementById("threshold-value"),
  alphaSlider: document.getElementById("alpha-slider"),
  alphaValue: document.getElementById("alpha-value"),
  inputValidationHint: document.getElementById("input-validation-hint"),
  analyzeBtn: document.getElementById("analyze-btn"),
  resetBtn: document.getElementById("reset-btn"),

  emptyResultsState: document.getElementById("empty-results-state"),
  emptyUploadBtn: document.getElementById("empty-upload-btn"),
  emptyCameraBtn: document.getElementById("empty-camera-btn"),
  emptyCatalogBtn: document.getElementById("empty-catalog-btn"),
  loadingState: document.getElementById("loading-state"),
  cancelAnalyzeBtn: document.getElementById("cancel-analyze-btn"),
  errorState: document.getElementById("error-state"),
  errorTitle: document.getElementById("error-title"),
  errorMessage: document.getElementById("error-message"),
  retryAnalyzeBtn: document.getElementById("retry-analyze-btn"),
  errorUploadLeafBtn: document.getElementById("error-upload-leaf-btn"),
  errorOpenSettingsBtn: document.getElementById("error-open-settings-btn"),
  resultsContent: document.getElementById("results-content"),

  originalPreview: document.getElementById("original-preview"),
  isolatedPreview: document.getElementById("isolated-preview"),
  gradcamPreview: document.getElementById("gradcam-preview"),
  lesionAreaChip: document.getElementById("lesion-area-chip"),
  zoomOriginalBtn: document.getElementById("zoom-original-btn"),
  zoomIsolatedBtn: document.getElementById("zoom-isolated-btn"),
  zoomGradcamBtn: document.getElementById("zoom-gradcam-btn"),
  downloadGradcamBtn: document.getElementById("download-gradcam-btn"),

  diagnosisBadge: document.getElementById("diagnosis-badge"),
  diagnosisTitle: document.getElementById("diagnosis-title"),
  lesionSummaryText: document.getElementById("lesion-summary-text"),
  farmerUrgency: document.getElementById("farmer-urgency"),
  farmerDamagedArea: document.getElementById("farmer-damaged-area"),
  confidencePct: document.getElementById("confidence-pct"),
  confidenceBar: document.getElementById("confidence-bar"),
  lowConfidenceBox: document.getElementById("low-confidence-box"),
  lowConfidenceText: document.getElementById("low-confidence-text"),
  retakePhotoBtn: document.getElementById("retake-photo-btn"),
  topkDetails: document.getElementById("topk-details"),
  topkList: document.getElementById("topk-list"),

  treatmentCard: document.getElementById("treatment-card"),
  treatmentSubtitle: document.getElementById("treatment-subtitle"),
  copyRemedyBtn: document.getElementById("copy-remedy-btn"),
  printRemedyBtn: document.getElementById("print-remedy-btn"),
  remedyCrop: document.getElementById("remedy-crop"),
  remedySeverity: document.getElementById("remedy-severity"),
  remedyPathogen: document.getElementById("remedy-pathogen"),
  remedyMedicationGallery: document.getElementById("remedy-medication-gallery"),
  remedyMedications: document.getElementById("remedy-medications"),
  remedySymptoms: document.getElementById("remedy-symptoms"),
  remedyPrevention: document.getElementById("remedy-prevention"),
  remedyTreatment: document.getElementById("remedy-treatment"),

  onlineResourcesCard: document.getElementById("online-resources-card"),
  onlineStatusNote: document.getElementById("online-status-note"),
  refreshOnlineBtn: document.getElementById("refresh-online-btn"),
  onlineLoading: document.getElementById("online-loading"),
  onlineContent: document.getElementById("online-content"),
  onlineWikiBox: document.getElementById("online-wiki-box"),
  onlineTaxonomyBox: document.getElementById("online-taxonomy-box"),
  onlinePapersBox: document.getElementById("online-papers-box"),
  onlinePapersList: document.getElementById("online-papers-list"),
  onlinePortalsRow: document.getElementById("online-portals-row"),

  catalogSearch: document.getElementById("catalog-search"),
  cropFilters: document.querySelectorAll(".filter-chip"),
  clearCatalogFilters: document.getElementById("clear-catalog-filters"),
  catalogCountLabel: document.getElementById("catalog-count-label"),
  catalogGrid: document.getElementById("catalog-grid"),
  catalogPagination: document.getElementById("catalog-pagination"),
  catalogLoadMoreBtn: document.getElementById("catalog-load-more-btn"),

  diseaseModal: document.getElementById("disease-modal"),
  modalDiseaseBadge: document.getElementById("modal-disease-badge"),
  modalDiseaseTitle: document.getElementById("modal-disease-title"),
  modalDiseasePathogen: document.getElementById("modal-disease-pathogen"),
  modalMedicationGallery: document.getElementById("modal-medication-gallery"),
  modalDiseaseMedications: document.getElementById("modal-disease-medications"),
  modalDiseaseSymptoms: document.getElementById("modal-disease-symptoms"),
  modalDiseasePrevention: document.getElementById("modal-disease-prevention"),
  modalDiseaseTreatment: document.getElementById("modal-disease-treatment"),
  closeDiseaseModal: document.getElementById("close-disease-modal"),
  modalCopyGuide: document.getElementById("modal-copy-guide"),
  modalGoDiagnose: document.getElementById("modal-go-diagnose"),

  lightboxModal: document.getElementById("lightbox-modal"),
  lightboxTitle: document.getElementById("lightbox-title"),
  lightboxImg: document.getElementById("lightbox-img"),
  closeLightboxModal: document.getElementById("close-lightbox-modal"),
};

function apiUrl(path) {
  return `${state.apiBase.replace(/\/+$/, "")}${path}`;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 2500) {
  const controller = new AbortController();
  const timerId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timerId);
  }
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

async function copyTextWithFeedback(buttonEl, text) {
  const originalLabel = buttonEl.textContent;
  try {
    await navigator.clipboard.writeText(text);
    buttonEl.textContent = "Copied!";
  } catch {
    buttonEl.textContent = "Copy failed";
  }
  setTimeout(() => {
    buttonEl.textContent = originalLabel;
  }, 1600);
}

function formatRemedyText(remedy) {
  if (!remedy) return "";
  const lines = [
    `${remedy.common_name} (${remedy.crop})`,
    `Severity: ${remedy.severity}`,
    `Pathogen / Cause: ${remedy.pathogen_or_cause}`,
    "",
    "Required Medicines / Active Treatments:",
    ...(remedy.medications || []).map((m) => `- ${m}`),
    "",
    "Visual Symptoms:",
    ...(remedy.symptoms || []).map((s) => `- ${s}`),
    "",
    "How to Treat:",
    ...(remedy.treatment || []).map((t) => `- ${t}`),
    "",
    "How to Prevent:",
    ...(remedy.prevention || []).map((p) => `- ${p}`),
  ];
  return lines.join("\n");
}

function switchTab(viewId) {
  el.tabButtons.forEach((btn) => {
    const isTarget = btn.dataset.view === viewId;
    btn.classList.toggle("active", isTarget);
    btn.setAttribute("aria-selected", String(isTarget));
  });
  el.viewSections.forEach((sec) => {
    sec.classList.toggle("hidden", sec.id !== viewId);
  });
}

function switchInputMode(mode) {
  const isUpload = mode === "upload";
  el.modeUploadBtn.classList.toggle("active", isUpload);
  el.modeCameraBtn.classList.toggle("active", !isUpload);
  el.modeUploadBtn.setAttribute("aria-selected", String(isUpload));
  el.modeCameraBtn.setAttribute("aria-selected", String(!isUpload));
  el.uploadPane.classList.toggle("hidden", !isUpload);
  el.cameraPane.classList.toggle("hidden", isUpload);

  if (isUpload) {
    stopCamera();
  } else {
    startCamera();
  }
}

function setApiConfigVisible(visible) {
  el.apiConfigBar.classList.toggle("hidden", !visible);
  el.toggleApiConfig.setAttribute("aria-expanded", String(visible));
  if (visible) {
    el.apiBaseInput.focus();
  }
}

function setStatusPill(variant, text) {
  if (!el.apiStatusPill || !el.apiStatusText) return;
  el.apiStatusPill.className = `status-pill ${variant}`;
  el.apiStatusText.textContent = text;
}

async function checkApiHealth() {
  setStatusPill("status-checking", "Checking AI Engine...");
  state.backendReady = false;
  state.browserAiReady = false;
  try {
    const response = await fetchWithTimeout(apiUrl("/api/health"), {}, 2000);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const contentType = response.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      throw new Error("Non-JSON response");
    }
    const data = await response.json();
    if (data.model_loaded) {
      state.backendReady = true;
      setStatusPill("status-ok", `Model Ready (${data.num_classes} classes)`);
      el.modelMissingBanner.classList.add("hidden");
    } else {
      setStatusPill("status-degraded", "Model Weights Missing");
      el.modelMissingDetail.textContent = data.message;
      el.modelMissingBanner.classList.remove("hidden");
    }
  } catch {
    if (window.BrowserLeafEngine && (await window.BrowserLeafEngine.isReady())) {
      state.browserAiReady = true;
      setStatusPill("status-ok", "Browser AI Ready (38 classes)");
      el.modelMissingBanner.classList.add("hidden");
    } else {
      setStatusPill("status-offline", "Backend Offline");
      el.modelMissingBanner.classList.add("hidden");
    }
  }
}

async function loadDiseaseCatalog() {
  try {
    const response = await fetchWithTimeout(apiUrl("/api/diseases"), {}, 2500);
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const payload = await response.json();
    state.diseases = payload.diseases || [];
    renderCatalog();
  } catch {
    if (Array.isArray(window.OFFLINE_DISEASES) && window.OFFLINE_DISEASES.length) {
      state.diseases = window.OFFLINE_DISEASES;
      renderCatalog();
      return;
    }
    el.catalogGrid.innerHTML = "";
    const errCard = document.createElement("div");
    errCard.className = "card";
    errCard.innerHTML = `
      <p class="error-text">Unable to load disease catalog from <code>${apiUrl("/api/diseases")}</code>. Make sure the FastAPI server is running.</p>
      <div class="inline-actions">
        <button type="button" class="btn btn-secondary btn-sm retry-catalog-btn">Retry Connection</button>
        <button type="button" class="btn btn-ghost btn-sm open-settings-inline-btn">API Settings</button>
      </div>
    `;
    errCard.querySelector(".retry-catalog-btn").addEventListener("click", () => {
      checkApiHealth();
      loadDiseaseCatalog();
    });
    errCard.querySelector(".open-settings-inline-btn").addEventListener("click", () => {
      setApiConfigVisible(true);
    });
    el.catalogGrid.appendChild(errCard);
  }
}

function renderList(listEl, items) {
  listEl.innerHTML = "";
  (items || []).forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    listEl.appendChild(li);
  });
}

function renderMedicationGallery(containerEl, listEl, remedy) {
  containerEl.innerHTML = "";
  const cards = remedy?.medication_cards || [];
  if (!cards.length) {
    listEl.classList.remove("hidden");
    renderList(listEl, remedy?.medications || []);
    return;
  }
  listEl.classList.add("hidden");
  cards.forEach((card) => {
    const itemEl = document.createElement("article");
    itemEl.className = "med-card";
    itemEl.innerHTML = `
      <div class="med-img-wrap">
        <img alt="" loading="lazy" />
      </div>
      <span class="med-category-badge"></span>
      <p class="med-name"></p>
      <p class="med-tip"></p>
    `;
    const img = itemEl.querySelector("img");
    img.src = card.image_url;
    img.alt = card.category;
    itemEl.querySelector(".med-img-wrap").addEventListener("click", () => {
      openLightbox(card.category, card.image_url);
    });
    itemEl.querySelector(".med-category-badge").textContent = card.category;
    itemEl.querySelector(".med-name").textContent = card.name;
    itemEl.querySelector(".med-tip").textContent = card.usage_tip;
    containerEl.appendChild(itemEl);
  });
}

function openDiseaseModal(item) {
  state.modalRemedy = item;
  const badgeClass = item.is_healthy ? "badge-healthy" : "badge-disease";
  const badgeLabel = item.is_healthy ? "Healthy" : `Severity: ${item.severity}`;

  el.modalDiseaseBadge.className = `status-badge ${badgeClass}`;
  el.modalDiseaseBadge.textContent = badgeLabel;
  el.modalDiseaseTitle.textContent = item.common_name;
  el.modalDiseasePathogen.textContent = `${item.crop} • ${item.pathogen_or_cause}`;

  renderMedicationGallery(el.modalMedicationGallery, el.modalDiseaseMedications, item);
  renderList(el.modalDiseaseSymptoms, item.symptoms);
  renderList(el.modalDiseasePrevention, item.prevention);
  renderList(el.modalDiseaseTreatment, item.treatment);
  el.diseaseModal.classList.remove("hidden");
}

function closeDiseaseModal() {
  el.diseaseModal.classList.add("hidden");
}

function openLightbox(title, imgSrc) {
  if (!imgSrc) return;
  el.lightboxTitle.textContent = title;
  el.lightboxImg.src = imgSrc;
  el.lightboxModal.classList.remove("hidden");
}

function closeLightbox() {
  el.lightboxModal.classList.add("hidden");
}

let vegetableSelectPopulated = false;

function populateVegetableSelect() {
  if (vegetableSelectPopulated || !el.vegetableSelect || !state.diseases.length) return;
  const crops = Array.from(
    new Set(state.diseases.map((d) => (d.crop || "").trim()).filter(Boolean))
  ).sort((a, b) => a.localeCompare(b));
  if (!crops.length) return;

  const currentVal = el.vegetableSelect.value || "auto";
  el.vegetableSelect.innerHTML = "";
  const autoOpt = document.createElement("option");
  autoOpt.value = "auto";
  autoOpt.textContent = `Auto-Detect (All Leaves — ${window.VEGETABLE_DISEASE_COUNT || 999} Vegetable Diseases)`;
  el.vegetableSelect.appendChild(autoOpt);

  crops.forEach((crop) => {
    const opt = document.createElement("option");
    opt.value = crop;
    opt.textContent = crop;
    el.vegetableSelect.appendChild(opt);
  });

  el.vegetableSelect.value = crops.includes(currentVal) ? currentVal : "auto";
  vegetableSelectPopulated = true;
}

async function loadOnlineResourcesForRemedy(remedy, displayTitle) {
  if (!window.OnlineDiseaseResources || !el.onlineResourcesCard) return;

  const diseaseName = remedy?.common_name || displayTitle || "Plant leaf disease";
  const cropName = remedy?.crop || "";
  const pathogen = remedy?.pathogen_or_cause || "";
  const wikiQuery = remedy?.wiki_query || "";

  el.onlineLoading.classList.remove("hidden");
  el.onlineWikiBox.classList.add("hidden");
  el.onlineTaxonomyBox.classList.add("hidden");
  el.onlinePapersBox.classList.add("hidden");
  el.onlineStatusNote.textContent = `Searching online agricultural databases for "${diseaseName}"...`;

  try {
    const online = await window.OnlineDiseaseResources.fetchOnlineResources({
      diseaseName,
      cropName,
      pathogen,
      wikiQuery,
    });

    el.onlineLoading.classList.add("hidden");

    if (online.wikipedia) {
      el.onlineWikiBox.innerHTML = "";
      const wrap = document.createElement("div");
      wrap.className = "online-wiki-inner";
      if (online.wikipedia.thumbnail) {
        const img = document.createElement("img");
        img.src = online.wikipedia.thumbnail;
        img.alt = online.wikipedia.title;
        img.className = "online-wiki-thumb";
        img.loading = "lazy";
        wrap.appendChild(img);
      }
      const textWrap = document.createElement("div");
      textWrap.className = "online-wiki-text";
      const h4 = document.createElement("h4");
      h4.textContent = `📖 Wikipedia Overview: ${online.wikipedia.title}`;
      const p = document.createElement("p");
      p.textContent = online.wikipedia.extract;
      const link = document.createElement("a");
      link.href = online.wikipedia.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.className = "online-ext-link";
      link.textContent = "Read full article on Wikipedia →";
      textWrap.append(h4, p, link);
      wrap.appendChild(textWrap);
      el.onlineWikiBox.appendChild(wrap);
      el.onlineWikiBox.classList.remove("hidden");
    }

    if (online.taxonomy) {
      el.onlineTaxonomyBox.innerHTML = "";
      const badge = document.createElement("div");
      badge.className = "online-taxonomy-pill";
      const parts = [
        online.taxonomy.scientificName,
        online.taxonomy.kingdom && `Kingdom: ${online.taxonomy.kingdom}`,
        online.taxonomy.phylum && `Phylum: ${online.taxonomy.phylum}`,
        online.taxonomy.family && `Family: ${online.taxonomy.family}`,
      ].filter(Boolean);
      const span = document.createElement("span");
      span.textContent = `🧬 GBIF Verified Pathogen Taxonomy: ${parts.join(" • ")}`;
      const link = document.createElement("a");
      link.href = online.taxonomy.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.className = "online-ext-link";
      link.textContent = "GBIF Record →";
      badge.append(span, link);
      el.onlineTaxonomyBox.appendChild(badge);
      el.onlineTaxonomyBox.classList.remove("hidden");
    }

    if (online.papers && online.papers.length) {
      el.onlinePapersList.innerHTML = "";
      online.papers.forEach((paper) => {
        const li = document.createElement("li");
        const a = document.createElement("a");
        a.href = paper.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = paper.title;
        const meta = document.createElement("span");
        meta.className = "muted-note";
        meta.textContent = ` (${paper.year || "n.d."} • ${paper.citations} citations)`;
        li.append(a, meta);
        el.onlinePapersList.appendChild(li);
      });
      el.onlinePapersBox.classList.remove("hidden");
    }

    el.onlinePortalsRow.innerHTML = "";
    (online.portals || []).forEach((portal) => {
      const a = document.createElement("a");
      a.href = portal.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.className = "portal-chip";
      a.textContent = `${portal.name} (${portal.tag}) ↗`;
      el.onlinePortalsRow.appendChild(a);
    });

    el.onlineStatusNote.textContent = online.onlineAvailable
      ? `Live online data loaded for "${online.query}" from Wikipedia, OpenAlex & GBIF.`
      : `Direct online agricultural portals ready for "${online.query}" (offline or network restricted).`;
  } catch {
    el.onlineLoading.classList.add("hidden");
    el.onlineStatusNote.textContent =
      "Online lookup unavailable right now — local 999-disease guide and portal links are shown below.";
  }
}

function clearCatalogFilters() {
  state.searchQuery = "";
  state.activeCropFilter = "all";
  state.catalogVisibleCount = 48;
  el.catalogSearch.value = "";
  el.cropFilters.forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.crop === "all");
  });
  renderCatalog();
}

function renderCatalog() {
  populateVegetableSelect();
  const q = state.searchQuery.trim().toLowerCase();
  const cropFilter = state.activeCropFilter;

  const filtered = state.diseases.filter((item) => {
    const matchesCrop =
      cropFilter === "all" ||
      item.crop.toLowerCase().includes(cropFilter.toLowerCase());
    if (!matchesCrop) return false;
    if (!q) return true;

    const searchable = [
      item.common_name,
      item.crop,
      item.pathogen_or_cause,
      ...(item.symptoms || []),
      ...(item.treatment || []),
    ]
      .join(" ")
      .toLowerCase();
    return searchable.includes(q);
  });

  if (el.catalogCountLabel) {
    const vegCount = window.VEGETABLE_DISEASE_COUNT || 999;
    const shownCount = Math.min(filtered.length, state.catalogVisibleCount);
    el.catalogCountLabel.textContent = `Showing ${shownCount} of ${filtered.length} matching diseases (Database: ${vegCount} Vegetable Diseases + Core Crops = ${state.diseases.length} total)`;
  }

  if (!filtered.length) {
    el.catalogGrid.innerHTML = "";
    if (el.catalogPagination) el.catalogPagination.classList.add("hidden");
    const emptyCard = document.createElement("div");
    emptyCard.className = "card";
    emptyCard.innerHTML = `
      <p class="muted-note">No diseases match your current filter.</p>
      <div class="inline-actions">
        <button type="button" class="btn btn-secondary btn-sm reset-empty-filters-btn">Show All Diseases</button>
      </div>
    `;
    emptyCard
      .querySelector(".reset-empty-filters-btn")
      .addEventListener("click", clearCatalogFilters);
    el.catalogGrid.appendChild(emptyCard);
    return;
  }

  const visibleItems = filtered.slice(0, state.catalogVisibleCount);
  el.catalogGrid.innerHTML = "";
  visibleItems.forEach((item) => {
    const card = document.createElement("article");
    card.className = "card catalog-card";

    const badgeClass = item.is_healthy ? "badge-healthy" : "badge-disease";
    const badgeLabel = item.is_healthy ? "Healthy" : `Severity: ${item.severity}`;

    card.innerHTML = `
      <span class="status-badge ${badgeClass}">${badgeLabel}</span>
      <h3></h3>
      <p class="pathogen"></p>
      <strong>Key Symptoms</strong>
      <ul class="symptoms-preview"></ul>
      <div class="catalog-card-footer">
        <button type="button" class="btn btn-secondary btn-sm view-guide-btn">
          View Full Treatment Guide
        </button>
      </div>
    `;
    card.querySelector("h3").textContent = item.common_name;
    card.querySelector(".pathogen").textContent = item.pathogen_or_cause;
    renderList(card.querySelector(".symptoms-preview"), (item.symptoms || []).slice(0, 2));
    card
      .querySelector(".view-guide-btn")
      .addEventListener("click", () => openDiseaseModal(item));
    el.catalogGrid.appendChild(card);
  });

  if (el.catalogPagination && el.catalogLoadMoreBtn) {
    if (filtered.length > visibleItems.length) {
      const remaining = filtered.length - visibleItems.length;
      el.catalogLoadMoreBtn.textContent = `Load More Diseases (${remaining} remaining)`;
      el.catalogPagination.classList.remove("hidden");
    } else {
      el.catalogPagination.classList.add("hidden");
    }
  }
}

function setSelectedFile(file) {
  if (state.originalPreviewUrl) {
    URL.revokeObjectURL(state.originalPreviewUrl);
  }
  state.selectedFile = file;
  state.originalPreviewUrl = file ? URL.createObjectURL(file) : null;
  el.inputValidationHint.classList.add("hidden");
  el.dropZone.classList.remove("needs-attention");

  if (file) {
    el.originalPreview.src = state.originalPreviewUrl;
    el.selectedThumbImg.src = state.originalPreviewUrl;
    el.selectedFileName.textContent = file.name;
    el.selectedFileSize.textContent = formatFileSize(file.size);
    el.selectedThumbCard.classList.remove("hidden");
    el.dropZone.querySelector(".drop-zone-title").textContent = "Photo ready for analysis";
  } else {
    el.selectedThumbCard.classList.add("hidden");
    el.selectedThumbImg.removeAttribute("src");
    el.dropZone.querySelector(".drop-zone-title").textContent =
      "Drop a leaf photo here or click to browse";
  }
}

async function startCamera() {
  stopCamera();
  el.cameraError.classList.add("hidden");
  el.retryCameraBtn.classList.add("hidden");
  el.cameraCanvas.classList.add("hidden");
  el.cameraVideo.classList.remove("hidden");
  el.captureBtn.classList.remove("hidden");
  el.retakeBtn.classList.add("hidden");

  if (!navigator.mediaDevices?.getUserMedia) {
    el.cameraError.textContent = "Camera API is not supported in this browser.";
    el.cameraError.classList.remove("hidden");
    el.retryCameraBtn.classList.remove("hidden");
    return;
  }

  try {
    state.cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.cameraFacingMode },
    });
    el.cameraVideo.srcObject = state.cameraStream;
  } catch (err) {
    el.cameraError.textContent = `Camera permission denied or unavailable: ${err.message}`;
    el.cameraError.classList.remove("hidden");
    el.retryCameraBtn.classList.remove("hidden");
  }
}

function stopCamera() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((track) => track.stop());
    state.cameraStream = null;
  }
}

function captureCameraFrame() {
  const video = el.cameraVideo;
  if (!video.videoWidth || !video.videoHeight) {
    el.cameraError.textContent = "Camera is still starting up. Wait a moment and click Capture Frame again.";
    el.cameraError.classList.remove("hidden");
    return;
  }

  el.cameraError.classList.add("hidden");
  const canvas = el.cameraCanvas;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob((blob) => {
    if (!blob) return;
    const file = new File([blob], "camera-capture.png", { type: "image/png" });
    setSelectedFile(file);
    el.cameraVideo.classList.add("hidden");
    el.cameraCanvas.classList.remove("hidden");
    el.captureBtn.classList.add("hidden");
    el.retakeBtn.classList.remove("hidden");
  }, "image/png");
}

function showAnalysisError(message, isLeafMissing = false) {
  el.resultsContent.classList.add("hidden");
  if (el.errorTitle) {
    el.errorTitle.textContent = isLeafMissing ? "🍃 Leaf Not Detected" : "Analysis Error";
  }
  el.errorMessage.textContent = message;
  el.errorState.classList.toggle("alert-warning", isLeafMissing);
  el.errorState.classList.toggle("alert-danger", !isLeafMissing);
  if (el.errorUploadLeafBtn) {
    el.errorUploadLeafBtn.classList.toggle("hidden", !isLeafMissing);
  }
  el.retryAnalyzeBtn.classList.toggle("hidden", isLeafMissing);
  el.errorOpenSettingsBtn.classList.toggle("hidden", isLeafMissing);
  el.errorState.classList.remove("hidden");
}

function displayPrediction(data) {
  state.gradcamDataUri = data.gradcam_image_base64 || state.originalPreviewUrl;
  state.lastRemedy = data.remedy || null;
  state.lastDisplayName = data.display_name || "";

  el.originalPreview.src = state.originalPreviewUrl;
  el.isolatedPreview.src = data.isolated_leaf_image_base64 || state.originalPreviewUrl;
  el.gradcamPreview.src = state.gradcamDataUri;

  const pct = (data.confidence * 100).toFixed(1);
  el.confidencePct.textContent = `${pct}%`;
  el.confidenceBar.style.width = `${Math.min(100, Math.max(0, data.confidence * 100))}%`;

  const affectedPct = Number(data.affected_percentage || 0).toFixed(1);
  const lesionCount = Number(data.lesion_count || 0);
  const isHealthy = Boolean(data.remedy?.is_healthy);
  const sev = String(data.remedy?.severity || "Moderate");

  el.farmerDamagedArea.textContent =
    lesionCount > 0 ? `${affectedPct}% (${lesionCount} spot areas)` : "0% (Clean)";
  if (isHealthy) {
    el.farmerUrgency.textContent = "Safe — No Spray Needed";
  } else if (sev.toLowerCase().includes("critical") || sev.toLowerCase().includes("high")) {
    el.farmerUrgency.textContent = "High Risk — Spray Today";
  } else {
    el.farmerUrgency.textContent = "Treat Soon (Next 1–2 Days)";
  }

  el.lesionAreaChip.textContent =
    lesionCount > 0
      ? `${lesionCount} Spot Area(s) • ${affectedPct}%`
      : "No Spots Found";
  el.lesionSummaryText.textContent =
    lesionCount > 0
      ? `Background removed automatically. Found ${lesionCount} diseased area(s) covering ~${affectedPct}% of the leaf.`
      : "Background removed automatically. No major diseased spots found on the leaf.";

  if (!data.is_confident) {
    el.diagnosisBadge.className = "status-badge badge-uncertain";
    el.diagnosisBadge.textContent = "Any-Leaf Visual Match";
    el.diagnosisTitle.textContent = data.display_name;
    el.confidenceBar.classList.add("uncertain");
    el.lowConfidenceText.textContent = data.warning_message;
    el.lowConfidenceBox.classList.remove("hidden");
    el.treatmentCard.classList.remove("hidden");
    el.treatmentCard.open = true;
    el.topkDetails.open = false;
  } else {
    el.diagnosisBadge.className = `status-badge ${
      isHealthy ? "badge-healthy" : "badge-disease"
    }`;
    el.diagnosisBadge.textContent = isHealthy ? "Healthy Leaf" : "Disease Found";
    el.diagnosisTitle.textContent = data.display_name;
    el.confidenceBar.classList.remove("uncertain");
    el.lowConfidenceBox.classList.add("hidden");
    el.treatmentCard.classList.remove("hidden");
    el.treatmentCard.open = true;
    el.topkDetails.open = false;
  }

  el.topkList.innerHTML = "";
  (data.top_k || []).forEach((item) => {
    const li = document.createElement("li");
    const nameSpan = document.createElement("span");
    nameSpan.textContent = item.display_name;
    const scoreSpan = document.createElement("strong");
    scoreSpan.textContent = `${(item.confidence * 100).toFixed(2)}%`;
    li.append(nameSpan, scoreSpan);
    el.topkList.appendChild(li);
  });

  if (data.remedy) {
    el.treatmentSubtitle.textContent = data.remedy.common_name;
    el.remedyCrop.textContent = data.remedy.crop;
    el.remedySeverity.textContent = data.remedy.severity;
    el.remedyPathogen.textContent = data.remedy.pathogen_or_cause;
    renderMedicationGallery(el.remedyMedicationGallery, el.remedyMedications, data.remedy);
    renderList(el.remedySymptoms, data.remedy.symptoms);
    renderList(el.remedyPrevention, data.remedy.prevention);
    renderList(el.remedyTreatment, data.remedy.treatment);
  }

  el.resultsContent.classList.remove("hidden");
  loadOnlineResourcesForRemedy(data.remedy, data.display_name);
}

async function analyzeLeaf() {
  if (!state.selectedFile) {
    el.inputValidationHint.textContent =
      "Please upload a leaf image or capture a camera frame first.";
    el.inputValidationHint.classList.remove("hidden");
    el.dropZone.classList.add("needs-attention");
    return;
  }

  el.inputValidationHint.classList.add("hidden");
  el.emptyResultsState.classList.add("hidden");
  el.errorState.classList.add("hidden");
  el.resultsContent.classList.add("hidden");
  el.loadingState.classList.remove("hidden");
  el.analyzeBtn.disabled = true;

  state.abortController = new AbortController();

  const threshold = Number(el.thresholdSlider.value) / 100;
  const alpha = Number(el.alphaSlider.value) / 100;
  const vegetable = el.vegetableSelect.value || "auto";

  const formData = new FormData();
  formData.append("file", state.selectedFile);
  formData.append("threshold", threshold.toFixed(2));
  formData.append("alpha", alpha.toFixed(2));
  formData.append("include_gradcam", "true");
  formData.append("vegetable", vegetable);

  try {
    let payload = null;
    if (state.backendReady) {
      const response = await fetch(apiUrl("/api/predict"), {
        method: "POST",
        body: formData,
        signal: state.abortController.signal,
      });
      payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detailMsg =
          payload?.detail?.message ||
          payload?.detail ||
          `Server returned HTTP ${response.status}`;
        throw new Error(detailMsg);
      }
    } else if (window.BrowserLeafEngine && (state.browserAiReady || (await window.BrowserLeafEngine.isReady()))) {
      state.browserAiReady = true;
      payload = await window.BrowserLeafEngine.analyze(state.selectedFile, {
        threshold,
        alpha,
        vegetable,
      });
    } else {
      const response = await fetch(apiUrl("/api/predict"), {
        method: "POST",
        body: formData,
        signal: state.abortController.signal,
      });
      payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(
          payload?.detail?.message || payload?.detail || `Server returned HTTP ${response.status}`
        );
      }
    }

    displayPrediction(payload);
  } catch (err) {
    if (err.name === "AbortError") {
      el.emptyResultsState.classList.remove("hidden");
    } else if (err instanceof TypeError && window.BrowserLeafEngine && (await window.BrowserLeafEngine.isReady())) {
      try {
        const payload = await window.BrowserLeafEngine.analyze(state.selectedFile, {
          threshold,
          alpha,
          vegetable,
        });
        displayPrediction(payload);
        return;
      } catch (innerErr) {
        const isNotLeaf =
          innerErr.code === "LEAF_NOT_DETECTED" ||
          /leaf not detected/i.test(innerErr.message || "");
        showAnalysisError(innerErr.message, isNotLeaf);
      }
    } else if (err instanceof TypeError) {
      showAnalysisError(
        `Cannot reach the FastAPI backend at ${state.apiBase}. ` +
          "Start the backend server with `uvicorn backend.main:app --host 127.0.0.1 --port 8000` " +
          "or deploy with `assets/model.onnx` for browser AI inference.",
        false
      );
    } else {
      const isNotLeaf =
        err.code === "LEAF_NOT_DETECTED" ||
        /leaf not detected/i.test(err.message || "");
      showAnalysisError(err.message, isNotLeaf);
    }
  } finally {
    state.abortController = null;
    el.loadingState.classList.add("hidden");
    el.analyzeBtn.disabled = false;
  }
}

function resetWorkspace() {
  if (state.abortController) {
    state.abortController.abort();
  }
  setSelectedFile(null);
  state.gradcamDataUri = null;
  state.lastRemedy = null;
  el.fileInput.value = "";
  el.resultsContent.classList.add("hidden");
  el.errorState.classList.add("hidden");
  el.loadingState.classList.add("hidden");
  el.emptyResultsState.classList.remove("hidden");
}

function bindEvents() {
  el.apiBaseInput.value = state.apiBase;

  el.brandHomeBtn.addEventListener("click", () => switchTab("diagnose-view"));

  if (el.apiStatusPill) {
    el.apiStatusPill.addEventListener("click", () => {
      checkApiHealth();
      loadDiseaseCatalog();
    });
  }

  if (el.installAppBtn) {
    const isStandaloneApp =
      window.matchMedia("(display-mode: standalone)").matches ||
      window.matchMedia("(display-mode: fullscreen)").matches ||
      window.navigator.standalone === true ||
      document.referrer.startsWith("android-app://");

    if (isStandaloneApp) {
      el.installAppBtn.classList.add("hidden");
    } else {
      window.addEventListener("beforeinstallprompt", (event) => {
        event.preventDefault();
        state.deferredInstallPrompt = event;
        el.installAppBtn.classList.remove("hidden");
      });

      window.addEventListener("appinstalled", () => {
        state.deferredInstallPrompt = null;
        el.installAppBtn.classList.add("hidden");
      });

      el.installAppBtn.addEventListener("click", async () => {
        if (!state.deferredInstallPrompt) return;
        state.deferredInstallPrompt.prompt();
        await state.deferredInstallPrompt.userChoice;
        state.deferredInstallPrompt = null;
        el.installAppBtn.classList.add("hidden");
      });
    }
  }

  el.toggleApiConfig.addEventListener("click", () => {
    const isHidden = el.apiConfigBar.classList.contains("hidden");
    setApiConfigVisible(isHidden);
  });

  el.closeApiConfig.addEventListener("click", () => setApiConfigVisible(false));

  el.saveApiBase.addEventListener("click", () => {
    const cleaned = el.apiBaseInput.value.trim();
    if (!cleaned) return;
    state.apiBase = cleaned;
    localStorage.setItem("crop_api_base", cleaned);
    checkApiHealth();
    loadDiseaseCatalog();
  });

  el.resetApiBase.addEventListener("click", () => {
    localStorage.removeItem("crop_api_base");
    state.apiBase = DEFAULT_API_BASE;
    el.apiBaseInput.value = DEFAULT_API_BASE;
    checkApiHealth();
    loadDiseaseCatalog();
  });

  el.dismissModelBanner.addEventListener("click", () => {
    el.modelMissingBanner.classList.add("hidden");
  });

  el.copyTrainCmd.addEventListener("click", () => {
    copyTextWithFeedback(el.copyTrainCmd, el.trainCmdSnippet.textContent.trim());
  });

  el.bannerOpenCatalog.addEventListener("click", () => switchTab("catalog-view"));
  el.bannerRetryHealth.addEventListener("click", () => {
    checkApiHealth();
    loadDiseaseCatalog();
  });

  el.tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.view));
  });

  el.modeUploadBtn.addEventListener("click", () => switchInputMode("upload"));
  el.modeCameraBtn.addEventListener("click", () => switchInputMode("camera"));

  el.dropZone.addEventListener("click", () => el.fileInput.click());
  el.dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      el.fileInput.click();
    }
  });
  el.browseFileBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    el.fileInput.click();
  });

  el.fileInput.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (file) setSelectedFile(file);
  });

  el.removeFileBtn.addEventListener("click", () => {
    setSelectedFile(null);
    el.fileInput.value = "";
  });

  el.dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    el.dropZone.classList.add("dragover");
  });

  el.dropZone.addEventListener("dragleave", () => {
    el.dropZone.classList.remove("dragover");
  });

  el.dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    el.dropZone.classList.remove("dragover");
    const file = event.dataTransfer?.files?.[0];
    if (file) setSelectedFile(file);
  });

  el.captureBtn.addEventListener("click", captureCameraFrame);
  el.retakeBtn.addEventListener("click", () => {
    setSelectedFile(null);
    startCamera();
  });
  el.switchCameraBtn.addEventListener("click", () => {
    state.cameraFacingMode =
      state.cameraFacingMode === "environment" ? "user" : "environment";
    startCamera();
  });
  el.retryCameraBtn.addEventListener("click", startCamera);

  el.thresholdSlider.addEventListener("input", () => {
    el.thresholdValue.textContent = `${el.thresholdSlider.value}%`;
  });

  el.alphaSlider.addEventListener("input", () => {
    el.alphaValue.textContent = `${el.alphaSlider.value}%`;
  });

  el.resetSettingsBtn.addEventListener("click", () => {
    el.vegetableSelect.value = "auto";
    el.thresholdSlider.value = "70";
    el.thresholdValue.textContent = "70%";
    el.alphaSlider.value = "45";
    el.alphaValue.textContent = "45%";
  });

  el.analyzeBtn.addEventListener("click", analyzeLeaf);
  el.resetBtn.addEventListener("click", resetWorkspace);

  el.emptyUploadBtn.addEventListener("click", () => {
    switchInputMode("upload");
    el.fileInput.click();
  });
  el.emptyCameraBtn.addEventListener("click", () => switchInputMode("camera"));
  el.emptyCatalogBtn.addEventListener("click", () => switchTab("catalog-view"));

  el.cancelAnalyzeBtn.addEventListener("click", () => {
    if (state.abortController) {
      state.abortController.abort();
    }
  });
  el.retryAnalyzeBtn.addEventListener("click", analyzeLeaf);
  if (el.errorUploadLeafBtn) {
    el.errorUploadLeafBtn.addEventListener("click", () => {
      resetWorkspace();
      switchInputMode("upload");
      el.fileInput.click();
    });
  }
  el.errorOpenSettingsBtn.addEventListener("click", () => setApiConfigVisible(true));

  el.zoomOriginalBtn.addEventListener("click", () => {
    openLightbox("1. Your Original Photo", el.originalPreview.src);
  });
  el.zoomIsolatedBtn.addEventListener("click", () => {
    openLightbox("2. Isolated Leaf Only (Background Removed)", el.isolatedPreview.src);
  });
  el.zoomGradcamBtn.addEventListener("click", () => {
    openLightbox("3. Detected Disease Spots & Grad-CAM", el.gradcamPreview.src);
  });
  el.downloadGradcamBtn.addEventListener("click", () => {
    if (!state.gradcamDataUri) return;
    const link = document.createElement("a");
    link.href = state.gradcamDataUri;
    link.download = "gradcam-leaf-heatmap.png";
    link.click();
  });

  el.retakePhotoBtn.addEventListener("click", () => {
    resetWorkspace();
    switchInputMode("upload");
    el.fileInput.click();
  });

  el.copyRemedyBtn.addEventListener("click", () => {
    copyTextWithFeedback(el.copyRemedyBtn, formatRemedyText(state.lastRemedy));
  });
  el.printRemedyBtn.addEventListener("click", () => window.print());

  if (el.refreshOnlineBtn) {
    el.refreshOnlineBtn.addEventListener("click", () => {
      if (state.lastRemedy || state.lastDisplayName) {
        loadOnlineResourcesForRemedy(state.lastRemedy, state.lastDisplayName);
      }
    });
  }

  el.catalogSearch.addEventListener("input", (event) => {
    state.searchQuery = event.target.value;
    state.catalogVisibleCount = 48;
    renderCatalog();
  });

  el.cropFilters.forEach((chip) => {
    chip.addEventListener("click", () => {
      el.cropFilters.forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.activeCropFilter = chip.dataset.crop;
      state.catalogVisibleCount = 48;
      renderCatalog();
    });
  });

  if (el.catalogLoadMoreBtn) {
    el.catalogLoadMoreBtn.addEventListener("click", () => {
      state.catalogVisibleCount += 60;
      renderCatalog();
    });
  }

  el.clearCatalogFilters.addEventListener("click", clearCatalogFilters);

  el.closeDiseaseModal.addEventListener("click", closeDiseaseModal);
  el.modalCopyGuide.addEventListener("click", () => {
    copyTextWithFeedback(el.modalCopyGuide, formatRemedyText(state.modalRemedy));
  });
  el.modalGoDiagnose.addEventListener("click", () => {
    closeDiseaseModal();
    switchTab("diagnose-view");
  });
  el.diseaseModal.addEventListener("click", (event) => {
    if (event.target === el.diseaseModal) closeDiseaseModal();
  });

  el.closeLightboxModal.addEventListener("click", closeLightbox);
  el.lightboxModal.addEventListener("click", (event) => {
    if (event.target === el.lightboxModal) closeLightbox();
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeDiseaseModal();
      closeLightbox();
    }
  });
}

function init() {
  bindEvents();
  checkApiHealth();
  loadDiseaseCatalog();
  if ("serviceWorker" in navigator && window.location.protocol !== "file:") {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
})();
