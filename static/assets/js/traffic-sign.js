(function () {
  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function initSignLookup() {
    const input = document.querySelector("[data-sign-search-input]");
    const cards = Array.from(document.querySelectorAll("[data-sign-card]"));
    const summary = document.querySelector("[data-sign-search-summary]");
    const empty = document.querySelector("[data-sign-search-empty]");

    if (!input || cards.length === 0) {
      return;
    }

    function applyFilter() {
      const query = input.value.trim().toLowerCase();
      let visibleCount = 0;

      cards.forEach((card) => {
        const haystack = (card.dataset.signSearch || "").toLowerCase();
        const isVisible = !query || haystack.includes(query);
        card.classList.toggle("is-hidden", !isVisible);
        if (isVisible) {
          visibleCount += 1;
        }
      });

      if (summary) {
        summary.textContent = query
          ? `${visibleCount} / ${cards.length} biển phù hợp`
          : `${cards.length} biển Việt Nam`;
      }

      if (empty) {
        empty.classList.toggle("is-hidden", visibleCount > 0);
      }
    }

    input.addEventListener("input", applyFilter);
    applyFilter();
  }

  function initRecognizer() {
    const form = document.getElementById("recognizerForm");
    if (!form) {
      return;
    }

    const fileInput = document.getElementById("fileInput");
    const fileDrop = document.getElementById("fileDrop");
    const fileName = document.getElementById("fileName");
    const sourceRadios = Array.from(document.querySelectorAll('input[name="source_type"]'));
    const sourcePanels = Array.from(document.querySelectorAll("[data-source-panel]"));
    const imageUrl = document.getElementById("imageUrl");
    const analyzeButton = document.getElementById("analyzeButton");
    const sourceImage = document.getElementById("sourceImage");
    const sourcePlaceholder = document.getElementById("sourcePlaceholder");
    const scanOverlay = document.getElementById("scanOverlay");
    const summaryBanner = document.getElementById("summaryBanner");
    const summaryText = document.getElementById("summaryText");
    const sourceLabel = document.getElementById("sourceLabel");
    const modelResults = document.getElementById("modelResults");
    const openCorrectionButton = document.getElementById("openCorrectionButton");
    const previewWindow = document.querySelector(".preview-window");
    const regionOverlay = document.getElementById("regionOverlay");
    const addRegionButton = document.getElementById("addRegionButton");
    const clearRegionsButton = document.getElementById("clearRegionsButton");
    const regionHint = document.getElementById("regionHint");
    const cameraVideo = document.getElementById("cameraVideo");
    const startCameraButton = document.getElementById("startCameraButton");
    const cameraStatus = document.getElementById("cameraStatus");
    const correctionModal = document.getElementById("correctionModal");
    const correctionCropImage = document.getElementById("correctionCropImage");
    const correctionContext = document.getElementById("correctionContext");
    const correctionSearchInput = document.getElementById("correctionSearchInput");
    const correctionOptionsBox = document.getElementById("correctionOptions");
    const correctionStatus = document.getElementById("correctionStatus");
    const submitCorrectionButton = document.getElementById("submitCorrectionButton");
    const closeCorrectionButton = document.getElementById("closeCorrectionButton");
    const correctionBatchModal = document.getElementById("correctionBatchModal");
    const correctionBatchList = document.getElementById("correctionBatchList");
    const correctionBatchStatus = document.getElementById("correctionBatchStatus");
    const submitCorrectionBatchButton = document.getElementById("submitCorrectionBatchButton");
    const closeCorrectionBatchButton = document.getElementById("closeCorrectionBatchButton");

    let selectedFile = null;
    let regions = [];
    let selectedRegionId = null;
    let nextRegionId = 1;
    let activeDrag = null;
    let cameraStream = null;
    let cameraCapturedBlob = null;
    let cameraCapturedUrl = "";
    let isLoading = false;
    let lastPayload = null;
    let correctionOptions = [];
    let activeCorrectionRegion = null;
    let selectedCorrectionSign = null;
    let correctionQueue = [];
    let correctionQueueIndex = 0;

    function currentSourceType() {
      const checked = sourceRadios.find((radio) => radio.checked);
      return checked ? checked.value : "upload";
    }

    function showSourcePanel(type) {
      sourcePanels.forEach((panel) => {
        panel.classList.toggle("active", panel.dataset.sourcePanel === type);
      });

      if (type === "camera") {
        clearRegions({ silent: true });
        clearCameraCapture();
        setPreview("");
        updateCameraPrompt();
        return;
      }

      stopCameraStream();
      clearCameraCapture();
      regionOverlay.classList.remove("is-hidden");

      if (type === "upload" && selectedFile) {
        handleFile(selectedFile, { resetRegions: false });
      } else if (type === "url" && imageUrl.value.trim()) {
        setPreview(imageUrl.value.trim());
      } else {
        setPreview("");
      }
    }

    function setLoading(nextValue) {
      isLoading = nextValue;
      analyzeButton.disabled = nextValue;
      analyzeButton.innerHTML = nextValue
        ? '<span class="spinner"></span>Đang dự đoán'
        : '<i class="bi bi-cpu-fill"></i>Nhận diện biển báo';
      scanOverlay.classList.toggle("active", nextValue);
    }

    function setPreview(src) {
      cameraVideo.classList.remove("visible");

      if (!src) {
        sourceImage.classList.remove("visible");
        sourceImage.removeAttribute("src");
        sourcePlaceholder.classList.remove("is-hidden");
        renderRegions();
        return;
      }

      sourceImage.src = src;
      sourceImage.classList.add("visible");
      sourcePlaceholder.classList.add("is-hidden");
      renderRegions();
    }

    function showCameraPreview() {
      sourceImage.classList.remove("visible");
      sourceImage.removeAttribute("src");

      const hasStream = Boolean(cameraStream);
      cameraVideo.classList.toggle("visible", hasStream);
      sourcePlaceholder.classList.toggle("is-hidden", hasStream);
      if (hasStream) {
        updateCameraPrompt();
      }
      renderRegions();
    }

    function handleFile(file, options = {}) {
      const { resetRegions = true } = options;
      selectedFile = file || null;
      fileName.textContent = selectedFile ? selectedFile.name : "Chưa có ảnh";

      if (resetRegions) {
        clearRegions({ silent: true });
      }

      if (!selectedFile) {
        setPreview("");
        return;
      }

      const reader = new FileReader();
      reader.onload = (event) => setPreview(event.target.result);
      reader.readAsDataURL(selectedFile);
    }

    function containedMediaRect(containerRect, naturalWidth, naturalHeight) {
      if (!naturalWidth || !naturalHeight) {
        return null;
      }

      const containerRatio = containerRect.width / Math.max(1, containerRect.height);
      const mediaRatio = naturalWidth / Math.max(1, naturalHeight);
      let width = containerRect.width;
      let height = containerRect.height;

      if (mediaRatio > containerRatio) {
        height = width / mediaRatio;
      } else {
        width = height * mediaRatio;
      }

      return {
        left: containerRect.left + (containerRect.width - width) / 2,
        top: containerRect.top + (containerRect.height - height) / 2,
        width,
        height,
      };
    }

    function getDisplayedImageRect() {
      if (!previewWindow) {
        return null;
      }

      let naturalWidth = 0;
      let naturalHeight = 0;
      if (sourceImage.classList.contains("visible") && sourceImage.naturalWidth) {
        naturalWidth = sourceImage.naturalWidth;
        naturalHeight = sourceImage.naturalHeight;
      } else if (cameraVideo.classList.contains("visible") && cameraVideo.videoWidth) {
        naturalWidth = cameraVideo.videoWidth;
        naturalHeight = cameraVideo.videoHeight;
      } else {
        return null;
      }

      const containerRect = previewWindow.getBoundingClientRect();
      const rect = containedMediaRect(containerRect, naturalWidth, naturalHeight);
      if (!rect) {
        return null;
      }

      return {
        left: rect.left - containerRect.left,
        top: rect.top - containerRect.top,
        width: rect.width,
        height: rect.height,
      };
    }

    function clamp(value, min, max) {
      return Math.min(Math.max(value, min), max);
    }

    function clampRegion(region) {
      const minSize = 0.03;
      const next = { ...region };
      next.w = clamp(Number(next.w) || minSize, minSize, 1);
      next.h = clamp(Number(next.h) || minSize, minSize, 1);
      next.x = clamp(Number(next.x) || 0, 0, Math.max(0, 1 - next.w));
      next.y = clamp(Number(next.y) || 0, 0, Math.max(0, 1 - next.h));
      return next;
    }

    function updateRegionHint() {
      const count = regions.length;
      if (!regionHint) {
        return;
      }

      if (count) {
        regionHint.textContent = `${count} khung đã chọn. Kết quả output sẽ bám theo số thứ tự từng khung.`;
      } else if (currentSourceType() === "camera") {
        if (cameraStream) {
          regionHint.textContent = "Nhấn Enter để chụp ảnh từ camera, sau đó thêm khung vuông để dự đoán.";
        } else if (cameraCapturedBlob) {
          regionHint.textContent = "Đã chụp ảnh camera. Có thể thêm khung vuông hoặc bấm nhận diện để quét tự động.";
        } else {
          regionHint.textContent = "Bật camera rồi nhấn Enter để chụp ảnh trước khi khoanh vùng.";
        }
      } else {
        regionHint.textContent = "Chưa chọn khung, hệ thống sẽ quét ảnh tự động.";
      }
      clearRegionsButton.disabled = count === 0;
    }

    function renderRegions() {
      if (!regionOverlay) {
        return;
      }

      regionOverlay.innerHTML = "";
      updateRegionHint();

      const imageRect = getDisplayedImageRect();
      const canShow = imageRect && regions.length > 0;
      regionOverlay.classList.toggle("is-hidden", !canShow);

      if (!canShow) {
        return;
      }

      regions = regions.map(clampRegion);

      regions.forEach((region, index) => {
        const box = document.createElement("div");
        box.className = `region-box${region.id === selectedRegionId ? " is-selected" : ""}`;
        box.style.left = `${imageRect.left + region.x * imageRect.width}px`;
        box.style.top = `${imageRect.top + region.y * imageRect.height}px`;
        box.style.width = `${region.w * imageRect.width}px`;
        box.style.height = `${region.h * imageRect.height}px`;
        box.dataset.regionId = String(region.id);

        const number = document.createElement("span");
        number.className = "region-number";
        number.textContent = String(index + 1);

        const resize = document.createElement("span");
        resize.className = "region-resize";
        resize.title = "Kéo để đổi kích thước";

        box.append(number, resize);
        box.addEventListener("pointerdown", (event) => startRegionDrag(event, region.id, "move"));
        resize.addEventListener("pointerdown", (event) => startRegionDrag(event, region.id, "resize"));
        regionOverlay.appendChild(box);
      });
    }

    function addRegion() {
      if (currentSourceType() === "camera" && cameraStream) {
        window.alert("Hãy nhấn Enter để chụp ảnh camera trước, rồi mới thêm khung dự đoán.");
        return;
      }

      const imageRect = getDisplayedImageRect();
      if (!imageRect) {
        window.alert(currentSourceType() === "camera" ? "Hãy bật camera và nhấn Enter để chụp ảnh trước khi thêm khung." : "Hãy chọn ảnh hoặc nhập URL ảnh trước khi thêm khung.");
        return;
      }

      const squarePx = Math.min(imageRect.width, imageRect.height) * 0.32;
      const w = squarePx / imageRect.width;
      const h = squarePx / imageRect.height;
      const offset = (regions.length % 4) * 0.045;
      const region = clampRegion({
        id: nextRegionId,
        x: 0.5 - w / 2 + offset,
        y: 0.5 - h / 2 + offset,
        w,
        h,
      });

      nextRegionId += 1;
      regions.push(region);
      selectedRegionId = region.id;
      renderRegions();
    }

    function clearRegions(options = {}) {
      const { silent = false } = options;
      regions = [];
      selectedRegionId = null;
      activeDrag = null;
      if (!silent) {
        updateRegionHint();
      }
      renderRegions();
    }

    function startRegionDrag(event, regionId, mode) {
      event.preventDefault();
      event.stopPropagation();

      const imageRect = getDisplayedImageRect();
      const region = regions.find((item) => item.id === regionId);
      if (!imageRect || !region) {
        return;
      }

      selectedRegionId = regionId;
      activeDrag = {
        mode,
        regionId,
        startX: event.clientX,
        startY: event.clientY,
        imageRect,
        original: { ...region },
      };

      document.addEventListener("pointermove", moveRegion);
      document.addEventListener("pointerup", stopRegionDrag, { once: true });
      renderRegions();
    }

    function moveRegion(event) {
      if (!activeDrag) {
        return;
      }

      const region = regions.find((item) => item.id === activeDrag.regionId);
      if (!region) {
        return;
      }

      const dx = event.clientX - activeDrag.startX;
      const dy = event.clientY - activeDrag.startY;
      const rect = activeDrag.imageRect;
      const original = activeDrag.original;

      if (activeDrag.mode === "move") {
        region.x = clamp(original.x + dx / rect.width, 0, Math.max(0, 1 - original.w));
        region.y = clamp(original.y + dy / rect.height, 0, Math.max(0, 1 - original.h));
      } else {
        const originalPx = original.w * rect.width;
        const maxPx = Math.max(
          30,
          Math.min((1 - original.x) * rect.width, (1 - original.y) * rect.height)
        );
        const nextPx = clamp(originalPx + Math.max(dx, dy), 30, maxPx);
        region.w = nextPx / rect.width;
        region.h = nextPx / rect.height;
      }

      renderRegions();
    }

    function stopRegionDrag() {
      document.removeEventListener("pointermove", moveRegion);
      activeDrag = null;
      renderRegions();
    }

    function regionsForRequest() {
      return regions.map((region, index) => {
        const clamped = clampRegion(region);
        return {
          index: index + 1,
          x: Number(clamped.x.toFixed(6)),
          y: Number(clamped.y.toFixed(6)),
          w: Number(clamped.w.toFixed(6)),
          h: Number(clamped.h.toFixed(6)),
        };
      });
    }

    function renderVietnamMatch(match) {
      if (!match) {
        return `
          <div class="vietnam-match muted-box">
            <strong>203 template wiki</strong>
            <span>Chưa tìm được biển Việt Nam khớp rõ ràng.</span>
          </div>
        `;
      }

      return `
        <div class="reference-match vietnam-match">
          <img src="${escapeHtml(match.image_url || "")}" alt="${escapeHtml(match.label || "")}">
          <div>
            <span class="model-tag">${escapeHtml(match.source_label || "Wiki 203")} · ${escapeHtml(match.confidence)}%</span>
            <h4>${escapeHtml(match.display_code || "")} - ${escapeHtml(match.label || "")}</h4>
            <p>${escapeHtml(match.purpose || match.description || "")}</p>
            <div class="result-meta">
              <span>${escapeHtml(match.category || "")}</span>
              <span>${escapeHtml(match.english_name || "")}</span>
            </div>
          </div>
        </div>
      `;
    }

    function renderReference(primary, vietnamMatch) {
      if (primary.source === "vietnam_template") {
        return renderVietnamMatch(vietnamMatch);
      }

      if (!primary.image_url) {
        return "";
      }

      const equivalent = primary.vietnam_equivalent;
      const equivalentText = equivalent
        ? `<span>Tương ứng 203: ${escapeHtml(equivalent.display_code || "")} - ${escapeHtml(equivalent.label || "")}</span>`
        : "";

      return `
        <div class="reference-match">
          <img src="${escapeHtml(primary.image_url)}" alt="${escapeHtml(primary.label || "")}">
          <div>
            <span class="model-tag">Ảnh mẫu GTSRB</span>
            <h4>${escapeHtml(primary.label || "")}</h4>
            <p>${escapeHtml(primary.description || "")}</p>
            <div class="result-meta">
              <span>Lớp ${escapeHtml(primary.class_id ?? "")}</span>
              <span>${escapeHtml(primary.source_label || "GTSRB 43 lớp")}</span>
              ${equivalentText}
            </div>
          </div>
        </div>
      `;
    }

    function renderModelCard(model) {
      const keyClass = escapeHtml(model.key || "");
      const name = escapeHtml(model.name || "Model");
      const match = model.vietnam_match || null;

      if (model.status !== "success") {
        return `
          <article class="result-card ${keyClass} has-error">
            <div class="result-head">
              <span class="model-tag">${name}</span>
              <span class="confidence">Lỗi</span>
            </div>
            <h3>Chưa chạy được model</h3>
            <p>${escapeHtml(model.error || "Không có thông tin lỗi.")}</p>
            ${model.vietnam_match && model.vietnam_match.is_reliable ? renderVietnamMatch(model.vietnam_match) : ""}
            <div class="result-meta">
              <span>${escapeHtml(model.model_file || "")}</span>
              <span>${escapeHtml(model.input_size || "")}</span>
            </div>
          </article>
        `;
      }

      const top = model.top_prediction || {};
      const primary = model.primary_result || {};
      const headline = primary.label || top.label || "Không rõ";
      const modelConfidence = top.confidence ?? primary.confidence ?? "--";
      const headlineDescription = primary.description || top.description || "";
      const noteLabel = `Dự đoán riêng của ${name}:`;
      const noteValue = `${top.label || "Không rõ"} · ${top.confidence ?? "--"}%`;

      return `
        <article class="result-card ${keyClass}">
          <div class="result-head">
            <span class="model-tag">${name}</span>
            <span class="confidence">${escapeHtml(modelConfidence)}%</span>
          </div>
          <h3>${escapeHtml(headline)}</h3>
          <p>${escapeHtml(headlineDescription)}</p>
          <div class="gtsrb-note">
            <strong>${escapeHtml(noteLabel)}</strong>
            <span>${escapeHtml(noteValue)}</span>
          </div>
          <div class="result-meta">
            <span>${escapeHtml(primary.source_label || "GTSRB 43 lớp")}</span>
            <span>${escapeHtml(primary.category || top.category || "")}</span>
            <span>${escapeHtml(model.model_file || "")}</span>
          </div>
          ${renderReference(primary, match)}
        </article>
      `;
    }

    function regionTitle(region) {
      const primary = region.primary_result || {};
      if (primary.label) {
        const confidence = primary.confidence !== undefined ? ` (${primary.confidence}%)` : "";
        return `${primary.label}${confidence}`;
      }
      return region.summary || "Chưa có kết quả rõ ràng";
    }

    function firstPrimaryResult(payload) {
      const models = Array.isArray(payload?.models) ? payload.models : [];
      for (const model of models) {
        if (model && model.primary_result && model.primary_result.label) {
          return model.primary_result;
        }
      }
      return null;
    }

    function correctionCandidates() {
      if (!lastPayload) {
        return [];
      }

      const regionResults = Array.isArray(lastPayload.regions) ? lastPayload.regions : [];
      if (regionResults.length) {
        return regionResults
          .filter((region) => region && region.crop_image_url)
          .map((region) => ({ ...region, correction_label: `Khung ${region.index}` }));
      }

      if (!lastPayload.source_image_url) {
        return [];
      }

      const primary = firstPrimaryResult(lastPayload);
      return [
        {
          index: "toan-anh",
          correction_label: "Toàn ảnh",
          crop_image_url: lastPayload.source_image_url,
          primary_result: primary || {},
          summary: lastPayload.summary || "Nguyên ảnh đầu vào",
          is_full_image: true,
        },
      ];
    }

    function updateCorrectionButtonState() {
      const count = correctionCandidates().length;
      openCorrectionButton.disabled = count === 0;
      openCorrectionButton.innerHTML = count > 1
        ? `<i class="bi bi-database-fill-up"></i>Cập nhật (${count})`
        : '<i class="bi bi-database-fill-up"></i>Cập nhật';
    }

    function renderRegionGroup(region) {
      const models = Array.isArray(region.models) ? region.models : [];
      const index = region.index ?? "?";

      return `
        <section class="region-result-group">
          <div class="region-result-head">
            <div class="region-result-main">
              <span class="region-index">Khung ${escapeHtml(index)}</span>
              <strong>${escapeHtml(regionTitle(region))}</strong>
            </div>
            <button class="secondary-button" type="button" data-correct-region-index="${escapeHtml(index)}">
              <i class="bi bi-database-fill-up"></i>
              Cập nhật
            </button>
          </div>
          <div class="region-model-grid">
            ${
              models.length
                ? models.map(renderModelCard).join("")
                : `
                  <article class="result-card has-error">
                    <div class="result-head">
                      <span class="model-tag">Backend</span>
                      <span class="confidence">Lỗi</span>
                    </div>
                    <h3>Không có dữ liệu model</h3>
                    <p>Backend chưa trả kết quả cho khung ${escapeHtml(index)}.</p>
                  </article>
                `
            }
          </div>
        </section>
      `;
    }

    function renderEmptyBackendResult() {
      return `
        <article class="result-card has-error">
          <div class="result-head">
            <span class="model-tag">Backend</span>
            <span class="confidence">Lỗi</span>
          </div>
          <h3>Không có dữ liệu model</h3>
          <p>Phản hồi không chứa danh sách kết quả dự đoán.</p>
        </article>
      `;
    }

    function renderResults(payload) {
      lastPayload = payload;
      summaryBanner.classList.remove("is-hidden");
      summaryText.textContent = payload.summary || "Đã nhận phản hồi từ backend.";
      sourceLabel.textContent = payload.source_label || "Nguồn ảnh";

      const regionResults = Array.isArray(payload.regions) ? payload.regions : [];
      const hasRegionResults = regionResults.length > 0;
      modelResults.classList.toggle("has-region-groups", hasRegionResults);
      updateCorrectionButtonState();

      if (currentSourceType() === "camera" && cameraStream) {
        showCameraPreview();
      } else if (currentSourceType() === "camera") {
        setPreview(hasRegionResults ? (payload.source_image_url || "") : (payload.annotated_image_url || payload.source_image_url || ""));
      } else if (hasRegionResults) {
        setPreview(payload.source_image_url || payload.annotated_image_url || "");
      } else {
        setPreview(payload.annotated_image_url || payload.source_image_url || "");
      }

      if (hasRegionResults) {
        modelResults.innerHTML = regionResults.map(renderRegionGroup).join("");
        return;
      }

      const models = Array.isArray(payload.models) ? payload.models : [];
      modelResults.innerHTML = models.length ? models.map(renderModelCard).join("") : renderEmptyBackendResult();
    }

    function renderError(error) {
      lastPayload = null;
      updateCorrectionButtonState();
      summaryBanner.classList.remove("is-hidden");
      sourceLabel.textContent = "Lỗi xử lý";
      summaryText.textContent = error.message || "Không thể phân tích ảnh.";
      modelResults.classList.remove("has-region-groups");
      modelResults.innerHTML = `
        <article class="result-card has-error">
          <div class="result-head">
            <span class="model-tag">CNN</span>
            <span class="confidence">Lỗi</span>
          </div>
          <h3>Không có kết quả</h3>
          <p>${escapeHtml(error.message || "Không thể phân tích ảnh.")}</p>
        </article>
        <article class="result-card efficientnetb3 has-error">
          <div class="result-head">
            <span class="model-tag">EfficientNetB3</span>
            <span class="confidence">Lỗi</span>
          </div>
          <h3>Không có kết quả</h3>
          <p>${escapeHtml(error.message || "Không thể phân tích ảnh.")}</p>
        </article>
      `;
    }

    async function analyze(event) {
      if (event) {
        event.preventDefault();
      }

      if (isLoading) {
        return;
      }

      const sourceType = currentSourceType();
      const formData = new FormData();
      formData.append("source_type", sourceType);

      try {
        if (sourceType === "upload") {
          if (!selectedFile) {
            window.alert("Hãy chọn một ảnh trước.");
            return;
          }
          formData.append("file", selectedFile);
          const selectedRegions = regionsForRequest();
          if (selectedRegions.length) {
            formData.append("regions", JSON.stringify(selectedRegions));
          }
        }

        if (sourceType === "url") {
          const value = imageUrl.value.trim();
          if (!value) {
            window.alert("Hãy nhập URL ảnh online.");
            return;
          }
          formData.append("image_url", value);
          const selectedRegions = regionsForRequest();
          if (selectedRegions.length) {
            formData.append("regions", JSON.stringify(selectedRegions));
          }
          setPreview(value);
        }

        if (sourceType === "camera") {
          if (cameraStream) {
            window.alert("Hãy nhấn Enter để chụp ảnh camera trước, rồi khoanh vùng và bấm nhận diện.");
            return;
          }

          if (!cameraCapturedBlob) {
            window.alert("Hãy bật camera và nhấn Enter để chụp ảnh trước.");
            return;
          }

          formData.append("file", cameraCapturedBlob, "camera-frame.jpg");
          const selectedRegions = regionsForRequest();
          if (selectedRegions.length) {
            formData.append("regions", JSON.stringify(selectedRegions));
          }
        }

        setLoading(true);
        summaryBanner.classList.add("is-hidden");

        const response = await fetch("/predict", {
          method: "POST",
          body: formData,
        });
        const payload = await response.json();

        if (!response.ok || payload.error) {
          throw new Error(payload.error || "Không thể phân tích ảnh.");
        }

        renderResults(payload);
      } catch (error) {
        renderError(error);
      } finally {
        setLoading(false);
      }
    }

    async function startCamera() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        window.alert("Trình duyệt không hỗ trợ camera hoặc trang chưa chạy qua http/https.");
        return;
      }

      try {
        clearCameraCapture();
        clearRegions({ silent: true });

        try {
          cameraStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "environment" },
            audio: false,
          });
        } catch (_) {
          cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        }

        cameraVideo.srcObject = cameraStream;
        await cameraVideo.play();
        cameraStatus.textContent = "Nhấn Enter để chụp ảnh từ camera.";
        showCameraPreview();
      } catch (error) {
        cameraStatus.textContent = "Không mở được camera.";
        window.alert(error.message || "Không mở được camera.");
      }
    }

    function stopCameraStream() {
      if (!cameraStream) {
        return;
      }

      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
      cameraVideo.srcObject = null;
      cameraVideo.classList.remove("visible");
      if (cameraStatus) {
        cameraStatus.textContent = "Camera chưa bật";
      }
    }

    function updateCameraPrompt() {
      if (!cameraStatus || currentSourceType() !== "camera" || isLoading) {
        return;
      }

      if (cameraStream) {
        cameraStatus.textContent = "Nhấn Enter để chụp ảnh từ camera.";
      } else if (cameraCapturedBlob) {
        cameraStatus.textContent = "Đã chụp ảnh. Thêm khung rồi bấm nhận diện, hoặc bấm nhận diện để quét tự động.";
      } else {
        cameraStatus.textContent = "Camera chưa bật";
      }
    }

    function clearCameraCapture() {
      cameraCapturedBlob = null;
      if (cameraCapturedUrl) {
        URL.revokeObjectURL(cameraCapturedUrl);
        cameraCapturedUrl = "";
      }
    }

    async function captureCameraStill() {
      if (!cameraStream) {
        return;
      }

      try {
        const blob = await captureCameraFrame();
        clearCameraCapture();
        cameraCapturedBlob = blob;
        cameraCapturedUrl = URL.createObjectURL(blob);
        stopCameraStream();
        setPreview(cameraCapturedUrl);
        updateCameraPrompt();
      } catch (error) {
        window.alert(error.message || "Không chụp được khung hình camera.");
      }
    }

    function captureCameraFrame() {
      if (!cameraVideo.videoWidth || !cameraVideo.videoHeight) {
        throw new Error("Camera chưa sẵn sàng.");
      }

      const canvas = document.createElement("canvas");
      canvas.width = cameraVideo.videoWidth;
      canvas.height = cameraVideo.videoHeight;
      const context = canvas.getContext("2d");
      context.drawImage(cameraVideo, 0, 0, canvas.width, canvas.height);

      return new Promise((resolve, reject) => {
        canvas.toBlob(
          (blob) => {
            if (blob) {
              resolve(blob);
            } else {
              reject(new Error("Không chụp được khung hình camera."));
            }
          },
          "image/jpeg",
          0.92
        );
      });
    }

    async function loadCorrectionOptions() {
      if (correctionOptions.length) {
        return correctionOptions;
      }

      const response = await fetch("/correction-options");
      const payload = await response.json();
      if (!response.ok || payload.error) {
        throw new Error(payload.error || "Không tải được danh sách biển báo.");
      }

      correctionOptions = Array.isArray(payload.options) ? payload.options : [];
      return correctionOptions;
    }

    function beginCorrectionFlow() {
      const candidates = correctionCandidates();
      if (!candidates.length) {
        window.alert("Chưa có ảnh để cập nhật. Hãy nhận diện trước.");
        return;
      }

      if (candidates.length === 1) {
        startCorrectionQueue(candidates);
        return;
      }

      openCorrectionBatchModal(candidates);
    }

    function startCorrectionQueue(items) {
      correctionQueue = items.slice();
      correctionQueueIndex = 0;
      closeCorrectionBatchModal();
      openCorrectionEditor(correctionQueue[correctionQueueIndex]);
    }

    function openCorrectionBatchModal(candidates) {
      correctionBatchList.innerHTML = candidates
        .map((item, index) => {
          const title = item.correction_label || `Khung ${item.index}`;
          return `
            <label class="correction-batch-item">
              <input type="checkbox" data-correction-batch-index="${index}">
              <img src="${escapeHtml(item.crop_image_url)}" alt="${escapeHtml(title)}">
              <strong>${escapeHtml(title)}</strong>
              <span>${escapeHtml(regionTitle(item))}</span>
            </label>
          `;
        })
        .join("");

      correctionBatchModal.dataset.candidates = JSON.stringify(candidates.map((_, index) => index));
      correctionBatchModal._correctionCandidates = candidates;
      correctionBatchStatus.textContent = "Tích các ảnh sai cần cập nhật.";
      submitCorrectionBatchButton.disabled = true;
      correctionBatchModal.classList.remove("is-hidden");
    }

    function closeCorrectionBatchModal() {
      correctionBatchModal.classList.add("is-hidden");
      correctionBatchList.innerHTML = "";
      correctionBatchModal._correctionCandidates = [];
    }

    function updateCorrectionBatchState() {
      const checkedCount = correctionBatchList.querySelectorAll("input:checked").length;
      submitCorrectionBatchButton.disabled = checkedCount === 0;
      correctionBatchStatus.textContent = checkedCount
        ? `${checkedCount} ảnh sẽ được cập nhật lần lượt.`
        : "Chọn ít nhất một ảnh sai.";
    }

    function submitCorrectionBatch() {
      const candidates = correctionBatchModal._correctionCandidates || [];
      const selected = Array.from(correctionBatchList.querySelectorAll("input:checked"))
        .map((input) => candidates[Number(input.dataset.correctionBatchIndex)])
        .filter(Boolean);

      if (!selected.length) {
        return;
      }

      startCorrectionQueue(selected);
    }

    function openCorrectionEditor(region) {
      if (!region || !region.crop_image_url) {
        window.alert("Chưa có ảnh crop để cập nhật. Hãy nhận diện lại trước.");
        return;
      }

      activeCorrectionRegion = region;
      selectedCorrectionSign = null;
      correctionCropImage.src = region.crop_image_url;
      const title = region.correction_label || (region.is_full_image ? "Toàn ảnh" : `Khung ${region.index}`);
      const progress = correctionQueue.length > 1 ? ` (${correctionQueueIndex + 1}/${correctionQueue.length})` : "";
      correctionContext.textContent = `Đang cập nhật ${title}${progress}. Kết quả hiện tại: ${regionTitle(region)}.`;
      correctionSearchInput.value = "";
      correctionStatus.textContent = "Đang tải danh sách biển báo...";
      submitCorrectionButton.disabled = true;
      correctionModal.classList.remove("is-hidden");
      correctionSearchInput.focus();

      loadCorrectionOptions()
        .then(() => {
          correctionStatus.textContent = "Tìm và chọn biển đúng.";
          renderCorrectionOptions("");
        })
        .catch((error) => {
          correctionStatus.textContent = error.message || "Không tải được danh sách biển báo.";
          correctionOptionsBox.innerHTML = "";
        });
    }

    function closeCorrectionModal() {
      correctionModal.classList.add("is-hidden");
      activeCorrectionRegion = null;
      selectedCorrectionSign = null;
      correctionQueue = [];
      correctionQueueIndex = 0;
      correctionOptionsBox.innerHTML = "";
    }

    function renderCorrectionOptions(query) {
      const normalizedQuery = query.trim().toLowerCase();
      const filtered = correctionOptions
        .filter((option) => {
          const haystack = `${option.search_text || ""} ${option.display_code || ""} ${option.label || ""}`.toLowerCase();
          return !normalizedQuery || haystack.includes(normalizedQuery);
        })
        .slice(0, 80);

      if (!filtered.length) {
        correctionOptionsBox.innerHTML = `
          <div class="gtsrb-note">
            <strong>Không tìm thấy biển phù hợp</strong>
            <span>Thử nhập mã biển, ví dụ 103c, hoặc tên như cấm rẽ trái.</span>
          </div>
        `;
        return;
      }

      correctionOptionsBox.innerHTML = filtered
        .map((option) => {
          const isSelected = selectedCorrectionSign && selectedCorrectionSign.id === option.id;
          return `
            <button class="correction-option${isSelected ? " is-selected" : ""}" type="button" data-sign-id="${escapeHtml(option.id)}">
              <img src="${escapeHtml(option.image_url || "")}" alt="${escapeHtml(option.label || "")}">
              <span>
                <strong>${escapeHtml(option.display_code || option.id)} - ${escapeHtml(option.label || "")}</strong>
                <span>${escapeHtml(option.category || "")}</span>
              </span>
            </button>
          `;
        })
        .join("");
    }

    function selectCorrectionSign(signId) {
      selectedCorrectionSign = correctionOptions.find((option) => String(option.id) === String(signId)) || null;
      submitCorrectionButton.disabled = !selectedCorrectionSign;
      correctionStatus.textContent = selectedCorrectionSign
        ? `Đã chọn: ${selectedCorrectionSign.display_code} - ${selectedCorrectionSign.label}`
        : "Chưa chọn biển đúng.";
      renderCorrectionOptions(correctionSearchInput.value);
    }

    async function submitCorrection() {
      if (!activeCorrectionRegion || !selectedCorrectionSign) {
        return;
      }

      submitCorrectionButton.disabled = true;
      correctionStatus.textContent = "Đang lưu mẫu mới và cập nhật bộ nhận diện...";

      try {
        const response = await fetch("/corrections", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            crop_image_url: activeCorrectionRegion.crop_image_url,
            sign_id: selectedCorrectionSign.id,
          }),
        });
        const payload = await response.json();

        if (!response.ok || payload.error) {
          throw new Error(payload.error || "Không cập nhật được mẫu mới.");
        }

        correctionStatus.textContent = payload.message || "Đã cập nhật mẫu mới.";
        summaryBanner.classList.remove("is-hidden");
        sourceLabel.textContent = "Đã cập nhật dữ liệu";
        summaryText.textContent = payload.message || "Mẫu mới đã được lưu và ưu tiên cho lần dự đoán tiếp theo.";

        if (activeCorrectionRegion) {
          const correctedLabel = `${selectedCorrectionSign.display_code} - ${selectedCorrectionSign.label}`;
          activeCorrectionRegion.primary_result = {
            label: correctedLabel,
            confidence: 100,
            source_label: "Dữ liệu cập nhật",
          };
          activeCorrectionRegion.summary = `Đã cập nhật đúng: ${correctedLabel}`;

          if (activeCorrectionRegion.is_full_image) {
            lastPayload.summary = `Đã cập nhật đúng cho toàn ảnh: ${correctedLabel}`;
          } else if (Array.isArray(lastPayload.regions)) {
            modelResults.innerHTML = lastPayload.regions.map(renderRegionGroup).join("");
          }
        }

        updateCorrectionButtonState();

        if (correctionQueueIndex + 1 < correctionQueue.length) {
          correctionQueueIndex += 1;
          window.setTimeout(() => openCorrectionEditor(correctionQueue[correctionQueueIndex]), 650);
        } else {
          window.setTimeout(closeCorrectionModal, 650);
        }
      } catch (error) {
        correctionStatus.textContent = error.message || "Không cập nhật được mẫu mới.";
        submitCorrectionButton.disabled = false;
      }
    }

    fileInput.addEventListener("change", () => {
      handleFile(fileInput.files && fileInput.files[0]);
    });

    sourceRadios.forEach((radio) => {
      radio.addEventListener("change", () => {
        showSourcePanel(radio.value);
      });
    });

    imageUrl.addEventListener("input", () => {
      const value = imageUrl.value.trim();
      clearRegions({ silent: true });
      if (currentSourceType() === "url" && value.startsWith("http")) {
        setPreview(value);
      }
    });

    fileDrop.addEventListener("dragover", (event) => {
      event.preventDefault();
      fileDrop.classList.add("dragging");
    });

    fileDrop.addEventListener("dragleave", () => {
      fileDrop.classList.remove("dragging");
    });

    fileDrop.addEventListener("drop", (event) => {
      event.preventDefault();
      fileDrop.classList.remove("dragging");
      const file = event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) {
        handleFile(file);
      }
    });

    addRegionButton.addEventListener("click", addRegion);
    clearRegionsButton.addEventListener("click", () => clearRegions());
    startCameraButton.addEventListener("click", startCamera);
    openCorrectionButton.addEventListener("click", beginCorrectionFlow);
    closeCorrectionButton.addEventListener("click", closeCorrectionModal);
    submitCorrectionButton.addEventListener("click", submitCorrection);
    closeCorrectionBatchButton.addEventListener("click", closeCorrectionBatchModal);
    submitCorrectionBatchButton.addEventListener("click", submitCorrectionBatch);
    correctionBatchList.addEventListener("change", updateCorrectionBatchState);
    correctionSearchInput.addEventListener("input", () => renderCorrectionOptions(correctionSearchInput.value));
    correctionOptionsBox.addEventListener("click", (event) => {
      const optionButton = event.target.closest("[data-sign-id]");
      if (optionButton) {
        selectCorrectionSign(optionButton.dataset.signId);
      }
    });
    correctionModal.addEventListener("click", (event) => {
      if (event.target === correctionModal) {
        closeCorrectionModal();
      }
    });
    correctionBatchModal.addEventListener("click", (event) => {
      if (event.target === correctionBatchModal) {
        closeCorrectionBatchModal();
      }
    });
    modelResults.addEventListener("click", (event) => {
      const button = event.target.closest("[data-correct-region-index]");
      if (button) {
        beginCorrectionFlow();
      }
    });
    sourceImage.addEventListener("load", renderRegions);
    window.addEventListener("resize", () => {
      renderRegions();
      if (currentSourceType() === "camera") {
        showCameraPreview();
      }
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !correctionBatchModal.classList.contains("is-hidden")) {
        closeCorrectionBatchModal();
        return;
      }

      if (event.key === "Escape" && !correctionModal.classList.contains("is-hidden")) {
        closeCorrectionModal();
        return;
      }

      if (event.key !== "Enter" || currentSourceType() !== "camera" || !cameraStream) {
        return;
      }

      if (!correctionModal.classList.contains("is-hidden")) {
        return;
      }

      if (!correctionBatchModal.classList.contains("is-hidden")) {
        return;
      }

      event.preventDefault();
      captureCameraStill();
    });

    form.addEventListener("submit", analyze);
    showSourcePanel(currentSourceType());
    updateRegionHint();
    updateCorrectionButtonState();
  }

  initSignLookup();
  initRecognizer();
})();
