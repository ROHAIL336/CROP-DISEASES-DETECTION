(() => {
  "use strict";

  const IMAGENET_MEAN = [0.485, 0.456, 0.406];
  const IMAGENET_STD = [0.229, 0.224, 0.225];
  const IMG_SIZE = 224;

  let sessionPromise = null;
  let classNamesPromise = null;

  const UNIVERSAL_FALLBACK = {
    necrotic_blight: {
      common_name: "Leaf Spot / Fungal Blight (Visual Symptom Match)",
      crop: "General Leaf / Broad-Spectrum",
      is_healthy: false,
      severity: "Moderate to High",
      pathogen_or_cause: "Fungal or Bacterial Leaf Spot / Blight",
      symptoms: [
        "Dark brown, black, or water-soaked necrotic spots detected on the leaf.",
        "Lesions may show yellow halos or concentric rings.",
      ],
      medications: [
        "Dithane M-45 / Mancozeb 80% WP (Corteva Pakistan, 50 g per 20L tank) — spray every 7–10 days",
        "Kavach / Chlorothalonil (Syngenta Pakistan, 40 g per 20L tank) — protective barrier spray",
        "Kocide 3000 / Copper Oxychloride (45–50 g per 20L tank) — covers fungal & bacterial spots (organic)",
        "Amistar Top (Azoxystrobin + Difenoconazole, Syngenta Pakistan, 20 mL per 20L tank) — systemic control",
      ],
      treatment: [
        "Remove heavily spotted lower leaves immediately and dispose away from crops.",
        "Spray mancozeb, chlorothalonil, or copper oxychloride on upper & lower leaf surfaces.",
        "Stop overhead watering to prevent splash spread.",
      ],
      prevention: [
        "Water only at soil/root level early in the morning.",
        "Space plants for strong airflow and rotate crops each season.",
      ],
    },
    rust_pustules: {
      common_name: "Leaf Rust (Visual Symptom Match)",
      crop: "General Leaf / Broad-Spectrum",
      is_healthy: false,
      severity: "Moderate",
      pathogen_or_cause: "Rust Fungus (Puccinia / Gymnosporangium / Uromyces spp.)",
      symptoms: [
        "Orange, cinnamon-brown, or rusty-red spots and pustules detected on the leaf.",
      ],
      medications: [
        "Tilt (Propiconazole, Syngenta Pakistan, 20 mL per 20L tank) — systemic rust control",
        "Folicur / Nativo (Bayer Pakistan, 15–20 mL per 20L tank) — stops rust pustules",
        "Thiovit Jet / Kumulus DF (Sulfur 80%, 40 g per 20L tank) or Neem Oil — organic option",
      ],
      treatment: [
        "Remove badly rusted leaves early and spray a triazole or sulfur fungicide.",
      ],
      prevention: [
        "Choose rust-resistant varieties and avoid evening overhead watering.",
      ],
    },
    powdery_mildew: {
      common_name: "Powdery Mildew (Visual Symptom Match)",
      crop: "General Leaf / Broad-Spectrum",
      is_healthy: false,
      severity: "Moderate",
      pathogen_or_cause: "Powdery Mildew Fungus",
      symptoms: [
        "White or pale powdery patches detected across the leaf surface.",
      ],
      medications: [
        "Thiovit Jet / Kumulus DF (Sulfur 80%, Syngenta/BASF, 40 g per 20L tank) — spray in cool morning",
        "Neem Oil or Potassium Bicarbonate (60–80 mL per 20L tank) — organic contact spray",
        "Score / Amistar Top (Syngenta Pakistan, 20 mL per 20L tank) — for severe white mildew",
      ],
      treatment: [
        "Spray both sides of leaves with sulfur, neem oil, or systemic fungicide every 7 days.",
      ],
      prevention: [
        "Plant in full sun with good air circulation and avoid dense overcrowding.",
      ],
    },
    chlorosis_viral: {
      common_name: "Yellowing / Viral Mosaic or Nutrient Chlorosis (Visual Match)",
      crop: "General Leaf / Broad-Spectrum",
      is_healthy: false,
      severity: "Moderate to High",
      pathogen_or_cause: "Whitefly / Aphid / Mite Vector or Nutrient Chlorosis",
      symptoms: [
        "Widespread yellowing, mottling, or chlorosis detected across the leaf blade.",
      ],
      medications: [
        "Neem Oil or Insecticidal Soap (80 mL per 20L tank) — controls whiteflies, aphids & mites",
        "Confidor (Imidacloprid, Bayer, 20 mL) or Actara (Thiamethoxam, Syngenta, 10 g per 20L tank) — vector control",
        "Zinc Sulfate + Chelated Iron Foliar Spray — corrects yellow leaf nutrient deficiency",
      ],
      treatment: [
        "Check leaf undersides for whiteflies/mites and spray Confidor, Actara, or Neem Oil.",
        "Uproot severely curled virus-infected young plants to protect healthy neighbors.",
      ],
      prevention: [
        "Use yellow sticky traps and insect netting on nurseries.",
      ],
    },
    healthy_foliage: {
      common_name: "Healthy Leaf / No Major Lesions Detected",
      crop: "General Leaf",
      is_healthy: true,
      severity: "None",
      pathogen_or_cause: "No significant disease lesions detected",
      symptoms: ["Leaf shows predominantly healthy green chlorophyll with no major spots."],
      medications: ["No medicine needed (کوئی دوائی ضروری نہیں)."],
      treatment: ["No spray needed; continue routine weekly leaf inspection."],
      prevention: ["Water at soil level in the morning and keep good airflow."],
    },
  };

  function getCatalogMap() {
    const map = new Map();
    (window.OFFLINE_DISEASES || []).forEach((item) => {
      if (item.label) map.set(item.label, item);
    });
    return map;
  }

  async function ensureModelLoaded() {
    if (!window.ort) {
      throw new Error("ONNX Runtime Web failed to load from CDN.");
    }
    if (!sessionPromise) {
      window.ort.env.wasm.numThreads = 1;
      sessionPromise = window.ort.InferenceSession.create("./assets/model.onnx", {
        executionProviders: ["wasm"],
      });
    }
    if (!classNamesPromise) {
      classNamesPromise = fetch("./assets/class_names.json").then((r) => {
        if (!r.ok) throw new Error("Unable to load class_names.json");
        return r.json();
      });
    }
    const [session, classNames] = await Promise.all([sessionPromise, classNamesPromise]);
    return { session, classNames };
  }

  async function loadImageElement(file) {
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.decoding = "async";
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = () => reject(new Error("Invalid image file"));
        img.src = url;
      });
      return img;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function fillMaskHoles(mask, width, height, maxHoleFraction = 0.015) {
    const total = width * height;
    const outside = new Uint8Array(total);
    const q = new Int32Array(total);
    let head = 0;
    let tail = 0;

    for (let r = 0; r < height; r++) {
      for (const c of [0, width - 1]) {
        const idx = r * width + c;
        if (!mask[idx] && !outside[idx]) {
          outside[idx] = 1;
          q[tail++] = idx;
        }
      }
    }
    for (let c = 0; c < width; c++) {
      for (const r of [0, height - 1]) {
        const idx = r * width + c;
        if (!mask[idx] && !outside[idx]) {
          outside[idx] = 1;
          q[tail++] = idx;
        }
      }
    }

    while (head < tail) {
      const cur = q[head++];
      const cr = (cur / width) | 0;
      const cc = cur % width;
      const nbs = [
        cr > 0 ? cur - width : -1,
        cr + 1 < height ? cur + width : -1,
        cc > 0 ? cur - 1 : -1,
        cc + 1 < width ? cur + 1 : -1,
      ];
      for (const nb of nbs) {
        if (nb >= 0 && !mask[nb] && !outside[nb]) {
          outside[nb] = 1;
          q[tail++] = nb;
        }
      }
    }

    const maxHoleArea = Math.max(20, Math.floor(total * maxHoleFraction));
    const result = new Uint8Array(mask);
    const visited = new Uint8Array(total);
    const hq = new Int32Array(total);

    for (let i = 0; i < total; i++) {
      if (mask[i] || outside[i] || visited[i]) continue;
      let hh = 0;
      let ht = 0;
      visited[i] = 1;
      hq[ht++] = i;
      const pixels = [];
      while (hh < ht) {
        const cur = hq[hh++];
        pixels.push(cur);
        const cr = (cur / width) | 0;
        const cc = cur % width;
        const nbs = [
          cr > 0 ? cur - width : -1,
          cr + 1 < height ? cur + width : -1,
          cc > 0 ? cur - 1 : -1,
          cc + 1 < width ? cur + 1 : -1,
        ];
        for (const nb of nbs) {
          if (nb >= 0 && !mask[nb] && !outside[nb] && !visited[nb]) {
            visited[nb] = 1;
            hq[ht++] = nb;
          }
        }
      }
      if (pixels.length <= maxHoleArea) {
        for (const idx of pixels) result[idx] = 1;
      }
    }
    return result;
  }

  function morphErode(mask, width, height, steps = 1) {
    let cur = new Uint8Array(mask);
    for (let s = 0; s < steps; s++) {
      const nxt = new Uint8Array(width * height);
      for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
          const i = y * width + x;
          if (
            cur[i] &&
            cur[i - width] &&
            cur[i + width] &&
            cur[i - 1] &&
            cur[i + 1]
          ) {
            nxt[i] = 1;
          }
        }
      }
      cur = nxt;
    }
    return cur;
  }

  function morphDilate(mask, width, height, steps = 1) {
    let cur = new Uint8Array(mask);
    for (let s = 0; s < steps; s++) {
      const nxt = new Uint8Array(cur);
      for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
          const i = y * width + x;
          if (cur[i - width] || cur[i + width] || cur[i - 1] || cur[i + 1]) {
            nxt[i] = 1;
          }
        }
      }
      cur = nxt;
    }
    return cur;
  }

  function keepLeafComponents(mask, greenLeaf, width, height) {
    const total = width * height;
    const minArea = Math.max(12, Math.floor(total * 0.015));
    const visited = new Uint8Array(total);
    const q = new Int32Array(total);
    const leafComps = [];
    const allComps = [];

    const cyImg = height / 2.0;
    const cxImg = width / 2.0;
    const maxDist = Math.hypot(cyImg, cxImg) + 1e-6;

    for (let i = 0; i < total; i++) {
      if (!mask[i] || visited[i]) continue;
      let head = 0;
      let tail = 0;
      visited[i] = 1;
      q[tail++] = i;
      const pixels = [];
      let greenHits = 0;
      let sumR = 0;
      let sumC = 0;

      while (head < tail) {
        const cur = q[head++];
        pixels.push(cur);
        const cr = (cur / width) | 0;
        const cc = cur % width;
        sumR += cr;
        sumC += cc;
        if (greenLeaf[cur]) greenHits++;
        const nbs = [
          cr > 0 ? cur - width : -1,
          cr + 1 < height ? cur + width : -1,
          cc > 0 ? cur - 1 : -1,
          cc + 1 < width ? cur + 1 : -1,
        ];
        for (const nb of nbs) {
          if (nb >= 0 && mask[nb] && !visited[nb]) {
            visited[nb] = 1;
            q[tail++] = nb;
          }
        }
      }

      const area = pixels.length;
      if (area < minArea) continue;
      allComps.push({ area, pixels });
      const greenRatio = greenHits / area;
      if (greenRatio >= 0.14 || greenHits >= Math.max(25, Math.floor(total * 0.008))) {
        const distCenter = Math.hypot(sumR / area - cyImg, sumC / area - cxImg);
        const centerWeight = 1.0 - 0.35 * (distCenter / maxDist);
        const score = area * (0.5 + greenRatio) * centerWeight;
        leafComps.push({ score, pixels });
      }
    }

    const kept = new Uint8Array(total);
    if (leafComps.length) {
      leafComps.sort((a, b) => b.score - a.score);
      // Keep ONLY the single primary hero leaf component (drops disconnected corner background leaves)
      for (const idx of leafComps[0].pixels) kept[idx] = 1;
      return kept;
    }

    if (allComps.length) {
      allComps.sort((a, b) => b.area - a.area);
      for (const idx of allComps[0].pixels) kept[idx] = 1;
      return kept;
    }

    return mask;
  }

  function extractLeafMask(rgba, width, height) {
    const total = width * height;
    const rArr = new Float32Array(total);
    const gArr = new Float32Array(total);
    const bArr = new Float32Array(total);
    const sat = new Float32Array(total);
    const cmax = new Float32Array(total);
    const greenLeaf = new Uint8Array(total);
    const extremeBackdrop = new Uint8Array(total);
    const soilOrBackdrop = new Uint8Array(total);

    let greenTotal = 0;
    for (let i = 0; i < total; i++) {
      const p = i * 4;
      const r = rgba[p] / 255.0;
      const g = rgba[p + 1] / 255.0;
      const b = rgba[p + 2] / 255.0;
      rArr[i] = r;
      gArr[i] = g;
      bArr[i] = b;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      cmax[i] = mx;
      sat[i] = (mx - mn) / (mx + 1e-6);
      const exg = 2.0 * g - r - b;
      if (exg > 0.035 && g >= r * 0.96 && g > b * 1.04 && mx > 0.07) {
        greenLeaf[i] = 1;
        greenTotal++;
      }
      const skyBlue = b > g * 1.08 && b > r * 1.12 && mx > 0.25;
      const darkShadow = mx < 0.22;
      const darkBrownSoil = r > g * 1.08 && g < 0.42 && mx < 0.55;
      const isExtreme = (mx > 0.89 && sat[i] < 0.14) || mx < 0.05 || skyBlue;
      if (isExtreme) {
        extremeBackdrop[i] = 1;
      }
      if (isExtreme || darkShadow || darkBrownSoil) {
        soilOrBackdrop[i] = 1;
      }
    }

    // Collect non-green border samples
    const borderIndices = [];
    for (let row = 0; row < height; row++) {
      borderIndices.push(row * width);
      borderIndices.push(row * width + (width - 1));
    }
    for (let col = 0; col < width; col++) {
      borderIndices.push(col);
      borderIndices.push((height - 1) * width + col);
    }

    const seedR = [];
    const seedG = [];
    const seedB = [];
    let greenBorderCount = 0;
    let soilBorderCount = 0;
    for (const idx of borderIndices) {
      if (greenLeaf[idx]) {
        greenBorderCount++;
      } else {
        seedR.push(rArr[idx]);
        seedG.push(gArr[idx]);
        seedB.push(bArr[idx]);
      }
      if (soilOrBackdrop[idx] && !extremeBackdrop[idx]) {
        soilBorderCount++;
      }
    }
    const borderTotal = Math.max(borderIndices.length, 1);
    const isOutdoorScene =
      greenBorderCount / borderTotal > 0.12 || soilBorderCount / borderTotal > 0.12;

    const median = (arr) => {
      if (!arr.length) return 0.9;
      const s = arr.slice().sort((a, b) => a - b);
      return s[Math.floor(s.length / 2)];
    };

    const bgFlood = new Uint8Array(total);
    if (seedR.length > 0) {
      const bmR = median(seedR);
      const bmG = median(seedG);
      const bmB = median(seedB);
      const minEdgeCmax = isOutdoorScene ? 0.38 : 0.14;

      const barrier = new Uint8Array(total);
      for (let i = 0; i < total; i++) {
        if (greenLeaf[i]) {
          barrier[i] = 1;
          continue;
        }
        if (extremeBackdrop[i]) continue;
        const dr = rArr[i] - bmR;
        const dg = gArr[i] - bmG;
        const db = bArr[i] - bmB;
        const distBorder = Math.sqrt(dr * dr + dg * dg + db * db);
        if (
          sat[i] > 0.24 &&
          cmax[i] > minEdgeCmax &&
          rArr[i] >= gArr[i] * 0.85 &&
          bArr[i] < gArr[i] * 0.85 &&
          distBorder > 0.18
        ) {
          barrier[i] = 1;
        }
      }

      const queue = new Int32Array(total);
      let head = 0;
      let tail = 0;
      for (const idx of borderIndices) {
        if (!barrier[idx] && !bgFlood[idx]) {
          bgFlood[idx] = 1;
          queue[tail++] = idx;
        }
      }

      while (head < tail) {
        const cur = queue[head++];
        const cr = (cur / width) | 0;
        const cc = cur % width;
        const neighbors = [
          cr > 0 ? cur - width : -1,
          cr + 1 < height ? cur + width : -1,
          cc > 0 ? cur - 1 : -1,
          cc + 1 < width ? cur + 1 : -1,
        ];
        for (const nxt of neighbors) {
          if (nxt < 0 || bgFlood[nxt] || barrier[nxt]) continue;
          const drn = rArr[nxt] - rArr[cur];
          const dgn = gArr[nxt] - gArr[cur];
          const dbn = bArr[nxt] - bArr[cur];
          const distN = Math.sqrt(drn * drn + dgn * dgn + dbn * dbn);
          const drb = rArr[nxt] - bmR;
          const dgb = gArr[nxt] - bmG;
          const dbb = bArr[nxt] - bmB;
          const distB = Math.sqrt(drb * drb + dgb * dgb + dbb * dbb);
          const isStudio =
            sat[nxt] < 0.14 && (cmax[nxt] > 0.80 || cmax[nxt] < 0.12);
          const isDrop = isOutdoorScene ? soilOrBackdrop[nxt] : extremeBackdrop[nxt];
          if (
            (distN <= 0.065 && distB <= 0.24) ||
            distB <= 0.14 ||
            isStudio ||
            isDrop
          ) {
            bgFlood[nxt] = 1;
            queue[tail++] = nxt;
          }
        }
      }
    }

    let rawLeaf = new Uint8Array(total);
    let leafCount = 0;
    for (let i = 0; i < total; i++) {
      const blocked = isOutdoorScene ? soilOrBackdrop[i] : extremeBackdrop[i];
      if (!bgFlood[i] && !blocked) {
        rawLeaf[i] = 1;
        leafCount++;
      }
    }

    // If textured background resisted border flood, anchor strictly to green-seeded foliage
    const greenFraction = greenTotal / total;
    if (leafCount / total > 0.78 && greenFraction > 0.05 && greenFraction < 0.65) {
      let grown = new Uint8Array(greenLeaf);
      for (let step = 0; step < 4; step++) {
        const next = new Uint8Array(grown);
        for (let y = 1; y < height - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const idx = y * width + x;
            if (
              rawLeaf[idx] &&
              (grown[idx - width] ||
                grown[idx + width] ||
                grown[idx - 1] ||
                grown[idx + 1])
            ) {
              next[idx] = 1;
            }
          }
        }
        grown = next;
      }
      rawLeaf = grown;
      leafCount = 0;
      for (let i = 0; i < total; i++) if (rawLeaf[i]) leafCount++;
    }

    if (leafCount / total < 0.04) {
      const fallback = new Uint8Array(total);
      let fbCount = 0;
      for (let i = 0; i < total; i++) {
        if (!extremeBackdrop[i] && (greenLeaf[i] || sat[i] > 0.14)) {
          fallback[i] = 1;
          fbCount++;
        }
      }
      if (fbCount / total >= 0.04) {
        return { leafMask: fallback, rArr, gArr, bArr, sat, cmax };
      }
      rawLeaf.fill(1);
      return { leafMask: rawLeaf, rArr, gArr, bArr, sat, cmax };
    }

    if (isOutdoorScene) {
      const eroded = morphErode(rawLeaf, width, height, 4);
      let erodedCount = 0;
      for (let i = 0; i < total; i++) if (eroded[i]) erodedCount++;

      let cleaned;
      if (erodedCount / total >= 0.05) {
        const heroCore = keepLeafComponents(eroded, greenLeaf, width, height);
        const dilatedHero = morphDilate(heroCore, width, height, 5);
        cleaned = new Uint8Array(total);
        for (let i = 0; i < total; i++) {
          if (dilatedHero[i] && rawLeaf[i]) cleaned[i] = 1;
        }
      } else {
        cleaned = keepLeafComponents(rawLeaf, greenLeaf, width, height);
      }
      const leafMask = fillMaskHoles(cleaned, width, height, 0.015);
      return { leafMask, rArr, gArr, bArr, sat, cmax };
    }

    const cleaned = keepLeafComponents(rawLeaf, greenLeaf, width, height);
    const leafMask = fillMaskHoles(cleaned, width, height, 0.25);
    return { leafMask, rArr, gArr, bArr, sat, cmax };
  }

  function validateLeafImage(img) {
    const grid = 160;
    const total = grid * grid;
    const canvas = document.createElement("canvas");
    canvas.width = grid;
    canvas.height = grid;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, grid, grid);
    const rgba = ctx.getImageData(0, 0, grid, grid).data;

    let greenCount = 0;
    let foliageCount = 0;
    let skinCount = 0;
    const greenArr = new Uint8Array(total);
    const foliageArr = new Uint8Array(total);

    for (let i = 0; i < total; i++) {
      const p = i * 4;
      const r = rgba[p] / 255.0;
      const g = rgba[p + 1] / 255.0;
      const b = rgba[p + 2] / 255.0;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      const sat = (mx - mn) / (mx + 1e-6);
      const exg = 2.0 * g - r - b;

      const isGreen =
        exg > 0.045 && g >= r * 0.96 && g > b * 1.06 && mx > 0.08 && sat > 0.16;
      const isChlorotic =
        g > b * 1.30 &&
        r > b * 1.30 &&
        sat > 0.25 &&
        mx > 0.22 &&
        r <= g * 1.38;
      const isSkin =
        r > 0.35 &&
        g > 0.18 &&
        b > 0.10 &&
        r > g * 1.15 &&
        g > b * 1.05 &&
        sat > 0.15 &&
        sat < 0.65;

      if (isGreen) {
        greenArr[i] = 1;
        greenCount++;
      }
      if (isGreen || isChlorotic) {
        foliageArr[i] = 1;
        foliageCount++;
      }
      if (isSkin) {
        skinCount++;
      }
    }

    const greenRatio = greenCount / total;
    const foliageRatio = foliageCount / total;
    const skinRatio = skinCount / total;

    if (greenRatio < 0.06 && foliageRatio < 0.18) {
      return {
        isLeaf: false,
        message: "Leaf not detected. Please upload a clear photo of a plant or vegetable leaf.",
      };
    }

    if (skinRatio > 0.35 && greenRatio < 0.12) {
      return {
        isLeaf: false,
        message: "Leaf not detected. Please upload a close-up photo of a plant leaf instead of people or objects.",
      };
    }

    const { leafMask } = extractLeafMask(rgba, grid, grid);
    let maskArea = 0;
    let greenInMask = 0;
    let foliageInMask = 0;
    for (let i = 0; i < total; i++) {
      if (leafMask[i]) {
        maskArea++;
        if (greenArr[i]) greenInMask++;
        if (foliageArr[i]) foliageInMask++;
      }
    }

    if (maskArea / total < 0.06) {
      return {
        isLeaf: false,
        message: "Leaf not detected. Center a single plant leaf clearly in the photo and try again.",
      };
    }

    const safeMask = Math.max(maskArea, 1);
    if (greenInMask / safeMask < 0.22 && foliageInMask / safeMask < 0.40) {
      return {
        isLeaf: false,
        message: "Leaf not detected. The uploaded image does not appear to contain a plant leaf.",
      };
    }

    return { isLeaf: true, message: "Leaf detected." };
  }

  function isolateLeafCanvas(img) {
    const srcW = img.naturalWidth || img.width;
    const srcH = img.naturalHeight || img.height;

    const grid = 160;
    const maskCanvas = document.createElement("canvas");
    maskCanvas.width = grid;
    maskCanvas.height = grid;
    const mctx = maskCanvas.getContext("2d");
    mctx.drawImage(img, 0, 0, grid, grid);
    const { leafMask } = extractLeafMask(
      mctx.getImageData(0, 0, grid, grid).data,
      grid,
      grid
    );

    let fgCount = 0;
    let minX = grid,
      maxX = 0,
      minY = grid,
      maxY = 0;
    for (let y = 0; y < grid; y++) {
      for (let x = 0; x < grid; x++) {
        if (leafMask[y * grid + x]) {
          fgCount++;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    const work = document.createElement("canvas");
    work.width = srcW;
    work.height = srcH;
    const wctx = work.getContext("2d");
    wctx.drawImage(img, 0, 0, srcW, srcH);

    const leafFraction = fgCount / (grid * grid);
    if (leafFraction >= 0.95 || fgCount === 0) {
      return work;
    }

    // Dilate mask by 2px so leaf tips and margins stay intact
    const dilated = new Uint8Array(leafMask);
    for (let step = 0; step < 2; step++) {
      const prev = new Uint8Array(dilated);
      for (let y = 1; y < grid - 1; y++) {
        for (let x = 1; x < grid - 1; x++) {
          const i = y * grid + x;
          if (
            prev[i - grid] ||
            prev[i + grid] ||
            prev[i - 1] ||
            prev[i + 1]
          ) {
            dilated[i] = 1;
          }
        }
      }
    }

    // Upscale mask and composite leaf onto neutral PlantVillage gray (188, 190, 186)
    const alphaSmall = document.createElement("canvas");
    alphaSmall.width = grid;
    alphaSmall.height = grid;
    const actx = alphaSmall.getContext("2d");
    const aImg = actx.createImageData(grid, grid);
    for (let i = 0; i < grid * grid; i++) {
      const v = dilated[i] ? 255 : 0;
      aImg.data[i * 4] = v;
      aImg.data[i * 4 + 1] = v;
      aImg.data[i * 4 + 2] = v;
      aImg.data[i * 4 + 3] = 255;
    }
    actx.putImageData(aImg, 0, 0);

    const alphaFull = document.createElement("canvas");
    alphaFull.width = srcW;
    alphaFull.height = srcH;
    const afCtx = alphaFull.getContext("2d");
    afCtx.drawImage(alphaSmall, 0, 0, srcW, srcH);

    const srcData = wctx.getImageData(0, 0, srcW, srcH);
    const maskData = afCtx.getImageData(0, 0, srcW, srcH).data;
    for (let i = 0; i < srcW * srcH; i++) {
      const a = maskData[i * 4] / 255.0;
      const p = i * 4;
      srcData.data[p] = Math.round(a * srcData.data[p] + (1 - a) * 188);
      srcData.data[p + 1] = Math.round(a * srcData.data[p + 1] + (1 - a) * 190);
      srcData.data[p + 2] = Math.round(a * srcData.data[p + 2] + (1 - a) * 186);
    }
    wctx.putImageData(srcData, 0, 0);

    const x1 = Math.floor((minX / grid) * srcW);
    const y1 = Math.floor((minY / grid) * srcH);
    const x2 = Math.ceil(((maxX + 1) / grid) * srcW);
    const y2 = Math.ceil(((maxY + 1) / grid) * srcH);
    const boxW = Math.max(x2 - x1, 16);
    const boxH = Math.max(y2 - y1, 16);
    const side = Math.round(Math.max(boxW, boxH) * 1.4);
    const cx = Math.floor((x1 + x2) / 2);
    const cy = Math.floor((y1 + y2) / 2);

    const cx1 = Math.max(0, cx - Math.floor(side / 2));
    const cy1 = Math.max(0, cy - Math.floor(side / 2));
    const cx2 = Math.min(srcW, cx + Math.floor(side / 2));
    const cy2 = Math.min(srcH, cy + Math.floor(side / 2));
    const cw = cx2 - cx1;
    const ch = cy2 - cy1;

    if (cw < 32 || ch < 32) return work;
    const cropped = document.createElement("canvas");
    cropped.width = cw;
    cropped.height = ch;
    cropped.getContext("2d").drawImage(work, cx1, cy1, cw, ch, 0, 0, cw, ch);
    return cropped;
  }

  function canvasToCHW(canvas, flipHorizontal = false, centerCrop = true) {
    const tmp = document.createElement("canvas");
    tmp.width = IMG_SIZE;
    tmp.height = IMG_SIZE;
    const ctx = tmp.getContext("2d");

    if (flipHorizontal) {
      ctx.translate(IMG_SIZE, 0);
      ctx.scale(-1, 1);
    }

    const w = canvas.width;
    const h = canvas.height;
    if (centerCrop) {
      const scale = 256 / Math.min(w, h);
      const rw = w * scale;
      const rh = h * scale;
      const sx = (rw - IMG_SIZE) / 2;
      const sy = (rh - IMG_SIZE) / 2;
      ctx.drawImage(canvas, -sx, -sy, rw, rh);
    } else {
      ctx.drawImage(canvas, 0, 0, IMG_SIZE, IMG_SIZE);
    }

    const rgba = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;
    const plane = IMG_SIZE * IMG_SIZE;
    const out = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      const p = i * 4;
      out[i] = (rgba[p] / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      out[plane + i] =
        (rgba[p + 1] / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      out[2 * plane + i] =
        (rgba[p + 2] / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }
    return out;
  }

  function softmax(logits) {
    let maxVal = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxVal) maxVal = logits[i];
    }
    const exps = new Float32Array(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - maxVal);
      exps[i] = e;
      sum += e;
    }
    for (let i = 0; i < logits.length; i++) exps[i] /= sum;
    return exps;
  }

  function analyzeLesionsOnCanvas(isolatedCanvas, isHealthyConfident, alpha) {
    const grid = 112;
    const gCanvas = document.createElement("canvas");
    gCanvas.width = grid;
    gCanvas.height = grid;
    const gCtx = gCanvas.getContext("2d");
    gCtx.drawImage(isolatedCanvas, 0, 0, grid, grid);
    const rgba = gCtx.getImageData(0, 0, grid, grid).data;

    const { leafMask, rArr, gArr, bArr, sat, cmax } = extractLeafMask(
      rgba,
      grid,
      grid
    );

    // Erode 2px inside leaf perimeter
    let interior = new Uint8Array(leafMask);
    for (let step = 0; step < 2; step++) {
      const next = new Uint8Array(interior);
      for (let y = 0; y < grid; y++) {
        for (let x = 0; x < grid; x++) {
          const i = y * grid + x;
          if (y === 0 || y === grid - 1 || x === 0 || x === grid - 1) {
            next[i] = 0;
          } else if (
            !interior[i - grid] ||
            !interior[i + grid] ||
            !interior[i - 1] ||
            !interior[i + 1]
          ) {
            next[i] = 0;
          }
        }
      }
      interior = next;
    }

    const total = grid * grid;
    const symptomMask = new Uint8Array(total);
    const heatScore = new Float32Array(total);
    let interiorCount = 0;
    let necCount = 0;
    let rustCount = 0;
    let chlCount = 0;
    let pwdCount = 0;

    for (let i = 0; i < total; i++) {
      if (!interior[i]) continue;
      interiorCount++;
      const r = rArr[i];
      const g = gArr[i];
      const b = bArr[i];
      const s = sat[i];
      const mx = cmax[i];

      const healthyGreen = g >= r * 1.005 && g >= b * 1.05 && mx > 0.08;
      const darkNec =
        !healthyGreen &&
        ((mx < 0.26 && s < 0.22) ||
          (r > g * 1.05 && r > b * 1.22 && mx < 0.62));
      const rust =
        !healthyGreen && r > 0.42 && g > 0.16 && g < r * 0.82 && b < g * 0.72;
      const chl =
        !healthyGreen &&
        !darkNec &&
        !rust &&
        r > 0.45 &&
        g > 0.42 &&
        b < g * 0.74 &&
        r >= g * 0.88;
      const pwd =
        mx > 0.72 && mx < 0.92 && s < 0.14 && g <= r * 1.06;

      if (darkNec) necCount++;
      if (rust) rustCount++;
      if (chl) chlCount++;
      if (pwd) pwdCount++;

      const active = isHealthyConfident
        ? false
        : darkNec || rust || chl || pwd;
      if (active) {
        symptomMask[i] = 1;
        heatScore[i] = 0.92;
      } else if (leafMask[i]) {
        heatScore[i] = healthyGreen ? 0.12 : 0.35;
      }
    }

    interiorCount = Math.max(interiorCount, 1);
    const symptomCount = necCount + rustCount + chlCount + pwdCount;
    const symptomPct = symptomCount / interiorCount;
    const affectedPercentage = isHealthyConfident
      ? 0.0
      : Math.round(Math.min(100, symptomPct * 100) * 10) / 10;

    // Extract connected bounding boxes
    const boxes = [];
    if (!isHealthyConfident) {
      const visited = new Uint8Array(total);
      const q = new Int32Array(total);
      const w = isolatedCanvas.width;
      const h = isolatedCanvas.height;
      for (let i = 0; i < total; i++) {
        if (!symptomMask[i] || visited[i]) continue;
        let head = 0,
          tail = 0;
        visited[i] = 1;
        q[tail++] = i;
        let minR = grid,
          maxR = 0,
          minC = grid,
          maxC = 0,
          area = 0;
        while (head < tail) {
          const cur = q[head++];
          area++;
          const cr = (cur / grid) | 0;
          const cc = cur % grid;
          if (cr < minR) minR = cr;
          if (cr > maxR) maxR = cr;
          if (cc < minC) minC = cc;
          if (cc > maxC) maxC = cc;
          const nbs = [
            cr > 0 ? cur - grid : -1,
            cr + 1 < grid ? cur + grid : -1,
            cc > 0 ? cur - 1 : -1,
            cc + 1 < grid ? cur + 1 : -1,
          ];
          for (const nb of nbs) {
            if (nb >= 0 && symptomMask[nb] && !visited[nb]) {
              visited[nb] = 1;
              q[tail++] = nb;
            }
          }
        }
        if (area >= 8) {
          boxes.push({
            area,
            x1: Math.max(0, Math.floor((minC / grid) * w) - 3),
            y1: Math.max(0, Math.floor((minR / grid) * h) - 3),
            x2: Math.min(w - 1, Math.ceil(((maxC + 1) / grid) * w) + 3),
            y2: Math.min(h - 1, Math.ceil(((maxR + 1) / grid) * h) + 3),
          });
        }
      }
      boxes.sort((a, b) => b.area - a.area);
    }
    const topBoxes = boxes.slice(0, 5);

    // Determine visual symptom pattern
    const necPct = necCount / interiorCount;
    const rustPct = rustCount / interiorCount;
    const chlPct = chlCount / interiorCount;
    const pwdPct = pwdCount / interiorCount;

    let visualPattern = "healthy_foliage";
    if (isHealthyConfident || (symptomPct < 0.02 && affectedPercentage < 2.5)) {
      visualPattern = "healthy_foliage";
    } else if (rustPct >= Math.max(necPct * 0.7, chlPct * 0.7, 0.012)) {
      visualPattern = "rust_pustules";
    } else if (pwdPct >= Math.max(necPct * 0.8, 0.02)) {
      visualPattern = "powdery_mildew";
    } else if (chlPct > necPct * 1.4 && chlPct >= 0.03) {
      visualPattern = "chlorosis_viral";
    } else if (symptomPct >= 0.015) {
      visualPattern = "necrotic_blight";
    }

    // Draw thermal leaf-masked overlay + red bounding boxes
    const heatSmall = document.createElement("canvas");
    heatSmall.width = grid;
    heatSmall.height = grid;
    const hCtx = heatSmall.getContext("2d");
    const hImg = hCtx.createImageData(grid, grid);
    for (let i = 0; i < total; i++) {
      const p = i * 4;
      if (!leafMask[i]) {
        hImg.data[p + 3] = 0;
        continue;
      }
      const v = heatScore[i];
      // Simple jet-like ramp (blue -> green -> yellow -> red)
      const rCol = Math.round(Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3))) * 255);
      const gCol = Math.round(Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2))) * 255);
      const bCol = Math.round(Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1))) * 255);
      hImg.data[p] = rCol;
      hImg.data[p + 1] = gCol;
      hImg.data[p + 2] = bCol;
      hImg.data[p + 3] = Math.round(alpha * 255);
    }
    hCtx.putImageData(hImg, 0, 0);

    const out = document.createElement("canvas");
    out.width = isolatedCanvas.width;
    out.height = isolatedCanvas.height;
    const octx = out.getContext("2d");
    octx.drawImage(isolatedCanvas, 0, 0);
    octx.drawImage(heatSmall, 0, 0, out.width, out.height);

    if (topBoxes.length) {
      const stroke = Math.max(2, Math.floor(Math.min(out.width, out.height) / 140));
      octx.lineWidth = stroke;
      octx.font = "bold 12px sans-serif";
      topBoxes.forEach((b, idx) => {
        octx.strokeStyle = "#ff3b30";
        octx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
        const tag = `Area ${idx + 1}`;
        const tagW = tag.length * 7 + 10;
        const tagY = Math.max(0, b.y1 - 18);
        octx.fillStyle = "#ff3b30";
        octx.fillRect(b.x1, tagY, tagW, 18);
        octx.fillStyle = "#ffffff";
        octx.fillText(tag, b.x1 + 5, tagY + 13);
      });
    }

    return {
      affectedPercentage,
      lesionCount: topBoxes.length,
      visualPattern,
      overlayDataUri: out.toDataURL("image/png"),
    };
  }

  function cropMatches(entryCrop, selectedVeg) {
    const sel = selectedVeg.trim().toLowerCase();
    const crop = (entryCrop || "").trim().toLowerCase();
    if (sel in crop) return true;
    return crop.includes(sel) || sel.includes(crop);
  }

  function resolveRemedy(
    selectedVeg,
    closestLabel,
    visualPattern,
    affectedPercentage,
    confidence,
    isConfident
  ) {
    const catalogMap = getCatalogMap();
    const allItems = window.OFFLINE_DISEASES || [];
    const closestEntry = catalogMap.get(closestLabel) || UNIVERSAL_FALLBACK.necrotic_blight;
    const useSpecific = selectedVeg && selectedVeg.toLowerCase() !== "auto";

    if (useSpecific) {
      const selLower = selectedVeg.toLowerCase();
      let vegEntries = allItems.filter((e) => {
        const c = (e.crop || "").toLowerCase();
        return c.includes(selLower) || selLower.includes(c);
      });
      if (!vegEntries.length) vegEntries = allItems.filter((e) => cropMatches(e.crop, selectedVeg));

      if (isConfident && closestEntry && (closestEntry.crop || "").toLowerCase().includes(selLower)) {
        return closestEntry;
      }
      if (visualPattern === "healthy_foliage" && affectedPercentage < 2.5) {
        const h = vegEntries.find((e) => e.is_healthy);
        if (h) return h;
      }
      const diseased = vegEntries.filter((e) => !e.is_healthy);
      const exactPattern = diseased.find((e) => (e.visual_pattern || "") === visualPattern);
      const chosen = exactPattern || diseased[0] || vegEntries[0];
      if (chosen) {
        return {
          ...chosen,
          common_name: `${chosen.common_name} (~${affectedPercentage.toFixed(1)}% leaf affected)`,
        };
      }
    }

    if (isConfident) return closestEntry;

    if (visualPattern === "healthy_foliage" && affectedPercentage < 2.5) {
      return {
        ...UNIVERSAL_FALLBACK.healthy_foliage,
        common_name: `Healthy Leaf (Closest match: ${closestEntry.common_name})`,
        medication_cards: closestEntry.is_healthy
          ? closestEntry.medication_cards
          : [
              {
                name: "No medicine needed (کوئی دوائی ضروری نہیں).",
                category: "Healthy Crop Care",
                image_url: "./assets/medicines/hygiene_care.jpg",
                usage_tip: "No spray needed — keep checking leaves once a week.",
              },
            ],
      };
    }

    if (confidence >= 0.5 && !closestEntry.is_healthy) {
      return {
        ...closestEntry,
        common_name: `${closestEntry.common_name} (Visual Match)`,
      };
    }

    const fb = UNIVERSAL_FALLBACK[visualPattern] || UNIVERSAL_FALLBACK.necrotic_blight;
    const defaultCards = [
      {
        name: fb.medications[0],
        category: "Contact Fungicide (Dithane / Kavach)",
        image_url: "./assets/medicines/dithane_m45.jpg",
        usage_tip: "Mix 50 g per 20L tank (ٹینکی) and coat both leaf surfaces.",
      },
      ...(fb.medications[1]
        ? [
            {
              name: fb.medications[1],
              category: "Protective / Mildew Spray",
              image_url:
                visualPattern === "powdery_mildew"
                  ? "./assets/medicines/neem_bio.jpg"
                  : "./assets/medicines/kavach.jpg",
              usage_tip: "Spray evenly across upper & lower leaves every 7–10 days.",
            },
          ]
        : []),
      ...(fb.medications[2]
        ? [
            {
              name: fb.medications[2],
              category: "Organic / Copper Option",
              image_url:
                visualPattern === "chlorosis_viral"
                  ? "./assets/medicines/zinc_micronutrient.jpg"
                  : "./assets/medicines/kocide_copper.jpg",
              usage_tip: "Use per 20L tank (ٹینکی) label directions.",
            },
          ]
        : []),
    ];
    return {
      ...fb,
      common_name: `${fb.common_name} (~${affectedPercentage.toFixed(1)}% leaf area affected)`,
      medication_cards:
        !closestEntry.is_healthy && closestEntry.medication_cards?.length
          ? closestEntry.medication_cards
          : defaultCards,
    };
  }

  async function analyze(file, { threshold = 0.7, alpha = 0.45, vegetable = "auto" } = {}) {
    const [{ session, classNames }, img] = await Promise.all([
      ensureModelLoaded(),
      loadImageElement(file),
    ]);

    const leafCheck = validateLeafImage(img);
    if (!leafCheck.isLeaf) {
      const err = new Error(leafCheck.message);
      err.code = "LEAF_NOT_DETECTED";
      throw err;
    }

    const isolatedCanvas = isolateLeafCanvas(img);
    const isolatedDataUri = isolatedCanvas.toDataURL("image/png");

    // 3-view TTA batch (3 x 3 x 224 x 224)
    const v1 = canvasToCHW(isolatedCanvas, false, true);
    const v2 = canvasToCHW(isolatedCanvas, true, true);
    const v3 = canvasToCHW(isolatedCanvas, false, false);
    const batch = new Float32Array(v1.length * 3);
    batch.set(v1, 0);
    batch.set(v2, v1.length);
    batch.set(v3, v1.length * 2);

    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const tensor = new window.ort.Tensor("float32", batch, [3, 3, IMG_SIZE, IMG_SIZE]);
    const outputs = await session.run({ [inputName]: tensor });
    const logitsData = outputs[outputName].data;

    const numClasses = classNames.length;
    const avgProbs = new Float32Array(numClasses);
    for (let v = 0; v < 3; v++) {
      const viewProbs = softmax(logitsData.subarray(v * numClasses, (v + 1) * numClasses));
      for (let c = 0; c < numClasses; c++) avgProbs[c] += viewProbs[c] / 3.0;
    }

    const indexed = Array.from(avgProbs, (p, idx) => ({ idx, p })).sort(
      (a, b) => b.p - a.p
    );
    const best = indexed[0];
    const bestClass = classNames[best.idx];
    const isConfident = best.p >= threshold;

    const catalogMap = getCatalogMap();
    const prelimEntry = catalogMap.get(bestClass);
    const useSpecific = vegetable && vegetable.toLowerCase() !== "auto";
    const isHealthyConfident =
      isConfident && Boolean(prelimEntry?.is_healthy) && !useSpecific;

    const lesionInfo = analyzeLesionsOnCanvas(
      isolatedCanvas,
      isHealthyConfident,
      alpha
    );
    const remedy = resolveRemedy(
      vegetable,
      bestClass,
      lesionInfo.visualPattern,
      lesionInfo.affectedPercentage,
      best.p,
      isConfident
    );

    const topK = indexed.slice(0, 3).map(({ idx, p }) => {
      const lbl = classNames[idx];
      const entry = catalogMap.get(lbl);
      return {
        class_label: lbl,
        display_name: entry ? entry.common_name : lbl.replace(/___/g, " — ").replace(/_/g, " "),
        confidence: p,
      };
    });

    return {
      predicted_class: bestClass,
      display_name: remedy.common_name,
      confidence: best.p,
      is_confident: isConfident,
      threshold,
      warning_message: isConfident
        ? null
        : `Model confidence (${(best.p * 100).toFixed(1)}%) is below the ${(threshold * 100).toFixed(0)}% exact-species threshold. Showing detected leaf spots, closest match, and broad-spectrum Pakistan medicines below.`,
      affected_percentage: lesionInfo.affectedPercentage,
      lesion_count: lesionInfo.lesionCount,
      visual_pattern: lesionInfo.visualPattern,
      top_k: topK,
      remedy,
      isolated_leaf_image_base64: isolatedDataUri,
      gradcam_image_base64: lesionInfo.overlayDataUri,
    };
  }

  async function isReady() {
    if (!window.ort) return false;
    try {
      const resp = await fetch("./assets/model.onnx", { method: "HEAD" });
      return resp.ok;
    } catch {
      return false;
    }
  }

  window.BrowserLeafEngine = { analyze, isReady, ensureModelLoaded };
})();
