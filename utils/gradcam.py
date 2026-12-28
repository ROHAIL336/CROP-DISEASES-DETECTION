"""Grad-CAM explainability and leaf-only lesion-region detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter


@dataclass(frozen=True)
class LesionAnalysis:
    """Visual disease-area analysis extracted strictly from the leaf foreground."""

    affected_percentage: float
    lesion_count: int
    lesion_boxes: List[Tuple[int, int, int, int]]
    visual_pattern: str
    overlay_image: Image.Image


class GradCAM:
    """Compute Gradient-weighted Class Activation Maps (Grad-CAM) for a target conv layer."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer or self._resolve_default_target_layer(model)
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._forward_handle = self.target_layer.register_forward_hook(self._on_forward)

    @staticmethod
    def _resolve_default_target_layer(model: nn.Module) -> nn.Module:
        """Select the final spatial convolutional block of MobileNetV3 / CNN backbones."""
        if hasattr(model, "features"):
            return model.features[-1]
        raise ValueError(
            "Unable to infer target layer automatically; pass `target_layer` explicitly."
        )

    def _on_forward(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        # Attach tensor-level gradient hook directly on `output` to avoid inplace-activation conflicts.
        self._activations = output.detach()
        output.register_hook(self._on_gradient)

    def _on_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Generate a normalized `(H, W)` Grad-CAM heatmap in `[0.0, 1.0]`."""
        self.model.eval()
        self._activations = None
        self._gradients = None

        with torch.enable_grad():
            tensor = input_tensor.detach().clone().requires_grad_(True)
            logits = self.model(tensor)

            if target_class_idx is None:
                target_class_idx = int(logits.argmax(dim=1).item())

            score = logits[0, target_class_idx]
            self.model.zero_grad(set_to_none=True)
            score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam).squeeze().cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        return cam.astype(np.float32)

    def close(self) -> None:
        """Remove registered forward hook to prevent memory leaks."""
        self._forward_handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _fill_mask_holes(foreground: np.ndarray, max_hole_fraction: float = 0.035) -> np.ndarray:
    """Fill small interior lesion holes inside leaf foreground without refilling large soil gaps."""
    h, w = foreground.shape
    outside = np.zeros((h, w), dtype=bool)
    q: deque[Tuple[int, int]] = deque()

    for r in range(h):
        for c in (0, w - 1):
            if not foreground[r, c] and not outside[r, c]:
                outside[r, c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if not foreground[r, c] and not outside[r, c]:
                outside[r, c] = True
                q.append((r, c))

    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not foreground[nr, nc] and not outside[nr, nc]:
                outside[nr, nc] = True
                q.append((nr, nc))

    holes = (~foreground) & (~outside)
    if not holes.any():
        return foreground

    max_hole_area = max(20, int(h * w * max_hole_fraction))
    result = foreground.copy()
    visited = np.zeros((h, w), dtype=bool)
    for r0 in range(h):
        for c0 in range(w):
            if not holes[r0, c0] or visited[r0, c0]:
                continue
            hq: deque[Tuple[int, int]] = deque([(r0, c0)])
            visited[r0, c0] = True
            pixels: List[Tuple[int, int]] = []
            while hq:
                r, c = hq.popleft()
                pixels.append((r, c))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and holes[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        hq.append((nr, nc))
            if len(pixels) <= max_hole_area:
                for r, c in pixels:
                    result[r, c] = True

    return result


def _morph_erode(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    """Binary 4-connected erosion."""
    cur = mask.copy()
    for _ in range(steps):
        nxt = cur.copy()
        nxt[1:-1, 1:-1] &= cur[:-2, 1:-1] & cur[2:, 1:-1] & cur[1:-1, :-2] & cur[1:-1, 2:]
        nxt[0, :] = False
        nxt[-1, :] = False
        nxt[:, 0] = False
        nxt[:, -1] = False
        cur = nxt
    return cur


def _morph_dilate(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    """Binary 4-connected dilation."""
    cur = mask.copy()
    for _ in range(steps):
        nxt = cur.copy()
        nxt[1:-1, :] |= cur[:-2, :] | cur[2:, :]
        nxt[:, 1:-1] |= cur[:, :-2] | cur[:, 2:]
        cur = nxt
    return cur


def _keep_major_components(mask: np.ndarray, min_fraction: float = 0.02) -> np.ndarray:
    """Remove tiny disconnected background speckles while retaining leaf components."""
    h, w = mask.shape
    min_area = max(12, int(h * w * min_fraction))
    visited = np.zeros((h, w), dtype=bool)
    kept = np.zeros((h, w), dtype=bool)

    for r0 in range(h):
        for c0 in range(w):
            if not mask[r0, c0] or visited[r0, c0]:
                continue
            q: deque[Tuple[int, int]] = deque([(r0, c0)])
            visited[r0, c0] = True
            pixels: List[Tuple[int, int]] = []
            while q:
                r, c = q.popleft()
                pixels.append((r, c))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            if len(pixels) >= min_area:
                for r, c in pixels:
                    kept[r, c] = True

    return kept if kept.any() else mask


def _keep_leaf_components(
    mask: np.ndarray,
    green_leaf: np.ndarray,
    min_fraction: float = 0.015,
) -> np.ndarray:
    """Keep only foreground components that represent actual foliage (filtering out hands/soil/pots)."""
    h, w = mask.shape
    min_area = max(12, int(h * w * min_fraction))
    visited = np.zeros((h, w), dtype=bool)
    leaf_comps: List[Tuple[float, List[Tuple[int, int]]]] = []
    all_comps: List[Tuple[int, List[Tuple[int, int]]]] = []

    cy_img, cx_img = h / 2.0, w / 2.0
    max_dist = float(np.hypot(cy_img, cx_img)) + 1e-6

    for r0 in range(h):
        for c0 in range(w):
            if not mask[r0, c0] or visited[r0, c0]:
                continue
            q: deque[Tuple[int, int]] = deque([(r0, c0)])
            visited[r0, c0] = True
            pixels: List[Tuple[int, int]] = []
            green_hits = 0
            sum_r = 0
            sum_c = 0
            while q:
                r, c = q.popleft()
                pixels.append((r, c))
                sum_r += r
                sum_c += c
                if green_leaf[r, c]:
                    green_hits += 1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            area = len(pixels)
            if area < min_area:
                continue
            all_comps.append((area, pixels))
            green_ratio = green_hits / float(area)
            if green_ratio >= 0.14 or green_hits >= max(25, int(h * w * 0.008)):
                dist_center = float(np.hypot((sum_r / area) - cy_img, (sum_c / area) - cx_img))
                center_weight = 1.0 - 0.35 * (dist_center / max_dist)
                score = area * (0.5 + green_ratio) * center_weight
                leaf_comps.append((score, pixels))

    kept = np.zeros((h, w), dtype=bool)
    if leaf_comps:
        leaf_comps.sort(key=lambda x: x[0], reverse=True)
        # Keep ONLY the single primary hero leaf component (drops disconnected corner background leaves)
        for r, c in leaf_comps[0][1]:
            kept[r, c] = True
        return kept

    if all_comps:
        all_comps.sort(key=lambda x: x[0], reverse=True)
        for r, c in all_comps[0][1]:
            kept[r, c] = True
        return kept

    return mask


def extract_leaf_mask(rgb_float: np.ndarray) -> np.ndarray:
    """Segment ONLY the hero leaf foreground from studio, white, gray, dark, hand, or soil backgrounds.

    Combines chlorophyll detection (ExG), dark-soil/shadow exclusion, border-seeded
    background flooding, single hero-leaf component selection, and interior hole-filling
    so ONLY the main leaf silhouette (including its internal lesions) is kept.
    """
    h, w, _ = rgb_float.shape
    r = rgb_float[..., 0]
    g = rgb_float[..., 1]
    b = rgb_float[..., 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / (cmax + 1e-6)
    exg = 2.0 * g - r - b

    # Chlorophyll green leaf pixels
    green_leaf = (exg > 0.035) & (g >= r * 0.96) & (g > b * 1.04) & (cmax > 0.07)

    # Non-leaf background cues: sky blue, bright white/gray studio, deep shadow, and dark brown soil
    sky_blue = (b > g * 1.08) & (b > r * 1.12) & (cmax > 0.25)
    dark_shadow = cmax < 0.22
    dark_brown_soil = (r > g * 1.08) & (g < 0.42) & (cmax < 0.55)
    extreme_backdrop = ((cmax > 0.89) & (sat < 0.14)) | (cmax < 0.05) | sky_blue
    soil_or_backdrop = extreme_backdrop | dark_shadow | dark_brown_soil

    # Border pixels that are not green foliage form background seeds
    border_coords: List[Tuple[int, int]] = []
    for row in range(h):
        border_coords.append((row, 0))
        border_coords.append((row, w - 1))
    for col in range(w):
        border_coords.append((0, col))
        border_coords.append((h - 1, col))

    seed_colors = [
        rgb_float[row, col]
        for row, col in border_coords
        if not green_leaf[row, col]
    ]
    border_total = max(len(border_coords), 1)
    green_border_ratio = sum(1 for row, col in border_coords if green_leaf[row, col]) / border_total
    soil_border_ratio = sum(
        1 for row, col in border_coords if dark_brown_soil[row, col] or dark_shadow[row, col]
    ) / border_total
    is_outdoor_scene = (green_border_ratio > 0.12) or (soil_border_ratio > 0.12)

    bg_flood = np.zeros((h, w), dtype=bool)
    if seed_colors:
        border_median = np.median(np.asarray(seed_colors, dtype=np.float32), axis=0)
        dist_from_border_all = np.linalg.norm(rgb_float - border_median, axis=-1)
        # In outdoor field photos protect bright yellow/tan leaf margins (cmax > 0.38);
        # in studio photos protect darker diseased lesions too (cmax > 0.14).
        min_edge_cmax = 0.38 if is_outdoor_scene else 0.14
        diseased_leaf_edge = (
            (sat > 0.24)
            & (cmax > min_edge_cmax)
            & (r >= g * 0.85)
            & (b < g * 0.85)
            & (dist_from_border_all > 0.18)
            & (~sky_blue)
        )
        foliage_barrier = green_leaf | diseased_leaf_edge

        q: deque[Tuple[int, int]] = deque()
        for row, col in border_coords:
            if not foliage_barrier[row, col] and not bg_flood[row, col]:
                bg_flood[row, col] = True
                q.append((row, col))

        while q:
            cr, cc = q.popleft()
            cur_pix = rgb_float[cr, cc]
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < h and 0 <= nc < w) or bg_flood[nr, nc]:
                    continue
                if foliage_barrier[nr, nc]:
                    continue

                nxt_pix = rgb_float[nr, nc]
                dist_neighbor = float(np.linalg.norm(nxt_pix - cur_pix))
                dist_border = float(np.linalg.norm(nxt_pix - border_median))
                is_neutral_studio = bool(sat[nr, nc] < 0.14 and (cmax[nr, nc] > 0.80 or cmax[nr, nc] < 0.12))
                if (
                    (dist_neighbor <= 0.065 and dist_border <= 0.24)
                    or dist_border <= 0.14
                    or is_neutral_studio
                    or (soil_or_backdrop[nr, nc] if is_outdoor_scene else extreme_backdrop[nr, nc])
                ):
                    bg_flood[nr, nc] = True
                    q.append((nr, nc))

    if is_outdoor_scene:
        raw_leaf = (~bg_flood) & (~soil_or_backdrop)
    else:
        raw_leaf = (~bg_flood) & (~extreme_backdrop)

    # If border flood missed textured background (e.g., soil/wood/hands), anchor strictly to green-seeded regions
    if raw_leaf.mean() > 0.78 and green_leaf.mean() > 0.05 and green_leaf.mean() < 0.65:
        grown = green_leaf.copy()
        for _ in range(4):
            expanded = grown.copy()
            expanded[1:-1, :] |= grown[:-2, :] | grown[2:, :]
            expanded[:, 1:-1] |= grown[:, :-2] | grown[:, 2:]
            grown = expanded & raw_leaf
        raw_leaf = grown

    if raw_leaf.mean() < 0.04:
        fallback = (~extreme_backdrop) & (green_leaf | (sat > 0.14))
        return fallback if fallback.mean() >= 0.04 else np.ones((h, w), dtype=bool)

    if is_outdoor_scene:
        # Morphological opening (4px) severs thin stems & narrow bridges to corner background leaves
        eroded = _morph_erode(raw_leaf, steps=4)
        if eroded.mean() >= 0.05:
            hero_core = _keep_leaf_components(eroded, green_leaf, min_fraction=0.015)
            cleaned = _morph_dilate(hero_core, steps=5) & raw_leaf
        else:
            cleaned = _keep_leaf_components(raw_leaf, green_leaf, min_fraction=0.015)
        return _fill_mask_holes(cleaned, max_hole_fraction=0.015)

    cleaned = _keep_leaf_components(raw_leaf, green_leaf, min_fraction=0.015)
    return _fill_mask_holes(cleaned, max_hole_fraction=0.25)


def validate_leaf_image(image: Image.Image) -> Tuple[bool, str]:
    """Verify whether the uploaded image actually contains a plant/vegetable leaf.

    Returns `(is_leaf, reason_message)`. Rejects non-leaf images (screenshots, people,
    bottles, rooms, cars, documents, blank/random objects) so the app never produces
    a fake disease diagnosis on non-leaf photos.
    """
    rgb = image.convert("RGB")
    grid_size = 160
    small_rgb = (
        np.asarray(
            rgb.resize((grid_size, grid_size), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    r = small_rgb[..., 0]
    g = small_rgb[..., 1]
    b = small_rgb[..., 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / (cmax + 1e-6)
    exg = 2.0 * g - r - b

    # Chlorophyll green pixels (require sat > 0.16 to ignore pale mint UI badges / tinted plastic)
    green_leaf = (exg > 0.045) & (g >= r * 0.96) & (g > b * 1.06) & (cmax > 0.08) & (sat > 0.16)
    # Yellow/olive chlorotic leaf tissue (strictly low blue so skin/tan/white don't match)
    chlorotic_leaf = (
        (g > b * 1.30)
        & (r > b * 1.30)
        & (sat > 0.25)
        & (cmax > 0.22)
        & (r <= g * 1.38)
    )
    # Human skin / warm tan heuristic
    skin_like = (
        (r > 0.35)
        & (g > 0.18)
        & (b > 0.10)
        & (r > g * 1.15)
        & (g > b * 1.05)
        & (sat > 0.15)
        & (sat < 0.65)
    )

    green_ratio = float(green_leaf.mean())
    foliage_ratio = float((green_leaf | chlorotic_leaf).mean())
    skin_ratio = float(skin_like.mean())

    # 1. Must have meaningful chlorophyll green or combined leaf foliage
    if green_ratio < 0.06 and foliage_ratio < 0.18:
        return (
            False,
            "Leaf not detected. Please upload a clear photo of a plant or vegetable leaf.",
        )

    # 2. Reject portraits / hands / skin-dominated photos without real green leaf area
    if skin_ratio > 0.35 and green_ratio < 0.12:
        return (
            False,
            "Leaf not detected. Please upload a close-up photo of a plant leaf instead of people or objects.",
        )

    # 3. Verify the segmented foreground mask actually looks like a leaf
    leaf_mask = extract_leaf_mask(small_rgb)
    mask_ratio = float(leaf_mask.mean())
    if mask_ratio < 0.06:
        return (
            False,
            "Leaf not detected. Center a single plant leaf clearly in the photo and try again.",
        )

    mask_area = max(int(leaf_mask.sum()), 1)
    green_in_mask = float((green_leaf & leaf_mask).sum()) / mask_area
    foliage_in_mask = float(((green_leaf | chlorotic_leaf) & leaf_mask).sum()) / mask_area

    if green_in_mask < 0.22 and foliage_in_mask < 0.40:
        return (
            False,
            "Leaf not detected. The uploaded image does not appear to contain a plant leaf.",
        )

    return True, "Leaf detected."


def isolate_leaf_for_inference(
    image: Image.Image,
    bg_color: Tuple[int, int, int] = (188, 190, 186),
    padding_ratio: float = 0.20,
) -> Image.Image:
    """Automatically remove background and tightly crop around ONLY the leaf area.

    Steps:
    1. Segment ONLY the leaf foreground via `extract_leaf_mask`.
    2. Dilate the mask slightly (2 px) so leaf margins stay intact, then composite
       onto a neutral PlantVillage-style studio gray background (`bg_color`).
    3. Crop squarely around the leaf bounding box with clean padding (`padding_ratio`)
       so the model sees ONLY the leaf area without clipping leaf tips.
    """
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    grid_size = 160
    small_rgb = (
        np.asarray(
            rgb.resize((grid_size, grid_size), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    leaf_mask = extract_leaf_mask(small_rgb)
    leaf_fraction = float(leaf_mask.mean())

    # Only skip masking if virtually the entire frame (>95%) is already leaf foreground
    if leaf_fraction >= 0.95:
        return rgb

    dilated = leaf_mask.copy()
    for _ in range(2):
        step = dilated.copy()
        step[1:-1, :] |= dilated[:-2, :] | dilated[2:, :]
        step[:, 1:-1] |= dilated[:, :-2] | dilated[:, 2:]
        dilated = step

    mask_full = (
        Image.fromarray(dilated.astype(np.uint8) * 255, mode="L")
        .resize((orig_w, orig_h), resample=Image.Resampling.BILINEAR)
        .filter(ImageFilter.GaussianBlur(radius=1.2))
    )
    alpha = (np.asarray(mask_full, dtype=np.float32) / 255.0)[..., None]
    fg_arr = np.asarray(rgb, dtype=np.float32)
    bg_arr = np.full_like(fg_arr, np.asarray(bg_color, dtype=np.float32))
    composited = np.clip(alpha * fg_arr + (1.0 - alpha) * bg_arr, 0, 255).astype(np.uint8)
    clean_img = Image.fromarray(composited, mode="RGB")

    # Compute tight leaf bounding box and pad to a square-friendly crop
    ys, xs = np.where(leaf_mask)
    if len(xs) == 0 or len(ys) == 0:
        return clean_img

    x1 = int((int(xs.min()) / grid_size) * orig_w)
    y1 = int((int(ys.min()) / grid_size) * orig_h)
    x2 = int(((int(xs.max()) + 1) / grid_size) * orig_w)
    y2 = int(((int(ys.max()) + 1) / grid_size) * orig_h)

    box_w = max(x2 - x1, 16)
    box_h = max(y2 - y1, 16)
    side = int(max(box_w, box_h) * (1.0 + 2.0 * padding_ratio))
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    crop_x1 = max(0, cx - side // 2)
    crop_y1 = max(0, cy - side // 2)
    crop_x2 = min(orig_w, cx + side // 2)
    crop_y2 = min(orig_h, cy + side // 2)

    if crop_x2 - crop_x1 < 32 or crop_y2 - crop_y1 < 32:
        return clean_img
    return clean_img.crop((crop_x1, crop_y1, crop_x2, crop_y2))


def _extract_connected_boxes(
    mask: np.ndarray,
    orig_width: int,
    orig_height: int,
    max_boxes: int = 5,
    min_pixels: int = 6,
) -> List[Tuple[int, int, int, int]]:
    """Find contiguous diseased regions on a downsampled mask and scale to image coords."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    components: List[Tuple[int, int, int, int, int]] = []

    for r0 in range(h):
        for c0 in range(w):
            if not mask[r0, c0] or visited[r0, c0]:
                continue
            queue: deque[Tuple[int, int]] = deque([(r0, c0)])
            visited[r0, c0] = True
            min_r = max_r = r0
            min_c = max_c = c0
            area = 0

            while queue:
                r, c = queue.popleft()
                area += 1
                if r < min_r:
                    min_r = r
                if r > max_r:
                    max_r = r
                if c < min_c:
                    min_c = c
                if c > max_c:
                    max_c = c

                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        queue.append((nr, nc))

            if area >= min_pixels:
                x1 = max(0, int((min_c / w) * orig_width) - 3)
                y1 = max(0, int((min_r / h) * orig_height) - 3)
                x2 = min(orig_width - 1, int(((max_c + 1) / w) * orig_width) + 3)
                y2 = min(orig_height - 1, int(((max_r + 1) / h) * orig_height) + 3)
                components.append((area, x1, y1, x2, y2))

    components.sort(key=lambda item: item[0], reverse=True)
    return [(x1, y1, x2, y2) for _area, x1, y1, x2, y2 in components[:max_boxes]]


def analyze_leaf_lesions(
    original_image: Image.Image,
    heatmap: np.ndarray,
    is_healthy_prediction: bool = False,
) -> Tuple[float, List[Tuple[int, int, int, int]], str, np.ndarray]:
    """Detect diseased regions strictly inside the segmented leaf foreground."""
    rgb = original_image.convert("RGB")
    orig_w, orig_h = rgb.size

    grid_size = 112
    small_rgb = np.asarray(
        rgb.resize((grid_size, grid_size), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    leaf_mask = extract_leaf_mask(small_rgb)

    # Erode leaf mask by 2px so edge shadows along the leaf margin are never boxed
    interior_leaf = leaf_mask.copy()
    for _ in range(2):
        eroded = interior_leaf.copy()
        eroded[1:-1, 1:-1] &= (
            interior_leaf[:-2, 1:-1]
            & interior_leaf[2:, 1:-1]
            & interior_leaf[1:-1, :-2]
            & interior_leaf[1:-1, 2:]
        )
        eroded[0, :] = False
        eroded[-1, :] = False
        eroded[:, 0] = False
        eroded[:, -1] = False
        interior_leaf = eroded
    if interior_leaf.sum() < 50:
        interior_leaf = leaf_mask

    r = small_rgb[..., 0]
    g = small_rgb[..., 1]
    b = small_rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / (cmax + 1e-6)

    healthy_green = (g >= r * 1.005) & (g >= b * 1.05) & (cmax > 0.08)
    dark_necrosis = interior_leaf & (~healthy_green) & (
        ((cmax < 0.26) & (sat < 0.22))
        | ((r > g * 1.05) & (r > b * 1.22) & (cmax < 0.62))
    )
    rust_orange = interior_leaf & (~healthy_green) & (
        (r > 0.42) & (g > 0.16) & (g < r * 0.82) & (b < g * 0.72)
    )
    chlorosis_yellow = interior_leaf & (~healthy_green) & (~dark_necrosis) & (~rust_orange) & (
        (r > 0.45) & (g > 0.42) & (b < g * 0.74) & (r >= g * 0.88)
    )
    powdery_white = interior_leaf & (cmax > 0.72) & (cmax < 0.92) & (sat < 0.14) & (g <= r * 1.06)

    cam_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)
    cam_grid = (
        np.asarray(
            Image.fromarray(cam_uint8, mode="L").resize(
                (grid_size, grid_size), resample=Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    # Normalize Grad-CAM strictly inside leaf_mask so background activations never distort saliency
    if leaf_mask.any():
        leaf_vals = cam_grid[leaf_mask]
        l_min, l_max = float(leaf_vals.min()), float(leaf_vals.max())
        if l_max - l_min > 1e-6:
            cam_grid = np.clip((cam_grid - l_min) / (l_max - l_min), 0.0, 1.0)
    gradcam_hot = interior_leaf & (cam_grid >= 0.58)

    symptom_mask = (
        (dark_necrosis | rust_orange)
        if is_healthy_prediction
        else (dark_necrosis | rust_orange | chlorosis_yellow | powdery_white)
    )
    leaf_area = max(int(interior_leaf.sum()), 1)

    nec_pct = float(dark_necrosis.sum()) / leaf_area
    rust_pct = float(rust_orange.sum()) / leaf_area
    chl_pct = float(chlorosis_yellow.sum()) / leaf_area
    pwd_pct = float(powdery_white.sum()) / leaf_area
    total_symptom_pct = float(symptom_mask.sum()) / leaf_area

    if is_healthy_prediction:
        return 0.0, [], "healthy_foliage", leaf_mask

    if total_symptom_pct >= 0.015:
        combined_mask = symptom_mask | (gradcam_hot & (~healthy_green))
    else:
        combined_mask = gradcam_hot & (~healthy_green)
        if combined_mask.sum() < 8:
            combined_mask = gradcam_hot

    affected_percentage = round(min(100.0, (float(combined_mask.sum()) / leaf_area) * 100.0), 1)
    boxes = (
        _extract_connected_boxes(
            combined_mask, orig_width=orig_w, orig_height=orig_h, max_boxes=5, min_pixels=8
        )
        if combined_mask.any()
        else []
    )

    if total_symptom_pct < 0.02 and affected_percentage < 2.5 and is_healthy_prediction:
        visual_pattern = "healthy_foliage"
    elif rust_pct >= max(nec_pct * 0.7, chl_pct * 0.7, 0.012):
        visual_pattern = "rust_pustules"
    elif pwd_pct >= max(nec_pct * 0.8, 0.02):
        visual_pattern = "powdery_mildew"
    elif chl_pct > nec_pct * 1.4 and chl_pct >= 0.03:
        visual_pattern = "chlorosis_viral"
    elif total_symptom_pct >= 0.015:
        visual_pattern = "necrotic_blight"
    else:
        visual_pattern = "healthy_foliage"

    return affected_percentage, boxes, visual_pattern, leaf_mask


def overlay_gradcam(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
    lesion_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    leaf_mask: Optional[np.ndarray] = None,
) -> Image.Image:
    """Blend a leaf-masked Grad-CAM heatmap onto the RGB image and draw lesion boxes."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    base_rgb = original_image.convert("RGB")
    width, height = base_rgb.size

    heatmap_uint8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255)
    heatmap_resized = (
        Image.fromarray(heatmap_uint8, mode="L")
        .resize((width, height), resample=Image.Resampling.BILINEAR)
    )
    normalized_map = np.asarray(heatmap_resized, dtype=np.float32) / 255.0

    # Restrict heatmap blending strictly to the segmented leaf foreground
    if leaf_mask is not None:
        mask_img = (
            Image.fromarray(leaf_mask.astype(np.uint8) * 255, mode="L")
            .resize((width, height), resample=Image.Resampling.BILINEAR)
            .filter(ImageFilter.GaussianBlur(radius=1.5))
        )
        alpha_mask = (np.asarray(mask_img, dtype=np.float32) / 255.0)[..., None] * alpha
        # Renormalize heatmap inside leaf pixels for clear contrast
        fg_bool = alpha_mask[..., 0] > (alpha * 0.25)
        if fg_bool.any():
            vals = normalized_map[fg_bool]
            vmin, vmax = float(vals.min()), float(vals.max())
            if vmax - vmin > 1e-6:
                normalized_map = np.clip((normalized_map - vmin) / (vmax - vmin), 0.0, 1.0)
    else:
        alpha_mask = alpha

    cmap = matplotlib.colormaps[colormap_name]
    colored_heatmap = (cmap(normalized_map)[..., :3] * 255.0).astype(np.float32)
    base_array = np.asarray(base_rgb, dtype=np.float32)

    blended = (1.0 - alpha_mask) * base_array + alpha_mask * colored_heatmap
    blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)
    result_img = Image.fromarray(blended_uint8, mode="RGB")

    if lesion_boxes:
        draw = ImageDraw.Draw(result_img)
        stroke = max(2, min(width, height) // 140)
        for idx, (x1, y1, x2, y2) in enumerate(lesion_boxes, start=1):
            draw.rectangle([x1, y1, x2, y2], outline=(255, 59, 48), width=stroke)
            tag = f"Area {idx}"
            tag_w = len(tag) * 7 + 8
            tag_y1 = max(0, y1 - 16)
            draw.rectangle([x1, tag_y1, min(width - 1, x1 + tag_w), tag_y1 + 16], fill=(255, 59, 48))
            draw.text((x1 + 4, tag_y1 + 2), tag, fill=(255, 255, 255))

    return result_img


def generate_gradcam_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class_idx: Optional[int] = None,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> Image.Image:
    """One-shot helper to compute leaf-masked Grad-CAM and return the blended overlay."""
    with GradCAM(model) as cam_extractor:
        heatmap = cam_extractor.generate(
            input_tensor=input_tensor,
            target_class_idx=target_class_idx,
        )
    small_rgb = (
        np.asarray(
            original_image.convert("RGB").resize((112, 112), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    leaf_mask = extract_leaf_mask(small_rgb)
    return overlay_gradcam(
        original_image=original_image,
        heatmap=heatmap,
        alpha=alpha,
        colormap_name=colormap_name,
        leaf_mask=leaf_mask,
    )


def generate_disease_region_analysis(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class_idx: Optional[int] = None,
    is_healthy_prediction: bool = False,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> LesionAnalysis:
    """Compute Grad-CAM, detect diseased lesion boxes strictly on the leaf, and return analysis."""
    with GradCAM(model) as cam_extractor:
        heatmap = cam_extractor.generate(
            input_tensor=input_tensor,
            target_class_idx=target_class_idx,
        )

    affected_pct, boxes, visual_pattern, leaf_mask = analyze_leaf_lesions(
        original_image=original_image,
        heatmap=heatmap,
        is_healthy_prediction=is_healthy_prediction,
    )

    overlay = overlay_gradcam(
        original_image=original_image,
        heatmap=heatmap,
        alpha=alpha,
        colormap_name=colormap_name,
        lesion_boxes=None if is_healthy_prediction and affected_pct < 2.5 else boxes,
        leaf_mask=leaf_mask,
    )

    return LesionAnalysis(
        affected_percentage=affected_pct,
        lesion_count=len(boxes),
        lesion_boxes=boxes,
        visual_pattern=visual_pattern,
        overlay_image=overlay,
    )
