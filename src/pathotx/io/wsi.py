"""
Tissue-agnostic Whole-Slide Image (WSI) reader, physical MPP cascade,
5-preset quality control, and 2D spatially stratified patch sampling.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from pathotx.config import QCConfig

Image.MAX_IMAGE_PIXELS = None

try:
    import openslide  # type: ignore

    OPENSLIDE_AVAILABLE = True
except ImportError:
    openslide = None
    OPENSLIDE_AVAILABLE = False

try:
    import tifffile  # type: ignore

    TIFFFILE_AVAILABLE = True
except ImportError:
    tifffile = None
    TIFFFILE_AVAILABLE = False

SUPPORTED_WSI_EXTENSIONS = frozenset(
    {".svs", ".ndpi", ".tif", ".tiff", ".mrxs", ".scn", ".png", ".jpg", ".jpeg"}
)
_APERIO_MPP_RE = re.compile(r"MPP\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_APERIO_MAG_RE = re.compile(r"AppMag\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def _page_to_rgb_array(page: Any) -> np.ndarray:
    """Convert a tifffile page array to `(H, W, 3)` uint8 RGB."""
    arr = np.asarray(page.asarray())
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


class WSIReader:
    """
    Unified Whole-Slide Image reader supporting ``openslide`` (``.svs``, ``.ndpi``,
    ``.mrxs``, ``.scn``, pyramidal ``.tif``) with automatic ``tifffile`` and ``PIL`` fallback.
    """

    def __init__(self, slide_path: Union[str, Path]):
        self.path = Path(slide_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"WSI file not found: {self.path}")

        self.backend: str = ""
        self._os_slide: Any = None
        self._tif: Any = None
        self._tif_pages: List[Any] = []
        self._pil_img: Optional[Image.Image] = None
        self._properties: Dict[str, str] = {}
        self._level_dimensions: Tuple[Tuple[int, int], ...] = ()
        self._level_downsamples: Tuple[float, ...] = ()
        self._cached_rgb_levels: Dict[int, np.ndarray] = {}

        self._open()

    def _open(self) -> None:
        ext = self.path.suffix.lower()
        # Try OpenSlide first for WSI formats
        if OPENSLIDE_AVAILABLE and ext not in {".png", ".jpg", ".jpeg"}:
            try:
                slide = openslide.OpenSlide(str(self.path))
                self._os_slide = slide
                self.backend = "openslide"
                self._properties = {str(k): str(v) for k, v in slide.properties.items()}
                self._level_dimensions = tuple((int(w), int(h)) for w, h in slide.level_dimensions)
                self._level_downsamples = tuple(float(d) for d in slide.level_downsamples)
                return
            except Exception:
                # Fall through cleanly to tifffile / PIL for plain/non-OpenSlide TIFFs
                pass

        if TIFFFILE_AVAILABLE and ext in {".tif", ".tiff", ".svs", ".scn"}:
            try:
                tif = tifffile.TiffFile(str(self.path))
                pages = []
                if tif.series and hasattr(tif.series[0], "levels") and len(tif.series[0].levels) > 0:
                    pages = [lvl.pages[0] for lvl in tif.series[0].levels]
                elif len(tif.pages) > 0:
                    pages = [tif.pages[0]]
                if pages:
                    self._tif = tif
                    self._tif_pages = pages
                    self.backend = "tifffile"
                    dims: List[Tuple[int, int]] = []
                    for p in pages:
                        shape = p.shape
                        if len(shape) == 3 and shape[0] in (3, 4) and shape[-1] not in (3, 4):
                            h, w = int(shape[1]), int(shape[2])
                        else:
                            h, w = int(shape[0]), int(shape[1])
                        dims.append((w, h))
                    self._level_dimensions = tuple(dims)
                    w0 = float(dims[0][0]) if dims[0][0] > 0 else 1.0
                    self._level_downsamples = tuple(w0 / max(1.0, float(w)) for w, _ in dims)
                    self._extract_tiff_properties(pages[0])
                    return
                tif.close()
            except Exception:
                pass

        # PIL fallback (standard TIFF/PNG/JPEG)
        img = Image.open(self.path)
        self._pil_img = img.convert("RGB")
        self.backend = "pil"
        w, h = self._pil_img.size
        self._level_dimensions = ((int(w), int(h)),)
        self._level_downsamples = (1.0,)
        info = getattr(img, "info", {}) or {}
        for k, v in info.items():
            self._properties[str(k)] = str(v)

    def _extract_tiff_properties(self, page: Any) -> None:
        tags = getattr(page, "tags", None)
        if tags is None:
            return
        for tag_name in ("ImageDescription", "XResolution", "YResolution", "ResolutionUnit", "Software"):
            if tag_name in tags:
                val = tags[tag_name].value
                self._properties[f"tiff.{tag_name}"] = str(val)
        desc = self._properties.get("tiff.ImageDescription", "")
        mpp_m = _APERIO_MPP_RE.search(desc)
        if mpp_m:
            self._properties["aperio.MPP"] = mpp_m.group(1)
        mag_m = _APERIO_MAG_RE.search(desc)
        if mag_m:
            self._properties["aperio.AppMag"] = mag_m.group(1)

    @property
    def dimensions(self) -> Tuple[int, int]:
        return self._level_dimensions[0]

    @property
    def level_count(self) -> int:
        return len(self._level_dimensions)

    @property
    def level_dimensions(self) -> Tuple[Tuple[int, int], ...]:
        return self._level_dimensions

    @property
    def level_downsamples(self) -> Tuple[float, ...]:
        return self._level_downsamples

    @property
    def properties(self) -> Dict[str, str]:
        return self._properties

    def get_best_level_for_downsample(self, downsample: float) -> int:
        """Return best pyramid level matching the requested downsample factor."""
        if self._os_slide is not None:
            return int(self._os_slide.get_best_level_for_downsample(float(downsample)))
        target = max(1.0, float(downsample))
        best_idx = 0
        for idx, ds in enumerate(self._level_downsamples):
            if ds <= target * 1.001:
                best_idx = idx
        return best_idx

    def _get_level_rgb(self, level: int) -> np.ndarray:
        if level not in self._cached_rgb_levels:
            if self.backend == "tifffile":
                self._cached_rgb_levels[level] = _page_to_rgb_array(self._tif_pages[level])
            elif self.backend == "pil" and self._pil_img is not None:
                self._cached_rgb_levels[level] = np.asarray(self._pil_img, dtype=np.uint8)
        return self._cached_rgb_levels[level]

    def read_region(
        self,
        location: Tuple[int, int],
        level: int,
        size: Tuple[int, int],
    ) -> Image.Image:
        """
        Read an RGB patch of ``size = (w, h)`` at ``level`` anchored at Level-0 ``location = (x0, y0)``.
        """
        lvl = max(0, min(int(level), self.level_count - 1))
        w, h = int(size[0]), int(size[1])
        x0, y0 = int(location[0]), int(location[1])

        if self._os_slide is not None:
            return self._os_slide.read_region((x0, y0), lvl, (w, h)).convert("RGB")

        ds = self._level_downsamples[lvl]
        lx = int(round(x0 / ds))
        ly = int(round(y0 / ds))
        arr = self._get_level_rgb(lvl)
        arr_h, arr_w = arr.shape[:2]

        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        src_x1 = max(0, lx)
        src_y1 = max(0, ly)
        src_x2 = min(arr_w, lx + w)
        src_y2 = min(arr_h, ly + h)
        if src_x2 > src_x1 and src_y2 > src_y1:
            dst_x1 = src_x1 - lx
            dst_y1 = src_y1 - ly
            canvas[dst_y1 : dst_y1 + (src_y2 - src_y1), dst_x1 : dst_x1 + (src_x2 - src_x1)] = arr[
                src_y1:src_y2, src_x1:src_x2
            ]
        return Image.fromarray(canvas, mode="RGB")

    def get_thumbnail(self, size: Tuple[int, int]) -> Image.Image:
        """Return an RGB thumbnail fitting within ``size = (max_w, max_h)``."""
        if self._os_slide is not None:
            return self._os_slide.get_thumbnail((int(size[0]), int(size[1]))).convert("RGB")
        # Pick smallest pyramid level >= requested size or lowest res level
        w0, h0 = self.dimensions
        target_ds = max(w0 / max(1.0, float(size[0])), h0 / max(1.0, float(size[1])), 1.0)
        lvl = self.get_best_level_for_downsample(target_ds)
        arr = self._get_level_rgb(lvl)
        img = Image.fromarray(arr, mode="RGB")
        img.thumbnail((int(size[0]), int(size[1])), Image.Resampling.LANCZOS)
        return img

    def close(self) -> None:
        if self._os_slide is not None:
            try:
                self._os_slide.close()
            except Exception:
                pass
            self._os_slide = None
        if self._tif is not None:
            try:
                self._tif.close()
            except Exception:
                pass
            self._tif = None
        if self._pil_img is not None:
            try:
                self._pil_img.close()
            except Exception:
                pass
            self._pil_img = None
        self._cached_rgb_levels.clear()

    def __enter__(self) -> WSIReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _parse_positive_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if np.isfinite(f) and f > 0.0:
        return f
    return None


def _parse_tiff_resolution_mpp(props: Dict[str, str]) -> Optional[float]:
    """Parse XResolution / ResolutionUnit TIFF tags into micrometers per pixel if plausible."""
    raw_res = props.get("tiff.XResolution")
    raw_unit = props.get("tiff.ResolutionUnit", "")
    if not raw_res:
        return None

    # tifffile stores rational as '(num, den)' or 'num/den' or numeric
    x_res: Optional[float] = None
    cleaned = raw_res.strip().strip("()")
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",")]
        if len(parts) == 2:
            num, den = _parse_positive_float(parts[0]), _parse_positive_float(parts[1])
            if num and den:
                x_res = num / den
    elif "/" in cleaned:
        parts = [p.strip() for p in cleaned.split("/")]
        if len(parts) == 2:
            num, den = _parse_positive_float(parts[0]), _parse_positive_float(parts[1])
            if num and den:
                x_res = num / den
    else:
        x_res = _parse_positive_float(cleaned)

    if not x_res:
        return None

    unit_lower = raw_unit.lower()
    if "centimeter" in unit_lower or unit_lower.strip() == "3":
        mpp = 10_000.0 / x_res
    elif "inch" in unit_lower or unit_lower.strip() == "2":
        mpp = 25_400.0 / x_res
    else:
        return None

    # Guard against default 72/96 DPI image writer tags (which imply ~265-353 um/px)
    if 0.05 <= mpp <= 10.0:
        return float(mpp)
    return None


def resolve_mpp(
    reader: WSIReader,
    samplesheet_mpp: Optional[float] = None,
    fallback_mpp: float = 0.5,
) -> Tuple[float, str]:
    """
    Resolve slide physical micrometers-per-pixel (MPP) using the fallback cascade:
    ``samplesheet -> openslide.mpp-x -> TIFF/Aperio -> 10 / objective_power -> fallback_mpp``.
    """
    ss_mpp = _parse_positive_float(samplesheet_mpp)
    if ss_mpp is not None:
        return ss_mpp, "samplesheet"

    props = reader.properties
    os_mpp = _parse_positive_float(props.get("openslide.mpp-x"))
    if os_mpp is not None:
        return os_mpp, "openslide.mpp-x"

    aperio_mpp = _parse_positive_float(props.get("aperio.MPP") or props.get("tiff.MPP"))
    if aperio_mpp is not None:
        return aperio_mpp, "tiff_aperio"

    tiff_res_mpp = _parse_tiff_resolution_mpp(props)
    if tiff_res_mpp is not None:
        return tiff_res_mpp, "tiff_resolution"

    obj_power = _parse_positive_float(
        props.get("openslide.objective-power") or props.get("aperio.AppMag")
    )
    if obj_power is not None:
        return 10.0 / obj_power, "objective_power"

    return float(fallback_mpp), "fallback"


def _compute_pen_ink_mask(rgb: np.ndarray, qc: QCConfig) -> np.ndarray:
    """Detect artificial surgical pen-ink pixels while leaving biological brown/black pigment untouched."""
    if not qc.ink_filter or rgb.size == 0:
        return np.zeros(rgb.shape[:2], dtype=bool)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    hue_match = np.zeros(hue.shape, dtype=bool)
    for lo, hi in qc.ink_hue_ranges:
        hue_match |= (hue >= int(lo)) & (hue <= int(hi))

    return hue_match & (sat >= int(qc.ink_saturation_min)) & (val <= int(qc.ink_value_max))


def compute_tissue_mask(
    reader: WSIReader,
    qc: QCConfig,
) -> Tuple[np.ndarray, float, float]:
    """
    Generate a clean binary tissue mask on a thumbnail matching the active ``QCConfig``.

    Returns ``(mask_bool, scale_x, scale_y)`` where ``scale_x = mask_w / width_lvl0``.
    """
    w0, h0 = reader.dimensions
    max_dim = max(2048, int(qc.thumbnail_max_dim)) if qc.adaptive_thumbnail else int(qc.thumbnail_max_dim)
    thumb = reader.get_thumbnail((max_dim, max_dim))
    thumb_np = np.asarray(thumb, dtype=np.uint8)
    mh, mw = thumb_np.shape[:2]

    hsv = cv2.cvtColor(thumb_np, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(thumb_np, cv2.COLOR_RGB2GRAY)
    sat = hsv[:, :, 1]

    ink_mask = _compute_pen_ink_mask(thumb_np, qc)

    # Otsu segmentation on saturation and inverted grayscale
    _, mask_sat = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = ((mask_sat > 0) | (mask_gray > 0)) & (gray < 245)

    if qc.use_optical_density:
        od = -np.log10((gray.astype(np.float32) + 1.0) / 256.0)
        mask |= od >= float(qc.od_threshold)

    if qc.preserve_pigment:
        # Preserve low-value textured melanin / anthracotic carbon / hemosiderin
        mask |= (gray < 140) & (~ink_mask)

    mask &= ~ink_mask

    # Morphological cleanup (OpenCV + scipy, warning-free)
    mask_u8 = mask.astype(np.uint8) * 255
    if qc.closing_radius > 0:
        k_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * qc.closing_radius + 1, 2 * qc.closing_radius + 1)
        )
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_close)

    if qc.fill_holes:
        mask_u8 = ndimage.binary_fill_holes(mask_u8 > 0).astype(np.uint8) * 255

    if qc.opening_radius > 0:
        k_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * qc.opening_radius + 1, 2 * qc.opening_radius + 1)
        )
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)

    # Remove small debris objects
    min_obj = max(1, int(qc.min_object_size))
    if min_obj > 1 and np.any(mask_u8 > 0):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask_u8 > 0).astype(np.uint8))
        cleaned = np.zeros(mask_u8.shape, dtype=bool)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_obj:
                cleaned |= labels == lbl
        mask_bool = cleaned
    else:
        mask_bool = mask_u8 > 0

    scale_x = float(mw) / max(1.0, float(w0))
    scale_y = float(mh) / max(1.0, float(h0))
    return mask_bool, scale_x, scale_y


def is_patch_valid(patch_rgb: np.ndarray, qc: QCConfig) -> bool:
    """Evaluate patch-level blur, optical density / nuclei presence, pigment, and pen-ink checks."""
    if patch_rgb.size == 0:
        return False

    ink_mask = _compute_pen_ink_mask(patch_rgb, qc)
    if float(np.mean(ink_mask)) > 0.50:
        return False

    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY) if patch_rgb.ndim == 3 else patch_rgb
    var_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if var_lap < float(qc.blur_laplacian_min):
        return False

    if qc.preserve_pigment:
        dark_pigment_frac = float(np.mean((gray < 140) & (~ink_mask)))
        if dark_pigment_frac >= 0.01:
            return True

    if qc.use_optical_density:
        od = -np.log10((gray.astype(np.float32) + 1.0) / 256.0)
        od_frac = float(np.mean(od >= float(qc.od_threshold)))
        has_nuclei = (
            float(np.mean(gray < int(qc.dark_nuclei_max_gray))) >= float(qc.dark_nuclei_min_fraction)
            if qc.dark_nuclei_check
            else False
        )
        return (od_frac >= float(qc.tissue_threshold)) or has_nuclei

    non_white_frac = float(np.mean((gray < 235) & (~ink_mask)))
    return non_white_frac >= max(0.02, float(qc.tissue_threshold) * 0.5)


def extract_candidate_coords(
    reader: WSIReader,
    qc: QCConfig,
    read_size_px: int,
    step_px: int,
) -> List[Tuple[int, int]]:
    """
    Find candidate Level-0 ``(x, y)`` patch origins whose thumbnail tissue overlap meets ``qc.tissue_threshold``.
    """
    w0, h0 = reader.dimensions
    mask, scale_x, scale_y = compute_tissue_mask(reader, qc)
    mh, mw = mask.shape

    tile_w = min(int(read_size_px), w0)
    tile_h = min(int(read_size_px), h0)
    step = max(1, int(step_px))

    xs = list(range(0, max(1, w0 - tile_w + 1), step))
    ys = list(range(0, max(1, h0 - tile_h + 1), step))

    coords: List[Tuple[int, int]] = []
    for y in ys:
        my1 = max(0, int(math.floor(y * scale_y)))
        my2 = min(mh, max(my1 + 1, int(math.ceil((y + tile_h) * scale_y))))
        for x in xs:
            mx1 = max(0, int(math.floor(x * scale_x)))
            mx2 = min(mw, max(mx1 + 1, int(math.ceil((x + tile_w) * scale_x))))
            region_mask = mask[my1:my2, mx1:mx2]
            if region_mask.size == 0:
                continue
            ratio = float(np.count_nonzero(region_mask)) / float(region_mask.size)
            if ratio >= float(qc.tissue_threshold):
                coords.append((int(x), int(y)))

    # Small-biopsy safety fallback when tissue mask is sparse or small relative to tile size
    if not coords and int(qc.min_patches) <= 1 and np.any(mask):
        ys_nz, xs_nz = np.nonzero(mask)
        cy = int(round(float(np.mean(ys_nz)) / max(scale_y, 1e-8)))
        cx = int(round(float(np.mean(xs_nz)) / max(scale_x, 1e-8)))
        ox = max(0, min(w0 - tile_w, cx - tile_w // 2))
        oy = max(0, min(h0 - tile_h, cy - tile_h // 2))
        coords.append((int(ox), int(oy)))

    return coords


def spatial_grid_subsample(
    coords_px: np.ndarray,
    max_patches: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Select up to ``max_patches`` indices using 2D spatially stratified grid sampling.

    Partitions the bounding box of ``coords_px`` into aspect-ratio-matched 2D spatial bins
    and samples across every occupied bin via round-robin stratified sweeps so tissue coverage
    is preserved across all spatial quadrants without row-order bias.
    """
    coords = np.asarray(coords_px, dtype=np.float64)
    n_total = len(coords)
    if n_total == 0 or max_patches <= 0:
        return np.zeros(0, dtype=np.int64)
    if n_total <= max_patches:
        return np.arange(n_total, dtype=np.int64)

    x_min, y_min = coords.min(axis=0)
    x_max, y_max = coords.max(axis=0)
    span_x = max(1.0, float(x_max - x_min))
    span_y = max(1.0, float(y_max - y_min))

    aspect = span_x / span_y
    n_bins_target = max(1, min(int(max_patches), n_total))
    gx = max(1, min(n_bins_target, int(round(math.sqrt(n_bins_target * aspect)))))
    gy = max(1, min(n_bins_target, int(math.ceil(n_bins_target / float(gx)))))

    # Assign each patch to (bx, by) spatial cell
    bx = np.clip(((coords[:, 0] - x_min) / span_x * gx).astype(np.int64), 0, gx - 1)
    by = np.clip(((coords[:, 1] - y_min) / span_y * gy).astype(np.int64), 0, gy - 1)

    buckets: Dict[Tuple[int, int], List[int]] = {}
    for idx in range(n_total):
        key = (int(by[idx]), int(bx[idx]))
        buckets.setdefault(key, []).append(idx)

    rng = np.random.default_rng(seed)
    ordered_keys = sorted(buckets.keys())
    for key in ordered_keys:
        perm = rng.permutation(len(buckets[key]))
        buckets[key] = [buckets[key][i] for i in perm]

    selected: List[int] = []
    pointers = {k: 0 for k in ordered_keys}
    while len(selected) < max_patches:
        progressed = False
        for key in ordered_keys:
            ptr = pointers[key]
            cell_indices = buckets[key]
            if ptr < len(cell_indices):
                selected.append(cell_indices[ptr])
                pointers[key] = ptr + 1
                progressed = True
                if len(selected) >= max_patches:
                    break
        if not progressed:
            break

    return np.sort(np.asarray(selected, dtype=np.int64))
