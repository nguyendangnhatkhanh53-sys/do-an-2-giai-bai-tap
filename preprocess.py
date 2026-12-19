"""OpenCV image preprocessing pipeline for Vietnamese homework/exam OCR.

Author: Thành (Member 1 - OpenCV Image Preprocessing)
Contract: run(image_bgr: np.ndarray, ...) -> np.ndarray
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import cv2
import numpy as np


BlurMethod = Literal["gaussian", "median", "bilateral", "none"]
ThreshMethod = Literal["gaussian", "mean"]


@dataclass
class PreprocessConfig:
    """Configurable parameters exposed for Streamlit UI sliders."""

    blur_method: BlurMethod = "gaussian"
    blur_ksize: int = 3
    use_shadow_removal: bool = True
    shadow_ksize: int = 41
    use_clahe: bool = False
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    use_deskew: bool = True
    max_skew_angle: float = 20.0
    use_threshold: bool = True
    thresh_method: ThreshMethod = "gaussian"
    block_size: int = 31
    c_value: int = 15
    morph_cleanup: bool = False
    return_bgr: bool = True


def _ensure_odd(value: int, minimum: int = 3, maximum: int | None = None) -> int:
    """Clamp value to a valid odd integer >= minimum."""
    val = max(int(value), minimum)
    if val % 2 == 0:
        val += 1
    if maximum is not None:
        max_odd = maximum if maximum % 2 == 1 else maximum - 1
        val = min(val, max(minimum, max_odd))
    return val


def _to_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """Validate and normalize input image to 3-channel uint8 BGR."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty numpy.ndarray.")

    arr = image
    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.max(arr))
        if max_val <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def to_grayscale(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR image to single-channel grayscale."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def denoise(
    gray: np.ndarray,
    method: BlurMethod = "gaussian",
    ksize: int = 3,
) -> np.ndarray:
    """Reduce sensor/paper noise while preserving character edges."""
    if method == "none":
        return gray
    k = _ensure_odd(ksize, minimum=3)
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(gray, k)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, d=k, sigmaColor=50, sigmaSpace=50)
    raise ValueError(f"Unsupported blur_method: {method}")


def remove_shadows(gray: np.ndarray, ksize: int = 35) -> np.ndarray:
    """Flatten uneven lighting and hand shadows via background division."""
    h, w = gray.shape[:2]
    max_dim = max(3, min(h, w) // 2 * 2 - 1)
    k = _ensure_odd(ksize, minimum=5, maximum=max_dim)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (k, k), 0)
    # Prevent division by zero on completely black border pixels
    safe_bg = np.maximum(background, 1)
    normalized = cv2.divide(gray, safe_bg, scale=255)
    return normalized


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    grid_size: int = 8,
) -> np.ndarray:
    """Enhance local contrast for faint ink or underexposed photos."""
    grid = max(2, int(grid_size))
    clip = max(0.5, float(clip_limit))
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    return clahe.apply(gray)


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 20.0) -> float:
    """Estimate document skew angle (degrees) using projection profile sharpness.

    Positive return value means the image should be rotated counter-clockwise by
    this angle to align text lines horizontally.
    """
    h, w = gray.shape[:2]
    if h < 20 or w < 20 or max_angle <= 0:
        return 0.0

    # Downscale for fast, deterministic angle search
    scale = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(
        gray,
        (max(16, int(w * scale)), max(16, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )

    # Invert Otsu binary mask so text pixels = 1, paper background = 0
    _, binary = cv2.threshold(
        small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    # Connect adjacent letters horizontally to emphasize line structure
    connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
    binary = cv2.dilate(binary, connect_kernel, iterations=1)

    if int(np.count_nonzero(binary)) < 25:
        return 0.0

    sh, sw = binary.shape[:2]
    center = (sw / 2.0, sh / 2.0)

    def _score(angle_deg: float) -> float:
        mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rotated = cv2.warpAffine(
            binary,
            mat,
            (sw, sh),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        row_sums = np.sum(rotated, axis=1, dtype=np.float64)
        # Sharp alternating text rows vs blank line gaps maximize gradient energy
        diff = np.diff(row_sums)
        return float(np.sum(diff * diff))

    # Coarse search then fine search
    coarse_angles = np.arange(-max_angle, max_angle + 0.5, 1.0)
    best_angle = max(coarse_angles, key=_score)

    fine_angles = np.arange(
        max(-max_angle, best_angle - 1.0),
        min(max_angle, best_angle + 1.0) + 0.125,
        0.25,
    )
    best_angle = max(fine_angles, key=_score)
    return float(best_angle)


def deskew(
    gray: np.ndarray,
    max_angle: float = 20.0,
    min_angle_threshold: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Rotate image to correct tilt when detected skew exceeds threshold."""
    angle = estimate_skew_angle(gray, max_angle=max_angle)
    if abs(angle) < min_angle_threshold:
        return gray, 0.0

    h, w = gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Expand canvas slightly so rotated corner text is never cropped out
    cos_a = abs(mat[0, 0])
    sin_a = abs(mat[0, 1])
    new_w = int(np.ceil(h * sin_a + w * cos_a))
    new_h = int(np.ceil(h * cos_a + w * sin_a))
    mat[0, 2] += (new_w / 2.0) - center[0]
    mat[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        gray,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle


def adaptive_binarize(
    gray: np.ndarray,
    method: ThreshMethod = "gaussian",
    block_size: int = 21,
    c_value: int = 10,
    morph_cleanup: bool = False,
) -> np.ndarray:
    """Apply local adaptive thresholding: T(x, y) = mu(x, y) - C."""
    h, w = gray.shape[:2]
    max_block = max(3, min(h, w))
    bsize = _ensure_odd(block_size, minimum=3, maximum=max_block)

    cv_method = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if method == "gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    binary = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv_method,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=bsize,
        C=int(c_value),
    )

    if morph_cleanup:
        # Remove isolated 1-2px noise dots without eroding Vietnamese diacritics
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def _estimate_background_stats(gray: np.ndarray) -> tuple[float, float]:
    """Estimate background median brightness and uneven-lighting spread."""
    h, w = gray.shape[:2]
    k = _ensure_odd(min(25, max(5, min(h, w) // 3)), minimum=5)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    p10, p90 = np.percentile(bg, [10, 90])
    return float(np.median(bg)), float(p90 - p10)


def run_with_details(
    image_bgr: np.ndarray,
    *,
    blur_method: BlurMethod = "gaussian",
    blur_ksize: int = 3,
    use_shadow_removal: bool = True,
    shadow_ksize: int = 41,
    use_clahe: bool = False,
    clahe_clip: float = 2.0,
    clahe_grid: int = 8,
    use_deskew: bool = True,
    max_skew_angle: float = 20.0,
    use_threshold: bool = True,
    thresh_method: ThreshMethod = "gaussian",
    block_size: int = 31,
    c_value: int = 15,
    morph_cleanup: bool = False,
    upscale_small: bool = True,
    return_bgr: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    """Run full OpenCV pipeline and return output image plus intermediate metadata."""
    bgr = _to_bgr_uint8(image_bgr)
    h, w = bgr.shape[:2]
    if upscale_small and min(h, w) >= 32 and h < 280:
        bgr = cv2.resize(bgr, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

    gray = to_grayscale(bgr)
    bg_median, bg_spread = _estimate_background_stats(gray)
    is_clean_digital = bg_median >= 240.0 and bg_spread <= 12.0

    skew_angle = 0.0
    if is_clean_digital:
        # Preserve crisp thin/italic strokes on clean uniform white screenshots
        deskewed = gray
        if use_deskew:
            deskewed, skew_angle = deskew(gray, max_angle=max_skew_angle)
        if use_threshold:
            _, final_gray = cv2.threshold(
                deskewed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        else:
            final_gray = deskewed
    else:
        # Balance uneven lighting / shadows first, then smooth amplified paper grain
        lit = remove_shadows(gray, ksize=shadow_ksize) if use_shadow_removal else gray
        denoised = denoise(lit, method=blur_method, ksize=blur_ksize)
        if use_shadow_removal and blur_method != "none":
            # Light bilateral smoothing flattens paper noise while keeping ink strokes sharp
            denoised = cv2.bilateralFilter(denoised, d=5, sigmaColor=25, sigmaSpace=25)

        enhanced = (
            apply_clahe(denoised, clip_limit=clahe_clip, grid_size=clahe_grid)
            if use_clahe
            else denoised
        )

        if use_deskew:
            deskewed, skew_angle = deskew(enhanced, max_angle=max_skew_angle)
        else:
            deskewed = enhanced

        if use_threshold:
            final_gray = adaptive_binarize(
                deskewed,
                method=thresh_method,
                block_size=block_size,
                c_value=c_value,
                morph_cleanup=morph_cleanup,
            )
        else:
            final_gray = deskewed

    output = (
        cv2.cvtColor(final_gray, cv2.COLOR_GRAY2BGR) if return_bgr else final_gray
    )
    info = {
        "detected_skew_deg": round(skew_angle, 2),
        "clean_digital_fastpath": is_clean_digital,
        "input_shape": bgr.shape,
        "output_shape": output.shape,
    }
    return output, info


def run(
    image_bgr: np.ndarray,
    *,
    blur_method: BlurMethod = "gaussian",
    blur_ksize: int = 3,
    use_shadow_removal: bool = True,
    shadow_ksize: int = 41,
    use_clahe: bool = False,
    clahe_clip: float = 2.0,
    clahe_grid: int = 8,
    use_deskew: bool = True,
    max_skew_angle: float = 20.0,
    use_threshold: bool = True,
    thresh_method: ThreshMethod = "gaussian",
    block_size: int = 31,
    c_value: int = 15,
    morph_cleanup: bool = False,
    upscale_small: bool = True,
    return_bgr: bool = True,
) -> np.ndarray:
    """Standard module entry point expected by app.py, tool1_ocr.py, and test.py."""
    output, _ = run_with_details(
        image_bgr,
        blur_method=blur_method,
        blur_ksize=blur_ksize,
        use_shadow_removal=use_shadow_removal,
        shadow_ksize=shadow_ksize,
        use_clahe=use_clahe,
        clahe_clip=clahe_clip,
        clahe_grid=clahe_grid,
        use_deskew=use_deskew,
        max_skew_angle=max_skew_angle,
        use_threshold=use_threshold,
        thresh_method=thresh_method,
        block_size=block_size,
        c_value=c_value,
        morph_cleanup=morph_cleanup,
        upscale_small=upscale_small,
        return_bgr=return_bgr,
    )
    return output


def get_default_params() -> dict[str, object]:
    """Return default preprocessing configuration as a plain dictionary."""
    return asdict(PreprocessConfig())
