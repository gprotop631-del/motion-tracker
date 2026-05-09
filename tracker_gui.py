from __future__ import annotations

import os
import shutil
import subprocess
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional, Tuple

import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

try:
    import onnxruntime as ort
    _HAS_ORT = True
except ImportError:
    _HAS_ORT = False


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def as_tracker(self) -> tuple[int, int, int, int]:
        return int(round(self.x)), int(round(self.y)), int(round(self.w)), int(round(self.h))


@dataclass
class TrackSpec:
    name: str
    replacement: str
    start: int
    end: int
    box: Box
    init_frame: int = 0  # frame index where ROI was drawn


def compute_track_positions(
    cap: cv2.VideoCapture, spec: TrackSpec,
    progress: Optional[Callable] = None,
) -> dict[int, tuple[float, float]]:
    """Find the box position on every frame using **template matching**.

    1. Extracts a context template (box + surrounding card ~50 px) from
       the init frame.
    2. On each frame in [start..end] searches for this template with
       cv2.matchTemplate  →  absolute position, zero drift.
    3. Frames where the card is partially / fully off-screen get an
       extrapolated position so the row-mask can clip the replacement
       and show only the visible portion of the number."""
    start, end, init_idx = spec.start, spec.end, spec.init_frame

    # ---- build template from init frame ----
    cap.set(cv2.CAP_PROP_POS_FRAMES, init_idx)
    ok, init_frame = cap.read()
    if not ok:
        return {}

    fh, fw = init_frame.shape[:2]
    pad_y, pad_x = 50, 30
    ty0 = max(0, int(spec.box.y) - pad_y)
    ty1 = min(fh, int(spec.box.y + spec.box.h) + pad_y)
    tx0 = max(0, int(spec.box.x) - pad_x)
    tx1 = min(fw, int(spec.box.x + spec.box.w) + pad_x)

    template = cv2.cvtColor(init_frame[ty0:ty1, tx0:tx1], cv2.COLOR_BGR2GRAY)
    t_h, t_w = template.shape[:2]
    rel_x = int(spec.box.x) - tx0       # box offset inside template
    rel_y = int(spec.box.y) - ty0

    # horizontal search band (scroll is mostly vertical)
    search_pad = 60
    sx0 = max(0, tx0 - search_pad)
    sx1 = min(fw, tx1 + search_pad)

    MARGIN = 30   # tight search window ± px around velocity prediction

    positions: dict[int, tuple[float, float]] = {}
    confidences: dict[int, float] = {}
    positions[init_idx] = (round(spec.box.x), round(spec.box.y))
    confidences[init_idx] = 1.0

    def _match(gray: np.ndarray, pred_ty: int) -> Optional[tuple[int, int, int, float]]:
        """Match template within ±MARGIN of predicted position *pred_ty*."""
        sy0 = max(0, pred_ty - MARGIN)
        sy1 = min(fh, pred_ty + t_h + MARGIN)
        roi = gray[sy0:sy1, sx0:sx1]
        if roi.shape[0] < t_h or roi.shape[1] < t_w:
            return None
        res = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv < 0.3:
            return None
        abs_y = ml[1] + sy0
        return round(ml[0] + sx0 + rel_x), round(abs_y + rel_y), abs_y, mv

    def _track_direction(frame_range, read_sequential: bool) -> None:
        """Track in one direction using velocity-predicted search."""
        prev_ty = ty0
        vel_y = 0.0  # estimated scroll speed (px/frame)
        for fi in frame_range:
            if not read_sequential:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok_r, frame = cap.read()
            if not ok_r:
                break
            # Predict where the template top should be
            pred_ty = int(round(prev_ty + vel_y))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            r = _match(gray, pred_ty)
            if r:
                positions[fi] = (r[0], r[1])
                confidences[fi] = r[3]
                new_vel = r[2] - prev_ty
                vel_y = vel_y * 0.7 + new_vel * 0.3  # smooth velocity
                prev_ty = r[2]
            else:
                # No match → card likely off-screen, keep predicting
                prev_ty = pred_ty
            if progress and abs(fi - init_idx) % 10 == 0:
                progress(abs(fi - start), end - start + 1, "analyzing")

    # ---- forward: init_idx+1 → end ----
    if init_idx < end:
        cap.set(cv2.CAP_PROP_POS_FRAMES, init_idx + 1)
        _track_direction(range(init_idx + 1, end + 1), read_sequential=True)

    # ---- backward: init_idx-1 → start ----
    _track_direction(range(init_idx - 1, start - 1, -1), read_sequential=False)

    # No extrapolation — only render frames with confident matches
    return positions


def _extrapolate_positions(
    positions: dict[int, tuple[float, float]],
    confidences: dict[int, float],
    start: int, end: int,
) -> None:
    """Fill gaps by linear extrapolation from the nearest confident matches.
    This gives approximate positions for frames where the card is partially
    off-screen, so the row-mask can clip the replacement correctly."""
    good = sorted(k for k, v in confidences.items() if v > 0.5)
    if not good:
        good = sorted(positions.keys())
    if not good:
        return

    if len(good) >= 2:
        vxs: list[float] = []
        vys: list[float] = []
        for i in range(1, len(good)):
            dt = good[i] - good[i - 1]
            if dt > 0:
                vxs.append((positions[good[i]][0] - positions[good[i - 1]][0]) / dt)
                vys.append((positions[good[i]][1] - positions[good[i - 1]][1]) / dt)
        avg_vx = float(np.median(vxs)) if vxs else 0.0
        avg_vy = float(np.median(vys)) if vys else 0.0
    else:
        avg_vx, avg_vy = 0.0, 0.0

    for fi in range(start, end + 1):
        if fi in positions:
            continue
        nearest = min(good, key=lambda g: abs(g - fi))
        dt = fi - nearest
        positions[fi] = (
            round(positions[nearest][0] + avg_vx * dt),
            round(positions[nearest][1] + avg_vy * dt),
        )


# ── Neon palette ──────────────────────────────────────────────────────
_C = dict(
    bg='#0d0d1a', panel='#1a1a2e', panel2='#16162a',
    cyan='#00e5ff', green='#00ff9f', purple='#b347ff',
    pink='#ff2d75', text='#e0e0e0', dim='#555570',
)


# ── LaMa AI inpainting ───────────────────────────────────────────────
_LAMA_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
_LAMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_LAMA_PATH = os.path.join(_LAMA_DIR, "lama_fp32.onnx")
_lama_session: Optional[object] = None


def ensure_lama(status_cb: Optional[Callable[[str], None]] = None) -> bool:
    """Download LaMa ONNX model if missing.  Returns True when ready."""
    if os.path.isfile(_LAMA_PATH) and os.path.getsize(_LAMA_PATH) > 50_000_000:
        return True
    if not _HAS_ORT:
        return False
    # Remove corrupt file
    if os.path.isfile(_LAMA_PATH):
        os.remove(_LAMA_PATH)
    os.makedirs(_LAMA_DIR, exist_ok=True)
    if status_cb:
        status_cb("Downloading LaMa model (~200 MB)...")
    try:
        req = urllib.request.Request(_LAMA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            with open(_LAMA_PATH, "wb") as f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if status_cb and total > 0:
                        pct = downloaded * 100 // total
                        status_cb(f"Downloading LaMa... {pct}%")
        if os.path.getsize(_LAMA_PATH) < 50_000_000:
            os.remove(_LAMA_PATH)
            return False
        if status_cb:
            status_cb("LaMa model ready")
        return True
    except Exception as exc:
        if status_cb:
            status_cb(f"LaMa download failed: {exc}")
        if os.path.exists(_LAMA_PATH):
            os.remove(_LAMA_PATH)
        return False


def _get_lama() -> Optional[object]:
    global _lama_session
    if _lama_session is not None:
        return _lama_session
    if not _HAS_ORT or not os.path.isfile(_LAMA_PATH):
        return None
    try:
        _lama_session = ort.InferenceSession(
            _LAMA_PATH, providers=['CPUExecutionProvider'])
        print(f"[LaMa] Model loaded OK")
        return _lama_session
    except Exception as exc:
        print(f"[LaMa] Failed to load model: {exc}")
        return None


def lama_inpaint(frame: np.ndarray, box: Box, pad: int = 60) -> Optional[np.ndarray]:
    """Inpaint *box* region using LaMa.  Returns full frame or None."""
    session = _get_lama()
    if session is None:
        return None
    fh, fw = frame.shape[:2]
    # Crop a context region around the box
    cx0 = max(0, int(box.x) - pad)
    cy0 = max(0, int(box.y) - pad)
    cx1 = min(fw, int(box.x + box.w) + pad)
    cy1 = min(fh, int(box.y + box.h) + pad)
    crop = frame[cy0:cy1, cx0:cx1].copy()
    ch, cw = crop.shape[:2]
    # Mask in crop coords (mark text area)
    mask = np.zeros((ch, cw), dtype=np.uint8)
    bx0 = max(0, int(box.x) - cx0 - 3)
    by0 = max(0, int(box.y) - cy0 - 3)
    bx1 = min(cw, int(box.x + box.w) - cx0 + 3)
    by1 = min(ch, int(box.y + box.h) - cy0 + 3)
    mask[by0:by1, bx0:bx1] = 255
    # Prepare 512x512 inputs
    img512 = cv2.resize(crop, (512, 512)).astype(np.float32) / 255.0
    img512 = img512[:, :, ::-1].copy()  # BGR → RGB
    img512 = np.transpose(img512, (2, 0, 1))[np.newaxis]  # 1×3×512×512
    msk512 = cv2.resize(mask, (512, 512))
    msk512 = (msk512 > 127).astype(np.float32)[np.newaxis, np.newaxis]  # 1×1×512×512
    # Run model
    try:
        inp_names = [i.name for i in session.get_inputs()]
        result = session.run(None, {inp_names[0]: img512, inp_names[1]: msk512})[0]
    except Exception as exc:
        print(f"[LaMa] Inference error: {exc}")
        return None
    result = np.squeeze(result)  # 3×512×512
    result = np.transpose(result, (1, 2, 0))  # 512×512×3 RGB
    result = result[:, :, ::-1].copy()  # → BGR
    result = np.clip(result * 255, 0, 255).astype(np.uint8)
    result = cv2.resize(result, (cw, ch))
    # Paste back
    out = frame.copy()
    out[cy0:cy1, cx0:cx1] = result
    return out


class VisualReplacer:
    def __init__(self) -> None:
        self.font_path = find_font()

    def render_box(self, frame: np.ndarray, box: Box, text: str) -> Box:
        font = self._font(box.h)
        tmp = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        draw = ImageDraw.Draw(tmp)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        text_w = float(r - l) + 6
        return Box(box.x, box.y, max(box.w, text_w), box.h)

    def apply(self, frame: np.ndarray, box: Box, text: str, color: Optional[tuple[int,int,int]] = None) -> np.ndarray:
        render_box = self.render_box(frame, box, text)
        erased = erase_region(frame, render_box)
        rgba, px, py = self._render_text(erased, render_box, text, color)
        return alpha_blend(erased, rgba, px, py)

    def _font(self, height: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        size = max(8, int(height * 0.92))
        if self.font_path:
            return ImageFont.truetype(self.font_path, size)
        return ImageFont.load_default()

    def _render_text(self, frame: np.ndarray, box: Box, text: str, color: Optional[tuple[int,int,int]] = None) -> tuple[np.ndarray, int, int]:
        scale = 4
        if color is None:
            color = sample_text_color(frame, box)
        font = ImageFont.truetype(self.font_path, max(8, int(box.h * 0.92 * scale))) if self.font_path else ImageFont.load_default()
        w = max(8, int(box.w * scale) + 24)
        h = max(8, int(box.h * scale) + 24)
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.text((8, 4), text, font=font, fill=(color[2], color[1], color[0], 255))
        small = img.resize((max(1, w // scale), max(1, h // scale)), Image.LANCZOS)
        return np.array(small, dtype=np.uint8), int(round(box.x - 2)), int(round(box.y - 2))


def find_font() -> str:
    paths = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/Roboto-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in paths:
        if os.path.isfile(path):
            return path
    return ""


def sample_text_color(frame: np.ndarray, box: Box) -> tuple[int, int, int]:
    h, w = frame.shape[:2]
    x0 = max(0, int(box.x))
    y0 = max(0, int(box.y))
    x1 = min(w, int(box.x + box.w))
    y1 = min(h, int(box.y + box.h))
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return 30, 30, 30
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Use Otsu to separate text from background reliably
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n_dark = int(np.sum(thresh == 0))
    n_light = int(np.sum(thresh == 255))
    if n_dark == 0 and n_light == 0:
        return 30, 30, 30
    # Text is the minority group (dark text on light bg or vice-versa)
    if n_dark <= n_light:
        mask = thresh == 0
    else:
        mask = thresh == 255
    pixels = roi[mask]
    if pixels.size == 0:
        return 30, 30, 30
    color = np.median(pixels.astype(float), axis=0)
    return int(color[0]), int(color[1]), int(color[2])


def erase_region(frame: np.ndarray, box: Box) -> np.ndarray:
    # Try LaMa AI inpainting first
    ai_result = lama_inpaint(frame, box)
    if ai_result is not None:
        return ai_result
    # Fallback: classical methods
    out = frame.copy()
    h, w = frame.shape[:2]
    pad = 3
    x0 = max(0, int(box.x) - pad)
    y0 = max(0, int(box.y) - pad)
    x1 = min(w, int(box.x + box.w) + pad)
    y1 = min(h, int(box.y + box.h) + pad)
    if x1 <= x0 or y1 <= y0:
        return out
    ring = sample_ring(frame, x0, y0, x1, y1, 8)
    if ring.size:
        std = np.std(ring.astype(float), axis=0)
        color = np.median(ring.astype(float), axis=0).astype(np.uint8)
        if np.all(std < 25):
            out[y0:y1, x0:x1] = color
            feather = 5
            mask = np.zeros((h, w), dtype=np.float32)
            mask[y0:y1, x0:x1] = 1.0
            mask = cv2.GaussianBlur(mask, (feather * 2 + 1, feather * 2 + 1), feather)
            mask3 = mask[:, :, np.newaxis]
            blended = (out.astype(np.float32) * mask3 + frame.astype(np.float32) * (1 - mask3))
            return blended.astype(np.uint8)
    # AI-quality inpainting: dilated mask + Navier-Stokes
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(mask, kernel, iterations=1)
    return cv2.inpaint(out, mask, 7, cv2.INPAINT_NS)


def sample_ring(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, pad: int) -> np.ndarray:
    h, w = frame.shape[:2]
    ox0 = max(0, x0 - pad)
    oy0 = max(0, y0 - pad)
    ox1 = min(w, x1 + pad)
    oy1 = min(h, y1 + pad)
    area = frame[oy0:oy1, ox0:ox1]
    mask = np.ones(area.shape[:2], dtype=bool)
    ix0 = max(0, x0 - ox0)
    iy0 = max(0, y0 - oy0)
    ix1 = min(area.shape[1], x1 - ox0)
    iy1 = min(area.shape[0], y1 - oy0)
    mask[iy0:iy1, ix0:ix1] = False
    return area[mask]


def compute_row_mask(
    frame: np.ndarray, box: Box, bg_color: tuple[int, int, int],
    tolerance: float = 30.0, pad: int = 5,
) -> tuple[np.ndarray, int, int, int, int]:
    """Per-row visibility mask.  For each row of the (padded) render region,
    checks the LEFT and RIGHT margin pixels against the expected card
    background colour.  Rows that don't match are marked False — meaning
    the card has scrolled away there and we should NOT render.

    Returns (mask[bool], y0, y1, x0, x1) in frame coordinates."""
    fh, fw = frame.shape[:2]
    y0 = max(0, int(box.y) - pad)
    y1 = min(fh, int(box.y + box.h) + pad)
    x0 = max(0, int(box.x) - pad)
    x1 = min(fw, int(box.x + box.w) + pad)
    if y1 <= y0 or x1 <= x0:
        return np.zeros(0, dtype=bool), y0, y1, x0, x1

    margin = 20
    left_start = max(0, x0 - margin)
    right_end = min(fw, x1 + margin)
    bg = np.array(bg_color, dtype=np.float64)
    n_rows = y1 - y0
    mask = np.ones(n_rows, dtype=bool)

    for i, ry in enumerate(range(y0, y1)):
        samples: list[np.ndarray] = []
        if left_start < x0:
            samples.append(frame[ry, left_start:x0])
        if x1 < right_end:
            samples.append(frame[ry, x1:right_end])
        if not samples:
            mask[i] = False
            continue
        margin_px = np.vstack(samples) if len(samples) > 1 else samples[0]
        if margin_px.size == 0:
            mask[i] = False
            continue
        mean_c = np.mean(margin_px.astype(np.float64), axis=0)
        if np.linalg.norm(mean_c - bg) >= tolerance:
            mask[i] = False

    return mask, y0, y1, x0, x1


def alpha_blend(frame: np.ndarray, rgba: np.ndarray, x: int, y: int) -> np.ndarray:
    out = frame.copy()
    h, w = frame.shape[:2]
    rh, rw = rgba.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + rw)
    y1 = min(h, y + rh)
    if x1 <= x0 or y1 <= y0:
        return out
    rx0 = x0 - x
    ry0 = y0 - y
    rx1 = rx0 + (x1 - x0)
    ry1 = ry0 + (y1 - y0)
    alpha = rgba[ry0:ry1, rx0:rx1, 3:4].astype(np.float32) / 255.0
    rgb = rgba[ry0:ry1, rx0:rx1, :3].astype(np.float32)
    bgr = rgb[:, :, ::-1]
    region = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = (region * (1 - alpha) + bgr * alpha).astype(np.uint8)
    return out


def render_video(input_path: str, output_path: str, tracks: list[TrackSpec], progress: Callable[[int, int, str], None]) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open input video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ---- Pass 1: analyse motion & sample colours / backgrounds ----
    all_positions: list[dict[int, tuple[float, float]]] = []
    text_colors: list[tuple[int, int, int]] = []
    bg_colors: list[tuple[int, int, int]] = []
    for i, spec in enumerate(tracks):
        positions = compute_track_positions(cap, spec, progress)
        all_positions.append(positions)
        # sample text colour and card background from the init frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, spec.init_frame)
        ok, init_frame = cap.read()
        if ok:
            text_colors.append(sample_text_color(init_frame, spec.box))
            bx0 = max(0, int(spec.box.x))
            by0 = max(0, int(spec.box.y))
            bx1 = min(w, int(spec.box.x + spec.box.w))
            by1 = min(h, int(spec.box.y + spec.box.h))
            ring = sample_ring(init_frame, bx0, by0, bx1, by1, 15)
            if ring.size:
                bg_c = tuple(int(v) for v in np.median(ring.astype(float), axis=0))
                bg_colors.append(bg_c)
            else:
                bg_colors.append((245, 245, 245))
        else:
            text_colors.append((30, 30, 30))
            bg_colors.append((245, 245, 245))
        progress(i + 1, len(tracks), "analyzing")

    # ---- Pass 2: render using pre-computed positions + clip mask ----
    tmp = str(Path(output_path).with_suffix(".noaudio.mp4"))
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    replacer = VisualReplacer()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = frame
        for i, spec in enumerate(tracks):
            if frame_idx in all_positions[i]:
                x, y = all_positions[i][frame_idx]
                box = Box(x, y, spec.box.w, spec.box.h)
                render_box = replacer.render_box(result, box, spec.replacement)
                # Compute visibility mask BEFORE erasing (on original pixels)
                row_mask, my0, my1, mx0, mx1 = compute_row_mask(
                    result, render_box, bg_colors[i],
                )
                # Normal erase + render
                rendered = replacer.apply(result, box, spec.replacement, text_colors[i])
                # Restore original pixels for rows NOT on the card
                for ri, ry in enumerate(range(my0, my1)):
                    if ri < len(row_mask) and not row_mask[ri]:
                        rendered[ry, mx0:mx1] = result[ry, mx0:mx1]
                result = rendered
        writer.write(result)
        if frame_idx % 5 == 0:
            progress(frame_idx, total, "render")
        frame_idx += 1
    cap.release()
    writer.release()
    mux_audio(tmp, input_path, output_path)
    if os.path.exists(tmp):
        os.remove(tmp)
    progress(total, total, "done")


def mux_audio(video_path: str, original_path: str, output_path: str) -> None:
    if not shutil.which("ffmpeg"):
        shutil.copy2(video_path, output_path)
        return
    cmd = ["ffmpeg", "-y", "-i", video_path, "-i", original_path, "-c", "copy", "-map", "0:v", "-map", "1:a?", output_path]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError:
        shutil.copy2(video_path, output_path)


class TrackerGUI:
    # ── Init ──────────────────────────────────────────────────────────
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Neon Tracker")
        self.root.geometry("1300x880")
        self.root.configure(bg=_C['bg'])
        self._setup_theme()

        self.video_path = ""
        self.output_path = ""
        self.cap: Optional[cv2.VideoCapture] = None
        self.total = 0
        self.fps = 30.0
        self.frame_w = 0
        self.frame_h = 0
        self.current_idx = 0
        self.current_frame: Optional[np.ndarray] = None
        self.photo = None
        self.scale = 1.0
        self.off_x = 0
        self.off_y = 0
        self.tracks: list[TrackSpec] = []
        self.active_track = 0
        self.drawing = False
        self.draw_start: Optional[tuple[int, int]] = None
        self.draw_rect = None
        self.pending_draw = False
        self.is_playing = False
        self._play_after_id: Optional[str] = None
        self.preview_cap: Optional[cv2.VideoCapture] = None
        self.previewing = False
        self.start_var = tk.IntVar(value=0)
        self.end_var = tk.IntVar(value=0)
        self.text_var = tk.StringVar(value="492194")
        self.track_count_var = tk.IntVar(value=1)
        self.status_var = tk.StringVar(value="Open video to start")
        self.id_source_var = tk.StringVar(value="vexboost")
        self._build_ui()

    # ── Theme ─────────────────────────────────────────────────────────
    def _setup_theme(self) -> None:
        s = ttk.Style()
        s.theme_use('clam')
        s.configure('.', background=_C['bg'], foreground=_C['text'], borderwidth=0,
                     font=('Segoe UI', 9))
        s.configure('TFrame', background=_C['bg'])
        s.configure('TLabel', background=_C['bg'], foreground=_C['dim'])
        s.configure('Title.TLabel', foreground=_C['cyan'], font=('Segoe UI', 11, 'bold'))
        s.configure('Status.TLabel', foreground=_C['green'], font=('Segoe UI', 10))
        s.configure('TButton', background=_C['panel'], foreground=_C['cyan'],
                     font=('Segoe UI', 9, 'bold'), padding=5)
        s.map('TButton', background=[('active', '#2a2a50')],
              foreground=[('active', _C['green'])])
        s.configure('Accent.TButton', background='#003340', foreground=_C['green'],
                     font=('Segoe UI', 10, 'bold'), padding=6)
        s.map('Accent.TButton', background=[('active', '#004d60')])
        s.configure('Pink.TButton', background='#3d0020', foreground=_C['pink'],
                     font=('Segoe UI', 9, 'bold'), padding=5)
        s.map('Pink.TButton', background=[('active', '#5a0030')])
        s.configure('TEntry', fieldbackground=_C['panel'], foreground=_C['text'],
                     insertcolor=_C['cyan'], padding=4)
        s.configure('TSpinbox', fieldbackground=_C['panel'], foreground=_C['text'],
                     arrowcolor=_C['cyan'], padding=3)
        s.configure('TScale', background=_C['bg'], troughcolor=_C['panel'])
        s.configure('Green.Horizontal.TProgressbar', background=_C['green'],
                     troughcolor=_C['panel'])

    # ── Build UI ──────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        # ---- top bar ----
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=10, pady=8)
        ttk.Button(top, text="Open Video", command=self.open_video).pack(side="left", padx=3)
        ttk.Button(top, text="Output...", command=self.choose_output).pack(side="left", padx=3)
        ttk.Button(top, text="RENDER", command=self.render,
                   style='Accent.TButton').pack(side="left", padx=10)
        ttk.Button(top, text="Preview", command=self.start_preview).pack(side="left", padx=3)
        self.play_btn = ttk.Button(top, text="Play", command=self.toggle_play)
        self.play_btn.pack(side="left", padx=3)
        ttk.Label(top, textvariable=self.status_var, style='Status.TLabel').pack(side="right", padx=10)

        # ---- body ----
        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=10, pady=4)

        self.canvas = tk.Canvas(body, bg='#08081a', highlightthickness=1,
                                highlightbackground=_C['panel'], width=920, height=640)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

        # ---- side panel ----
        side = ttk.Frame(body, width=310)
        side.pack(side="right", fill="y", padx=(10, 0))
        side.pack_propagate(False)

        # Track count + navigation
        ttk.Label(side, text="TRACKS", style='Title.TLabel').pack(anchor="w")
        nav = ttk.Frame(side)
        nav.pack(fill="x", pady=4)
        ttk.Label(nav, text="Count:").pack(side="left")
        self.count_spin = ttk.Spinbox(nav, from_=1, to=20, width=4,
                                       textvariable=self.track_count_var)
        self.count_spin.pack(side="left", padx=4)
        ttk.Button(nav, text="Create", command=self._create_track_slots).pack(side="left", padx=4)

        nav2 = ttk.Frame(side)
        nav2.pack(fill="x", pady=4)
        ttk.Button(nav2, text="<< Prev", command=self.prev_track, width=8).pack(side="left")
        self.track_nav_label = ttk.Label(nav2, text="0 / 0", style='Title.TLabel')
        self.track_nav_label.pack(side="left", expand=True)
        ttk.Button(nav2, text="Next >>", command=self.next_track, width=8).pack(side="right")

        sep = tk.Frame(side, height=2, bg=_C['panel'])
        sep.pack(fill="x", pady=6)

        ttk.Label(side, text="Replacement text").pack(anchor="w")
        ttk.Entry(side, textvariable=self.text_var).pack(fill="x", pady=3)
        row = ttk.Frame(side)
        row.pack(fill="x", pady=5)
        ttk.Button(row, text="Set Start", command=self.set_start).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(row, text="Set End", command=self.set_end).pack(side="left", expand=True, fill="x", padx=2)
        row2 = ttk.Frame(side)
        row2.pack(fill="x")
        ttk.Label(row2, text="Start").pack(side="left")
        ttk.Entry(row2, textvariable=self.start_var, width=8).pack(side="left", padx=3)
        ttk.Label(row2, text="End").pack(side="left")
        ttk.Entry(row2, textvariable=self.end_var, width=8).pack(side="left", padx=3)

        btn_row = ttk.Frame(side)
        btn_row.pack(fill="x", pady=6)
        ttk.Button(btn_row, text="Draw ROI", command=self.begin_draw_track,
                   style='Accent.TButton').pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(btn_row, text="Delete", command=self.delete_track,
                   style='Pink.TButton').pack(side="left", padx=2)

        self.track_list = tk.Listbox(
            side, height=12, bg=_C['panel'], fg=_C['cyan'],
            selectbackground=_C['green'], selectforeground=_C['bg'],
            font=('Consolas', 9), borderwidth=0,
            highlightthickness=1, highlightcolor=_C['cyan'],
        )
        self.track_list.pack(fill="both", expand=True, pady=(6, 0))
        self.track_list.bind('<<ListboxSelect>>', self._on_track_select)

        # ---- bottom bar ----
        bottom = ttk.Frame(self.root)
        bottom.pack(fill="x", padx=10, pady=6)
        for txt, delta in [("-10", -10), ("-1", -1), ("+1", 1), ("+10", 10)]:
            ttk.Button(bottom, text=txt, command=lambda d=delta: self.step(d), width=4).pack(side="left", padx=1)
        self.slider = ttk.Scale(bottom, from_=0, to=0, command=self.on_slider)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.frame_label = ttk.Label(bottom, text="0 / 0")
        self.frame_label.pack(side="right")
        self.progress = ttk.Progressbar(self.root, mode="determinate",
                                         style='Green.Horizontal.TProgressbar')
        self.progress.pack(fill="x", padx=10, pady=(0, 8))

    # ── Track slot management ─────────────────────────────────────────
    def _create_track_slots(self) -> None:
        count = self.track_count_var.get()
        if count < 1:
            return
        self.tracks.clear()
        self.track_list.delete(0, "end")
        for i in range(count):
            name = f"Track {i + 1}"
            spec = TrackSpec(name, "", 0, max(0, self.total - 1),
                             Box(0, 0, 0, 0), init_frame=0)
            self.tracks.append(spec)
            self.track_list.insert("end", f"{name}: (empty)")
        self.active_track = 0
        self._update_nav_label()
        self._load_active_track()

    def prev_track(self) -> None:
        if not self.tracks:
            return
        self.active_track = (self.active_track - 1) % len(self.tracks)
        self._update_nav_label()
        self._load_active_track()

    def next_track(self) -> None:
        if not self.tracks:
            return
        self.active_track = (self.active_track + 1) % len(self.tracks)
        self._update_nav_label()
        self._load_active_track()

    def _on_track_select(self, event) -> None:
        sel = list(self.track_list.curselection())
        if sel:
            self.active_track = sel[0]
            self._update_nav_label()
            self._load_active_track()

    def _update_nav_label(self) -> None:
        n = len(self.tracks)
        self.track_nav_label.configure(
            text=f"{self.active_track + 1} / {n}" if n else "0 / 0")
        if n:
            self.track_list.selection_clear(0, "end")
            self.track_list.selection_set(self.active_track)
            self.track_list.see(self.active_track)

    def _load_active_track(self) -> None:
        if not self.tracks:
            return
        spec = self.tracks[self.active_track]
        self.text_var.set(spec.replacement)
        self.start_var.set(spec.start)
        self.end_var.set(spec.end)

    def _save_active_track(self) -> None:
        if not self.tracks:
            return
        spec = self.tracks[self.active_track]
        spec.replacement = self.text_var.get().strip()
        spec.start = int(self.start_var.get())
        spec.end = int(self.end_var.get())
        i = self.active_track
        bx = spec.box
        if bx.w > 0:
            label = f"Track {i+1}: {spec.start}-{spec.end} -> {spec.replacement}"
        else:
            label = f"Track {i+1}: (empty)"
        self.track_list.delete(i)
        self.track_list.insert(i, label)
        self.track_list.selection_set(i)

    # ── Video I/O ─────────────────────────────────────────────────────
    def open_video(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.mov *.mkv *.avi"), ("All", "*.*")])
        if not path:
            return
        self._stop_play()
        if self.preview_cap:
            self.preview_cap.release()
            self.preview_cap = None
        self.previewing = False
        if self.cap:
            self.cap.release()
        self.video_path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open video")
            return
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.current_idx = 0
        self.end_var.set(max(0, self.total - 1))
        self.slider.configure(to=max(0, self.total - 1))
        p = Path(path)
        self.output_path = str(p.with_name(p.stem + "_tracked.mp4"))
        self.load_frame(0)
        self.status_var.set(f"Loaded: {Path(path).name}")

    def choose_output(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".mp4",
                                             filetypes=[("MP4", "*.mp4")])
        if path:
            self.output_path = path

    # ── Frame display ─────────────────────────────────────────────────
    def load_frame(self, idx: int) -> None:
        src = self.preview_cap if self.previewing and self.preview_cap else self.cap
        if not src:
            return
        total = int(src.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = max(0, min(idx, max(0, total - 1)))
        src.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = src.read()
        if not ok:
            return
        self.current_idx = idx
        self.current_frame = frame
        self._slider_updating = True
        self.slider.set(idx)
        self._slider_updating = False
        self.frame_label.configure(text=f"{idx} / {max(0, total - 1)}")
        self.show_frame()

    def show_frame(self) -> None:
        if self.current_frame is None:
            return
        frame = self.current_frame.copy()
        if not self.previewing:
            for i, t in enumerate(self.tracks):
                if t.box.w < 1:
                    continue
                if t.start <= self.current_idx <= t.end:
                    x, y, w, h = t.box.as_tracker()
                    color = (0, 255, 159) if i == self.active_track else (0, 200, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, str(i + 1), (x, max(0, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        self._display(frame)

    def _display(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        self.scale = min(cw / self.frame_w, ch / self.frame_h) if self.frame_w and self.frame_h else 1.0
        dw = int(self.frame_w * self.scale)
        dh = int(self.frame_h * self.scale)
        self.off_x = (cw - dw) // 2
        self.off_y = (ch - dh) // 2
        img = Image.fromarray(rgb).resize((dw, dh), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(self.off_x, self.off_y, anchor="nw", image=self.photo)
        if self.pending_draw:
            self.canvas.create_text(20, 20, anchor="nw", fill=_C['green'],
                                    font=("Segoe UI", 11, "bold"),
                                    text="Draw rectangle around the value")
        if self.previewing:
            self.canvas.create_text(20, 20, anchor="nw", fill=_C['cyan'],
                                    font=("Segoe UI", 11, "bold"), text="PREVIEW")

    # ── Slider / step ─────────────────────────────────────────────────
    def on_slider(self, value: str) -> None:
        if (self.cap or self.preview_cap) and not getattr(self, '_slider_updating', False):
            self.load_frame(int(float(value)))

    def step(self, delta: int) -> None:
        self.load_frame(self.current_idx + delta)

    def set_start(self) -> None:
        self.start_var.set(self.current_idx)
        if self.end_var.get() < self.current_idx:
            self.end_var.set(self.current_idx)
        self._save_active_track()

    def set_end(self) -> None:
        self.end_var.set(self.current_idx)
        self._save_active_track()

    # ── Draw ROI ──────────────────────────────────────────────────────
    def begin_draw_track(self) -> None:
        if self.current_frame is None:
            messagebox.showwarning("No video", "Open video first")
            return
        txt = self.text_var.get().strip()
        if not txt:
            messagebox.showwarning("No text", "Enter replacement text")
            return
        self._save_active_track()
        start = int(self.start_var.get())
        if self.current_idx != start:
            self.load_frame(start)
            self.status_var.set(f"Jumped to frame {start} — draw rectangle")
        else:
            self.status_var.set("Draw rectangle over the value")
        self.pending_draw = True
        self.show_frame()

    def canvas_to_frame(self, x: int, y: int) -> tuple[int, int]:
        fx = int((x - self.off_x) / self.scale)
        fy = int((y - self.off_y) / self.scale)
        return max(0, min(self.frame_w - 1, fx)), max(0, min(self.frame_h - 1, fy))

    def on_mouse_down(self, event) -> None:
        if not self.pending_draw:
            return
        self.drawing = True
        self.draw_start = (event.x, event.y)
        if self.draw_rect:
            self.canvas.delete(self.draw_rect)
        self.draw_rect = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline=_C['green'], width=2)

    def on_mouse_move(self, event) -> None:
        if self.drawing and self.draw_rect and self.draw_start:
            self.canvas.coords(self.draw_rect, self.draw_start[0], self.draw_start[1],
                               event.x, event.y)

    def on_mouse_up(self, event) -> None:
        if not self.drawing or not self.draw_start:
            return
        self.drawing = False
        x0, y0 = self.canvas_to_frame(*self.draw_start)
        x1, y1 = self.canvas_to_frame(event.x, event.y)
        x, y = min(x0, x1), min(y0, y1)
        w, h = abs(x1 - x0), abs(y1 - y0)
        if w < 4 or h < 4:
            messagebox.showwarning("Too small", "Draw a bigger rectangle")
            return
        start = int(self.start_var.get())
        end = int(self.end_var.get())
        if end < start:
            start, end = end, start
        # If we have an active empty slot, fill it; otherwise append
        if self.tracks and self.tracks[self.active_track].box.w < 1:
            spec = self.tracks[self.active_track]
            spec.replacement = self.text_var.get().strip()
            spec.start = start
            spec.end = end
            spec.box = Box(float(x), float(y), float(w), float(h))
            spec.init_frame = self.current_idx
        else:
            name = f"Track {len(self.tracks) + 1}"
            spec = TrackSpec(name, self.text_var.get().strip(), start, end,
                             Box(float(x), float(y), float(w), float(h)),
                             init_frame=self.current_idx)
            self.tracks.append(spec)
            self.active_track = len(self.tracks) - 1
        self._save_active_track()
        self._update_nav_label()
        self.pending_draw = False
        self.status_var.set(f"ROI set for Track {self.active_track + 1}")
        self.show_frame()

    def delete_track(self) -> None:
        if not self.tracks:
            return
        idx = self.active_track
        self.track_list.delete(idx)
        del self.tracks[idx]
        if self.tracks:
            self.active_track = min(idx, len(self.tracks) - 1)
        else:
            self.active_track = 0
        self._update_nav_label()
        if self.tracks:
            self._load_active_track()
        self.show_frame()

    # ── Render ────────────────────────────────────────────────────────
    def render(self) -> None:
        valid = [t for t in self.tracks if t.box.w > 0 and t.replacement]
        if not self.video_path:
            messagebox.showwarning("No video", "Open video first")
            return
        if not valid:
            messagebox.showwarning("No tracks", "Add at least one track with ROI")
            return
        if not self.output_path:
            self.choose_output()
            if not self.output_path:
                return
        self._stop_play()
        self.progress.configure(maximum=max(1, self.total), value=0)
        self.status_var.set("Rendering...")
        threading.Thread(target=self._render_thread, daemon=True,
                         args=(False,)).start()

    def start_preview(self) -> None:
        valid = [t for t in self.tracks if t.box.w > 0 and t.replacement]
        if not self.video_path:
            messagebox.showwarning("No video", "Open video first")
            return
        if not valid:
            messagebox.showwarning("No tracks", "Add at least one track with ROI")
            return
        if not self.output_path:
            self.choose_output()
            if not self.output_path:
                return
        self._stop_play()
        self.progress.configure(maximum=max(1, self.total), value=0)
        self.status_var.set("Rendering preview...")
        threading.Thread(target=self._render_thread, daemon=True,
                         args=(True,)).start()

    def _render_thread(self, auto_play: bool) -> None:
        try:
            # Auto-download LaMa AI model on first render
            def _lama_status(msg: str) -> None:
                self.root.after(0, lambda: self.status_var.set(msg))
            ensure_lama(status_cb=_lama_status)
            valid = [t for t in self.tracks if t.box.w > 0 and t.replacement]
            render_video(self.video_path, self.output_path, valid, self.on_progress)
            if auto_play:
                self.root.after(0, lambda: self._on_preview_done(self.output_path))
            else:
                self.root.after(0, lambda: messagebox.showinfo("Done",
                                f"Saved:\n{self.output_path}"))
        except Exception as exc:
            error_text = str(exc)
            self.root.after(0, lambda: messagebox.showerror("Render error", error_text))

    def _on_preview_done(self, path: str) -> None:
        if self.preview_cap:
            self.preview_cap.release()
        self.preview_cap = cv2.VideoCapture(path)
        if not self.preview_cap.isOpened():
            self.preview_cap = None
            messagebox.showerror("Error", "Cannot open rendered video")
            return
        total = int(self.preview_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.slider.configure(to=max(0, total - 1))
        self.previewing = True
        self.load_frame(0)
        self.status_var.set(f"Preview ready — press Play")
        self.toggle_play()

    # ── Playback ──────────────────────────────────────────────────────
    def toggle_play(self) -> None:
        if not (self.cap or self.preview_cap):
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_btn.configure(text="Pause")
            self._play_next()
        else:
            self.play_btn.configure(text="Play")
            if self._play_after_id:
                self.root.after_cancel(self._play_after_id)
                self._play_after_id = None

    def _stop_play(self) -> None:
        self.is_playing = False
        self.play_btn.configure(text="Play")
        if self._play_after_id:
            self.root.after_cancel(self._play_after_id)
            self._play_after_id = None
        if self.previewing:
            if self.preview_cap:
                self.preview_cap.release()
                self.preview_cap = None
            self.previewing = False
            if self.cap:
                self.slider.configure(to=max(0, self.total - 1))
                self.load_frame(0)

    def _play_next(self) -> None:
        if not self.is_playing:
            return
        src = self.preview_cap if self.previewing and self.preview_cap else self.cap
        if not src:
            return
        total = int(src.get(cv2.CAP_PROP_FRAME_COUNT))
        nxt = self.current_idx + 1
        if nxt >= total:
            self.is_playing = False
            self.play_btn.configure(text="Play")
            return
        self.load_frame(nxt)
        delay = max(1, int(1000 / self.fps))
        self._play_after_id = self.root.after(delay, self._play_next)

    # ── Progress callback ─────────────────────────────────────────────
    def on_progress(self, frame: int, total: int, status: str) -> None:
        def update() -> None:
            self.progress.configure(maximum=max(1, total), value=frame)
            if status == "done":
                self.status_var.set("Done")
            else:
                self.status_var.set(f"{status.title()} {frame}/{total}")
        self.root.after(0, update)

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    TrackerGUI().run()
