"""
DefenseVisionAI — Premium Bounding Box Renderer
================================================
Custom drawing module for high-quality, threat-categorized
bounding boxes with rounded corners, confidence bars,
and summary overlays.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# COLOR PALETTE — Threat-categorized, vibrant, high-contrast
# Format: (R, G, B)
# ============================================================

CLASS_COLORS = {
    # Military vehicles — RED family (CRITICAL threat)
    'BMP':              (239, 68, 68),
    'tank':             (220, 38, 38),
    'Military truck':   (248, 113, 113),
    'Tiger':            (185, 28, 28),

    # Rocket / artillery systems — ORANGE family (CRITICAL threat)
    'Grad':             (251, 146, 60),
    'Smerch':           (249, 115, 22),

    # Aircraft — CYAN / SKY family (HIGH threat)
    'airplane':         (56, 189, 248),

    # Naval — TEAL family (HIGH threat)
    'ship':             (45, 212, 191),
    'harbor':           (20, 184, 166),

    # Infrastructure — INDIGO / BLUE family (MEDIUM threat)
    'airport':          (96, 165, 250),
    'bridge':           (129, 140, 248),
    'overpass':         (139, 92, 246),
    'dam':              (99, 102, 241),
    'chimney':          (107, 114, 128),
    'trainstation':     (110, 131, 160),
    'Expressway-Service-area': (100, 116, 139),
    'Expressway-toll-station': (113, 130, 153),

    # Sports facilities — GREEN family (LOW threat)
    'baseballfield':    (74, 222, 128),
    'basketballcourt':  (52, 211, 153),
    'golffield':        (134, 239, 172),
    'groundtrackfield': (110, 231, 183),
    'tenniscourt':      (167, 243, 208),
    'stadium':          (16, 185, 129),

    # Storage / Energy — AMBER family (MEDIUM threat)
    'storagetank':      (251, 191, 36),
    'windmill':         (253, 224, 71),

    # Vehicles — ORANGE (MEDIUM threat)
    'vehicle':          (255, 160, 40),

    # Unknown — GRAY
    'undefined':        (156, 163, 175),
}

THREAT_LEVELS = {
    'CRITICAL': ['tank', 'BMP', 'Grad', 'Smerch', 'Military truck', 'Tiger'],
    'HIGH':     ['airplane', 'ship', 'airport', 'harbor'],
    'MEDIUM':   ['bridge', 'dam', 'overpass', 'storagetank', 'vehicle',
                 'chimney', 'trainstation', 'Expressway-Service-area',
                 'Expressway-toll-station'],
    'LOW':      ['baseballfield', 'basketballcourt', 'golffield',
                 'groundtrackfield', 'tenniscourt', 'stadium', 'windmill'],
    'UNKNOWN':  ['undefined'],
}

THREAT_COLORS = {
    'CRITICAL': (239, 68, 68),
    'HIGH':     (251, 146, 60),
    'MEDIUM':   (251, 191, 36),
    'LOW':      (74, 222, 128),
    'UNKNOWN':  (156, 163, 175),
}


def get_color(class_name: str) -> tuple:
    """Get RGB color for a class, with fallback."""
    return CLASS_COLORS.get(class_name, (156, 163, 175))


def get_threat_level(class_name: str) -> str:
    """Get threat level string for a class."""
    for level, classes in THREAT_LEVELS.items():
        if class_name in classes:
            return level
    return 'UNKNOWN'


def _draw_rounded_rect(draw, xy, radius, fill=None, outline=None, width=1):
    """Draw a rounded rectangle on a PIL ImageDraw."""
    x1, y1, x2, y2 = xy
    max_radius = min((x2 - x1), (y2 - y1)) // 2
    r = min(radius, max(max_radius, 0))

    if r <= 0:
        if fill:
            draw.rectangle(xy, fill=fill)
        if outline:
            draw.rectangle(xy, outline=outline, width=width)
        return

    if fill:
        draw.rectangle([x1 + r, y1, x2 - r, y2], fill=fill)
        draw.rectangle([x1, y1 + r, x1 + r, y2 - r], fill=fill)
        draw.rectangle([x2 - r, y1 + r, x2, y2 - r], fill=fill)
        draw.pieslice([x1, y1, x1 + 2 * r, y1 + 2 * r], 180, 270, fill=fill)
        draw.pieslice([x2 - 2 * r, y1, x2, y1 + 2 * r], 270, 360, fill=fill)
        draw.pieslice([x1, y2 - 2 * r, x1 + 2 * r, y2], 90, 180, fill=fill)
        draw.pieslice([x2 - 2 * r, y2 - 2 * r, x2, y2], 0, 90, fill=fill)

    if outline:
        draw.arc([x1, y1, x1 + 2 * r, y1 + 2 * r], 180, 270, fill=outline, width=width)
        draw.arc([x2 - 2 * r, y1, x2, y1 + 2 * r], 270, 360, fill=outline, width=width)
        draw.arc([x1, y2 - 2 * r, x1 + 2 * r, y2], 90, 180, fill=outline, width=width)
        draw.arc([x2 - 2 * r, y2 - 2 * r, x2, y2], 0, 90, fill=outline, width=width)
        draw.line([x1 + r, y1, x2 - r, y1], fill=outline, width=width)
        draw.line([x1 + r, y2, x2 - r, y2], fill=outline, width=width)
        draw.line([x1, y1 + r, x1, y2 - r], fill=outline, width=width)
        draw.line([x2, y1 + r, x2, y2 - r], fill=outline, width=width)


def _load_font(size: int):
    """Try to load a clean font, fallback to default."""
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf",
                 "LiberationSans-Regular.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def draw_premium_boxes(image_cv2, detections, model_name=""):
    """
    Draw premium bounding boxes on an image.

    Parameters
    ----------
    image_cv2 : np.ndarray
        BGR image from OpenCV.
    detections : list[dict]
        Each dict: {'class_name': str, 'confidence': float,
                    'bbox': [x1, y1, x2, y2], 'model': str}
    model_name : str
        Label shown in the summary overlay.

    Returns
    -------
    np.ndarray
        Annotated BGR image.
    """
    if image_cv2 is None or len(image_cv2.shape) < 3:
        return image_cv2

    h, w = image_cv2.shape[:2]
    scale = min(w, h) / 800  # adaptive sizing
    scale = max(scale, 0.5)

    # Convert BGR → RGBA PIL
    rgb = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb).convert('RGBA')
    overlay = Image.new('RGBA', base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(13, int(16 * scale))
    small_size = max(11, int(13 * scale))
    font = _load_font(font_size)
    small_font = _load_font(small_size)

    line_w = max(2, int(3 * scale))
    corner_r = max(4, int(8 * scale))

    # ── Draw each detection ──────────────────────────────────
    for det in detections:
        cls = det['class_name']
        conf = det['confidence']
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        color = get_color(cls)

        # Outer box — rounded, colored
        _draw_rounded_rect(draw, (x1, y1, x2, y2), corner_r,
                           outline=color + (240,), width=line_w)
        # Inner glow
        _draw_rounded_rect(draw, (x1 + 1, y1 + 1, x2 - 1, y2 - 1),
                           corner_r, outline=color + (60,), width=1)

        # ── Label header ─────────────────────────────────────
        label = f" {cls}  {conf:.0%} "
        bb = draw.textbbox((0, 0), label, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]

        hdr_h = th + int(10 * scale)
        hdr_x2 = min(x1 + tw + int(16 * scale), w)
        hdr_y1 = max(0, y1 - hdr_h - 1)

        _draw_rounded_rect(draw,
                           (x1, hdr_y1, hdr_x2, y1),
                           corner_r,
                           fill=color + (210,))

        draw.text((x1 + int(6 * scale), hdr_y1 + int(3 * scale)),
                  label, fill=(255, 255, 255, 255), font=font)

        # ── Confidence bar (left edge) ───────────────────────
        bar_w = max(3, int(4 * scale))
        box_h = y2 - y1
        if box_h > 10:
            bar_h = int(box_h * conf)
            bar_x1 = x1 - bar_w - int(4 * scale)
            bar_x2 = x1 - int(2 * scale)

            # background track
            _draw_rounded_rect(draw,
                               (bar_x1, y1, bar_x2, y2), 2,
                               fill=(0, 0, 0, 100))
            # filled portion
            if bar_h > 0:
                _draw_rounded_rect(draw,
                                   (bar_x1, y2 - bar_h, bar_x2, y2), 2,
                                   fill=color + (220,))

        # ── Corner accents (top-left and bottom-right) ───────
        accent_len = max(8, int(16 * scale))
        al = min(accent_len, (x2 - x1) // 3, (y2 - y1) // 3)
        draw.line([(x1, y1), (x1 + al, y1)], fill=color + (255,), width=line_w + 1)
        draw.line([(x1, y1), (x1, y1 + al)], fill=color + (255,), width=line_w + 1)
        draw.line([(x2, y2), (x2 - al, y2)], fill=color + (255,), width=line_w + 1)
        draw.line([(x2, y2), (x2, y2 - al)], fill=color + (255,), width=line_w + 1)

    # ── Summary overlay (top-left) ───────────────────────────
    if detections:
        threat_counts = {}
        for d in detections:
            t = get_threat_level(d['class_name'])
            threat_counts[t] = threat_counts.get(t, 0) + 1

        lines = [f"  DETECTIONS: {len(detections)}"]
        for level in ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW'):
            if level in threat_counts:
                lines.append(f"  ■ {level}: {threat_counts[level]}")
        if model_name:
            lines.append(f"  MODEL: {model_name}")

        max_tw = 0
        total_h = 0
        for ln in lines:
            bb = draw.textbbox((0, 0), ln, font=small_font)
            max_tw = max(max_tw, bb[2] - bb[0])
            total_h += bb[3] - bb[1] + int(5 * scale)

        pad = int(10 * scale)
        sx, sy = int(10 * scale), int(10 * scale)
        sw = max_tw + pad * 2 + int(4 * scale)
        sh = total_h + pad * 2

        _draw_rounded_rect(draw,
                           (sx, sy, sx + sw, sy + sh), int(8 * scale),
                           fill=(10, 14, 23, 200))
        _draw_rounded_rect(draw,
                           (sx, sy, sx + sw, sy + sh), int(8 * scale),
                           outline=(0, 229, 255, 140), width=1)

        # Accent line on the left
        draw.rectangle([sx, sy + int(8 * scale),
                        sx + 3, sy + sh - int(8 * scale)],
                       fill=(0, 229, 255, 200))

        cy = sy + pad
        for ln in lines:
            if 'CRITICAL' in ln:
                tc = THREAT_COLORS['CRITICAL'] + (255,)
            elif 'HIGH' in ln:
                tc = THREAT_COLORS['HIGH'] + (255,)
            elif 'MEDIUM' in ln:
                tc = THREAT_COLORS['MEDIUM'] + (255,)
            elif 'LOW' in ln:
                tc = THREAT_COLORS['LOW'] + (255,)
            elif 'DETECTIONS' in ln or 'MODEL' in ln:
                tc = (0, 229, 255, 255)
            else:
                tc = (220, 230, 240, 255)
            draw.text((sx + pad, cy), ln, fill=tc, font=small_font)
            bb = draw.textbbox((0, 0), ln, font=small_font)
            cy += bb[3] - bb[1] + int(5 * scale)

    # Composite and return BGR
    result = Image.alpha_composite(base, overlay).convert('RGB')
    return cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
