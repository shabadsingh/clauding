#!/usr/bin/env python3
"""
Image to DST Embroidery Digitizer
Converts raster images into Tajima DST embroidery machine files.
"""

import io
import os
import uuid
import base64
import math

import numpy as np
from PIL import Image
import cv2
from flask import Flask, request, jsonify, send_file, render_template

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB

# In-memory store for generated DST files {file_id: bytes}
_store: dict[str, bytes] = {}


# ═══════════════════════════════════════════════════════════
#  DST FILE FORMAT WRITER  (Tajima)
# ═══════════════════════════════════════════════════════════

def _balanced_ternary(n: int) -> list[int]:
    """
    Decompose n into balanced ternary coefficients [-1, 0, +1]
    for weights [1, 3, 9, 27].  The max representable value is ±40.
    """
    c = [0, 0, 0, 0]
    for i in range(4):
        r = n % 3
        if r == 2:
            c[i] = -1
            n += 1
        else:
            c[i] = r
        n //= 3
    return c


def _dst_record(dx: int, dy: int, flags: int) -> bytes:
    """
    Encode one 3-byte DST record.

    Byte layout
    -----------
    byte[0]  Y±1 (b7/b6),  Y±9  (b3/b2),  X±1 (b4/b5),  X±9  (b0/b1)
    byte[1]  Y±3 (b7/b6),  Y±27 (b3/b2),  X±3 (b4/b5),  X±27 (b0/b1)
    byte[2]  flags  (0x00=stitch, 0x83=jump, 0xC3=color-change, 0xF3=end)
    """
    b = [0, 0, flags]
    y = _balanced_ternary(dy)
    x = _balanced_ternary(dx)

    # ── Y bits ──────────────────────────────────────────────
    if   y[0] ==  1: b[0] |= 0x80   # w=1  positive
    elif y[0] == -1: b[0] |= 0x40   # w=1  negative
    if   y[1] ==  1: b[1] |= 0x80   # w=3  positive
    elif y[1] == -1: b[1] |= 0x40   # w=3  negative
    if   y[2] ==  1: b[0] |= 0x08   # w=9  positive
    elif y[2] == -1: b[0] |= 0x04   # w=9  negative
    if   y[3] ==  1: b[1] |= 0x08   # w=27 positive
    elif y[3] == -1: b[1] |= 0x04   # w=27 negative

    # ── X bits ──────────────────────────────────────────────
    if   x[0] ==  1: b[0] |= 0x10   # w=1  positive
    elif x[0] == -1: b[0] |= 0x20   # w=1  negative
    if   x[1] ==  1: b[1] |= 0x10   # w=3  positive
    elif x[1] == -1: b[1] |= 0x20   # w=3  negative
    if   x[2] ==  1: b[0] |= 0x01   # w=9  positive
    elif x[2] == -1: b[0] |= 0x02   # w=9  negative
    if   x[3] ==  1: b[1] |= 0x01   # w=27 positive
    elif x[3] == -1: b[1] |= 0x02   # w=27 negative

    return bytes(b)


_MAX_STEP = 40   # max DST displacement per record (1+3+9+27)
_F_STITCH = 0x00
_F_JUMP   = 0x83
_F_COLOR  = 0xC3
_F_END    = 0xF3


def _emit_move(recs: list, x0: int, y0: int, x1: int, y1: int, flags: int):
    """Emit one or more records to step from (x0,y0) to (x1,y1)."""
    dx, dy = x1 - x0, y1 - y0
    while dx or dy:
        sx = max(-_MAX_STEP, min(_MAX_STEP, dx))
        sy = max(-_MAX_STEP, min(_MAX_STEP, dy))
        recs.append(_dst_record(sx, sy, flags))
        dx -= sx
        dy -= sy


def write_dst(plan: list[tuple], name: str = "Design") -> bytes:
    """
    Convert a stitch plan into DST file bytes.

    Parameters
    ----------
    plan : list of (x, y, cmd)
        x, y  – position in DST units (0.1 mm)
        cmd   – 'stitch' | 'jump' | 'color_change' | 'end'
    name : str
        Design name embedded in the header.

    Returns
    -------
    bytes  – complete .dst file content
    """
    recs: list[bytes] = []
    cx, cy = 0, 0
    n_stitches = 0
    n_colors   = 0
    xs, ys = [0], [0]

    for x, y, cmd in plan:
        if cmd == "jump":
            _emit_move(recs, cx, cy, x, y, _F_JUMP)
            cx, cy = x, y

        elif cmd == "stitch":
            # Insert jump records for large gaps (> _MAX_STEP per step)
            while abs(x - cx) > _MAX_STEP or abs(y - cy) > _MAX_STEP:
                nx = cx + max(-_MAX_STEP, min(_MAX_STEP, x - cx))
                ny = cy + max(-_MAX_STEP, min(_MAX_STEP, y - cy))
                recs.append(_dst_record(nx - cx, ny - cy, _F_JUMP))
                cx, cy = nx, ny
            recs.append(_dst_record(x - cx, y - cy, _F_STITCH))
            cx, cy = x, y
            n_stitches += 1
            xs.append(x)
            ys.append(y)

        elif cmd == "color_change":
            recs.append(_dst_record(0, 0, _F_COLOR))
            n_colors += 1

        elif cmd == "end":
            recs.append(_dst_record(0, 0, _F_END))

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    header = _build_dst_header(
        name, n_stitches, n_colors,
        max_x - min_x, 0,
        max_y - min_y, 0,
        0, 0,
    )
    return header + b"".join(recs)


def _build_dst_header(
    name: str,
    st: int, co: int,
    px: int, nx: int,
    py: int, ny: int,
    ax: int, ay: int,
) -> bytes:
    """Build the 512-byte ASCII DST header."""
    h = bytearray(b" " * 512)

    def w(pos: int, text: str):
        enc = text.encode("ascii", errors="replace")
        h[pos : pos + len(enc)] = enc

    n = (name + " " * 16)[:16]
    w(0,   f"LA:{n}\r")           # 20 bytes  (3 + 16 + 1)
    w(20,  f"ST:{st:07d}  \r")    # 13 bytes
    w(33,  f"CO:{co:03d}  \r")    #  9 bytes
    w(42,  f"+X:{px:05d}  \r")    # 10 bytes
    w(52,  f"-X:{nx:05d}  \r")    # 10 bytes
    w(62,  f"+Y:{py:05d}  \r")    # 10 bytes
    w(72,  f"-Y:{ny:05d}  \r")    # 10 bytes
    w(82,  f"AX:+{abs(ax):05d}  \r")   # 11 bytes
    w(93,  f"AY:+{abs(ay):05d}  \r")   # 11 bytes
    w(104, f"MX:+00000  \r")      # 11 bytes
    w(115, f"MY:+00000  \r")      # 11 bytes
    w(126, f"PD:******  \r")      # 11 bytes
    h[511] = 0x1A
    return bytes(h)


# ═══════════════════════════════════════════════════════════
#  STITCH GENERATION
# ═══════════════════════════════════════════════════════════

def resample_path(pts: list, interval: float) -> list:
    """
    Resample a polyline at uniform arc-length intervals.

    Parameters
    ----------
    pts      : list of [x, y]
    interval : desired spacing in same units

    Returns
    -------
    list of [x, y] resampled at `interval` spacing
    """
    if len(pts) < 2 or interval <= 0:
        return list(pts)

    arr = np.array(pts, dtype=float)
    diffs = np.diff(arr, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]

    if total < interval:
        return [pts[0], pts[-1]]

    sample_d = np.arange(0.0, total, interval)
    result = []
    for d in sample_d:
        i = int(np.searchsorted(cum, d, side="right")) - 1
        i = max(0, min(i, len(arr) - 2))
        sl = seg_len[i]
        t = (d - cum[i]) / sl if sl > 1e-9 else 0.0
        p = arr[i] + t * (arr[i + 1] - arr[i])
        result.append(p.tolist())

    result.append(pts[-1])
    return result


def gen_fill_stitches(
    mask: np.ndarray,
    row_spacing: int,
    stitch_len: int,
) -> list[tuple]:
    """
    Tatami (brick-pattern) scan-line fill.

    Parameters
    ----------
    mask        : 2-D bool array (H × W)
    row_spacing : pixel spacing between rows
    stitch_len  : max stitch length in pixels

    Returns
    -------
    list of ('jump'|'stitch', (col, row))
    """
    h, w = mask.shape
    row_spacing = max(1, row_spacing)
    stitch_len  = max(2, stitch_len)
    result: list[tuple] = []
    direction = 1   # +1 = left→right, -1 = right→left

    for ri, row_y in enumerate(range(0, h, row_spacing)):
        row = mask[row_y]

        # Find contiguous runs using diff
        padded = np.concatenate([[False], row, [False]])
        d = np.diff(padded.astype(np.int8))
        starts = np.where(d == 1)[0]
        ends   = np.where(d == -1)[0]   # exclusive
        runs = [(int(s), int(e) - 1) for s, e in zip(starts, ends) if e - s >= 3]

        if not runs:
            direction *= -1
            continue

        # Tatami half-brick offset on odd rows
        offset = (ri & 1) * (stitch_len // 2)

        row_pts: list[int] = []
        for rs, re in runs:
            # Start inside the run accounting for offset
            c0 = rs + (offset % stitch_len)
            if c0 > re:
                c0 = rs

            cols = list(range(c0, re + 1, stitch_len))
            if not cols:
                cols = [rs]
            if cols[-1] < re - stitch_len // 3:
                cols.append(re)
            row_pts.extend(cols)

        if direction == -1:
            row_pts = list(reversed(row_pts))

        if row_pts:
            result.append(("jump",   (row_pts[0], row_y)))
            for col in row_pts[1:]:
                result.append(("stitch", (col, row_y)))

        direction *= -1

    return result


def gen_satin_stitches(
    contour: np.ndarray,
    width_px: float,
    stitch_len: int,
) -> list[tuple]:
    """
    Simplified satin stitch for narrow shapes:
    zig-zag perpendicular to the contour direction.

    Parameters
    ----------
    contour   : OpenCV contour array
    width_px  : typical shape width in pixels
    stitch_len: stitch sampling length in pixels

    Returns
    -------
    list of ('jump'|'stitch', (col, row))
    """
    pts = contour.reshape(-1, 2)
    if len(pts) < 4:
        return []

    # Resample contour to get backbone
    backbone = resample_path(pts.tolist(), stitch_len)
    if len(backbone) < 2:
        return []

    result: list[tuple] = []
    half = width_px / 2.0

    for i, (x, y) in enumerate(backbone):
        # Compute local normal direction
        if i == 0:
            dx, dy = backbone[1][0] - x, backbone[1][1] - y
        elif i == len(backbone) - 1:
            dx, dy = x - backbone[-2][0], y - backbone[-2][1]
        else:
            dx = backbone[i + 1][0] - backbone[i - 1][0]
            dy = backbone[i + 1][1] - backbone[i - 1][1]

        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue
        nx, ny = -dy / length, dx / length   # perpendicular (normal)

        # Two zig-zag points across the shape
        x1, y1 = x + nx * half,  y + ny * half
        x2, y2 = x - nx * half,  y - ny * half

        if i == 0:
            result.append(("jump",   (round(x1), round(y1))))
        else:
            result.append(("stitch", (round(x1), round(y1))))

        result.append(("stitch", (round(x2), round(y2))))

    return result


def gen_outline_stitches(
    contour: np.ndarray,
    stitch_len: int,
) -> list[tuple]:
    """
    Running stitch along a contour outline.

    Returns
    -------
    list of ('jump'|'stitch', (col, row))
    """
    pts = contour.reshape(-1, 2).tolist()
    if len(pts) < 2:
        return []

    resampled = resample_path(pts, stitch_len)
    if len(resampled) < 2:
        return []

    result: list[tuple] = [("jump", (round(resampled[0][0]), round(resampled[0][1])))]
    for p in resampled[1:]:
        result.append(("stitch", (round(p[0]), round(p[1]))))
    # Close the contour
    result.append(("stitch", (round(resampled[0][0]), round(resampled[0][1]))))
    return result


# ═══════════════════════════════════════════════════════════
#  IMAGE PROCESSING
# ═══════════════════════════════════════════════════════════

def quantize_image(rgb: np.ndarray, n_colors: int) -> tuple[np.ndarray, list[tuple]]:
    """
    Reduce image to n_colors using PIL Median Cut.

    Returns
    -------
    (quantized_rgb, colors)
        quantized_rgb : H×W×3 uint8 array
        colors        : list of (R, G, B) thread colours
    """
    pil = Image.fromarray(rgb)
    q   = pil.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=0)
    pal = q.getpalette()[: n_colors * 3]
    colors = [(pal[i * 3], pal[i * 3 + 1], pal[i * 3 + 2]) for i in range(n_colors)]
    quantized = np.array(q.convert("RGB"))
    return quantized, colors


def digitize(img_bytes: bytes, cfg: dict) -> tuple[bytes, str, dict]:
    """
    Full digitisation pipeline.

    Parameters
    ----------
    img_bytes : raw image file bytes
    cfg       : settings dict (see /digitize route)

    Returns
    -------
    (dst_bytes, preview_b64, stats)
    """
    # ── Load & resize ────────────────────────────────────────
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    orig_w, orig_h = img.size

    width_mm  = float(cfg.get("width_mm", 100))
    height_mm = width_mm * orig_h / orig_w

    ppm = 10          # processing pixels per mm
    proc_w = int(np.clip(width_mm  * ppm, 50, 900))
    proc_h = int(np.clip(height_mm * ppm, 50, 900))

    img = img.resize((proc_w, proc_h), Image.LANCZOS)
    arr = np.array(img)

    # ── Quantize colours ─────────────────────────────────────
    n_colors  = int(cfg.get("n_colors", 6))
    q_arr, colors = quantize_image(arr, n_colors)

    # ── Processing parameters ────────────────────────────────
    fill_sp_mm   = float(cfg.get("fill_spacing_mm", 0.4))
    stitch_mm    = float(cfg.get("stitch_len_mm",   2.5))
    min_area_mm2 = float(cfg.get("min_area_mm2",    4.0))
    outline_only = str(cfg.get("outline_only", "false")).lower() == "true"
    skip_bg      = str(cfg.get("skip_bg",      "true")).lower()  == "true"

    fill_sp_px  = max(1, int(fill_sp_mm  * ppm))
    stitch_px   = max(2, int(stitch_mm   * ppm))
    min_area_px = max(4, int(min_area_mm2 * ppm * ppm))

    # DST unit = 0.1 mm; ppm px = 1 mm → 10 DST units per mm
    dst_per_px = 10.0 / ppm

    # ── Rank colours by area ─────────────────────────────────
    ranked: list[tuple] = []
    for i, color in enumerate(colors):
        mask_bool = np.all(q_arr == np.array(color, dtype=np.uint8), axis=2)
        ranked.append((int(mask_bool.sum()), i, color))
    ranked.sort(reverse=True)

    if skip_bg and len(ranked) > 1:
        ranked = ranked[1:]   # drop largest area (background / fabric)

    # ── Morphological kernel ─────────────────────────────────
    kernel = np.ones((3, 3), np.uint8)

    # ── Process each colour layer ────────────────────────────
    layers: list[tuple] = []   # [(color, [(cmd, (col, row)), …]), …]

    for _area, _ci, color in ranked:
        mask = np.all(q_arr == np.array(color, dtype=np.uint8), axis=2).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        layer_pts: list[tuple] = []

        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < min_area_px:
                continue

            # Bounding box to decide fill vs satin
            _x, _y, bw, bh = cv2.boundingRect(cnt)
            narrow = min(bw, bh) * dst_per_px < 30  # < 3 mm → satin

            if not outline_only:
                if narrow:
                    layer_pts.extend(
                        gen_satin_stitches(cnt, min(bw, bh) * 0.8, stitch_px)
                    )
                else:
                    cnt_mask = np.zeros((proc_h, proc_w), np.uint8)
                    cv2.drawContours(cnt_mask, [cnt], -1, 1, cv2.FILLED)
                    layer_pts.extend(
                        gen_fill_stitches(cnt_mask.astype(bool), fill_sp_px, stitch_px)
                    )

            layer_pts.extend(gen_outline_stitches(cnt, stitch_px))

        if layer_pts:
            layers.append((color, layer_pts))

    if not layers:
        raise ValueError("No stitchable areas found. Try reducing Min Area or increasing Colors.")

    # ── Build DST stitch plan ────────────────────────────────
    plan: list[tuple] = []
    for li, (color, layer_pts) in enumerate(layers):
        for cmd, (col, row) in layer_pts:
            x = int(col * dst_per_px)
            y = int((proc_h - row) * dst_per_px)   # flip Y for DST
            plan.append((x, y, cmd))
        if li < len(layers) - 1:
            plan.append((0, 0, "color_change"))
    plan.append((0, 0, "end"))

    dst_bytes = write_dst(plan)

    # ── Stats ────────────────────────────────────────────────
    n_st = sum(1 for _, _, c in plan if c == "stitch")
    n_jp = sum(1 for _, _, c in plan if c == "jump")
    stats = {
        "stitches":   n_st,
        "jumps":      n_jp,
        "colors":     len(layers),
        "width_mm":   round(width_mm,  1),
        "height_mm":  round(height_mm, 1),
        "thread_colors": [{"r": c[0], "g": c[1], "b": c[2]} for c, _ in layers],
    }

    # ── Preview ──────────────────────────────────────────────
    preview_b64 = _render_preview(layers, proc_w, proc_h)

    return dst_bytes, preview_b64, stats


def _render_preview(layers: list, pw: int, ph: int) -> str:
    """Render stitch paths to a PNG and return as base64."""
    scale = 2
    canvas = np.full((ph * scale, pw * scale, 3), 245, dtype=np.uint8)

    # Light grid lines to suggest fabric weave
    grid = 20 * scale
    canvas[::grid, :] = [230, 230, 230]
    canvas[:, ::grid] = [230, 230, 230]

    for color, layer_pts in layers:
        prev = None
        bgr = (int(color[2]), int(color[1]), int(color[0]))   # RGB → BGR
        dark_bgr = (
            max(0, bgr[0] - 40),
            max(0, bgr[1] - 40),
            max(0, bgr[2] - 40),
        )

        for cmd, (col, row) in layer_pts:
            cx = int(np.clip(col * scale, 0, pw * scale - 1))
            cy = int(np.clip(row * scale, 0, ph * scale - 1))

            if cmd == "stitch":
                if prev is not None:
                    cv2.line(canvas, prev, (cx, cy), bgr, 1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 1, dark_bgr, -1)
                prev = (cx, cy)
            elif cmd == "jump":
                prev = (cx, cy)
            else:
                prev = None

    _, buf = cv2.imencode(".png", canvas)
    return base64.b64encode(buf.tobytes()).decode()


# ═══════════════════════════════════════════════════════════
#  FLASK ROUTES
# ═══════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/digitize", methods=["POST"])
def api_digitize():
    if "image" not in request.files:
        return jsonify({"error": "No image field in request"}), 400

    f = request.files["image"]
    if not f or f.filename == "":
        return jsonify({"error": "Empty file"}), 400

    img_bytes = f.read()

    cfg = {
        "width_mm":        request.form.get("width_mm",        100),
        "n_colors":        request.form.get("n_colors",          6),
        "fill_spacing_mm": request.form.get("fill_spacing_mm",  0.4),
        "stitch_len_mm":   request.form.get("stitch_len_mm",    2.5),
        "min_area_mm2":    request.form.get("min_area_mm2",     4.0),
        "outline_only":    request.form.get("outline_only", "false"),
        "skip_bg":         request.form.get("skip_bg",       "true"),
    }

    try:
        dst_bytes, preview_b64, stats = digitize(img_bytes, cfg)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:
        import traceback
        app.logger.error(traceback.format_exc())
        return jsonify({"error": f"Processing failed: {exc}"}), 500

    file_id = str(uuid.uuid4())
    _store[file_id] = dst_bytes

    return jsonify({"file_id": file_id, "preview": preview_b64, "stats": stats})


@app.route("/download/<file_id>")
def api_download(file_id: str):
    data = _store.get(file_id)
    if data is None:
        return jsonify({"error": "File not found or expired"}), 404
    return send_file(
        io.BytesIO(data),
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name="embroidery.dst",
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    os.makedirs("templates", exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)
