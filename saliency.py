#!/usr/bin/env python3
"""
grub-palette — Phase 2: Saliency Map + Menu Placement
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Algorithm: Spectral Residual Saliency (Hou & Zhang 2007)
  - No ML model needed, fast, works on any image type

Outputs:
  heatmap.png      — saliency overlay on original image
  placement.json   — grid scores + recommended (x, y) + zone name

Usage:
  python3 saliency.py <image> [--grid N] [--out-dir DIR] [--no-display]

  --grid N       Grid divisions (default 3 → 3x3=9 zones)
  --out-dir DIR  Output directory (default: same as image)
  --no-display   Skip cv2.imshow (for headless servers)
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────
#  Spectral Residual Saliency
# ─────────────────────────────────────────────────────────

def spectral_residual_saliency(img_bgr: np.ndarray) -> np.ndarray:
    """
    Returns a float32 saliency map in [0, 1], same H×W as input.

    Steps:
      1. Grayscale + resize to fixed scale (faster FFT)
      2. Log-amplitude spectrum
      3. Spectral residual = log_amp - smoothed(log_amp)
      4. Reconstruct with original phase → IFFT → square → blur
      5. Upsample back to original size
    """
    orig_h, orig_w = img_bgr.shape[:2]

    # Work at a fixed 64×64 for the FFT (speed + robustness)
    PROC_SIZE = 64
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    small = cv2.resize(gray, (PROC_SIZE, PROC_SIZE), interpolation=cv2.INTER_AREA)

    # FFT
    fft = np.fft.fft2(small)
    log_amp = np.log(np.abs(fft) + 1e-8)
    phase   = np.angle(fft)

    # Smooth the log amplitude with a small average filter (kernel 3×3)
    kernel   = np.ones((3, 3), np.float32) / 9.0
    smoothed = cv2.filter2D(log_amp, -1, kernel)

    # Spectral residual
    residual = log_amp - smoothed

    # Reconstruct: exp(residual) × e^(i·phase) → IFFT
    reconstructed = np.fft.ifft2(
        np.exp(residual) * np.exp(1j * phase)
    ).real

    # Square → Gaussian blur
    saliency_small = reconstructed ** 2
    saliency_small = cv2.GaussianBlur(saliency_small, (9, 9), 0)

    # Upsample to original resolution
    saliency = cv2.resize(saliency_small, (orig_w, orig_h),
                          interpolation=cv2.INTER_LINEAR)

    # Normalize to [0, 1]
    mn, mx = saliency.min(), saliency.max()
    if mx - mn > 1e-8:
        saliency = (saliency - mn) / (mx - mn)
    else:
        saliency = np.zeros_like(saliency)

    return saliency.astype(np.float32)


# ─────────────────────────────────────────────────────────
#  Grid analysis
# ─────────────────────────────────────────────────────────

ZONE_NAMES = {
    (0, 0): "top-left",     (0, 1): "top-center",     (0, 2): "top-right",
    (1, 0): "middle-left",  (1, 1): "center",          (1, 2): "middle-right",
    (2, 0): "bottom-left",  (2, 1): "bottom-center",   (2, 2): "bottom-right",
}


def analyze_grid(saliency: np.ndarray, grid: int = 3) -> dict:
    """
    Divide saliency map into grid×grid cells.
    Returns scores per cell and the recommended (x, y) placement.
    """
    h, w = saliency.shape
    cell_h = h // grid
    cell_w = w // grid

    cells = []
    for row in range(grid):
        for col in range(grid):
            y0 = row * cell_h
            x0 = col * cell_w
            y1 = y0 + cell_h
            x1 = x0 + cell_w

            region = saliency[y0:y1, x0:x1]
            score  = float(region.mean())

            zone_name = ZONE_NAMES.get((row, col), f"zone-{row}-{col}")

            cells.append({
                "row":       row,
                "col":       col,
                "zone":      zone_name,
                "x":         x0,
                "y":         y0,
                "width":     cell_w,
                "height":    cell_h,
                "saliency":  round(score, 4),
            })

    # Best = lowest saliency (least "interesting" → safest for menu)
    best = min(cells, key=lambda c: c["saliency"])

    # Sort all cells for readability in JSON
    ranked = sorted(cells, key=lambda c: c["saliency"])

    return {
        "image_size":   {"width": w, "height": h},
        "grid":         f"{grid}x{grid}",
        "recommended":  {
            "zone":     best["zone"],
            "x":        best["x"],
            "y":        best["y"],
            "note":     "Top-left corner of the safest grid cell for menu placement"
        },
        "all_zones":    ranked,   # sorted safest → busiest
    }


# ─────────────────────────────────────────────────────────
#  Heatmap visualisation
# ─────────────────────────────────────────────────────────

def draw_heatmap(img_bgr: np.ndarray,
                 saliency: np.ndarray,
                 placement: dict,
                 grid: int = 3) -> np.ndarray:
    """
    Returns a composite BGR image:
      Left  — original with grid overlay + recommended zone highlighted
      Right — false-color saliency heatmap
    """
    h, w = img_bgr.shape[:2]

    # ── False-color heatmap ──────────────────────────────
    heat_u8  = (saliency * 255).astype(np.uint8)
    heat_rgb = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    # ── Original + grid overlay ──────────────────────────
    overlay = img_bgr.copy()
    cell_h  = h // grid
    cell_w  = w // grid

    rec = placement["recommended"]

    for row in range(grid):
        for col in range(grid):
            x0 = col * cell_w
            y0 = row * cell_h
            x1 = x0 + cell_w
            y1 = y0 + cell_h

            is_best = (x0 == rec["x"] and y0 == rec["y"])

            # Highlight the recommended zone in green, others in white
            color     = (0, 220, 80) if is_best else (200, 200, 200)
            thickness = 3            if is_best else 1
            cv2.rectangle(overlay, (x0, y0), (x1, y1), color, thickness)

            if is_best:
                # Semi-transparent green fill
                fill = overlay.copy()
                cv2.rectangle(fill, (x0, y0), (x1, y1), (0, 180, 60), -1)
                cv2.addWeighted(fill, 0.18, overlay, 0.82, 0, overlay)

                # Label
                label = "MENU HERE"
                font  = cv2.FONT_HERSHEY_SIMPLEX
                scale = min(cell_w, cell_h) / 180.0
                thick = max(1, int(scale * 2))
                (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
                tx = x0 + (cell_w - tw) // 2
                ty = y0 + (cell_h + th) // 2
                # Drop shadow
                cv2.putText(overlay, label, (tx+1, ty+1),
                            font, scale, (0, 0, 0), thick + 1)
                cv2.putText(overlay, label, (tx, ty),
                            font, scale, (0, 255, 100), thick)

    # ── Add heatmap overlay on the right panel too ───────
    heat_with_grid = heat_rgb.copy()
    for row in range(grid + 1):
        cv2.line(heat_with_grid, (0, row * cell_h), (w, row * cell_h),
                 (255, 255, 255), 1)
    for col in range(grid + 1):
        cv2.line(heat_with_grid, (col * cell_w, 0), (col * cell_w, h),
                 (255, 255, 255), 1)

    # ── Headers ──────────────────────────────────────────
    header_h = 36
    font     = cv2.FONT_HERSHEY_SIMPLEX

    def make_header(text: str, width: int) -> np.ndarray:
        bar = np.zeros((header_h, width, 3), dtype=np.uint8)
        bar[:] = (30, 30, 30)
        cv2.putText(bar, text, (10, 24), font, 0.6, (220, 220, 220), 1)
        return bar

    left_panel  = np.vstack([make_header("Original + Placement", w), overlay])
    right_panel = np.vstack([make_header("Saliency Heatmap (bright=busy)", w),
                             heat_with_grid])

    return np.hstack([left_panel, right_panel])


# ─────────────────────────────────────────────────────────
#  Pretty-print to terminal
# ─────────────────────────────────────────────────────────

def print_results(placement: dict) -> None:
    rec    = placement["recommended"]
    zones  = placement["all_zones"]
    size   = placement["image_size"]

    print(f"\n┌{'─'*47}┐")
    print(f"│     grub-palette — Saliency Analysis          │")
    print(f"└{'─'*47}┘\n")
    print(f"  Image size : {size['width']}×{size['height']}")
    print(f"  Grid       : {placement['grid']}\n")

    print(f"  ✔ Recommended zone  : {rec['zone']}")
    print(f"    theme.txt coords  : x={rec['x']}  y={rec['y']}\n")

    print(f"  All zones (safest → busiest):")
    bar_max = 30
    max_s   = max(z["saliency"] for z in zones) or 1.0
    for z in zones:
        filled = int((z["saliency"] / max_s) * bar_max)
        bar    = "█" * filled + "░" * (bar_max - filled)
        marker = " ← best" if z["zone"] == rec["zone"] else ""
        print(f"    {z['zone']:16s}  [{bar}]  {z['saliency']:.4f}{marker}")
    print()


# ─────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="GRUB theme saliency analysis — finds safest zone for menu placement"
    )
    parser.add_argument("image",       help="Input image (any format OpenCV reads)")
    parser.add_argument("--grid",      type=int, default=3,
                        help="Grid size (default 3 → 3×3)")
    parser.add_argument("--out-dir",   default=None,
                        help="Output directory (default: same as image)")
    parser.add_argument("--no-display", action="store_true",
                        help="Skip imshow window (headless mode)")
    args = parser.parse_args()

    # ── Load ─────────────────────────────────────────────
    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: file not found: {img_path}", file=sys.stderr)
        sys.exit(1)

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Error: OpenCV could not read {img_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir) if args.out_dir else img_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Saliency ─────────────────────────────────────────
    print(f"  Computing saliency for {img_path.name} "
          f"({img.shape[1]}×{img.shape[0]})…")

    saliency  = spectral_residual_saliency(img)
    placement = analyze_grid(saliency, grid=args.grid)

    # ── Save JSON ─────────────────────────────────────────
    json_path = out_dir / "placement.json"
    with open(json_path, "w") as f:
        json.dump(placement, f, indent=2)
    print(f"  Saved: {json_path}")

    # ── Save heatmap ──────────────────────────────────────
    composite   = draw_heatmap(img, saliency, placement, grid=args.grid)
    heatmap_path = out_dir / "heatmap.png"
    cv2.imwrite(str(heatmap_path), composite)
    print(f"  Saved: {heatmap_path}")

    # ── Terminal output ───────────────────────────────────
    print_results(placement)

    # ── Optional display ──────────────────────────────────
    if not args.no_display:
        cv2.imshow("grub-palette — Saliency", composite)
        print("  Press any key to close the window…")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
