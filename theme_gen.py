#!/usr/bin/env python3
"""
grub-palette — Phase 3: theme.txt Generator
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Reads:
  palette.json    — from Phase 1 (C++ color extractor, --json flag)
  placement.json  — from Phase 2 (saliency.py)

Writes a complete GRUB theme folder:
  <out-dir>/
    theme.txt
    background.png       (symlink or copy of your wallpaper)
    select_c.png         (selection bar — center tile)
    select_l.png         (selection bar — left cap)
    select_r.png         (selection bar — right cap)
    scrollbar_thumb.png
    scrollbar_frame.png
    install.sh           (distro-aware installer with rollback)

Usage:
  python3 theme_gen.py \\
      --palette  palette.json \\
      --placement placement.json \\
      --wallpaper /path/to/wallpaper.jpg \\
      --resolution 1920x1080 \\
      --title "Choose your OS" \\
      --out-dir ./my-grub-theme
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────
#  Colour helpers
# ─────────────────────────────────────────────────────────

def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def wcag_luminance(r, g, b) -> float:
    def lin(v):
        v /= 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(hex1: str, hex2: str) -> float:
    l1 = wcag_luminance(*hex_to_rgb(hex1))
    l2 = wcag_luminance(*hex_to_rgb(hex2))
    if l1 < l2:
        l1, l2 = l2, l1
    return (l1 + 0.05) / (l2 + 0.05)


def ensure_readable(text_hex: str, bg_hex: str,
                    fallback_light="#F0F0F0",
                    fallback_dark="#101010") -> str:
    """
    If text_hex has < 4.5:1 contrast against bg_hex,
    return the fallback that scores higher.
    """
    if contrast_ratio(text_hex, bg_hex) >= 4.5:
        return text_hex

    cr_light = contrast_ratio(fallback_light, bg_hex)
    cr_dark  = contrast_ratio(fallback_dark,  bg_hex)
    fixed = fallback_light if cr_light >= cr_dark else fallback_dark
    print(f"  ⚠  Auto-fixed contrast: {text_hex} → {fixed} "
          f"(was {contrast_ratio(text_hex, bg_hex):.1f}:1, "
          f"now {contrast_ratio(fixed, bg_hex):.1f}:1)")
    return fixed


# ─────────────────────────────────────────────────────────
#  PNG asset generation (pure numpy + cv2, no Pillow)
# ─────────────────────────────────────────────────────────

def hex_to_bgr(h: str) -> tuple[int, int, int]:
    r, g, b = hex_to_rgb(h)
    return (b, g, r)


def make_selection_bar(out_dir: Path, accent_hex: str,
                       width: int = 400, height: int = 40) -> None:
    """
    Create 3-part selection bar: select_l.png, select_c.png, select_r.png
    Semi-transparent rounded pill shape drawn onto a blank canvas.
    """
    b, g, r = hex_to_bgr(accent_hex)
    alpha = 180  # ~70% opacity

    cap_w = height  # square caps = radius fits height

    def rounded_rect_mask(w, h, radius) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(mask, (radius, 0), (w - radius, h), 255, -1)
        cv2.rectangle(mask, (0, radius), (w, h - radius), 255, -1)
        cv2.circle(mask, (radius,     radius),     radius, 255, -1)
        cv2.circle(mask, (w - radius, radius),     radius, 255, -1)
        cv2.circle(mask, (radius,     h - radius), radius, 255, -1)
        cv2.circle(mask, (w - radius, h - radius), radius, 255, -1)
        return mask

    radius = height // 2 - 2

    # Left cap
    left = np.zeros((height, cap_w, 4), dtype=np.uint8)
    mask = rounded_rect_mask(cap_w * 2, height, radius)[:, :cap_w]
    left[:, :, 0] = b
    left[:, :, 1] = g
    left[:, :, 2] = r
    left[:, :, 3] = (mask.astype(np.float32) / 255 * alpha).astype(np.uint8)
    cv2.imwrite(str(out_dir / "select_l.png"), left)

    # Center tile (solid, 1px wide to tile)
    center = np.zeros((height, 1, 4), dtype=np.uint8)
    center[:, :, 0] = b
    center[:, :, 1] = g
    center[:, :, 2] = r
    center[:, :, 3] = alpha
    cv2.imwrite(str(out_dir / "select_c.png"), center)

    # Right cap
    right = np.zeros((height, cap_w, 4), dtype=np.uint8)
    mask_r = rounded_rect_mask(cap_w * 2, height, radius)[:, cap_w:]
    right[:, :, 0] = b
    right[:, :, 1] = g
    right[:, :, 2] = r
    right[:, :, 3] = (mask_r.astype(np.float32) / 255 * alpha).astype(np.uint8)
    cv2.imwrite(str(out_dir / "select_r.png"), right)


def make_scrollbar(out_dir: Path, accent_hex: str,
                   surface_hex: str) -> None:
    """Minimal scrollbar assets (4px wide)."""
    ab, ag, ar = hex_to_bgr(accent_hex)
    sb, sg, sr = hex_to_bgr(surface_hex)

    # Thumb — solid accent color, 4×20
    thumb = np.zeros((20, 4, 4), dtype=np.uint8)
    thumb[:, :, 0] = ab
    thumb[:, :, 1] = ag
    thumb[:, :, 2] = ar
    thumb[:, :, 3] = 200
    cv2.imwrite(str(out_dir / "scrollbar_thumb.png"), thumb)

    # Frame — dim surface color, 4×20
    frame = np.zeros((20, 4, 4), dtype=np.uint8)
    frame[:, :, 0] = sb
    frame[:, :, 1] = sg
    frame[:, :, 2] = sr
    frame[:, :, 3] = 100
    cv2.imwrite(str(out_dir / "scrollbar_frame.png"), frame)


# ─────────────────────────────────────────────────────────
#  Layout maths
# ─────────────────────────────────────────────────────────

def compute_layout(res_w: int, res_h: int,
                   placement: dict) -> dict:
    """
    Scale placement coordinates from the analysis image size
    to the target resolution, then compute menu dimensions.
    """
    src_w = placement["image_size"]["width"]
    src_h = placement["image_size"]["height"]
    rec   = placement["recommended"]

    scale_x = res_w / src_w
    scale_y = res_h / src_h

    # Scale the recommended origin
    menu_x = int(rec["x"] * scale_x)
    menu_y = int(rec["y"] * scale_y)

    # Menu size: fill ~40% of the screen width, ~55% of height
    # and clamp so it never goes off-screen
    menu_w = min(int(res_w * 0.40), res_w - menu_x - 20)
    menu_h = min(int(res_h * 0.55), res_h - menu_y - 80)

    # If there's no room at the recommended position, fall back to center
    if menu_w < 200 or menu_h < 150:
        menu_x = (res_w - 400) // 2
        menu_y = (res_h - 300) // 2
        menu_w = 400
        menu_h = 300
        print("  ℹ  Placement fell back to center (no room at recommended zone).")

    item_h      = 40
    progress_y  = menu_y + menu_h + 12

    return {
        "menu_x":     menu_x,
        "menu_y":     menu_y,
        "menu_w":     menu_w,
        "menu_h":     menu_h,
        "item_h":     item_h,
        "progress_y": min(progress_y, res_h - 20),
    }


# ─────────────────────────────────────────────────────────
#  theme.txt rendering
# ─────────────────────────────────────────────────────────

TEMPLATE_PATH = Path(__file__).parent / "template" / "theme.txt.tpl"


def render_theme(palette: dict, layout: dict,
                 title: str, font_name: str) -> str:
    roles = {e["role"]: e["hex"] for e in palette["palette"]}

    surface   = roles["Surface"]
    primary   = ensure_readable(roles["Primary"],   surface)
    secondary = ensure_readable(roles["Secondary"], surface)
    accent    = roles["Accent"]
    contrast  = ensure_readable(roles["Contrast"],  surface)

    tpl = TEMPLATE_PATH.read_text()

    replacements = {
        "{{SURFACE}}":    surface,
        "{{PRIMARY}}":    primary,
        "{{SECONDARY}}":  secondary,
        "{{ACCENT}}":     accent,
        "{{CONTRAST}}":   contrast,
        "{{FONT_NAME}}":  font_name,
        "{{FONT_SIZE}}":  "16",
        "{{TITLE_SIZE}}": "24",
        "{{TITLE}}":      title,
        "{{MENU_X}}":     str(layout["menu_x"]),
        "{{MENU_Y}}":     str(layout["menu_y"]),
        "{{MENU_W}}":     str(layout["menu_w"]),
        "{{MENU_H}}":     str(layout["menu_h"]),
        "{{ITEM_H}}":     str(layout["item_h"]),
        "{{PROGRESS_Y}}": str(layout["progress_y"]),
    }

    for placeholder, value in replacements.items():
        tpl = tpl.replace(placeholder, value)

    return tpl


# ─────────────────────────────────────────────────────────
#  install.sh generator
# ─────────────────────────────────────────────────────────

INSTALL_TEMPLATE = r"""#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════
#  GRUB Theme Installer — generated by grub-palette
#  Safe: backs up /etc/default/grub before touching it
#        uses sed to change only GRUB_THEME= line
# ══════════════════════════════════════════════════════════
set -euo pipefail

THEME_NAME="{theme_name}"
THEME_DIR="/boot/grub/themes/$THEME_NAME"
GRUB_DEFAULTS="/etc/default/grub"
SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"

# ── Colour output ─────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'
YELLOW='\033[1;33m'; NC='\033[0m'
info()    {{ echo -e "${{GREEN}}[INFO]${{NC}}  $1"; }}
warn()    {{ echo -e "${{YELLOW}}[WARN]${{NC}}  $1"; }}
error()   {{ echo -e "${{RED}}[ERR]${{NC}}   $1" >&2; exit 1; }}

# ── Root check ────────────────────────────────────────────
[[ "$EUID" -ne 0 ]] && error "Run as root: sudo bash install.sh"

# ── Detect GRUB install prefix ───────────────────────────
if   [[ -d /boot/grub2 ]]; then
    GRUB_DIR="/boot/grub2"
    THEME_DIR="/boot/grub2/themes/$THEME_NAME"
elif [[ -d /boot/grub  ]]; then
    GRUB_DIR="/boot/grub"
else
    error "Cannot find /boot/grub or /boot/grub2."
fi

# ── Detect update-grub command ───────────────────────────
detect_grub_update() {{
    if   command -v update-grub        &>/dev/null; then echo "update-grub"
    elif command -v grub-mkconfig      &>/dev/null; then echo "grub-mkconfig -o $GRUB_DIR/grub.cfg"
    elif command -v grub2-mkconfig     &>/dev/null; then echo "grub2-mkconfig -o $GRUB_DIR/grub.cfg"
    else error "No grub-mkconfig variant found. Install grub-common."; fi
}}

GRUB_UPDATE=$(detect_grub_update)
info "Detected grub update command: $GRUB_UPDATE"

# ── Backup /etc/default/grub ─────────────────────────────
BACKUP="${{GRUB_DEFAULTS}}.grub-palette.bak"
if [[ ! -f "$BACKUP" ]]; then
    cp "$GRUB_DEFAULTS" "$BACKUP"
    info "Backup created: $BACKUP"
else
    warn "Backup already exists at $BACKUP — skipping."
fi

# ── Install theme files ───────────────────────────────────
info "Installing theme to $THEME_DIR …"
mkdir -p "$THEME_DIR"
cp -r "$SCRIPT_DIR"/. "$THEME_DIR"/
rm -f "$THEME_DIR/install.sh"   # don't copy installer into theme dir

# ── Set GRUB_THEME in /etc/default/grub ──────────────────
# Safe: only touches the GRUB_THEME= line, nothing else
sed -i '/^GRUB_THEME=/d' "$GRUB_DEFAULTS"
echo "GRUB_THEME=$THEME_DIR/theme.txt" >> "$GRUB_DEFAULTS"
info "Set GRUB_THEME=$THEME_DIR/theme.txt"

# ── Regenerate GRUB config ────────────────────────────────
info "Running: $GRUB_UPDATE"
eval "$GRUB_UPDATE"

echo ""
echo -e "${{GREEN}}✔  Theme '$THEME_NAME' installed successfully.${{NC}}"
echo "   Reboot to see it."
echo ""
echo "   To uninstall / rollback:"
echo "     sudo cp $BACKUP $GRUB_DEFAULTS"
echo "     sudo rm -rf $THEME_DIR"
echo "     sudo $GRUB_UPDATE"
"""


# ─────────────────────────────────────────────────────────
#  Summary printer
# ─────────────────────────────────────────────────────────

def print_summary(out_dir: Path, palette: dict,
                  layout: dict, resolution: str) -> None:
    roles = {e["role"]: e["hex"] for e in palette["palette"]}
    print(f"\n┌{'─'*51}┐")
    print(f"│     grub-palette — Theme Generated              │")
    print(f"└{'─'*51}┘\n")
    print(f"  Output dir  : {out_dir}")
    print(f"  Resolution  : {resolution}\n")
    print(f"  Palette used:")
    for role, hex_ in roles.items():
        print(f"    {role:12s}  {hex_}")
    print(f"\n  Layout:")
    print(f"    Menu pos   : x={layout['menu_x']}  y={layout['menu_y']}")
    print(f"    Menu size  : {layout['menu_w']}×{layout['menu_h']}")
    print(f"    Item height: {layout['item_h']}px")
    print(f"\n  Files written:")
    for f in sorted(out_dir.iterdir()):
        print(f"    {f.name}")
    print(f"\n  Install:\n    sudo bash {out_dir}/install.sh\n")


# ─────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="GRUB theme generator — Phase 3"
    )
    parser.add_argument("--palette",    required=True,
                        help="palette.json from grub-palette --json")
    parser.add_argument("--placement",  required=True,
                        help="placement.json from saliency.py")
    parser.add_argument("--wallpaper",  required=True,
                        help="Wallpaper image (any format OpenCV reads)")
    parser.add_argument("--resolution", default="1920x1080",
                        help="Target GRUB resolution, e.g. 1920x1080 (default)")
    parser.add_argument("--title",      default="Select OS",
                        help="Title shown at top of the GRUB screen")
    parser.add_argument("--font",       default="Unknown Regular",
                        help="GRUB font name (must already be installed as .pf2)")
    parser.add_argument("--theme-name", default="grub-palette-theme",
                        help="Theme folder name (default: grub-palette-theme)")
    parser.add_argument("--out-dir",    default="./grub-theme-output",
                        help="Output directory")
    args = parser.parse_args()

    # ── Load inputs ───────────────────────────────────────
    palette_path   = Path(args.palette)
    placement_path = Path(args.placement)
    wallpaper_path = Path(args.wallpaper)

    for p in (palette_path, placement_path, wallpaper_path):
        if not p.exists():
            print(f"Error: not found: {p}", file=sys.stderr)
            sys.exit(1)

    with open(palette_path)   as f: palette   = json.load(f)
    with open(placement_path) as f: placement = json.load(f)

    res_w, res_h = (int(x) for x in args.resolution.lower().split("x"))

    # ── Prepare output dir ────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Copy / resize wallpaper ───────────────────────────
    print(f"  Processing wallpaper…")
    img = cv2.imread(str(wallpaper_path))
    if img is None:
        print(f"Error: cannot read wallpaper {wallpaper_path}", file=sys.stderr)
        sys.exit(1)

    # Resize to target resolution
    bg = cv2.resize(img, (res_w, res_h), interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(str(out_dir / "background.png"), bg)
    print(f"  Saved background.png ({res_w}×{res_h})")

    # ── Layout ────────────────────────────────────────────
    layout = compute_layout(res_w, res_h, placement)

    # ── PNG assets ────────────────────────────────────────
    roles  = {e["role"]: e["hex"] for e in palette["palette"]}
    accent  = roles.get("Accent",  "#5588FF")
    surface = roles.get("Surface", "#111111")

    print(f"  Generating selection bar assets…")
    make_selection_bar(out_dir, accent, width=layout["menu_w"],
                       height=layout["item_h"])
    make_scrollbar(out_dir, accent, surface)

    # ── theme.txt ─────────────────────────────────────────
    print(f"  Rendering theme.txt…")
    theme_txt = render_theme(palette, layout,
                             title=args.title,
                             font_name=args.font)
    (out_dir / "theme.txt").write_text(theme_txt)
    print(f"  Saved theme.txt")

    # ── install.sh ────────────────────────────────────────
    install_sh = INSTALL_TEMPLATE.format(theme_name=args.theme_name)
    install_path = out_dir / "install.sh"
    install_path.write_text(install_sh)
    install_path.chmod(0o755)
    print(f"  Saved install.sh")

    # ── Summary ───────────────────────────────────────────
    print_summary(out_dir, palette, layout, args.resolution)


if __name__ == "__main__":
    main()
