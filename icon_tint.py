#!/usr/bin/env python3
"""
grub-palette — Phase 5: Icon Tinter
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Draws a set of GRUB boot-entry icons in pure Python (no external
assets), tints them with the Accent color from palette.json, and
writes them to the theme folder.

Icons generated:
  os_linux      — Tux-style penguin silhouette
  os_windows    — Four-pane window grid
  os_arch       — Triangle / arch shape
  os_ubuntu     — Circle of dots
  os_fedora     — Stylised stem + arc
  os_recovery   — Wrench silhouette
  os_memtest    — RAM stick with pins
  os_usb        — USB trident symbol
  os_unknown    — Question mark

Sizes: 24x24  and  48x48  (GRUB uses both depending on theme config)

Tinting:
  Base icons drawn white-on-transparent, then each RGB channel
  is multiplied by the Accent color fraction. Alpha is preserved.

Usage:
  python3 icon_tint.py \\
      --palette  palette.json \\
      --theme-dir ./grub-theme-output \\
      [--grub-cfg /boot/grub/grub.cfg]
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────
#  Color helpers
# ─────────────────────────────────────────────────────────

def hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def tint_icon(icon: np.ndarray, r: int, g: int, b: int) -> np.ndarray:
    """Multiply RGB channels by accent color. Alpha untouched."""
    out = icon.astype(np.float32).copy()
    out[:, :, 0] *= b / 255.0
    out[:, :, 1] *= g / 255.0
    out[:, :, 2] *= r / 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────
#  Drawing primitives  (BGRA canvas)
# ─────────────────────────────────────────────────────────

W = (255, 255, 255, 255)   # white opaque
T = (0, 0, 0, 0)           # transparent


def blank(s: int) -> np.ndarray:
    return np.zeros((s, s, 4), dtype=np.uint8)


def fcircle(c, cx, cy, r, col=W):
    cv2.circle(c, (cx, cy), r, col, -1, cv2.LINE_AA)


def oring(c, cx, cy, r, th, col=W):
    cv2.circle(c, (cx, cy), r, col, th, cv2.LINE_AA)


def frect(c, x0, y0, x1, y1, col=W):
    cv2.rectangle(c, (x0, y0), (x1, y1), col, -1)


def fpoly(c, pts, col=W):
    arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(c, [arr], col, cv2.LINE_AA)


def seg(c, p1, p2, th=1, col=W):
    cv2.line(c, p1, p2, col, th, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────
#  Icon drawers
# ─────────────────────────────────────────────────────────

def icon_linux(s: int) -> np.ndarray:
    c = blank(s)
    m = s // 2
    # Body
    cv2.ellipse(c, (m, int(s*.62)), (int(s*.28), int(s*.32)),
                0, 0, 360, W, -1, cv2.LINE_AA)
    # Head
    fcircle(c, m, int(s*.22), int(s*.17))
    # Feet
    fpoly(c, [(int(m-s*.17), s-1), (int(m-.05*s), int(s*.88)),
              (int(m-s*.27), int(s*.88))])
    fpoly(c, [(int(m+s*.17), s-1), (int(m+.05*s), int(s*.88)),
              (int(m+s*.27), int(s*.88))])
    # Beak
    fpoly(c, [(m, int(s*.27)), (int(m-s*.06), int(s*.33)),
              (int(m+s*.06), int(s*.33))])
    # Eyes
    er = max(1, int(s*.04))
    fcircle(c, int(m-s*.07), int(s*.19), er)
    fcircle(c, int(m+s*.07), int(s*.19), er)
    return c


def icon_windows(s: int) -> np.ndarray:
    c  = blank(s)
    p  = max(1, s // 9)
    g  = max(1, s // 8)
    hw = (s - 2*p - g) // 2
    frect(c, p,      p,      p+hw,   p+hw)
    frect(c, p+hw+g, p,      s-p,    p+hw)
    frect(c, p,      p+hw+g, p+hw,   s-p)
    frect(c, p+hw+g, p+hw+g, s-p,    s-p)
    return c


def icon_arch(s: int) -> np.ndarray:
    c   = blank(s)
    m   = s // 2
    pad = max(1, s // 9)
    fpoly(c, [(m, pad), (s-pad, s-pad), (pad, s-pad)])
    ip  = max(2, s // 5)
    fpoly(c, [(m, ip + s//4), (s-ip, s-ip), (ip, s-ip)], col=T)
    return c


def icon_ubuntu(s: int) -> np.ndarray:
    c  = blank(s)
    m  = s // 2
    R  = int(s * .34)
    r  = max(2, int(s * .12))
    th = max(1, int(s * .07))
    oring(c, m, m, R, th)
    for deg in (90, 210, 330):
        a  = math.radians(deg)
        dx = int(R * math.cos(a))
        dy = int(R * math.sin(a))
        fcircle(c, m+dx, m-dy, r)
    return c


def icon_fedora(s: int) -> np.ndarray:
    c  = blank(s)
    m  = s // 2
    th = max(2, s // 8)
    frect(c, m-th//2, s//5,   m+th//2, s - s//6)     # stem
    frect(c, s//5,    m-th//2, s-s//5, m+th//2)       # crossbar
    cv2.ellipse(c, (m, s//4), (int(s*.22), int(s*.18)),
                0, 180, 360, W, th, cv2.LINE_AA)       # top arc
    return c


def icon_recovery(s: int) -> np.ndarray:
    c  = blank(s)
    m  = s // 2
    th = max(2, s // 6)
    pts = cv2.boxPoints(((m, m), (int(s*.65), th), 45.0))
    fpoly(c, pts.astype(int).tolist())
    oring(c, int(s*.24), int(s*.24), int(s*.17), max(2, s//7))
    fcircle(c, int(s*.78), int(s*.78), max(2, s//9))
    return c


def icon_memtest(s: int) -> np.ndarray:
    c  = blank(s)
    p  = max(1, s // 8)
    h  = s // 3
    frect(c, p, p, s-p, p+h)
    nw = max(2, s//6)
    nx = s//2 - nw//2
    frect(c, nx, p+h - max(1, s//10), nx+nw, p+h, col=T)
    n_pins = 6
    pin_h  = max(2, s // 5)
    step   = (s - 2*p) // (n_pins + 1)
    for i in range(1, n_pins+1):
        px = p + i * step
        seg(c, (px, p+h), (px, p+h+pin_h), max(1, s//16))
    return c


def icon_usb(s: int) -> np.ndarray:
    c  = blank(s)
    m  = s // 2
    th = max(2, s // 8)
    st = s // 5
    sb = int(s * .75)
    ay = int(s * .40)
    dx = int(s * .28)
    frect(c, m-th//2, st, m+th//2, sb)
    pw = int(s * .30)
    ph = max(2, s // 7)
    frect(c, m-pw//2, sb, m+pw//2, sb+ph)
    seg(c, (m, ay), (m-dx, ay), max(1, th-1))
    seg(c, (m-dx, ay), (m-dx, int(s*.27)), max(1, th-1))
    fcircle(c, m-dx, int(s*.21), max(2, s//10))
    seg(c, (m, ay), (m+dx, ay), max(1, th-1))
    seg(c, (m+dx, ay), (m+dx, int(s*.27)), max(1, th-1))
    sq = max(2, s//9)
    frect(c, m+dx-sq, int(s*.21)-sq, m+dx+sq, int(s*.21)+sq)
    return c


def icon_unknown(s: int) -> np.ndarray:
    c  = blank(s)
    m  = s // 2
    th = max(2, s // 7)
    cv2.ellipse(c, (m, int(s*.34)), (int(s*.22), int(s*.20)),
                0, 180, 360, W, th, cv2.LINE_AA)
    frect(c, m-th//2, int(s*.44), m+th//2, int(s*.65))
    fcircle(c, m, int(s*.80), max(2, s//10))
    return c


# ─────────────────────────────────────────────────────────
#  Registry + keyword matcher
# ─────────────────────────────────────────────────────────

ICONS = {
    "os_linux":    icon_linux,
    "os_windows":  icon_windows,
    "os_arch":     icon_arch,
    "os_ubuntu":   icon_ubuntu,
    "os_fedora":   icon_fedora,
    "os_recovery": icon_recovery,
    "os_memtest":  icon_memtest,
    "os_usb":      icon_usb,
    "os_unknown":  icon_unknown,
}

KEYWORD_MAP = [
    (["arch"],                                        "os_arch"),
    (["ubuntu","kubuntu","xubuntu","lubuntu","mint"], "os_ubuntu"),
    (["fedora","rhel","centos","rocky","alma"],       "os_fedora"),
    (["windows","win10","win11","microsoft"],         "os_windows"),
    (["memtest","memory test"],                       "os_memtest"),
    (["recovery","rescue","repair"],                  "os_recovery"),
    (["usb","live"],                                  "os_usb"),
    (["linux","debian","manjaro","endeavour",
      "opensuse","void","gentoo","nixos","pop"],      "os_linux"),
]


def detect_icon(title: str) -> str:
    lo = title.lower()
    for keywords, name in KEYWORD_MAP:
        if any(k in lo for k in keywords):
            return name
    return "os_unknown"


def parse_grub_cfg(path: Path) -> list:
    text    = path.read_text(errors="replace")
    entries = re.findall(r"menuentry\s+'([^']+)'", text)
    entries += re.findall(r'menuentry\s+"([^"]+)"', text)
    return entries


# ─────────────────────────────────────────────────────────
#  Preview sheet
# ─────────────────────────────────────────────────────────

def write_preview(accent_hex: str, icons_dir: Path) -> None:
    ar, ag, ab = hex_to_rgb(accent_hex)
    SZ   = 48
    PAD  = 14
    COLS = 3
    names = list(ICONS.keys())
    ROWS  = math.ceil(len(names) / COLS)
    LABEL = 14

    cell  = SZ + PAD * 2
    W_px  = cell * COLS + PAD
    H_px  = (cell + LABEL) * ROWS + PAD

    sheet = np.full((H_px, W_px, 3), 30, dtype=np.uint8)

    for idx, name in enumerate(names):
        row = idx // COLS
        col = idx  % COLS
        x0  = col * cell + PAD
        y0  = row * (cell + LABEL) + PAD

        base   = ICONS[name](SZ)
        tinted = tint_icon(base, ar, ag, ab)

        alpha  = tinted[:, :, 3:4].astype(np.float32) / 255.0
        rgb    = tinted[:, :, :3].astype(np.float32)
        bg     = sheet[y0:y0+SZ, x0:x0+SZ].astype(np.float32)
        sheet[y0:y0+SZ, x0:x0+SZ] = np.clip(
            rgb * alpha + bg * (1 - alpha), 0, 255
        ).astype(np.uint8)

        label = name.replace("os_", "")
        fnt   = cv2.FONT_HERSHEY_SIMPLEX
        sc    = 0.30
        lw    = cv2.getTextSize(label, fnt, sc, 1)[0][0]
        cv2.putText(sheet, label,
                    (x0 + (SZ - lw)//2, y0 + SZ + LABEL - 2),
                    fnt, sc, (160, 160, 160), 1, cv2.LINE_AA)

    out = icons_dir / "_preview.png"
    cv2.imwrite(str(out), sheet)
    return out


# ─────────────────────────────────────────────────────────
#  Main generation
# ─────────────────────────────────────────────────────────

SIZES = [24, 48]


def generate_icons(accent_hex: str, theme_dir: Path,
                   grub_cfg=None) -> None:

    ar, ag, ab = hex_to_rgb(accent_hex)
    icons_dir  = theme_dir / "icons"
    icons_dir.mkdir(exist_ok=True)

    print(f"\n┌{'─'*51}┐")
    print( "│     grub-palette — Icon Tinter                  │")
    print(f"└{'─'*51}┘\n")
    print(f"  Accent  : {accent_hex}  (R={ar} G={ag} B={ab})")
    print(f"  Output  : {icons_dir}\n")

    for name, fn in ICONS.items():
        for size in SIZES:
            tinted = tint_icon(fn(size), ar, ag, ab)
            cv2.imwrite(str(icons_dir / f"{name}_{size}.png"), tinted)
        sizes_str = "  ".join(
            f"{s}×{s}({(icons_dir/f'{name}_{s}.png').stat().st_size}b)"
            for s in SIZES
        )
        print(f"  {name:16s}  {sizes_str}")

    preview = write_preview(accent_hex, icons_dir)
    print(f"\n  Preview → {preview}")

    if grub_cfg and grub_cfg.exists():
        entries = parse_grub_cfg(grub_cfg)
        if entries:
            print(f"\n  Detected boot entries in grub.cfg:")
            for t in entries:
                print(f"    \"{t}\"  →  {detect_icon(t)}.png")
    else:
        print(f"\n  Pass --grub-cfg /boot/grub/grub.cfg to auto-detect")
        print(f"  which icons map to your boot entries.")

    print(f"""
  theme.txt boot_menu block needs:
    icon_width  = 24
    icon_height = 24

  GRUB matches icons by --class in menuentry:
    menuentry "Arch Linux" --class arch {{ ... }}
                                  ^^^^ → icons/os_arch_24.png
""")


# ─────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="GRUB icon tinter — Phase 5")
    p.add_argument("--palette",   required=True)
    p.add_argument("--theme-dir", default="./grub-theme-output")
    p.add_argument("--grub-cfg",  default=None)
    args = p.parse_args()

    with open(args.palette) as f:
        palette = json.load(f)

    roles      = {e["role"]: e["hex"] for e in palette["palette"]}
    accent_hex = roles.get("Accent", "#5588FF")
    theme_dir  = Path(args.theme_dir)
    grub_cfg   = Path(args.grub_cfg) if args.grub_cfg else None

    generate_icons(accent_hex, theme_dir, grub_cfg)


if __name__ == "__main__":
    main()
