#!/usr/bin/env python3
"""
grub-palette — Phase 4: Font Converter
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Converts a TTF/OTF font into GRUB .pf2 bitmap font files.

Strategy:
  1. Try grub-mkfont (fastest, most accurate — uses system GRUB tooling)
  2. Fall back to pure Python: freetype-py rasterizes glyphs,
     we write the .pf2 binary format manually.

Auto-sizes based on target resolution height:
  ≤ 720p  → body=14  title=20  hint=12
     1080p → body=16  title=24  hint=13
     1440p → body=20  title=30  hint=16
     4K+   → body=28  title=42  hint=22

Outputs:
  <theme-dir>/font_body.pf2
  <theme-dir>/font_title.pf2
  <theme-dir>/font_hint.pf2
  + patches theme.txt with correct font names

Usage:
  python3 font_conv.py \\
      --font  /path/to/Font.ttf \\
      --resolution 1920x1080 \\
      --theme-dir ./grub-theme-output

Dependencies (Python fallback):
  pip install freetype-py fonttools
"""

import argparse
import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path


# ─────────────────────────────────────────────────────────
#  Auto-size table
# ─────────────────────────────────────────────────────────

def auto_sizes(res_h: int) -> dict[str, int]:
    """Return {body, title, hint} point sizes for a given height."""
    if   res_h <= 720:  return {"body": 14, "title": 20, "hint": 12}
    elif res_h <= 1080: return {"body": 16, "title": 24, "hint": 13}
    elif res_h <= 1440: return {"body": 20, "title": 30, "hint": 16}
    else:               return {"body": 28, "title": 42, "hint": 22}


# ─────────────────────────────────────────────────────────
#  .pf2 binary format writer (pure Python fallback)
# ─────────────────────────────────────────────────────────
#
#  PF2 file layout:
#    FILE section   — magic + version
#    FONT section   — family, weight, slant, size, max_width/height, ascent, descent
#    NAME section   — display name string
#    CHIX section   — character index table (code + offset per glyph)
#    DATA section   — glyph bitmaps, each prefixed with width/height/x_offset/y_offset/device_width
#
#  All integers big-endian. Section tags are 4-byte ASCII.
#  Reference: grub2/grub-core/font/font.c

GLYPHS_ASCII = list(range(32, 127))   # Basic Latin — covers all GRUB UI text


def _section(tag: str, data: bytes) -> bytes:
    """Wrap data in a PF2 section: 4-byte tag + 4-byte length + data."""
    assert len(tag) == 4
    return tag.encode() + struct.pack(">I", len(data)) + data


def _render_glyph(face, codepoint: int):
    """
    Render one glyph using freetype.
    Returns (bitmap_bytes, width, height, bearing_x, bearing_y, advance) or None.
    """
    import freetype
    try:
        face.load_char(chr(codepoint),
                       freetype.FT_LOAD_RENDER | freetype.FT_LOAD_TARGET_MONO)
    except Exception:
        return None

    bm = face.glyph.bitmap
    w  = bm.width
    h  = bm.rows

    if w == 0 or h == 0:
        # Space / invisible glyph — still need a valid entry
        adv = face.glyph.advance.x >> 6
        return (b"", 0, 0,
                face.glyph.bitmap_left,
                face.glyph.bitmap_top,
                adv)

    # freetype MONO bitmap: 1 bit per pixel, MSB first, rows padded to bytes
    pitch = bm.pitch  # bytes per row (may be negative)
    raw   = bytes(bm.buffer)

    # Unpack bits → 1-byte-per-pixel array, then re-pack as PF2 expects
    # PF2 uses the same mono format freetype gives us — just copy pitch×rows
    # (PF2 row stride = ceil(width/8) bytes, same as FT_LOAD_TARGET_MONO)
    pf2_pitch = (w + 7) // 8
    bitmap    = bytearray(pf2_pitch * h)

    for row in range(h):
        src_off = row * abs(pitch)
        dst_off = row * pf2_pitch
        src_row = raw[src_off: src_off + pf2_pitch]
        bitmap[dst_off: dst_off + len(src_row)] = src_row

    adv = face.glyph.advance.x >> 6
    return (bytes(bitmap), w, h,
            face.glyph.bitmap_left,
            face.glyph.bitmap_top,
            adv)


def write_pf2(ttf_path: Path, size_pt: int, out_path: Path) -> str:
    """
    Convert TTF → .pf2 using pure Python.
    Returns the GRUB font name string (for use in theme.txt).
    """
    import freetype
    from fontTools.ttLib import TTFont

    # ── Get font family name from TTF metadata ────────────
    tt    = TTFont(str(ttf_path))
    names = tt["name"]

    def get_name(name_id):
        rec = names.getDebugName(name_id)
        return rec if rec else ""

    family  = get_name(1) or ttf_path.stem
    style   = get_name(2) or "Regular"
    tt.close()

    grub_font_name = f"{family} {style} {size_pt}"

    # ── Rasterize glyphs with freetype ───────────────────
    face = freetype.Face(str(ttf_path))
    face.set_pixel_sizes(0, size_pt)

    metrics = face.size
    ascent  = metrics.ascender  >> 6
    descent = -(metrics.descender >> 6)   # descender is negative in FT

    glyphs    = {}
    max_w     = 0
    max_h     = 0

    for cp in GLYPHS_ASCII:
        result = _render_glyph(face, cp)
        if result is None:
            continue
        bm, w, h, bx, by, adv = result
        glyphs[cp] = (bm, w, h, bx, by, adv)
        max_w = max(max_w, w)
        max_h = max(max_h, h)

    # ── Build DATA section ────────────────────────────────
    # Each glyph record:
    #   uint16 width, uint16 height,
    #   int16  x_offset, int16 y_offset,
    #   uint16 device_width
    #   <bitmap bytes>
    data_buf     = bytearray()
    chix_entries = {}   # codepoint → byte offset inside DATA payload

    for cp in sorted(glyphs):
        bm, w, h, bx, by, adv = glyphs[cp]
        chix_entries[cp] = len(data_buf)
        data_buf += struct.pack(">HHhhH", w, h, bx, by, adv)
        data_buf += bm

    # ── Build CHIX section ────────────────────────────────
    # Each entry: uint32 codepoint + uint8 storage_flags + uint32 offset
    # storage_flags = 0 (uncompressed)
    chix_buf = bytearray()
    for cp in sorted(chix_entries):
        chix_buf += struct.pack(">IBi", cp, 0, chix_entries[cp])
        # Note: PF2 spec uses unsigned offset into DATA section payload

    # ── Build FONT metadata section ───────────────────────
    # Fields: point_size(uint16), max_width(uint16), max_height(uint16),
    #         ascent(int16), descent(int16)
    font_buf = struct.pack(">HHHhh",
                           size_pt, max_w, max_h, ascent, descent)

    # ── Build NAME section ────────────────────────────────
    name_buf = grub_font_name.encode("utf-8") + b"\x00"

    # ── Assemble file ─────────────────────────────────────
    # FILE section magic
    file_magic = b"PFF2\x00\x00\x00\x04FILE"   # tag=FILE, length=4, version=4 (0x00000004 big-endian... )
    # Actually the very first thing in PF2 is the magic string then sections:
    pf2_magic = b"PFF2"

    sections  = pf2_magic
    sections += _section("NAME", name_buf)
    sections += _section("FONT", font_buf)
    sections += _section("CHIX", bytes(chix_buf))
    sections += _section("DATA", bytes(data_buf))

    out_path.write_bytes(sections)
    return grub_font_name


# ─────────────────────────────────────────────────────────
#  grub-mkfont wrapper (primary path)
# ─────────────────────────────────────────────────────────

def try_grub_mkfont(ttf_path: Path, size_pt: int,
                    out_path: Path, font_name: str) -> bool:
    """
    Try to run grub-mkfont. Returns True on success.
    grub-mkfont -s SIZE -n "NAME" -o out.pf2 font.ttf
    """
    binary = shutil.which("grub-mkfont") or shutil.which("grub2-mkfont")
    if not binary:
        return False

    cmd = [binary, "-s", str(size_pt),
           "-n", font_name,
           "-o", str(out_path),
           str(ttf_path)]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        return result.returncode == 0
    except Exception:
        return False


# ─────────────────────────────────────────────────────────
#  Font name extractor (shared)
# ─────────────────────────────────────────────────────────

def get_font_family(ttf_path: Path) -> tuple[str, str]:
    """Returns (family, style) from TTF name table."""
    try:
        from fontTools.ttLib import TTFont
        tt  = TTFont(str(ttf_path))
        fam = tt["name"].getDebugName(1) or ttf_path.stem
        sty = tt["name"].getDebugName(2) or "Regular"
        tt.close()
        return fam, sty
    except Exception:
        return ttf_path.stem, "Regular"


# ─────────────────────────────────────────────────────────
#  theme.txt patcher
# ─────────────────────────────────────────────────────────

def patch_theme_txt(theme_dir: Path, sizes: dict[str, int],
                    family: str, style: str) -> None:
    """
    Replace font references in theme.txt with the new .pf2 names.
    Handles both terminal-font and font= inside component blocks.
    """
    theme_path = theme_dir / "theme.txt"
    if not theme_path.exists():
        print(f"  ℹ  theme.txt not found at {theme_path} — skipping patch.")
        return

    body_name  = f"{family} {style} {sizes['body']}"
    title_name = f"{family} {style} {sizes['title']}"
    hint_name  = f"{family} {style} {sizes['hint']}"

    text = theme_path.read_text()
    original = text

    # terminal-font line
    text = re.sub(r'terminal-font:\s*"[^"]*"',
                  f'terminal-font: "{body_name}"', text)

    # font= lines — distinguish by context heuristic:
    #   title label (contains "Choose" or title= line nearby) → title font
    #   hint label  (contains "navigate" or "hint")           → hint font
    #   everything else                                        → body font

    def replace_font_line(m):
        ctx = text[max(0, m.start()-300): m.start()]
        if re.search(r'text\s*=\s*"[^"]*(?:Choose|Select|Boot)', ctx, re.I):
            name = title_name
        elif re.search(r'text\s*=\s*"[^"]*(?:navigate|Enter|↑|hint)', ctx, re.I):
            name = hint_name
        else:
            name = body_name
        return f'font   = "{name}"'

    text = re.sub(r'font\s*=\s*"[^"]*"', replace_font_line, text)

    # item_font lines → body
    text = re.sub(r'item_font\s*=\s*"[^"]*"',
                  f'item_font        = "{body_name}"', text)

    # text_color font line in progress_bar → hint
    text = re.sub(r'(text_color.*\n.*?)font\s*=\s*"[^"]*"',
                  lambda m: m.group(0).replace(
                      re.search(r'font\s*=\s*"[^"]*"', m.group(0)).group(),
                      f'font             = "{hint_name}"'),
                  text)

    if text != original:
        theme_path.write_text(text)
        print(f"  Patched theme.txt with new font names.")
    else:
        print(f"  theme.txt already up to date.")


# ─────────────────────────────────────────────────────────
#  Main converter
# ─────────────────────────────────────────────────────────

def convert_font(ttf_path: Path, size_pt: int,
                 role: str, theme_dir: Path) -> str:
    """
    Convert font at given size, save as font_{role}.pf2.
    Returns the GRUB font name string.
    """
    out_path   = theme_dir / f"font_{role}.pf2"
    family, style = get_font_family(ttf_path)
    font_name  = f"{family} {style} {size_pt}"

    # ── Try grub-mkfont first ─────────────────────────────
    if try_grub_mkfont(ttf_path, size_pt, out_path, font_name):
        print(f"  [grub-mkfont] font_{role}.pf2  ({size_pt}pt)  ✔")
        return font_name

    # ── Fall back to Python ───────────────────────────────
    print(f"  [python-pf2]  font_{role}.pf2  ({size_pt}pt)  …")
    actual_name = write_pf2(ttf_path, size_pt, out_path)
    sz = out_path.stat().st_size
    print(f"               → {out_path.name}  ({sz:,} bytes)  ✔")
    return actual_name


# ─────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="GRUB font converter — Phase 4"
    )
    parser.add_argument("--font",        required=True,
                        help="TTF or OTF font file")
    parser.add_argument("--resolution",  default="1920x1080",
                        help="Target resolution, e.g. 1920x1080")
    parser.add_argument("--theme-dir",   default="./grub-theme-output",
                        help="Theme folder to write .pf2 files into")
    parser.add_argument("--sizes",       default=None,
                        help='Override sizes as JSON: \'{"body":16,"title":24,"hint":13}\'')
    args = parser.parse_args()

    ttf_path   = Path(args.font)
    theme_dir  = Path(args.theme_dir)

    if not ttf_path.exists():
        print(f"Error: font not found: {ttf_path}", file=sys.stderr)
        sys.exit(1)

    theme_dir.mkdir(parents=True, exist_ok=True)

    # ── Sizes ─────────────────────────────────────────────
    if args.sizes:
        sizes = json.loads(args.sizes)
    else:
        _, res_h = (int(x) for x in args.resolution.lower().split("x"))
        sizes    = auto_sizes(res_h)

    family, style = get_font_family(ttf_path)

    print(f"\n┌{'─'*49}┐")
    print(f"│     grub-palette — Font Converter              │")
    print(f"└{'─'*49}┘\n")
    print(f"  Font       : {ttf_path.name}")
    print(f"  Family     : {family} {style}")
    print(f"  Resolution : {args.resolution}")
    print(f"  Sizes      : body={sizes['body']}  title={sizes['title']}  hint={sizes['hint']}\n")
    print(f"  Converting…")

    # ── Convert all three roles ───────────────────────────
    names = {}
    for role in ("body", "title", "hint"):
        names[role] = convert_font(ttf_path, sizes[role], role, theme_dir)

    # ── Patch theme.txt ───────────────────────────────────
    patch_theme_txt(theme_dir, sizes, family, style)

    # ── Summary ───────────────────────────────────────────
    print(f"\n  Font names for theme.txt:")
    for role, name in names.items():
        print(f"    {role:8s} → \"{name}\"")

    print(f"\n  Files written to {theme_dir}:")
    for role in ("body", "title", "hint"):
        p = theme_dir / f"font_{role}.pf2"
        if p.exists():
            print(f"    font_{role}.pf2  ({p.stat().st_size:,} bytes)")

    print()


if __name__ == "__main__":
    main()
