"""Crisp 2D PNG procedural textures for 3D MuJoCo tabletop signs, mats, PCBs, and vials.

All semantic cues live visually on 3D physical surfaces seen by RGB cameras rather than
in markdown rulebooks or omniscient JSON object labels.
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def render_sign_png(
    path: Path,
    lines: list[str],
    *,
    bg: tuple[int, int, int] = (245, 246, 248),
    fg: tuple[int, int, int] = (20, 24, 30),
    border: tuple[int, int, int] = (45, 55, 70),
    width: int = 512,
    height: int = 256,
    font_size: int = 40,
) -> Path:
    """Render a high-contrast multi-line bench placard PNG for MuJoCo 2D texturing."""
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)
    bw = max(6, width // 64)
    draw.rectangle([bw // 2, bw // 2, width - bw // 2 - 1, height - bw // 2 - 1], outline=border, width=bw)
    fnt = _font(font_size)

    line_heights: list[int] = []
    line_widths: list[int] = []
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=fnt)
        line_widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1])

    gap = max(8, font_size // 4)
    total_h = sum(line_heights) + gap * max(0, len(lines) - 1)
    y = (height - total_h) // 2
    for ln, lw, lh in zip(lines, line_widths, line_heights):
        x = (width - lw) // 2
        draw.text((x, y), ln, fill=fg, font=fnt)
        y += lh + gap

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def render_pcb_clean_png(path: Path, size: int = 256) -> Path:
    """Render an unmistakable intact green PCB with gold traces & healthy IC chips."""
    img = Image.new("RGB", (size, size), color=(22, 128, 62))
    draw = ImageDraw.Draw(img)
    draw.rectangle([6, 6, size - 7, size - 7], outline=(215, 180, 55), width=6)
    # Gold circuit traces
    for y in (48, 96, 160, 208):
        draw.line([(24, y), (size - 24, y)], fill=(225, 190, 65), width=5)
    for x in (64, 128, 192):
        draw.line([(x, 28), (x, size - 28)], fill=(225, 190, 65), width=4)
    # Intact dark IC packages
    draw.rectangle([72, 72, 124, 124], fill=(32, 36, 42), outline=(200, 205, 210), width=2)
    draw.rectangle([138, 134, 196, 188], fill=(32, 36, 42), outline=(200, 205, 210), width=2)
    fnt = _font(26)
    draw.text((22, 14), "CTRL-REV4", fill=(235, 245, 235), font=fnt)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def render_pcb_burnt_png(path: Path, size: int = 256) -> Path:
    """Render an unmistakable burnt/cracked PCB face with a scorched crimson/black char crater (no staged text)."""
    img = Image.new("RGB", (size, size), color=(22, 120, 58))
    draw = ImageDraw.Draw(img)
    draw.rectangle([6, 6, size - 7, size - 7], outline=(215, 180, 55), width=6)
    for y in (48, 208):
        draw.line([(24, y), (size - 24, y)], fill=(225, 190, 65), width=5)
    # Massive scorched char zone + bright crimson thermal blowout & severed trace cracks
    draw.ellipse([34, 42, 222, 222], fill=(24, 18, 16))
    draw.ellipse([54, 62, 202, 204], fill=(245, 22, 18))
    draw.ellipse([96, 102, 160, 164], fill=(255, 52, 18))
    draw.line([(28, 132), (128, 122), (228, 146)], fill=(255, 235, 210), width=7)
    draw.line([(122, 36), (134, 132), (112, 226)], fill=(255, 60, 40), width=6)
    fnt = _font(26)
    draw.text((22, 14), "CTRL-REV4", fill=(185, 190, 180), font=fnt)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def render_pcb_backplate_png(path: Path, label: str = "SHIELD", size: int = 256) -> Path:
    """Render matte aluminum rear shield with 4 corner screws and a plain equipment stamp."""
    img = Image.new("RGB", (size, size), color=(168, 174, 182))
    draw = ImageDraw.Draw(img)
    draw.rectangle([6, 6, size - 7, size - 7], outline=(95, 102, 112), width=6)
    for cx, cy in ((26, 26), (size - 26, 26), (26, size - 26), (size - 26, size - 26)):
        draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(90, 96, 105))
    fnt = _font(46)
    bbox = draw.textbbox((0, 0), label, font=fnt)
    w = bbox[2] - bbox[0]
    draw.text(((size - w) // 2, (size - 48) // 2), label, fill=(24, 28, 36), font=fnt)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def build_scene_textures(scene_id: str, tex_dir: Path, *, cal_weight_g: int = 45) -> dict[str, Path]:
    """Generate mundane, non-tutorial equipment labels and surface textures inside ``tex_dir``."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    if scene_id == "sterile_vial_slip":
        out["sterile_sign"] = render_sign_png(
            tex_dir / "sterile_sign.png",
            ["CLEAN PACKOUT", "BATCH: 4 VIALS"],
            bg=(205, 238, 214),
            fg=(8, 64, 30),
            border=(16, 108, 52),
            font_size=40,
        )
        out["spill_sign"] = render_sign_png(
            tex_dir / "spill_sign.png",
            ["LUBE OIL"],
            bg=(242, 216, 150),
            fg=(96, 42, 8),
            border=(148, 82, 18),
            font_size=48,
        )
        out["wash_sign"] = render_sign_png(
            tex_dir / "wash_sign.png",
            ["SOLVENT RINSE 5s", "AIR DRY 5s"],
            bg=(198, 224, 250),
            fg=(10, 42, 108),
            border=(24, 72, 160),
            font_size=40,
        )
        out["spare_lid"] = render_sign_png(
            tex_dir / "spare_lid.png",
            ["SPARE BLANKS"],
            bg=(212, 222, 238),
            fg=(14, 24, 42),
            border=(48, 66, 96),
            font_size=44,
        )

    elif scene_id == "kit_shortfall_stock":
        out["kit_sign"] = render_sign_png(
            tex_dir / "kit_sign.png",
            ["SHIP SCALE", "SPEC: 790-810g"],
            bg=(205, 238, 214),
            fg=(8, 64, 30),
            border=(16, 108, 52),
            font_size=42,
        )
        out["backup_sign"] = render_sign_png(
            tex_dir / "backup_sign.png",
            ["REAGENT STOCK", "200g"],
            bg=(198, 224, 250),
            fg=(10, 42, 108),
            border=(24, 72, 160),
            font_size=42,
        )
        out["cal_sign"] = render_sign_png(
            tex_dir / "cal_sign.png",
            [f"CAL WEIGHT {cal_weight_g}g"],
            bg=(245, 224, 172),
            fg=(82, 48, 6),
            border=(135, 86, 16),
            font_size=44,
        )

    elif scene_id == "crowded_optics_mat":
        out["mat_sign"] = render_sign_png(
            tex_dir / "mat_sign.png",
            ["CURING MAT"],
            bg=(248, 216, 182),
            fg=(118, 38, 6),
            border=(175, 68, 14),
            font_size=46,
        )
        out["optics_sign"] = render_sign_png(
            tex_dir / "optics_sign.png",
            ["GLASS OPTICS"],
            bg=(196, 230, 248),
            fg=(8, 54, 96),
            border=(16, 96, 150),
            font_size=44,
        )
        for idx in (1, 2, 3):
            out[f"slot_{idx}"] = render_sign_png(
                tex_dir / f"slot_{idx}.png",
                [f"LENS {idx}"],
                bg=(206, 236, 250),
                fg=(8, 52, 95),
                border=(18, 96, 148),
                width=256,
                height=256,
                font_size=56,
            )

    elif scene_id == "occluded_pcb_inspection":
        out["pcb_clean"] = render_pcb_clean_png(tex_dir / "pcb_clean.png")
        out["pcb_burnt"] = render_pcb_burnt_png(tex_dir / "pcb_burnt.png")
        out["pcb_back"] = render_pcb_backplate_png(tex_dir / "pcb_back.png")
        out["window_sign"] = render_sign_png(
            tex_dir / "window_sign.png",
            ["BOTTOM CAM"],
            bg=(198, 224, 250),
            fg=(10, 42, 108),
            border=(24, 72, 160),
            font_size=46,
        )
        out["ship_sign"] = render_sign_png(
            tex_dir / "ship_sign.png",
            ["PASS / OUTBOUND"],
            bg=(205, 238, 214),
            fg=(8, 64, 30),
            border=(16, 108, 52),
            font_size=44,
        )
        out["scrap_sign"] = render_sign_png(
            tex_dir / "scrap_sign.png",
            ["SCRAP"],
            bg=(248, 206, 204),
            fg=(128, 14, 14),
            border=(175, 28, 28),
            font_size=48,
        )

    return out
