"""Draw the five avatar reactions into assets/avatar/<expression>.png (our own artwork).

One round character, five expressions. Each is drawn at 4x and downsampled for smooth edges.
Usage: python scripts/make_avatars.py [--size 600 --out assets/avatar]
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SS = 4  # supersampling factor
FACE, OUTLINE, DARK = "#FFD45C", "#3A2E1F", "#2B211A"
MOUTH, TONGUE, BLUSH, TEAR = "#7A2E22", "#F07C7C", (255, 120, 140, 90), "#8CC8F5"
BACKGROUND = {"happy": "#FFF1C9", "sad": "#DCEBFA", "angry": "#FBDAD3",
              "surprised": "#EADFF7", "neutral": "#ECECEC"}
FACE_COLOR = {"angry": "#F9A273"}  # flushed; everyone else uses FACE
LINE = 12


def bez(*pts, n=64):
    """Quadratic or cubic Bezier through control points (600-unit coordinates) -> polyline."""
    out = []
    for i in range(n + 1):
        t = i / n
        if len(pts) == 3:
            (x0, y0), (x1, y1), (x2, y2) = pts
            x = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * x1 + t ** 2 * x2
            y = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * y1 + t ** 2 * y2
        else:
            (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts
            x = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t ** 2 * x2 + t ** 3 * x3
            y = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t ** 2 * y2 + t ** 3 * y3
        out.append((x, y))
    return out


class Canvas:
    def __init__(self, size: int, bg: str):
        self.k = size * SS / 600
        self.img = Image.new("RGBA", (size * SS, size * SS), bg)
        self.d = ImageDraw.Draw(self.img)

    def s(self, pts):
        return [(x * self.k, y * self.k) for x, y in pts]

    def box(self, cx, cy, rx, ry):
        return [(cx - rx) * self.k, (cy - ry) * self.k, (cx + rx) * self.k, (cy + ry) * self.k]

    def stroke(self, pts, width=LINE, color=OUTLINE):
        p = self.s(pts)
        w = width * self.k
        self.d.line(p, fill=color, width=round(w), joint="curve")
        for x, y in (p[0], p[-1]):  # round caps
            self.d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=color)

    def ellipse(self, cx, cy, rx, ry, fill=None, outline=None, width=LINE):
        self.d.ellipse(self.box(cx, cy, rx, ry), fill=fill, outline=outline,
                       width=round(width * self.k) if outline else 0)

    def polygon(self, pts, fill=None, outline=None, width=LINE):
        self.d.polygon(self.s(pts), fill=fill)
        if outline:
            self.stroke(pts + pts[:1], width, outline)

    def overlay(self, draw_fn):
        """Draw semi-transparent shapes on a separate layer, then blend it in."""
        layer = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        draw_fn(ImageDraw.Draw(layer))
        self.img = Image.alpha_composite(self.img, layer)
        self.d = ImageDraw.Draw(self.img)

    def clipped(self, mask_pts, draw_fn):
        """Draw with draw_fn, keeping only what falls inside the polygon mask_pts."""
        layer = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        draw_fn(ImageDraw.Draw(layer))
        mask = Image.new("L", self.img.size, 0)
        ImageDraw.Draw(mask).polygon(self.s(mask_pts), fill=255)
        layer.putalpha(Image.composite(layer.getchannel("A"), mask, mask))
        self.img = Image.alpha_composite(self.img, layer)
        self.d = ImageDraw.Draw(self.img)


def font(px):
    for name in ["Avenir Next.ttc", "Helvetica.ttc", "Arial.ttf", "DejaVuSans-Bold.ttf"]:
        for folder in ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
                       "C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu"]:
            try:
                return ImageFont.truetype(f"{folder}/{name}", px)
            except OSError:
                continue
    return ImageFont.load_default(px)


def face(c: Canvas, expr: str):
    c.ellipse(300, 285, 200, 200, fill=FACE_COLOR.get(expr, FACE), outline=OUTLINE, width=14)
    k = c.k
    c.overlay(lambda d: d.ellipse([170 * k, 130 * k, 290 * k, 210 * k], fill=(255, 255, 255, 70)))


def dot_eyes(c, rx=17, ry=24, dy=0):
    for x in (228, 372):
        c.ellipse(x, 258 + dy, rx, ry, fill=DARK)
        c.ellipse(x + 6, 250 + dy, 6, 7, fill="white")


def blush(c, alpha=90):
    k = c.k
    c.overlay(lambda d: [d.ellipse([(x - 30) * k, 292 * k, (x + 30) * k, 318 * k], fill=BLUSH[:3] + (alpha,))
                         for x in (172, 428)])


def draw_happy(c):
    for x in (228, 372):  # closed, smiling eyes
        c.stroke(bez((x - 28, 266), (x, 226), (x + 28, 266)), 13)
    c.stroke(bez((198, 192), (228, 172), (258, 186)), 11)
    c.stroke(bez((342, 186), (372, 172), (402, 192)), 11)
    blush(c)
    mouth = bez((205, 330), (300, 350), (395, 330))[:-1] + bez((395, 330), (380, 460), (220, 460), (205, 330))
    c.polygon(mouth, fill=MOUTH)
    c.clipped(mouth, lambda d: d.ellipse([245 * c.k, 400 * c.k, 355 * c.k, 480 * c.k], fill=TONGUE))
    c.stroke(mouth + mouth[:1], 12)


def draw_sad(c):
    dot_eyes(c, 16, 20, dy=8)
    c.stroke([(198, 212), (258, 190)], 11)   # inner ends raised
    c.stroke([(342, 190), (402, 212)], 11)
    c.stroke(bez((240, 392), (300, 330), (360, 392)), 12)
    tear = bez((218, 292), (196, 330), (204, 352), (218, 352)) + bez((218, 352), (232, 352), (240, 330), (218, 292))
    c.polygon(tear, fill=TEAR, outline=OUTLINE, width=6)


def draw_angry(c):
    for x in (228, 372):  # eyes cut off on top by the lowered brows
        c.d.chord(c.box(x, 252, 20, 22), 0, 180, fill=DARK)
    c.stroke([(190, 192), (262, 228)], 16)
    c.stroke([(338, 228), (410, 192)], 16)
    c.d.rounded_rectangle(c.box(300, 372, 62, 22), radius=10 * c.k, fill="white",
                          outline=OUTLINE, width=round(10 * c.k))
    c.stroke([(240, 372), (360, 372)], 6)
    for x in (270, 300, 330):
        c.stroke([(x, 354), (x, 390)], 6)
    # anger mark, top right
    cx, cy = 478, 92
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        c.stroke(bez((cx + sx * 10, cy + sy * 34), (cx + sx * 10, cy + sy * 10), (cx + sx * 34, cy + sy * 10)),
                 9, "#D93A2B")


def draw_surprised(c):
    for x in (228, 372):
        c.ellipse(x, 252, 32, 38, fill="white", outline=OUTLINE, width=9)
        c.ellipse(x, 256, 15, 17, fill=DARK)
        c.ellipse(x + 5, 250, 5, 5, fill="white")
    c.stroke(bez((192, 182), (222, 148), (262, 166)), 11)
    c.stroke(bez((338, 166), (378, 148), (408, 182)), 11)
    c.ellipse(300, 385, 32, 42, fill=MOUTH, outline=OUTLINE, width=11)


def draw_neutral(c):
    dot_eyes(c)
    c.stroke([(200, 200), (258, 200)], 11)
    c.stroke([(342, 200), (400, 200)], 11)
    c.stroke([(255, 372), (345, 372)], 12)


DRAW = {"happy": draw_happy, "sad": draw_sad, "angry": draw_angry,
        "surprised": draw_surprised, "neutral": draw_neutral}


def render(expr: str, size: int) -> Image.Image:
    c = Canvas(size, BACKGROUND[expr])
    face(c, expr)
    DRAW[expr](c)
    f = font(round(40 * c.k))
    label = expr.capitalize()
    w = c.d.textlength(label, font=f)
    c.d.text(((600 * c.k - w) / 2, 515 * c.k), label, font=f, fill=OUTLINE)
    return c.img.convert("RGB").resize((size, size), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=600)
    ap.add_argument("--out", default="assets/avatar")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for expr in DRAW:
        render(expr, args.size).save(out / f"{expr}.png")
        print(f"wrote {out / expr}.png")


if __name__ == "__main__":
    main()
