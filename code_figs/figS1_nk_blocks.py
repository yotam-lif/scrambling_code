"""Draw the cyclic NK interaction blocks for Fig. S1 and export them with Inkscape.

Run from anywhere with --png for an additional 300 dpi preview. The SVG is
generated in a temporary directory. No external artwork is required.
"""

import argparse
from math import cos, radians, sin
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


OUTPUT = Path(__file__).resolve().parents[1] / "figs_paper"
K = 4
RING_SITES = 18
GREEN = "#318574"
GREY = "#6f777c"
DARK = "#253e4a"
BLOCK_COLORS = ("#c18636", "#9b70a4", "#507dab", GREEN)


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def text(parent, x, y, size, *parts, anchor="middle", **attrs):
    """Assemble a label from plain strings and styled (string, attributes) spans."""
    node = element(parent, "text", x=x, y=y, font_size=f"{size}px", text_anchor=anchor, **attrs)
    for part in parts:
        if isinstance(part, str):
            if len(node):
                node[-1].tail = (node[-1].tail or "") + part
            else:
                node.text = (node.text or "") + part
        else:
            value, style = part
            element(node, "tspan", **style).text = value


def italic(value):
    return value, {"font_style": "italic"}


def sub(value):
    return value, {"font_style": "italic", "baseline_shift": "sub", "font_size": "70%"}


def draw_ring(panel):
    """Draw a band around K+1 consecutive loci, with a rounded cap at each end."""
    ring = element(panel, "g", id="circular-diagram", transform="translate(0,-39)")
    radius, half_width = 135, 25
    start = 5
    end = start + K

    def point(site, r=radius):
        angle = radians(-90 + (site - 2) * 360 / RING_SITES)
        return round(206 + r * cos(angle), 3), round(246 + r * sin(angle), 3)

    def xy(site, r):
        x, y = point(site, r)
        return f"{x},{y}"

    outer, inner = radius + half_width, radius - half_width
    band = (f"M {xy(start, outer)} A {outer},{outer} 0 0 1 {xy(end, outer)} "
            f"{half_width},{half_width} 0 0 1 {xy(end, inner)} "
            f"{inner},{inner} 0 0 0 {xy(start, inner)} "
            f"{half_width},{half_width} 0 0 1 {xy(start, outer)} Z")
    element(ring, "path", id="block-a", d=band, fill="#e2f0ec", stroke=GREEN, stroke_width=2.3)
    element(ring, "circle", cx=206, cy=246, r=radius, fill="none", stroke="#a8afb4", stroke_width=2)
    labels = {1: ("1",), start: (italic("a"),), end: (italic("a"), "+", italic("K")),
              RING_SITES: (italic("N"),)}
    for site in range(1, RING_SITES + 1):
        x, y = point(site)
        element(ring, "circle", id=f"ring-site-{site}", cx=x, cy=y, r=21 if site == end else 18,
                fill="white", stroke=GREEN if start <= site <= end else GREY, stroke_width=2)
        if site in labels:
            text(ring, x, y + 6.5, 19, *labels[site])
    text(ring, 206, 250.99167, 24, italic("K"), f" = {K}")
    text(ring, 398, 275, 25, italic("B"), sub("a"), fill="#277464")
    element(ring, "path", d="M 377,267 H 364", stroke=GREEN, stroke_width=1.7, fill="none")
    text(panel, 206, 391.00702, 23, italic("B"), sub("a"), " = {", italic("a"), ", ",
         italic("a"), "+1, …, ", italic("a"), "+", italic("K"), "}")


def draw_pair(panel, distance, y):
    """A block starting at s covers both sites exactly when j-K <= s <= i."""
    far = distance == K
    name = "far" if far else "near"
    row = element(panel, "g", id=f"{name}-pair", transform=f"translate(0,{y})")
    i, j = K, K + distance
    step = 42

    def x(site):
        return 486 + step * site

    text(row, 478, -30.01251 if far else -86.00842, 21, "|j - i| = " + ("K" if far else "1"),
         anchor="start", font_style="italic")
    for start in range(j - K, i + 1):
        offset = i - start
        half_height = 30 if far else 33 + 15 * offset
        color = BLOCK_COLORS[-1 - offset]
        element(row, "rect", id=f"{name}-block-{start}", x=x(start) - 22, y=-half_height,
                width=K * step + 44, height=2 * half_height, rx=4, fill="none",
                stroke=color, stroke_width=2.1)
        label_x = x(start + K) + 17
        if not far and offset == 0:
            label_x = 824.00702  # Original inset to clear the next block label.
        text(row, label_x, -half_height - 8, 20, italic("B"), sub(f"i−{offset}" if offset else "i"),
             anchor="end", fill=color)

    element(row, "path", d="M 466,0 H 884", fill="none", stroke="#a8afb4", stroke_width=2)
    for side in (453, 897):
        text(row, side, 6, 21, "…", fill=GREY)
    for site in range(2 * K + 2):
        marked = site in (i, j)
        element(row, "circle", id=f"{name}-site-{site}", cx=x(site), cy=0, r=15,
                fill=DARK if marked else "white", stroke=DARK if marked else "#879096",
                stroke_width=1.9)
        if marked:
            text(row, x(site), 6, 20, italic("i" if site == i else "j"), fill="white")
    if far:
        text(row, 865.04633, 66.97223, 23, italic("m"), sub("ij"), " = 1")
    else:
        text(row, 859.04913, 60.97473, 23, italic("m"), sub("ij"), " = ", italic("K"))


def build_svg():
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="156.18698mm",
                      height="69.73544105mm", viewBox="0 0 885.05956 395.16748", fill="#20252a")
    root.set("font-family", "Arial, Helvetica, sans-serif")
    element(root, "title").text = "Figure S1. Interaction blocks and shared blocks in the cyclic NK model"
    drawing = element(root, "g", transform="translate(-20,-15.672852)")
    a = element(drawing, "g", id="panel-a")
    text(a, 22.998611, 37.998611, 27, "A", anchor="start", font_weight="bold")
    draw_ring(a)
    b = element(drawing, "g", id="panel-b")
    text(b, 442, 37.998611, 27, "B", anchor="start", font_weight="bold")
    draw_pair(b, K, 120)
    draw_pair(b, 1, 313)
    return ET.ElementTree(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", action="store_true", help="also export a 300-dpi PNG")
    args = parser.parse_args()
    inkscape = shutil.which("inkscape") or "/Applications/Inkscape.app/Contents/MacOS/inkscape"
    if not Path(inkscape).is_file():
        parser.error("Inkscape is required. Install it or add it to PATH.")

    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        source = Path(tmp) / "figS1_nk_blocks.svg"
        build_svg().write(source, encoding="utf-8", xml_declaration=True)
        for fmt in (["pdf", "png"] if args.png else ["pdf"]):
            result = source.with_suffix(f".{fmt}")
            subprocess.run([inkscape, str(source), f"--export-type={fmt}",
                            f"--export-filename={result}", "--export-area-page",
                            "--export-background=white", "--export-background-opacity=1",
                            "--export-dpi=300", "--export-text-to-path"], check=True)
            target = OUTPUT / result.name
            result.replace(target)
            print(f"Saved: {target}")


if __name__ == "__main__":
    main()
