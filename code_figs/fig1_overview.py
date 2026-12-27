"""Export Figure 1 from ext_svg/fig1_overview.svg to figs_paper/fig1_overview.pdf.

Edit the SVG in Inkscape and run this script from any working directory.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile

import fitz


SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE = SCRIPT_DIR / "ext_svg" / "fig1_overview.svg"
OUTPUT = SCRIPT_DIR.parent / "figs_paper" / "fig1_overview.pdf"


def main():
    inkscape = shutil.which("inkscape") or "/Applications/Inkscape.app/Contents/MacOS/inkscape"
    if not Path(inkscape).is_file():
        raise SystemExit("Install Inkscape or add it to PATH to export Figure 1.")

    OUTPUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        drawing = Path(tmp) / "drawing.pdf"
        subprocess.run([inkscape, str(SOURCE), "--export-area-drawing", "--export-type=pdf",
                        f"--export-filename={drawing}"], check=True)

        # Inkscape versions differ in rounding the drawing bounds. Keep the paper's
        # original page dimensions in points, with selectable text and vector paths.
        result = Path(tmp) / OUTPUT.name
        with fitz.open(drawing) as source, fitz.open() as document:
            page = document.new_page(width=497, height=489)
            page.show_pdf_page(page.rect, source, 0, keep_proportion=False)
            document.save(result, deflate=True)
        result.replace(OUTPUT)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
