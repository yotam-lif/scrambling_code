r"""PDF output that does not rely on colour inheritance, for printing from Windows.

Matplotlib's PDF backend writes a repeated shape -- a ``plot``/``errorbar``/``scatter`` marker
or a hexbin hexagon -- ONCE, as a Form XObject with no colour of its own, and sets the fill
colour outside it before each placement, leaving the shape to inherit it.  That is valid PDF
and every Mac viewer draws it, but some Windows print paths drop the inherited colour and
fill with the PDF default, black: figs S1-S4 printed as solid black hexbins, with no purple
and no gradient.

:func:`inline_pdf_colors` makes the backend write every instance in place, each with its own
colour operator, which is what it already does whenever reuse would not save space.  The
figure looks identical; the file grows with the number of markers.
"""

from matplotlib.backend_bases import RendererBase
from matplotlib.backends import backend_pdf


def inline_pdf_colors():
    """Draw every marker and collection member inline in PDFs saved after this call."""
    backend_pdf.RendererPdf.draw_markers = RendererBase.draw_markers
    backend_pdf.RendererPdf.draw_path_collection = RendererBase.draw_path_collection
