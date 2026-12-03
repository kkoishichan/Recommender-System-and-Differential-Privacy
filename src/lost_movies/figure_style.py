"""Shared figure style for the showcase: ET Book on white, with the page's ink and accents."""

PAPER = "#F3EAD6"
INK = "#111111"
INK2 = "#3A3A3A"
MUTED = "#6A6A66"
GRID = "#E8E6DC"
EDGE = "#B9B6AC"
PRUSSIAN = "#0B4F8A"
MIST = "#7FA7CC"
PINE = "#1F6E4A"
CARMINE = "#C1121F"
STONE = "#8A8880"
GRAPHITE = "#55554F"

# Archived exports keep their method footnotes; the showcase page draws the same figures without them.
FOOTNOTES = True


def family() -> list[str]:
    from .showcase import figure_font_family

    return figure_font_family()
