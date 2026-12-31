"""Draw DeepClip artifact scores as a region x type heat map (SVG). Standard library only.

Usage: python render_artifact_map.py <artifacts.json> <out.svg>
<artifacts.json> holds the tool result's `artifacts` object: {region: {type: probability}}.
An existing <out.svg> is never overwritten.
"""

import json
import sys

REGIONS = ["face", "eyes", "nose", "mouth"]
TYPES = {"blur": "blur", "color": "color", "texture": "tex.", "structure": "str.", "blend": "blend"}
LOW, HIGH = (0xFD, 0xF1, 0xF1), (0xDC, 0x5B, 0x50)
LEFT, TOP, WIDTH, HEIGHT, GAP = 70, 28, 68, 48, 2


def color(value: float) -> str:
    value = min(max(value, 0.0), 1.0)
    return "#" + "".join(f"{round(a + (b - a) * value):02x}" for a, b in zip(LOW, HIGH))


def render(artifacts: dict[str, dict[str, float]]) -> str:
    width = LEFT + len(TYPES) * (WIDTH + GAP)
    height = TOP + len(REGIONS) * (HEIGHT + GAP) + 30
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#1b1f24" text-anchor="middle">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    for i, label in enumerate(TYPES.values()):
        parts.append(f'<text x="{LEFT + i * (WIDTH + GAP) + WIDTH / 2}" y="18">{label}</text>')
    for j, region in enumerate(REGIONS):
        y = TOP + j * (HEIGHT + GAP)
        parts.append(f'<text x="8" y="{y + 29}" text-anchor="start">{region}</text>')
        for i, kind in enumerate(TYPES):
            x = LEFT + i * (WIDTH + GAP)
            value = artifacts.get(region, {}).get(kind)
            fill = "#eeeeee" if value is None else color(value)
            score = "-" if value is None else f"{value:.2f}"
            parts.append(f'<rect x="{x}" y="{y}" width="{WIDTH}" height="{HEIGHT}" fill="{fill}"/>')
            parts.append(f'<text x="{x + WIDTH / 2}" y="{y + 29}">{score}</text>')
    parts.append(f'<text x="{width / 2}" y="{height - 10}">artifact map (region × type)</text></svg>')
    return "\n".join(parts)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8-sig") as f:
        svg = render(json.load(f))
    try:
        with open(sys.argv[2], "x", encoding="utf-8") as f:
            f.write(svg)
    except FileExistsError:
        sys.exit(f"{sys.argv[2]} already exists; choose another name")


if __name__ == "__main__":
    main()
