"""Draw the fixed-pool example in Figure 3 as an accessible GitHub illustration."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ink, teal, rust, empty = "#142c40", "#00766d", "#b24b2a", "#dbe5e8"
masks = [
    ("Static", "Reuse the same subset", [[0, 5, 10]] * 4),
    (
        "RandomKV",
        "Sample independently",
        [[0, 5, 10], [0, 3, 9], [11, 7, 9], [10, 2, 6]],
    ),
    (
        "RotateKV",
        "Sample without replacement",
        [[0, 5, 10], [1, 3, 9], [4, 7, 11], [2, 6, 8]],
    ),
]
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 390" width="1080" height="390" role="img" aria-labelledby="title desc">',
    '<title id="title">GRACE-LM · Temporal sparse attention</title>',
    '<desc id="desc">Four queries, three reads per query, twelve remote positions. Static visits three distinct positions, RandomKV nine in this example, and RotateKV all twelve.</desc>',
    '<rect width="1080" height="390" rx="18" fill="#f4f8f8"/>',
    '<g font-family="Inter,Segoe UI,Arial,sans-serif">',
]


def label(x, y, txt, size, color=ink, weight=400):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{txt}</text>'
    )


def cell(x, y, c, width=20, height=21):
    svg.append(
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}" rx="2"/>'
    )


label(38, 48, "GRACE-LM", 32, ink, 800)
label(246, 47, "3 remote reads per query   /   12 positions in the pool", 21, "#45616d")
svg.append(
    '<path d="M38 72H1042 M359 97V317 M712 97V317 M38 336H1042" stroke="#c6d7dc"/>'
)
for panel, (name, note, rows) in enumerate(masks):
    x = 39 + panel * 353
    label(x, 122, name, 24, ink, 700)
    label(x, 148, note, 17, "#45616d")
    seen = set()
    for i, row in enumerate(rows):
        for j in range(12):
            c = (
                empty
                if j not in row
                else ink
                if i == 0
                else rust
                if j in seen
                else teal
            )
            cell(x + 25 * j, 170 + 28 * i, c)
        seen.update(row)
    label(x, 311, f"{len(seen)} / 12", 21, teal, 700)
    label(x + 83, 310, "distinct positions", 17)
for x, txt, color in [
    (39, "First query", ink),
    (269, "New position", teal),
    (544, "Revisit", rust),
    (768, "Unread at this query", empty),
]:
    cell(x, 354, color, 16, 16)
    label(x + 26, 368, txt, 17)
svg.append("</g></svg>")
(ROOT / "assets" / "access.svg").write_text("\n".join(svg) + "\n")
