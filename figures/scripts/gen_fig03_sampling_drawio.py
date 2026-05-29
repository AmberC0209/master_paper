#!/usr/bin/env python3
"""Generate draw.io XML for fig03_sampling_strategy."""

# Layout constants
CANVAS_W = 1200
CANVAS_H = 860

LABEL_W = 130       # left label column width
PANEL_X = LABEL_W + 10   # panel grid start x
PANEL_W = CANVAS_W - PANEL_X - 20  # panel grid width

BLOCK_W = 80
BLOCK_H = 50
COL_GAP = 10        # horizontal gap between blocks
ROW_GAP = 8         # vertical gap between sub-rows

N_COLS = 6
N_ROWS = 3          # sub-rows per strategy

# Column x positions (within panel, offset from PANEL_X)
col_xs = [PANEL_X + i * (BLOCK_W + COL_GAP) for i in range(N_COLS)]
# col_xs: 140, 230, 320, 410, 500, 590  → absolute x on canvas

LEGEND_H = 48
PANEL_SPACING = 20   # gap between panels

# Each panel: title area + 3 sub-rows
# sub-row content height = 3 * BLOCK_H + 2 * ROW_GAP = 166
# panel padding top/bottom = 14 each → panel_h = 166 + 28 = 194 → round to 200
SUB_CONTENT_H = N_ROWS * BLOCK_H + (N_ROWS - 1) * ROW_GAP  # 166
PANEL_PAD_V = 17
PANEL_H = SUB_CONTENT_H + 2 * PANEL_PAD_V  # 200

# Panel y-start positions
panel_ys = [
    LEGEND_H + 10,
    LEGEND_H + 10 + PANEL_H + PANEL_SPACING,
    LEGEND_H + 10 + 2 * (PANEL_H + PANEL_SPACING),
]

# Sub-row y positions within each panel (relative to panel top)
sub_row_ys_rel = [
    PANEL_PAD_V,
    PANEL_PAD_V + BLOCK_H + ROW_GAP,
    PANEL_PAD_V + 2 * (BLOCK_H + ROW_GAP),
]

# Strategy data
strategies = [
    {
        "name": "Uniform Random",
        "bold": False,
        "highlight": False,
        # 18 batches, read as 3 groups of 6
        "batches": list("CDCSDCSDCDSCDC") + list("SDSC"),
        # = C D C S D C | S D C D S C | D C S D S C
    },
    {
        "name": "Size-Weighted Random",
        "bold": False,
        "highlight": False,
        "batches": list("DCDDSDC") + list("DDCDSDC") + list("DDCD"),
        # D C D D S D | C D D C D S | D C D D C D
    },
    {
        "name": "Round-Robin\n（本文）",
        "bold": True,
        "highlight": True,
        "batches": list("CDSCDSCDSCDS") + list("CDSCDN"),
        # C D S C D S | C D S C D S | C D S C D S
    },
]

# Fix: precise batch sequences
strategies[0]["batches"] = list("C D C S D C S D C D S C D C S D S C".replace(" ", ""))
strategies[1]["batches"] = list("D C D D S D C D D C D S D C D D C D".replace(" ", ""))
strategies[2]["batches"] = list("C D S C D S C D S C D S C D S C D S".replace(" ", ""))

# Color map
COLOR_MAP = {
    "C": ("#4472C4", "#FFFFFF"),
    "D": ("#E07B39", "#FFFFFF"),
    "S": ("#5BA85A", "#FFFFFF"),
}

# Draw.io cell id counter
_id = 10

def new_id():
    global _id
    _id += 1
    return str(_id)

cells = []

def add_cell(value, style, x, y, w, h, vertex=True, edge=False, source=None, target=None):
    cid = new_id()
    geo_attrs = f'x="{x}" y="{y}" width="{w}" height="{h}"'
    if vertex:
        cells.append(
            f'<mxCell id="{cid}" value="{value}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry {geo_attrs} as="geometry" /></mxCell>'
        )
    elif edge:
        cells.append(
            f'<mxCell id="{cid}" value="{value}" style="{style}" edge="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry">'
            f'<mxPoint x="{source[0]}" y="{source[1]}" as="sourcePoint" />'
            f'<mxPoint x="{target[0]}" y="{target[1]}" as="targetPoint" />'
            f'</mxGeometry></mxCell>'
        )
    return cid

# ---- LEGEND ----
LEGEND_Y = 12
leg_total_w = 380
leg_x = (CANVAS_W - leg_total_w) // 2

# Legend background
add_cell("", "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#CCCCCC;strokeWidth=1;",
         leg_x - 15, LEGEND_Y, leg_total_w + 30, 34)

items = [
    ("C", "#4472C4", "Classification"),
    ("D", "#E07B39", "Detection"),
    ("S", "#5BA85A", "Segmentation"),
]
lx = leg_x
for sym, color, label in items:
    add_cell("", f"rounded=1;whiteSpace=wrap;html=1;fillColor={color};strokeColor=none;",
             lx, LEGEND_Y + 8, 18, 18)
    add_cell(label, "text;html=1;align=left;verticalAlign=middle;resizable=0;strokeColor=none;fillColor=none;"
             "fontFamily=Arial;fontSize=12;",
             lx + 22, LEGEND_Y + 6, 100, 22)
    lx += 130

# ---- PANELS ----
for pi, (strategy, panel_y) in enumerate(zip(strategies, panel_ys)):
    name = strategy["name"]
    highlight = strategy["highlight"]
    bold = strategy["bold"]
    batches = strategy["batches"]

    # Panel background
    if highlight:
        bg_style = (f"rounded=2;whiteSpace=wrap;html=1;fillColor=#EEF4FB;"
                    f"strokeColor=#4472C4;strokeWidth=2;")
    else:
        bg_style = "rounded=2;whiteSpace=wrap;html=1;fillColor=#F9F9F9;strokeColor=#CCCCCC;strokeWidth=1;"

    add_cell("", bg_style, PANEL_X - 10, panel_y, PANEL_W + 10, PANEL_H)

    # Panel label (left side, rotated)
    font_style = "fontStyle=1;" if bold else ""
    label_style = (f"text;html=1;align=center;verticalAlign=middle;resizable=0;"
                   f"strokeColor=none;fillColor=none;fontFamily=Arial;fontSize=13;"
                   f"{font_style}rotation=-90;")
    # Label positioned to the left of panel
    label_cx = PANEL_X - 10 - 80
    label_cy = panel_y + PANEL_H // 2 - 30
    add_cell(name.replace("\n", "&#xa;"), label_style, label_cx, label_cy, 100, 60)

    # Sub-row divider lines
    for ri in range(1, N_ROWS):
        div_y = panel_y + sub_row_ys_rel[ri] - ROW_GAP // 2 - 1
        cid = new_id()
        cells.append(
            f'<mxCell id="{cid}" value="" style="endArrow=none;dashed=1;strokeColor=#dddddd;strokeWidth=1;" '
            f'edge="1" parent="1">'
            f'<mxGeometry x="0" y="0" width="10" height="10" as="geometry">'
            f'<mxPoint x="{PANEL_X - 5}" y="{div_y}" as="sourcePoint" />'
            f'<mxPoint x="{PANEL_X + PANEL_W - 5}" y="{div_y}" as="targetPoint" />'
            f'</mxGeometry></mxCell>'
        )

    # Batch blocks
    for bi, sym in enumerate(batches[:18]):
        row = bi // N_COLS
        col = bi % N_COLS
        bx = col_xs[col]
        by = panel_y + sub_row_ys_rel[row]
        fill, fc = COLOR_MAP.get(sym, ("#888888", "#FFFFFF"))
        block_style = (f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor=none;"
                       f"fontColor={fc};fontFamily=Arial;fontSize=12;fontStyle=1;verticalAlign=middle;")
        add_cell(sym, block_style, bx, by, BLOCK_W, BLOCK_H)

# ---- X-AXIS LABELS ----
last_panel_y = panel_ys[2]
axis_y = last_panel_y + PANEL_H + 6
for ci in range(N_COLS):
    ax = col_xs[ci] + BLOCK_W // 2 - 10
    add_cell(str(ci + 1),
             "text;html=1;align=center;verticalAlign=top;resizable=0;strokeColor=none;fillColor=none;"
             "fontFamily=Arial;fontSize=11;fontColor=#555555;",
             ax, axis_y, 20, 18)

# Axis label text
axis_label_y = axis_y + 20
add_cell("Iteration Index (per sub-row)",
         "text;html=1;align=center;verticalAlign=top;resizable=0;strokeColor=none;fillColor=none;"
         "fontFamily=Arial;fontSize=11;fontColor=#555555;",
         PANEL_X, axis_label_y, PANEL_W, 20)

# ---- ASSEMBLE XML ----
cells_xml = "\n        ".join(cells)

xml = f"""<mxfile host="app.diagrams.net" modified="2026-04-13T00:00:00.000Z" agent="draw.io" version="21.0.0">
  <diagram name="sampling_strategy" id="sampling_strategy">
    <mxGraphModel dx="1422" dy="762" grid="0" gridSize="10" guides="0" tooltips="1" connect="0" arrows="0" fold="0" page="0" pageScale="1" pageWidth="{CANVAS_W}" pageHeight="{CANVAS_H}" math="0" shadow="0">
      <root>
        <mxCell id="0" />
        <mxCell id="1" parent="0" />
        {cells_xml}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>"""

out = "/Users/chenghong/Documents/硕士毕设/master_paper/figures/fig03_sampling_strategy.drawio"
with open(out, "w", encoding="utf-8") as f:
    f.write(xml)

print(f"Written: {out}")
print(f"Canvas: {CANVAS_W} x {CANVAS_H}")
print(f"Panel Y positions: {panel_ys}")
print(f"Col X positions: {col_xs}")
print(f"Cells generated: {len(cells)}")
