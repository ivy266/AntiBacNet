#!/usr/bin/env python3
"""Render the selected case molecules with their original M IDs and one IG legend.

Reuses saved IG without recomputation. Each core folder contains only the
individual molecule PNGs and legend PNG as plot products. CSV/JSON data remain.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Bbox
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.spatial import ConvexHull

BOLD_ATOM_FONT = font_manager.findfont(
    font_manager.FontProperties(family="DejaVu Sans", weight="bold"))


def svg_path(data):
    """Read the absolute path commands emitted by RDKit (no rasterization)."""
    tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?", data)
    vertices, codes = [], []
    i, command = 0, None
    current = (0.0, 0.0)
    first = current
    sizes = {"M": 2, "L": 2, "C": 6, "Q": 4, "H": 1, "V": 1}
    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i]
            i += 1
            if command in {"Z", "z"}:
                vertices.append(first)
                codes.append(MplPath.CLOSEPOLY)
                current = first
                continue
        if command not in sizes:
            raise ValueError("Unsupported RDKit SVG path command: " + str(command))
        count = sizes[command]
        values = [float(v) for v in tokens[i:i + count]]
        i += count
        if command == "H":
            values = [values[0], current[1]]
        elif command == "V":
            values = [current[0], values[0]]
        pairs = list(zip(values[::2], values[1::2]))
        code = {"M": MplPath.MOVETO, "L": MplPath.LINETO,
                "H": MplPath.LINETO, "V": MplPath.LINETO,
                "C": MplPath.CURVE4, "Q": MplPath.CURVE3}[command]
        vertices.extend(pairs)
        codes.extend([code] * len(pairs))
        current = pairs[-1]
        if command == "M":
            first = current
            command = "L"
    return MplPath(vertices, codes)


def draw_svg(ax, svg, points_per_pixel):
    """Convert RDKit vector geometry into Matplotlib vector artists.

    Chemical glyphs retain RDKit's outlines; figure labels remain editable text.
    Unsupported SVG elements fail explicitly instead of silently disappearing.
    """
    root = ET.fromstring(svg)
    for element in root.iter():
        tag = element.tag.split("}")[-1]
        if tag in {"svg", "metadata", "defs", "g"}:
            continue
        style = dict(part.split(":", 1) for part in element.get("style", "").split(";") if ":" in part)
        fill = style.get("fill", element.get("fill", "none"))
        stroke = style.get("stroke", element.get("stroke", "none"))
        linewidth = float(style.get("stroke-width", "1").replace("px", "")) * points_per_pixel
        kwargs = {"facecolor": fill, "edgecolor": stroke, "linewidth": linewidth,
                  "alpha": float(style.get("opacity", "1")), "zorder": 2}
        if style.get("stroke-dasharray") not in {None, "none"}:
            dash = [float(x) * points_per_pixel for x in re.split(r"[ ,]+", style["stroke-dasharray"])]
            kwargs["linestyle"] = (0, dash)
        if tag == "path":
            artist = PathPatch(svg_path(element.attrib["d"]), **kwargs)
        elif tag == "ellipse":
            artist = Ellipse((float(element.attrib["cx"]), float(element.attrib["cy"])),
                             2 * float(element.attrib["rx"]), 2 * float(element.attrib["ry"]), **kwargs)
        elif tag == "rect":
            artist = Rectangle((float(element.get("x", 0)), float(element.get("y", 0))),
                               float(element.attrib["width"]), float(element.attrib["height"]), **kwargs)
        else:
            raise ValueError("Unsupported RDKit SVG element: " + tag)
        ax.add_patch(artist)


def molecule_art(ax, item, query, scores, cmap, norm, *,
                 atom_font_size=16, padding=0.12, bond_line_width=2.3,
                 variable_outline_width=0.65):
    mol = Chem.MolFromMolBlock(item["mol_block"], removeHs=False)
    if mol is None or mol.GetNumAtoms() != len(scores):
        raise ValueError("Molecule atom count does not match attribution")
    rdDepictor.GenerateDepictionMatching2DStructure(
        mol, query, atomMap=list(enumerate(item["core_query_to_atom"])))
    # Core alignment regenerates 2D coordinates and clears bond directions.
    # Restore wedge/dash bonds from the molecule's retained stereochemistry.
    Chem.WedgeMolBonds(mol, mol.GetConformer())
    bbox = ax.get_window_extent()
    width = max(100, round(bbox.width / ax.figure.dpi * 72 * 2))
    height = max(100, round(bbox.height / ax.figure.dpi * 72 * 2))
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedFontSize = atom_font_size
    opts.bondLineWidth = bond_line_width
    opts.fontFile = BOLD_ATOM_FONT
    opts.padding = padding
    opts.clearBackground = False
    opts.highlightBondWidthMultiplier = 1
    palette = {i: tuple(cmap(norm(float(score)))[:3]) for i, score in enumerate(scores)}
    radii = {i: 0.29 for i in range(len(scores))}
    drawer.DrawMolecule(mol, highlightAtoms=list(range(len(scores))),
                        highlightBonds=[], highlightAtomColors=palette,
                        highlightAtomRadii=radii)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    draw_svg(ax, svg, bbox.width / ax.figure.dpi * 72 / width)
    changed = item["changed_atom_indices"]
    if changed:
        angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        cloud = []
        for idx in changed:
            point = drawer.GetDrawCoords(idx)
            cloud.extend(np.c_[point.x + 12 * np.cos(angles), point.y + 12 * np.sin(angles)])
        cloud = np.asarray(cloud)
        hull = ConvexHull(cloud)
        ax.add_patch(Polygon(cloud[hull.vertices], closed=True, fill=False,
                             edgecolor="#666666", linewidth=variable_outline_width,
                             linestyle=(0, (2.5, 2)), zorder=3))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)


SIGNED_IG_COLORS = [
    (0.00, '#2166AC'), (0.25, '#4A91BD'), (0.40, '#82B9D7'),
    (0.50, '#F5F5F5'),
    (0.60, '#E88C80'), (0.75, '#D75956'), (1.00, '#B2182B'),
]
DPI = 600
WIDTH_MM, HEIGHT_MM = 190, 118
LEGEND_WIDTH_MM, LEGEND_HEIGHT_MM = 380, 42
INK = '#28343E'
COLORBAR_TITLE = 'Signed atom IG on -log2(MIC)'


def export_png(fig, out, name, qa_dir=None):
    """Export only PNG; optional temporary PDF is for rendered QA, not delivery."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in [*fig.texts, *[t for ax in fig.axes if ax.axison for t in ax.get_xticklabels()]]:
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.x1 or box.y1 > fig.bbox.y1:
            raise ValueError('Text outside canvas: ' + text.get_text())
    fig.savefig(out / (name + '.png'), dpi=DPI, facecolor='white')
    if qa_dir is not None:
        qa_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(qa_dir / (name + '.pdf'), facecolor='white')
    plt.close(fig)


def molecule_labels(item):
    measured = float(item['true_log2mic'])
    mic = float(item['true_mic_um'])
    predicted = -float(item['target_mean'])
    predicted_mic = 2.0 ** predicted
    if (not all(math.isfinite(v) for v in (measured, mic, predicted, predicted_mic))
            or mic <= 0 or predicted_mic <= 0
            or not math.isclose(math.log2(mic), measured, rel_tol=1e-8, abs_tol=1e-8)):
        raise ValueError('Invalid MIC/log2 MIC: ' + item['molecule_id'])
    return [item['molecule_id'],
            f'Measured log₂(MIC): {measured:.2f} ({mic:.2f} µM)',
            f'Predicted log₂(MIC): {predicted:.2f} ({predicted_mic:.2f} µM)']


def fit_molecule_to_header(fig, ax):
    """Enlarge the actual molecular artwork and anchor its top near the header."""
    fig.canvas.draw()
    content = Bbox.union([patch.get_extents() for patch in ax.patches])
    content = content.transformed(ax.transData.inverted())
    x0, x1 = sorted((content.x0, content.x1))
    y0, y1 = sorted((content.y0, content.y1))
    pad = (x1 - x0) * .012
    x0, x1, y0, y1 = x0-pad, x1+pad, y0-pad, y1+pad
    ratio = (y1-y0) / (x1-x0)
    width = .97
    height = width * WIDTH_MM / HEIGHT_MM * ratio
    if height > .655:
        height = .655
        width = height * HEIGHT_MM / WIDTH_MM / ratio
    ax.set_position([(1-width)/2, .685-height, width, height])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)


def draw_molecule(item, query, cmap, norm):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor='white')
    # Reserve a fixed three-line header; give nearly the full width to chemistry.
    ax = fig.add_axes([0.015, 0.03, 0.97, 0.655])
    ax.set_axis_off()
    fig.canvas.draw()
    molecule_art(ax, item, query, item['total_mean'], cmap, norm,
                 atom_font_size=34, padding=0.04, bond_line_width=3.2,
                 variable_outline_width=1.2)
    fit_molecule_to_header(fig, ax)
    molecule_labels(item)  # Validate source values before drawing the header.
    fig.text(.5, .96, item['molecule_id'], ha='center', va='top',
             fontsize=28, weight='bold')
    # Two aligned rows: muted label, emphasized log2 value, secondary MIC value.
    values = [
        ('Measured log₂(MIC):', float(item['true_log2mic']), float(item['true_mic_um'])),
        ('Predicted log₂(MIC):', -float(item['target_mean']), 2.0 ** (-float(item['target_mean']))),
    ]
    for (label, value, mic), y in zip(values, (.835, .755)):
        fig.text(.085, y, label, ha='left', va='center', fontsize=20, color='#526472')
        fig.text(.61, y, f'{value:.2f}'.replace('-', '−'), ha='right', va='center',
                 fontsize=22, weight='semibold', color=INK)
        fig.text(.65, y, f'({mic:.2f} µM)', ha='left', va='center',
                 fontsize=19, color='#667681')
    fig.add_artist(Line2D([.075, .94], [.705, .705], transform=fig.transFigure,
                          color='#DDE4E8', linewidth=.75))
    return fig


def centered_text_line(fig, segments, y, fontsize=20):
    """Center differently colored phrases as one measured, non-overlapping line."""
    texts = [fig.text(0, y, text, ha='left', va='center', fontsize=fontsize, color=color)
             for text, color in segments]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    widths = [text.get_window_extent(renderer).width / fig.bbox.width for text in texts]
    total_width = sum(widths)
    if total_width > .95:
        raise ValueError('Color explanation is too wide; increase the legend canvas width')
    x = (1 - total_width) / 2
    for text, width in zip(texts, widths):
        text.set_x(x)
        x += width


def draw_colorbar(cmap, norm):
    fig = plt.figure(figsize=(LEGEND_WIDTH_MM / 25.4, LEGEND_HEIGHT_MM / 25.4),
                     facecolor='white')
    cax = fig.add_axes([.21, .765, .58, .065])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
    bound = norm.vmax
    ticks = [-bound, -bound / 2, 0, bound / 2, bound]
    cb.set_ticks(ticks, labels=[f'{v:.2g}' for v in ticks])
    cb.ax.tick_params(labelsize=19, length=3, pad=4)
    # Color strip -> ticks -> title -> one-line explanation.
    fig.text(.5, .43, COLORBAR_TITLE, ha='center', va='center', fontsize=20)
    centered_text_line(fig, [
        ('Red: contribution toward lower MIC', '#B2182B'),
        ('   |   ', '#9AA6AE'),
        ('Blue: toward higher MIC', '#2166AC'),
        ('   |   ', '#9AA6AE'),
        ('Dashed outline: variable region', INK),
    ], .14, fontsize=20)
    return fig


def plot_results(results, out=None, *, qa_dir=None):
    results = Path(results)
    if results.is_dir() and (results / f'{results.name}_ig.json').is_file():
        results = results / f'{results.name}_ig.json'
    if results.is_dir():
        manifest = json.loads((results / 'run_manifest.json').read_text())
        data = json.loads((results / 'molecules.json').read_text())
        bundle = {'schema_version': 1, 'manifest': manifest, 'molecules': data}
    else:
        bundle = json.loads(results.read_text())
        manifest, data = bundle['manifest'], bundle['molecules']
    if manifest['status'] != 'complete' or not data or not all(m['all_passed'] for m in data):
        raise ValueError('Refuse plots: missing or failed IG results')
    if manifest['arguments']['target'] != 'negative_log2mic':
        raise ValueError('This plot requires regression attribution on negative log2 MIC')
    core_id = data[0]['core_id']
    if any(m['core_id'] != core_id for m in data) or len({m['molecule_id'] for m in data}) != len(data):
        raise ValueError('Need one core and unique molecule IDs')
    # The case archive is named case_data_ig.json but retains CORE0012 as its
    # source core_id. Name figures after the archive, not after the source core.
    prefix = results.name[:-len('_ig.json')] if results.is_file() and results.name.endswith('_ig.json') else core_id
    if out is None:
        base = results if results.is_dir() else results.parent
        out = base if base.name == prefix else base / prefix
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    qa_dir = Path(qa_dir).resolve() if qa_dir else None
    if qa_dir == out:
        raise ValueError('Use a separate temporary QA directory; final plots are PNG only')
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 13, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.linewidth': .8, 'text.color': INK, 'axes.labelcolor': INK})
    cmap = colors.LinearSegmentedColormap.from_list('signed_ig', SIGNED_IG_COLORS, N=1025)
    scores = [np.asarray(m['total_mean'], dtype=float) for m in data]
    if any(v.ndim != 1 or not v.size or not np.isfinite(v).all() for v in scores):
        raise ValueError('Empty or non-finite atom IG')
    vmax = max(float(np.abs(v).max()) for v in scores)
    norm = colors.Normalize(-max(vmax, 1e-12), max(vmax, 1e-12))
    query = Chem.MolFromMolBlock(data[0]['core_query_mol_block'], removeHs=False)
    if query is None:
        raise ValueError('Invalid saved core geometry')
    rdDepictor.Compute2DCoords(query)
    names, labels = [], {}
    # Render completely before replacing known old plot products.
    with tempfile.TemporaryDirectory(prefix=f'.{prefix}.plots_', dir=out) as tmp:
        stage = Path(tmp)
        for item in data:
            name = prefix + '_' + item['molecule_id'] + '_atom_ig'
            labels[item['molecule_id']] = molecule_labels(item)
            export_png(draw_molecule(item, query, cmap, norm), stage, name, qa_dir)
            names.append(name + '.png')
        colorbar_name = prefix + '_colorbar'
        export_png(draw_colorbar(cmap, norm), stage, colorbar_name, qa_dir)
        names.append(colorbar_name + '.png')
        owned = re.compile(re.escape(prefix) +
            r'_(?:atom_ig(?:_page\d+)?|regions|M\d+_atom_ig|colorbar)\.(?:png|pdf|svg|tiff)$')
        for name in names:
            (stage / name).replace(out / name)
        for path in out.iterdir():
            if path.is_file() and owned.fullmatch(path.name) and path.name not in names:
                path.unlink()
    baseline = manifest['arguments'].get('baseline', 'unspecified')
    previous_figures = bundle.get('figures', {})
    previous_validation = previous_figures.get('numerical_validation', previous_figures.get('validation', {}))
    numerical_validation = {k: previous_validation[k] for k in (
        'molecules', 'seed_conformer_samples', 'all_passed', 'maximum_prediction_difference',
        'integration_nodes', 'unimol_source_unchanged') if k in previous_validation}
    bundle['figures'] = {
        'status': 'rendered; visual review pending', 'layout': 'one molecule per PNG plus shared legend',
        'n_molecules': len(data), 'formats': ['png'], 'files': names, 'dpi': DPI,
        'molecule_size_mm': [WIDTH_MM, HEIGHT_MM], 'colorbar_size_mm': [LEGEND_WIDTH_MM, LEGEND_HEIGHT_MM],
        'font_pt': {'molecule_id': 28, 'row_labels': 20, 'log2_values': 22, 'mic_values': 19,
                    'colorbar_title': 20, 'colorbar_ticks': 19, 'legend': 20, 'atom_labels_before_fit': 17},
        'molecule_fit': 'Tight actual-artwork bounds; isotropic fit below header; 1.2% padding',
        'variable_outline_width_pt': 1.2,
        'color_strip_height_mm': LEGEND_HEIGHT_MM * .065,
        'color_strip_length_mm': LEGEND_WIDTH_MM * .58,
        'header_layout': 'Three lines; aligned measured/predicted labels, right-aligned bold log2 values, muted parenthetical MIC',
        'legend_layout': 'Color strip, ticks, title directly below, then one line of Red/Blue/variable-region explanations',
        'labels': labels, 'colorbar_title': COLORBAR_TITLE,
        'atom_color_limit': vmax, 'color_stops': SIGNED_IG_COLORS,
        'color_scale': 'same symmetric linear scale for all molecules; no per-molecule normalization',
        'baseline': baseline, 'atom_IG': 'embedding + pair bias allocated to atoms',
        'prediction_MIC': '2 ** mean predicted log2 MIC; not arithmetic mean of MIC predictions',
        'numerical_validation': numerical_validation,
        'uncertainty': 'Numerical per-seed SD and sign agreement remain in atom_scores.csv and the IG archive',
        'interpretation': 'Contributions relative to the saved baseline; not attention weights or causal effects',
        'chemistry': 'Stored LMDB atom order, core-aligned 2D drawing and preserved stereochemistry',
    }
    archive = results if results.is_file() and out == results.parent.resolve() else out / f'{prefix}_ig.json'
    archive.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + '\n')
    print(f'Figures: {out} ({len(data)} molecule PNGs + 1 colorbar PNG)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path,
                        default=HERE / 'case_data' / 'explain' / 'case_data' / 'case_data_ig.json',
                        help='IG archive or its result directory (default: case_data/explain/case_data)')
    parser.add_argument('--out-dir', type=Path, help='Exact figure directory; default beside the IG archive')
    parser.add_argument('--qa-dir', type=Path, help='Optional separate temporary directory for PDF layout audits')
    args = parser.parse_args()
    plot_results(args.results, args.out_dir, qa_dir=args.qa_dir)
