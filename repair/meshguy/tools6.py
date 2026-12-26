"""G-code -> 3D objects.

3D printer G-code: every extruding move is drawn as a bead (line width x layer height) into a
voxel grid, layer by layer; the grid is turned back into a surface. Optional: fill each layer
solid (ignores sparse infill), leave out supports, split into the objects the slicer labelled.
CNC G-code: the machined part = a block of stock minus the volume the tool swept through.
"""
from __future__ import annotations

import math
import os
import re
import zipfile

import numpy as np

from . import ops, tools4


# ================================================================ reading printer G-code
_OBJ_START = [re.compile(r";\s*printing object\s+(.+)", re.I),                       # PrusaSlicer / Orca
              re.compile(r"EXCLUDE_OBJECT_START\s+NAME=(\S+)", re.I),               # Klipper
              re.compile(r";\s*start printing object, unique label id:\s*(\d+)", re.I),  # Bambu Studio
              re.compile(r";MESH:(.+)", re.I)]                                       # Cura
_OBJ_STOP = [re.compile(r";\s*stop printing object", re.I), re.compile(r"EXCLUDE_OBJECT_END", re.I)]
_TYPE = [re.compile(r";\s*TYPE:\s*(.+)", re.I), re.compile(r";\s*FEATURE:\s*(.+)", re.I)]


def read_gcode_text(path):
    """Plain G-code, or the G-code inside a Bambu/Orca '.gcode.3mf' plate file."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".gcode")]
            if not names:
                raise RuntimeError("This 3MF has no sliced G-code inside (slice and export the plate first).")
            return z.read(sorted(names)[0]).decode("utf-8", "ignore")
    with open(path, "r", errors="ignore") as fh:
        return fh.read()


def parse_print_gcode(text, arc_step=0.5):
    """Extruding segments as rows: x0 y0 z0 x1 y1 z1 dE obj_index is_support, plus object names.
    Handles absolute/relative positions and extrusion (G90/G91, M82/M83, G92 E), G2/G3 arcs and
    the object / feature comments written by Bambu Studio, OrcaSlicer, PrusaSlicer, Cura, Klipper."""
    pos = np.zeros(3)
    e = 0.0
    abs_xyz, abs_e = True, True
    segs = []
    obj_names, obj_idx = ["model"], 0
    support = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line[0] == ";" or "EXCLUDE_OBJECT" in line.upper():
            for rx in _OBJ_START:
                m = rx.search(line)
                if m:
                    name = m.group(1).strip()
                    if name not in obj_names:
                        obj_names.append(name)
                    obj_idx = obj_names.index(name)
                    break
            else:
                if any(rx.search(line) for rx in _OBJ_STOP):
                    obj_idx = 0
                for rx in _TYPE:
                    m = rx.search(line)
                    if m:
                        support = "support" in m.group(1).lower() or "brim" in m.group(1).lower() \
                                  or "skirt" in m.group(1).lower()
            if line[0] == ";":
                continue
        code = line.split(";")[0].upper().split()
        if not code:
            continue
        cmd = code[0]
        words = {}
        for tok in code[1:]:
            if len(tok) > 1 and tok[0].isalpha():
                try:
                    words[tok[0]] = float(tok[1:])
                except ValueError:
                    pass
        if cmd == "G90":
            abs_xyz = True
            continue
        if cmd == "G91":
            abs_xyz = False
            continue
        if cmd == "M82":
            abs_e = True
            continue
        if cmd == "M83":
            abs_e = False
            continue
        if cmd == "G92":
            if "E" in words:
                e = words["E"]
            for i, ax in enumerate("XYZ"):
                if ax in words:
                    pos[i] = words[ax]
            continue
        if cmd not in ("G0", "G1", "G00", "G01", "G2", "G3", "G02", "G03"):
            continue
        new = pos.copy()
        for i, ax in enumerate("XYZ"):
            if ax in words:
                new[i] = words[ax] if abs_xyz else pos[i] + words[ax]
        de = 0.0
        if "E" in words:
            de = words["E"] - e if abs_e else words["E"]
            e = words["E"] if abs_e else e + words["E"]
        if cmd in ("G2", "G3", "G02", "G03") and ("I" in words or "J" in words):
            c = pos[:2] + [words.get("I", 0.0), words.get("J", 0.0)]
            a0 = math.atan2(pos[1] - c[1], pos[0] - c[0])
            a1 = math.atan2(new[1] - c[1], new[0] - c[0])
            cw = cmd in ("G2", "G02")
            sweep = (a0 - a1) if cw else (a1 - a0)
            sweep = sweep % (2 * math.pi) or 2 * math.pi
            r = math.hypot(pos[0] - c[0], pos[1] - c[1])
            n = max(2, int(math.ceil(r * sweep / arc_step)))
            pts = [pos.copy()]
            for k in range(1, n + 1):
                t = k / n
                a = a0 - sweep * t if cw else a0 + sweep * t
                pts.append(np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a), pos[2] + (new[2] - pos[2]) * t]))
            pts[-1] = new.copy()
            if de > 1e-6:
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    segs.append((*p0, *p1, de / n, obj_idx, support))
        elif de > 1e-6 and (new[0] != pos[0] or new[1] != pos[1]):
            segs.append((*pos, *new, de, obj_idx, support))
        pos = new
    return np.array(segs, dtype=np.float64).reshape(-1, 9), obj_names


def estimate_print_settings(segs, filament_d=1.75):
    """Layer height (most common Z step) and line width (from plastic used per mm of move)."""
    z = np.round(segs[:, 5], 3)
    layers = np.unique(z)
    steps = np.diff(layers)
    h = float(np.median(steps[(steps > 0.02) & (steps < 1.0)])) if len(steps) else 0.2
    length = np.hypot(segs[:, 3] - segs[:, 0], segs[:, 4] - segs[:, 1])
    ok = length > 0.5
    area = segs[ok, 6] * math.pi * (filament_d / 2) ** 2 / length[ok]  # mm² of bead cross-section
    w = float(np.median(area) / h) if ok.any() else 0.45
    w = float(np.clip(w, 0.15, 3.0))
    return h, w


# ================================================================ printer G-code -> objects
def gcode_to_objects(path, line_width=0.0, layer_height=0.0, filament_d=1.75, fill_solid=True,
                     skip_supports=True, split_objects=True, max_voxels=60_000_000, log=print):
    """Rebuild the printed objects from 3D-printer G-code. Returns list of (name, mesh)."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_fill_holes
    segs, names = parse_print_gcode(read_gcode_text(path))
    if not len(segs):
        raise RuntimeError("No extruding moves found - is this 3D-printer G-code? (For CNC use 'machined part'.)")
    if skip_supports:
        kept = segs[segs[:, 8] == 0]
        if len(kept):
            log(f"left out {len(segs) - len(kept):,} support / brim / skirt moves")
            segs = kept
    h_est, w_est = estimate_print_settings(segs, filament_d)
    h = layer_height or h_est
    w = line_width or w_est
    log(f"layer height {h:.3f} mm, line width {w:.3f} mm" + ("" if line_width else " (estimated)"))
    groups = sorted(set(segs[:, 7].astype(int))) if split_objects else [None]
    out = []
    for gi in groups:
        s = segs if gi is None else segs[segs[:, 7].astype(int) == gi]
        base = os.path.splitext(os.path.splitext(os.path.basename(path))[0])[0]
        name = base if gi is None or len(groups) == 1 else names[gi]
        if name.isdigit():
            name = f"{base} object {name}"
        xy = np.vstack([s[:, [0, 1]], s[:, [3, 4]]])
        lo = xy.min(axis=0) - w * 2
        hi = xy.max(axis=0) + w * 2
        ztop = s[:, 5]
        layers = np.unique(np.round(ztop / h).astype(int))
        nz = len(layers)
        px = max(w / 3.0, math.sqrt(np.prod(hi - lo) * nz / max_voxels))
        nx, ny = int((hi[0] - lo[0]) / px) + 2, int((hi[1] - lo[1]) / px) + 2
        layer_of = np.round(ztop / h).astype(int)
        z_index = {L: i for i, L in enumerate(layers)}
        vol = np.zeros((nz + 2, ny, nx), np.uint8)  # padded top and bottom
        width_px = max(1, int(round(w / px)))
        for L in layers:
            ss = s[layer_of == L]
            img = Image.new("L", (nx, ny), 0)
            dr = ImageDraw.Draw(img)
            for x0, y0, _, x1, y1, *_ in ss:
                a = ((x0 - lo[0]) / px, (y0 - lo[1]) / px)
                b = ((x1 - lo[0]) / px, (y1 - lo[1]) / px)
                dr.line([a, b], fill=255, width=width_px)
                r = width_px / 2
                dr.ellipse([b[0] - r, b[1] - r, b[0] + r, b[1] + r], fill=255)  # round ends join the beads
            a = np.asarray(img) > 0
            if fill_solid:
                a = binary_fill_holes(a)
            vol[z_index[L] + 1] = a
        # layer k occupies z from (L-1)*h to L*h  -> voxel centre at (L-0.5)*h
        z0 = (layers[0] - 0.5) * h - h  # one padding layer below
        spacing = (px, px, h)
        origin = (lo[0], lo[1], z0)
        V = tools4.Volume(vol.astype(np.float32), spacing, origin, name)
        if not np.all(np.diff(layers) == 1):
            log(f"{name}: some layers are missing (variable layer height?) - the surface may show steps")
        m = tools4.volume_to_mesh(V, 0.5)
        m = ops.smooth(m, 2, 0.3)
        m = ops.simplify_voxel_result(m, px)
        m = ops.translate(m, 0, 0, -m.computeBoundingBox().min.z + (layers[0] - 1) * h)
        if split_objects and gi is None:
            parts = ops.split_parts(m)
            big = [p for p in parts if abs(p.volume()) > 1.0]
            for i, p in enumerate(big or parts[:1]):
                out.append((f"{name} {i + 1}" if len(big) > 1 else name, p))
        else:
            out.append((name, m))
        log(f"{name}: {nz} layers, {len(s):,} moves -> {m.topology.numValidFaces():,} triangles")
    if split_objects and len(groups) == 1 and len(out) == 1:
        parts = ops.split_parts(out[0][1])
        big = [p for p in parts if abs(p.volume()) > 1.0]
        if len(big) > 1:
            out = [(f"{out[0][0]} {i + 1}", p) for i, p in enumerate(big)]
            log(f"no object labels in the file: split into {len(big)} separate pieces")
    return out


# ================================================================ CNC G-code -> machined part
def swept_multi(polys, radius, max_voxels=40_000_000):
    """Volume swept by a ball of 'radius' along several separate paths (one voxel grid)."""
    from scipy.ndimage import distance_transform_edt
    pts = np.vstack(polys)
    lo, hi = pts.min(axis=0) - radius * 2, pts.max(axis=0) + radius * 2
    voxel = max(radius / 4, float((np.prod(hi - lo) / max_voxels) ** (1 / 3)))
    n = np.ceil((hi - lo) / voxel).astype(int) + 1
    grid = np.ones(n[::-1], bool)  # [z, y, x]; False = on the path
    for p in polys:
        if len(p) < 2:
            continue
        dense = np.vstack([tools4.resample(p[i:i + 2], voxel * 0.5) for i in range(len(p) - 1)])
        ij = np.clip(np.round((dense - lo) / voxel).astype(int), 0, n - 1)
        grid[ij[:, 2], ij[:, 1], ij[:, 0]] = False
    dist = distance_transform_edt(grid) * voxel
    return tools4.volume_to_mesh(tools4.Volume(dist, (voxel,) * 3, lo), radius, less_inside=True)



def cnc_gcode_to_part(path, tool_radius=3.0, stock_margin=2.0, stock_bottom=None, log=print):
    """Machined part = stock block minus everything the tool swept through (cutting moves only)."""
    cut, travel = tools4.parse_gcode(path)
    if not cut.polys:
        raise RuntimeError("No cutting moves found.")
    pts = np.vstack(cut.polys)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    top = float(hi[2])
    bottom = float(stock_bottom) if stock_bottom is not None else float(lo[2]) - max(2.0, tool_radius)
    smin = np.array([lo[0] - tool_radius - stock_margin, lo[1] - tool_radius - stock_margin, bottom])
    smax = np.array([hi[0] + tool_radius + stock_margin, hi[1] + tool_radius + stock_margin, top])
    # only moves that are inside the stock height matter; keep path order per polyline
    import meshlib.mrmeshpy as mr
    stock = mr.makeCube(mr.Vector3f(*map(float, smax - smin)), mr.Vector3f(*map(float, smin)))
    log(f"stock {smax[0] - smin[0]:.1f} × {smax[1] - smin[1]:.1f} × {smax[2] - smin[2]:.1f} mm, tool radius {tool_radius} mm")
    swept = swept_multi(cut.polys, tool_radius)
    part = ops.boolean(stock, swept, "Subtract (A - B)")
    log(f"machined part: {part.topology.numValidFaces():,} triangles")
    return part
