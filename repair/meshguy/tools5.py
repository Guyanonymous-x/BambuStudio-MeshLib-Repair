"""MeshGuy improvements: split for printing with connectors, Bambu Studio hand-off and
colour painting, auto-orient, drain/vent holes, project files and batch processing."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np
import meshlib.mrmeshpy as mr

from . import fileio, healer, ops, tools, tools2, tools3, tools4
from .ops import to_numpy, from_numpy, packed, copy


# ================================================================ 1. split for printing, with connectors
def _section_spots(m, axis, pos, need_radius, count):
    """Points on the cut face with at least need_radius of solid material around them."""
    from matplotlib.path import Path
    lines, _, _ = tools.section(m, axis, pos)
    k = "XYZ".index(axis)
    a, b = [i for i in range(3) if i != k]
    loops = [p for p in lines if len(p) > 3]
    if not loops:
        return []
    allp = np.vstack(loops)
    lo, hi = allp[:, [a, b]].min(axis=0), allp[:, [a, b]].max(axis=0)
    step = max(need_radius / 3, float(np.max(hi - lo)) / 300)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
    pts = np.c_[gx.ravel(), gy.ravel()]
    depth = np.zeros(len(pts), int)
    for p in loops:
        depth += Path(p[:, [a, b]]).contains_points(pts)
    inside = pts[depth % 2 == 1]
    if not len(inside):
        return []
    from scipy.spatial import cKDTree
    edge = np.vstack([tools4.resample(p, step)[:, [a, b]] for p in loops])
    d, _ = cKDTree(edge).query(inside)
    ok = inside[d >= need_radius]
    if not len(ok):
        return []
    # spread the spots out: farthest-point picking, starting from the deepest point
    dk = d[d >= need_radius]
    chosen = [int(np.argmax(dk))]
    while len(chosen) < count:
        dist = np.min(np.linalg.norm(ok[:, None, :] - ok[chosen][None, :, :], axis=2), axis=1)
        j = int(np.argmax(dist))
        if dist[j] < need_radius * 3:
            break
        chosen.append(j)
    out = []
    for j in chosen:
        p3 = np.zeros(3)
        p3[k] = pos
        p3[a], p3[b] = ok[j]
        out.append(p3)
    return out


def _cylinder(center, axis, radius, length):
    """Cylinder centred on 'center' along X/Y/Z."""
    c = ops.primitive("Cylinder", 1.0)  # 1 mm, base on z=0
    v, f = to_numpy(c)
    v = v.astype(np.float64)
    v[:, :2] *= radius * 2
    v[:, 2] = v[:, 2] * length - length / 2
    k = "XYZ".index(axis)
    if k == 0:
        v = v[:, [2, 0, 1]]
    elif k == 1:
        v = v[:, [1, 2, 0]]
    if k != 2 and np.linalg.det(np.eye(3)[[2, 0, 1]] if k == 0 else np.eye(3)[[1, 2, 0]]) < 0:
        f = f[:, ::-1]
    return from_numpy(v + center, f)


def split_for_print(m, bed=(256.0, 256.0, 256.0), connector="pegs", peg_d=6.0, peg_len=12.0, clearance=0.2,
                    pegs_per_cut=2, log=print):
    """Cut a model that is too big for the printer into pieces that fit, cut faces closed,
    with matching connectors so the pieces line up when glued.
    connector: 'pegs' (built-in peg on one piece, hole in the other), 'pins' (holes in both
    pieces plus separate loose pins), or 'none'. Returns (pieces, pins)."""
    margin = 2.0
    pieces = [copy(packed(m))]
    pins = []
    for _ in range(64):
        big = None
        for i, p in enumerate(pieces):
            s = p.computeBoundingBox().size()
            over = [s.x / (bed[0] - margin), s.y / (bed[1] - margin), s.z / (bed[2] - margin)]
            if max(over) > 1:
                big = (i, int(np.argmax(over)), over)
                break
        if big is None:
            break
        i, k, over = big
        p = pieces.pop(i)
        axis = "XYZ"[k]
        bb = p.computeBoundingBox()
        lo, hi = [bb.min.x, bb.min.y, bb.min.z][k], [bb.max.x, bb.max.y, bb.max.z][k]
        n = int(math.ceil(over[k]))
        pos = lo + (hi - lo) / n  # first slice of an even split
        below, above = ops.plane_cut(p, axis, pos, cap=True)
        if connector != "none":
            r = peg_d / 2
            spots = _section_spots(p, axis, pos, r + 1.2, pegs_per_cut)
            if not spots:
                log(f"cut at {axis}={pos:.1f}: no room for {peg_d} mm connectors (wall too thin) – glue faces only")
            for c in spots:
                hole = _cylinder(c, axis, r + clearance, peg_len + 2 * clearance)
                if connector == "pegs":
                    peg = _cylinder(c + np.eye(3)[k] * (peg_len / 4), axis, r, peg_len / 2)  # sticks out of 'below'
                    below = ops.boolean(below, peg, "Union (A + B)")
                    above = ops.boolean(above, ops.translate(hole, *(np.eye(3)[k] * (peg_len / 4))), "Subtract (A - B)")
                else:
                    below = ops.boolean(below, hole, "Subtract (A - B)")
                    above = ops.boolean(above, hole, "Subtract (A - B)")
                    pins.append(ops.drop_to_floor(_cylinder(np.zeros(3), "Z", r, peg_len - 1)))
            if spots:
                log(f"cut at {axis}={pos:.1f}: {len(spots)} {connector} of {peg_d} mm")
        else:
            log(f"cut at {axis}={pos:.1f}")
        pieces += [x for x in (below, above) if x.topology.numValidFaces()]
    return pieces, pins


# ================================================================ 2. Bambu Studio hand-off
BAMBU_PATHS = [r"C:\Program Files\Bambu Studio\bambu-studio.exe",
               r"C:\Program Files (x86)\Bambu Studio\bambu-studio.exe",
               os.path.expandvars(r"%LOCALAPPDATA%\Programs\Bambu Studio\bambu-studio.exe"),
               r"D:\Program Files\Bambu Studio\bambu-studio.exe"]


def find_bambu(saved=""):
    for p in [saved] + BAMBU_PATHS:
        if p and os.path.isfile(p):
            return p
    return None


def send_to_bambu(exe, path):
    subprocess.Popen([exe, path], close_fds=True)


# ================================================================ 3. Bambu colour painting (filament per triangle)
def paint_code(state):
    """Triangle paint code used by Bambu Studio / Orca / PrusaSlicer for filament 'state' (1 = first)."""
    if state <= 0:
        return ""
    if state < 3:
        return "4" if state == 1 else "8"
    return f"{state - 3:X}C"


def save_bambu_painted(path, items, max_filaments=16):
    """3MF where each triangle is painted with a filament number (Bambu 'paint_color', and the
    PrusaSlicer 'mmu_segmentation' equivalent). Colours are reduced to at most max_filaments.
    Returns the palette: list of (filament number, '#RRGGBB', triangle count)."""
    from xml.sax.saxutils import escape
    from scipy.spatial import cKDTree
    allc = [c[to_numpy(m)[1]].mean(axis=1) for _, m, c in items if c is not None]
    if not allc:
        raise RuntimeError("No colours to paint: colour the objects first (Colours page).")
    fc_all = np.vstack(allc)
    q = (np.round(fc_all / 24) * 24).clip(0, 255).astype(np.uint8)
    pal, inv = np.unique(q, axis=0, return_inverse=True)
    counts = np.bincount(inv.ravel())
    order = np.argsort(-counts)[:max_filaments]
    # drop colour groups under 1.5 % of the triangles (blends where two colours meet)
    keep = [i for i in order if counts[i] >= 0.015 * counts.sum()] or list(order[:1])
    pal = pal[keep]
    tree = cKDTree(pal.astype(float))
    ns = ('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
          'xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06" '
          'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021"')
    res, build, oid, used = [], [], 1, np.zeros(len(pal), int)
    for name, m, c in items:
        v, f = to_numpy(m)
        tri_xml = []
        if c is not None and len(c) == len(v):
            _, idx = tree.query(c[f].mean(axis=1).astype(float))
            for (a, b, d), k in zip(f, idx):
                code = paint_code(int(k) + 1)
                used[k] += 1
                tri_xml.append(f'<triangle v1="{a}" v2="{b}" v3="{d}" paint_color="{code}" slic3rpe:mmu_segmentation="{code}"/>')
        else:
            tri_xml = [f'<triangle v1="{a}" v2="{b}" v3="{d}"/>' for a, b, d in f]
        verts = "".join(f'<vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>' for x, y, z in v)
        res.append(f'<object id="{oid}" type="model" name="{escape(name)}"><mesh><vertices>{verts}</vertices>'
                   f'<triangles>{"".join(tri_xml)}</triangles></mesh></object>')
        build.append(f'<item objectid="{oid}"/>')
        oid += 1
    model = (f'<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xml:lang="en-US" {ns}>'
             f'<metadata name="Application">MeshGuy</metadata>'
             f'<resources>{"".join(res)}</resources><build>{"".join(build)}</build></model>')
    ctypes = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/'
              'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
              'relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-'
              '3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/'
            '2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.'
            'com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ctypes)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)
    return [(i + 1, "#%02X%02X%02X" % tuple(int(x) for x in pal[i]), int(used[i])) for i in range(len(pal)) if used[i]]


# ================================================================ 5. auto-orient
def _candidate_dirs(m, n_hull=40):
    dirs = [np.array(d, float) for d in
            [(0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]]
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                dirs.append(np.array([sx, sy, sz], float) / math.sqrt(3))
    hull = mr.makeConvexHull(m)
    _, _, _, n, area = tools4.face_data(hull)
    for i in np.argsort(-area)[:n_hull]:  # big flat sides of the hull make stable bases
        dirs.append(n[i])
    out = []
    for d in dirs:
        d = d / np.linalg.norm(d)
        if not any(np.dot(d, o) > 0.999 for o in out):
            out.append(d)
    return out


def orient_score(cen, n, area, overhang_deg=45.0):
    z0 = cen[:, 2].min()
    over = (n[:, 2] < -math.cos(math.radians(90 - overhang_deg))) & (cen[:, 2] > z0 + 0.5)
    support = float((area[over] * (cen[over, 2] - z0)).sum())  # rough support volume
    contact = float(area[(n[:, 2] < -0.98) & (cen[:, 2] < z0 + 0.3)].sum())
    height = float(np.ptp(cen[:, 2]))
    return support, contact, height, over


def auto_orient(m, overhang_deg=45.0, log=print):
    """Try many orientations; pick the one needing the least support, preferring a big flat base."""
    light = m if m.topology.numValidFaces() <= 60000 else ops.decimate(m, 100 * 60000 / m.topology.numValidFaces())
    _, _, cen0, n0, area = tools4.face_data(light)
    best = None
    for d in _candidate_dirs(light):
        R = tools4._rot_between(d, [0, 0, -1])
        cen, n = cen0 @ R.T, n0 @ R.T
        support, contact, height, _ = orient_score(cen, n, area, overhang_deg)
        score = support - 0.5 * contact * height * 0.05 + 0.02 * height * area.sum() ** 0.5
        if best is None or score < best[0]:
            best = (score, R, support, contact, height)
    _, R, support, contact, height = best
    out = ops.drop_to_floor(tools4.apply_matrix(m, R, np.zeros(3)))
    log(f"orientation picked: support about {support / 1000:.1f} cm³, base contact {contact:.0f} mm², height {height:.1f} mm")
    return out


def overhang_mask(m, overhang_deg=45.0):
    _, _, cen, n, area = tools4.face_data(m)
    return orient_score(cen, n, area, overhang_deg)[3]


# ================================================================ 6. drain / vent holes
def add_drain_holes(hollowed, original, wall, count=2, diameter=3.0, vent_top=True):
    """Drill holes through the bottom wall into the hollow inside (and optionally one at the top)
    so resin / powder can drain and air can escape."""
    cav = ops.inner_cavity(packed(original), wall, "normal")
    if cav.topology.numValidFaces() == 0:
        return hollowed
    cv, _ = to_numpy(cav)
    z0 = cv[:, 2].min()
    low = cv[cv[:, 2] < z0 + max(wall, 1.0)]
    picks = [low[np.argmin(low[:, 2])]]
    while len(picks) < count and len(low) > len(picks):
        d = np.min(np.linalg.norm(low[:, None, :2] - np.array(picks)[None, :, :2], axis=2), axis=1)
        j = int(np.argmax(d))
        if d[j] < diameter * 2:
            break
        picks.append(low[j])
    bb = original.computeBoundingBox()
    out = hollowed
    for p in picks:
        length = (p[2] - bb.min.z) + 2 * wall + 2
        c = _cylinder(np.array([p[0], p[1], bb.min.z - 1 + length / 2]), "Z", diameter / 2, length)
        out = ops.boolean(out, c, "Subtract (A - B)")
    if vent_top:
        top = cv[np.argmax(cv[:, 2])]
        length = (bb.max.z - top[2]) + 2 * wall + 2
        c = _cylinder(np.array([top[0], top[1], bb.max.z + 1 - length / 2]), "Z", diameter / 2, length)
        out = ops.boolean(out, c, "Subtract (A - B)")
    return out


# ================================================================ 7. project files
def save_project(path, objs):
    """.mgp = zip: manifest.json + one file per object (meshes as PLY, everything else as .npy)."""
    tmp = tempfile.mkdtemp(prefix="meshguy_")
    try:
        manifest = []
        with zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
            for i, o in enumerate(objs):
                e = {"name": o.name, "color": o.color, "visible": o.visible}
                if o.mesh is not None:
                    p = os.path.join(tmp, f"m{i}.ply")
                    mr.saveMesh(packed(o.mesh), p)
                    z.write(p, f"m{i}.ply")
                    e["mesh"] = f"m{i}.ply"
                    for key, arr in (("colors", o.colors), ("face_sel", o.face_sel)):
                        if arr is not None:
                            p = os.path.join(tmp, f"{key}{i}.npy")
                            np.save(p, arr)
                            z.write(p, f"{key}{i}.npy")
                            e[key] = f"{key}{i}.npy"
                elif o.cloud is not None:
                    p = os.path.join(tmp, f"c{i}.npz")
                    np.savez_compressed(p, points=o.cloud.points,
                                        normals=o.cloud.normals if o.cloud.normals is not None else np.zeros(0),
                                        colors=o.cloud.colors if o.cloud.colors is not None else np.zeros(0))
                    z.write(p, f"c{i}.npz")
                    e["cloud"] = f"c{i}.npz"
                elif o.lines is not None:
                    p = os.path.join(tmp, f"l{i}.npz")
                    np.savez_compressed(p, *o.lines.polys, closed=np.array(o.lines.closed))
                    z.write(p, f"l{i}.npz")
                    e["lines"] = f"l{i}.npz"
                elif o.vol is not None:
                    p = os.path.join(tmp, f"v{i}.npz")
                    np.savez_compressed(p, data=o.vol.data, spacing=o.vol.spacing, origin=o.vol.origin)
                    z.write(p, f"v{i}.npz")
                    e["vol"] = f"v{i}.npz"
                manifest.append(e)
            z.writestr("manifest.json", json.dumps({"meshguy_project": 1, "objects": manifest}, indent=1))
        os.replace(path + ".tmp", path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load_project(path):
    """Returns a list of dicts: name, color, visible, and one of mesh/cloud/lines/vol (+colors, face_sel)."""
    tmp = tempfile.mkdtemp(prefix="meshguy_")
    out = []
    try:
        with zipfile.ZipFile(path) as z:
            man = json.loads(z.read("manifest.json"))
            z.extractall(tmp)
        for e in man["objects"]:
            d = {"name": e["name"], "color": e["color"], "visible": e.get("visible", True)}
            if "mesh" in e:
                d["mesh"] = mr.loadMesh(os.path.join(tmp, e["mesh"]))
                for key in ("colors", "face_sel"):
                    if key in e:
                        d[key] = np.load(os.path.join(tmp, e[key]))
            elif "cloud" in e:
                a = np.load(os.path.join(tmp, e["cloud"]))
                d["cloud"] = tools3.Cloud(a["points"], a["normals"] if a["normals"].size else None,
                                          a["colors"] if a["colors"].size else None)
            elif "lines" in e:
                a = np.load(os.path.join(tmp, e["lines"]))
                polys = [a[k] for k in sorted((k for k in a.files if k.startswith("arr_")), key=lambda s: int(s[4:]))]
                d["lines"] = tools4.Lines(polys, list(a["closed"]))
            elif "vol" in e:
                a = np.load(os.path.join(tmp, e["vol"]))
                d["vol"] = tools4.Volume(a["data"], a["spacing"], a["origin"], e["name"])
            out.append(d)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


# ================================================================ 8. batch processing
def batch_process(files, out_dir, steps, fmt=".3mf", log=print):
    """steps: dict with optional keys heal ('local'/'auto'), simplify (percent), hollow (wall mm),
    orient (True), height (mm, scale to this height), drop (True). Returns (done, failed)."""
    done, failed = 0, []
    os.makedirs(out_dir, exist_ok=True)
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            items = fileio.load(f, True)
            m = items[0][1] if len(items) == 1 else ops.merge([x[1] for x in items])
            if steps.get("heal"):
                s = healer.defaults(m)
                if steps["heal"] == "auto":
                    m = healer.auto(m, s, log=lambda *_: None)
                else:
                    m = healer.repair(m, {"parts", "holes", "selfint", "flipped", "degenerate"}, s, log=lambda *_: None)
            if steps.get("height"):
                h = m.computeBoundingBox().size().z
                if h > 0:
                    k = steps["height"] / h
                    m = ops.scale(m, k, k, k, about="min")
            if steps.get("simplify"):
                m = ops.decimate(m, float(steps["simplify"]), ops.diag(m) * 0.0005)  # never visibly change the shape
            if steps.get("hollow"):
                m = tools2.set_wall_thickness(m, float(steps["hollow"]), "normal", log=lambda *_: None)
            if steps.get("orient"):
                m = auto_orient(m, log=lambda *_: None)
            if steps.get("drop", True):
                m = ops.drop_to_floor(ops.center_xy(m, 0, 0))
            out = os.path.join(out_dir, name + fmt)
            fileio.save(out, [(name, m)])
            done += 1
            log(f"{name}: done -> {os.path.basename(out)} ({m.topology.numValidFaces():,} triangles)")
        except Exception as e:
            failed.append(name)
            log(f"{name}: FAILED - {e}")
    return done, failed
