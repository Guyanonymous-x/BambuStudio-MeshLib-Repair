"""Extra MeshLib tools: the rest of the Mesh Repair, Mesh Edit and Inspect sets."""
from __future__ import annotations

import os

import numpy as np
import meshlib
import meshlib.mrmeshpy as mr
import meshlib.mrmeshnumpy as mn

from . import ops
from .ops import _mp, copy, packed, holes, to_numpy, from_numpy

FONT_DIR = os.path.dirname(meshlib.__file__)
FONTS = {"Noto Sans": "NotoSans-Regular.ttf", "Noto Sans SemiBold": "NotoSans-SemiBold.ttf",
         "Noto Sans Mono": "NotoSansMono-Regular.ttf"}


# ================================================================ Mesh Repair
def rewrap(m, gap: float, quality="normal"):
    """Shrink-wrap: wrap a closed skin around the model, bridging gaps up to 'gap' mm.
    Good for messy scans and models made of many overlapping pieces."""
    p = mr.OffsetParameters()
    p.voxelSize = min(ops.auto_voxel(m, quality), gap / 3)
    p.signDetectionMode = mr.SignDetectionMode.HoleWindingRule if holes(m) else mr.SignDetectionMode.OpenVDB
    out = mr.doubleOffsetMesh(_mp(m), float(gap), -float(gap), p)
    return ops.simplify_voxel_result(out, p.voxelSize)


def fill_holes_flat(m):
    """Fewest triangles, no new points (good for small or flat holes)."""
    return ops.fill_holes(m)


def fill_holes_smooth(m):
    """Fill with even triangles that continue the surrounding curvature (good for big holes)."""
    m = copy(m)
    edge = float(m.averageEdgeLength())
    for e in holes(m):
        s = mr.FillHoleNicelySettings()
        s.triangulateParams.metric = mr.getUniversalMetric(m)
        s.subdivideSettings.maxEdgeLen = edge * 1.5
        s.smoothCurvature = True
        try:
            mr.fillHoleNicely(m, e, s)
        except Exception:
            mr.fillHole(m, e)
    m.pack()
    return m


def stitch_two_holes(m):
    """Join the two holes of the mesh with a tube (e.g. two halves of a broken pipe)."""
    m = copy(m)
    hs = holes(m)
    if len(hs) < 2:
        raise RuntimeError("The object needs at least two holes to stitch.")
    # stitch the two holes whose centres are closest
    cents = []
    for e in hs:
        pts, f = [], e
        while True:
            p = m.orgPnt(f)
            pts.append((p.x, p.y, p.z))
            f = m.topology.prev(f.sym())
            if f == e or len(pts) > 1_000_000:
                break
        cents.append(np.mean(pts, axis=0))
    best, pair = 1e30, (0, 1)
    for i in range(len(hs)):
        for j in range(i + 1, len(hs)):
            d = np.linalg.norm(cents[i] - cents[j])
            if d < best:
                best, pair = d, (i, j)
    p = mr.StitchHolesParams()
    p.metric = mr.getUniversalMetric(m)
    mr.buildCylinderBetweenTwoHoles(m, hs[pair[0]], hs[pair[1]], p)
    m.pack()
    return m


def reduce_noise(m, strength: float = 0.5):
    """Remove scanner noise while keeping sharp edges."""
    m = copy(m)
    s = mr.DenoiseViaNormalsSettings()
    s.beta = float(np.clip(0.0005 + strength * 0.01, 0.0001, 0.1))
    s.normalIters = int(5 + strength * 15)
    s.pointIters = int(10 + strength * 30)
    mr.meshDenoiseViaNormals(m, s)
    return m


def orient_normals(m):
    from . import healer
    return healer.repair(m, {"flipped"}, healer.defaults(m), log=lambda *_: None)


def fix_tunnels(m, max_len: float):
    """Close handles/tunnels whose loop is shorter than max_len (mm)."""
    m = copy(packed(m))
    ts = mr.DetectTunnelSettings()
    ts.maxTunnelLength = float(max_len)
    mr.eliminateTunnels(m, mr.FaceBitSet(), ts)
    m.pack()
    return m


def make_delone(m, iters: int = 5):
    """Flip edges so triangles are as close to equilateral as possible (shape unchanged)."""
    m = copy(m)
    mr.makeDeloneEdgeFlips(m, mr.DeloneSettings(), int(iters))
    return m


def unite_close_vertices(m, dist: float, only_boundary: bool = True):
    """Weld vertices closer than dist (mm): fixes cracks from unwelded STL exports."""
    m = copy(m)
    n = mr.uniteCloseVertices(m, float(dist), bool(only_boundary))
    m.pack()
    return m, int(n)


def smooth_boundary(m, iterations: int = 5):
    """Smooth jagged hole/open edges."""
    m = copy(packed(m))
    bv = mr.getBoundaryVerts(m.topology)
    if bv.count() == 0:
        return m
    p = mr.MeshRelaxParams()
    p.region = bv
    p.iterations = int(iterations)
    p.force = 0.5
    mr.relax(m, p)
    return m


def optimize(m):
    """Lossless clean-up: weld duplicates, drop slivers, compact memory (shape kept within 0.001 %)."""
    m, _ = unite_close_vertices(m, ops.diag(m) * 1e-6, False)
    m = ops.fix_degeneracies(m)
    m.packOptimally() if hasattr(m, "packOptimally") else m.pack()
    return m


# ================================================================ Mesh Edit
def text_mesh(text: str, height: float = 10.0, depth: float = 2.0, font: str = "Noto Sans"):
    """3D letters lying on the bed (Z = 0 .. depth)."""
    p = mr.SymbolMeshParams()
    p.text = text
    p.pathToFontFile = os.path.join(FONT_DIR, FONTS.get(font, FONTS["Noto Sans"]))
    m = mr.createSymbolsMesh(p)
    v, f = to_numpy(m)
    if len(v) == 0:
        raise RuntimeError("No letters could be made from that text.")
    v = v.astype(np.float64)
    h = v[:, 1].max() - v[:, 1].min()
    sc = height / h if h > 0 else 1.0
    v[:, :2] *= sc
    zmin, zmax = v[:, 2].min(), v[:, 2].max()
    v[:, 2] = (v[:, 2] - zmin) / ((zmax - zmin) or 1) * depth
    v[:, 0] -= (v[:, 0].min() + v[:, 0].max()) / 2
    v[:, 1] -= (v[:, 1].min() + v[:, 1].max()) / 2
    return from_numpy(v, f)


def text_on_top(target, text: str, height: float, depth: float, engrave: bool, font="Noto Sans"):
    """Emboss (raise) or engrave (cut) text into the top of an object, centred."""
    t = text_mesh(text, height, depth + 0.2, font)
    bb = target.computeBoundingBox()
    c = bb.center()
    # sink the letters 0.2 mm (embossed) or 'depth' mm (engraved) into the top surface
    top = bb.max.z
    z0 = top - depth if engrave else top - 0.2
    t = ops.translate(t, c.x, c.y, z0)
    return ops.boolean(target, t, "Subtract (A - B)" if engrave else "Union (A + B)")


def extrude_region(m, mask, distance: float):
    """Pull the selected faces out (or push in) by distance, building side walls."""
    m = copy(packed(m))
    region = ops._fbs(mask)
    mr.makeDegenerateBandAroundRegion(m, region)
    m2 = copy(m)
    m2.pack()
    # after the band is inserted face ids are unchanged for the old faces; move region verts
    v, f = to_numpy(m)
    n = len(mask)
    sel = np.zeros(len(f), bool)
    sel[:n] = mask
    tri = v[f[sel]].astype(np.float64)
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(axis=0)
    nn /= (np.linalg.norm(nn) or 1)
    vm = np.zeros(len(v), bool)
    vm[f[sel].ravel()] = True
    v = v.astype(np.float64)
    v[vm] += nn * distance
    return ops.fix_degeneracies(from_numpy(v, f))


def extrude_base(m, base_z: float | None = None):
    """For open shells (e.g. a terrain or a relief): extend the open edges straight down to a flat base."""
    m = copy(packed(m))
    hs = holes(m)
    if not hs:
        raise RuntimeError("The object has no open edges to extend down (it is already closed).")
    bb = m.computeBoundingBox()
    z = bb.min.z - max(1.0, 0.05 * float(bb.size().z)) if base_z is None else float(base_z)
    plane = mr.Plane3f(mr.Vector3f(0, 0, 1), z)
    for e in hs:
        ne = mr.extendHole(m, e, plane)
        mr.fillHole(m, ne)
    m.pack()
    return m


def section(m, axis: str, pos: float):
    """Cross-section at axis = pos. Returns (list of Nx3 polylines, total length, closed area)."""
    n = ops.AXES[axis]
    plane = mr.Plane3f(mr.Vector3f(*n), float(pos))
    secs = mr.extractPlaneSections(_mp(m), plane)
    lines, total, area = [], 0.0, 0.0
    k = "XYZ".index(axis)
    a, b = [i for i in range(3) if i != k]
    for s in secs:
        pts = np.array([[m.edgePoint(ep).x, m.edgePoint(ep).y, m.edgePoint(ep).z] for ep in s], dtype=np.float64)
        if len(pts) < 2:
            continue
        lines.append(pts)
        total += float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if np.allclose(pts[0], pts[-1], atol=1e-5):
            x, y = pts[:, a], pts[:, b]
            area += 0.5 * (np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return lines, total, abs(area)


def save_points(m, path: str):
    """Mesh to points: save the vertices as a point cloud (.xyz text or .ply)."""
    v, _ = to_numpy(m)
    if path.lower().endswith(".ply"):
        pc = mn.pointCloudFromPoints(v.astype(np.float32))
        mr.PointsSave.toAnySupportedFormat(pc, path) if hasattr(mr, "PointsSave") else mr.savePoints(pc, path)
    else:
        np.savetxt(path, v, fmt="%.6f")
    return len(v)


# ================================================================ Inspect: feature fitting
def fit_plane(pts):
    c = pts.mean(axis=0)
    n = np.linalg.svd(pts - c, full_matrices=False)[2][2]
    rms = float(np.sqrt(np.mean(((pts - c) @ n) ** 2)))
    return {"centre": c, "normal": n, "rms": rms}


def fit_sphere(pts):
    A = np.c_[2 * pts, np.ones(len(pts))]
    b = (pts ** 2).sum(axis=1)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    c = x[:3]
    r = float(np.sqrt(x[3] + c @ c))
    rms = float(np.sqrt(np.mean((np.linalg.norm(pts - c, axis=1) - r) ** 2)))
    return {"centre": c, "radius": r, "diameter": 2 * r, "rms": rms}


def fit_circle(pts):
    pl = fit_plane(pts)
    n = pl["normal"]
    u = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    q = np.c_[(pts - pl["centre"]) @ u, (pts - pl["centre"]) @ w]
    A = np.c_[2 * q, np.ones(len(q))]
    x = np.linalg.lstsq(A, (q ** 2).sum(axis=1), rcond=None)[0]
    r = float(np.sqrt(x[2] + x[:2] @ x[:2]))
    c = pl["centre"] + x[0] * u + x[1] * w
    rms = float(np.sqrt(np.mean((np.linalg.norm(q - x[:2], axis=1) - r) ** 2)))
    return {"centre": c, "normal": n, "radius": r, "diameter": 2 * r, "rms": rms}


def fit_cylinder(pts, normals):
    """Axis = direction most perpendicular to all surface normals; then a circle fit across it."""
    # the axis is the direction least represented in the normals (3x3 scatter matrix, smallest eigenvector)
    w_, vecs = np.linalg.eigh(normals.T @ normals)
    axis = vecs[:, 0]
    u = np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    c0 = pts.mean(axis=0)
    q = np.c_[(pts - c0) @ u, (pts - c0) @ w]
    A = np.c_[2 * q, np.ones(len(q))]
    x = np.linalg.lstsq(A, (q ** 2).sum(axis=1), rcond=None)[0]
    r = float(np.sqrt(x[2] + x[:2] @ x[:2]))
    c = c0 + x[0] * u + x[1] * w
    h = (pts - c) @ axis
    rms = float(np.sqrt(np.mean((np.linalg.norm(q - x[:2], axis=1) - r) ** 2)))
    return {"axis_point": c, "axis": axis, "radius": r, "diameter": 2 * r, "length": float(h.max() - h.min()),
            "rms": rms}


def fit_feature(kind, m, mask):
    v, f = to_numpy(packed(m))
    sel = f[mask]
    pts = v[np.unique(sel.ravel())].astype(np.float64)
    if len(pts) < 4:
        raise RuntimeError("Select more of the surface first (Select brush).")
    if kind == "Plane":
        return fit_plane(pts)
    if kind == "Sphere":
        return fit_sphere(pts)
    if kind == "Circle":
        return fit_circle(pts)
    tri = v[sel].astype(np.float64)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
    return fit_cylinder(pts, nrm)


# ================================================================ Inspect: report
def quality_report(name, m, heal_result=None, deviation=None) -> str:
    """HTML quality-control report."""
    import html
    import time
    a = ops.analyze(m)
    rows = [("Triangles", f"{a['triangles']:,}"), ("Vertices", f"{a['vertices']:,}"),
            ("Size X × Y × Z", "%.3f × %.3f × %.3f mm" % a["size"]),
            ("Surface area", f"{a['area']:,.3f} mm²"),
            ("Volume", f"{a['volume']:,.3f} mm³" if a["volume"] is not None else "not closed"),
            ("Holes", a["holes"]), ("Loose parts", a["parts"]),
            ("Self-intersections", a.get("self_intersections"))]
    if heal_result:
        for k, label in [("flipped", "Inside-out parts"), ("degenerate", "Zero-area triangles"),
                         ("tunnels", "Small tunnels"), ("thin", "Thin-wall triangles"),
                         ("undercuts", "Undercut triangles")]:
            if k in heal_result:
                rows.append((label, heal_result[k]))
    if deviation is not None and np.isfinite(deviation).any():
        d = deviation[np.isfinite(deviation)]
        rows += [("Deviation max outside", f"{d.max():.4f} mm"), ("Deviation max inside", f"{d.min():.4f} mm"),
                 ("Deviation mean |d|", f"{np.abs(d).mean():.4f} mm"),
                 ("Deviation within ±0.1 mm", f"{(np.abs(d) <= 0.1).mean() * 100:.1f} %")]
    ok = a["holes"] == 0 and not a.get("self_intersections")
    body = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>" for k, v in rows)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Quality report – {html.escape(name)}</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#222}}table{{border-collapse:collapse}}
td{{border:1px solid #ccc;padding:6px 12px}}td:first-child{{background:#f4f4f4;font-weight:600}}
.ok{{color:#1a7f37}}.bad{{color:#c62828}}</style></head><body>
<h1>Quality control report</h1><p><b>{html.escape(name)}</b> — {time.strftime('%Y-%m-%d %H:%M')}</p>
<p class="{'ok' if ok else 'bad'}"><b>{'PASS: closed and clean' if ok else 'ATTENTION: repair needed'}</b></p>
<table>{body}</table><p style="color:#777">Generated by MeshGuy</p></body></html>"""
