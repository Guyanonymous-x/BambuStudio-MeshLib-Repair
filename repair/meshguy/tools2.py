"""More MeshGuy tools: lattice infill, deformers, segmentation, placing, bed
arrangement, surface (geodesic) distance and colours."""
from __future__ import annotations

import math

import numpy as np
import meshlib.mrmeshpy as mr
import meshlib.mrmeshnumpy as mn
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from . import ops
from .ops import _mp, copy, packed, to_numpy, from_numpy

MAX_VOXELS = 12_000_000  # keeps lattice generation well under ~1.5 GB of memory


# ================================================================ lattice infill
LATTICES = ("Gyroid", "Diamond", "Schwarz P", "Cubic grid")


def _field(kind, x, y, z):
    if kind == "Gyroid":
        return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    if kind == "Diamond":
        return (np.sin(x) * np.sin(y) * np.sin(z) + np.sin(x) * np.cos(y) * np.cos(z)
                + np.cos(x) * np.sin(y) * np.cos(z) + np.cos(x) * np.cos(y) * np.sin(z))
    if kind == "Schwarz P":
        return np.cos(x) + np.cos(y) + np.cos(z)
    raise ValueError(kind)


def lattice_block(lo, hi, kind="Gyroid", cell=10.0, thickness=1.0):
    """A solid lattice filling the box lo..hi (mm). Strut/sheet thickness ~ thickness (mm)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    size = hi - lo
    vox = max(cell / 14.0, thickness / 3.0)
    n = np.ceil(size / vox).astype(int) + 3
    while np.prod(n) > MAX_VOXELS:
        vox *= 1.15
        n = np.ceil(size / vox).astype(int) + 3
    ax = [lo[i] + (np.arange(n[i]) - 1) * vox for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    k = 2 * np.pi / cell
    if kind == "Cubic grid":
        # distance to the nearest of three families of axis-aligned bars
        fx = np.abs(((X / cell) % 1.0) - 0.5) * cell
        fy = np.abs(((Y / cell) % 1.0) - 0.5) * cell
        fz = np.abs(((Z / cell) % 1.0) - 0.5) * cell
        d = np.minimum(np.minimum(np.hypot(fx, fy), np.hypot(fy, fz)), np.hypot(fx, fz))
        val = d - thickness / 2
    else:
        f = _field(kind, X * k, Y * k, Z * k)
        # |f| is ~ distance * k near the zero sheet: turn the sheet into a wall 'thickness' thick
        grad = {"Gyroid": 1.0, "Diamond": 1.0, "Schwarz P": 1.0}[kind]
        val = np.abs(f) / (k * grad) - thickness / 2
    # seal the outside of the block so the surface is closed
    val[[0, -1], :, :] = val[:, [0, -1], :] = 0  # placeholder to keep shape (overwritten below)
    val[0, :, :] = val[-1, :, :] = vox
    val[:, 0, :] = val[:, -1, :] = vox
    val[:, :, 0] = val[:, :, -1] = vox
    vol = mn.simpleVolumeFrom3Darray(np.ascontiguousarray(val, dtype=np.float32))
    vol.voxelSize = mr.Vector3f(vox, vox, vox)
    p = mr.MarchingCubesParams()
    p.iso = 0.0
    p.lessInside = True
    m = mr.marchingCubes(vol, p)
    origin = lo - vox - 0.5 * vox + 0.5 * vox  # grid index 0 sits at lo - vox
    return ops.simplify_voxel_result(ops.translate(m, *origin), vox)


def lattice_infill(m, kind="Gyroid", cell=10.0, thickness=1.0, wall=1.6, quality="normal", log=print):
    """Hollow the object, keeping an outer wall, and fill the inside with a lattice.
    Lighter and faster to print, still strong."""
    shell = ops.hollow(m, wall, quality)
    log("made the outer wall")
    inner = ops.offset(m, -wall * 0.5, quality)  # lattice reaches half-way into the wall: firmly joined
    bb = inner.computeBoundingBox()
    block = lattice_block((bb.min.x, bb.min.y, bb.min.z), (bb.max.x, bb.max.y, bb.max.z), kind, cell, thickness)
    log(f"built {kind} lattice ({block.topology.numValidFaces():,} triangles)")
    core = ops.boolean(block, inner, "Intersect (A and B)")
    log("trimmed the lattice to the inside")
    return _drop_crumbs(ops.boolean(shell, core, "Union (A + B)"))


def _drop_crumbs(m, fraction=0.005):
    """Remove loose fragments smaller than 'fraction' of the total volume (cut-off lattice ends)."""
    parts = ops.split_parts(m)
    if len(parts) < 2:
        return m
    vols = np.array([abs(p.volume()) for p in parts])
    keep = [p for p, v in zip(parts, vols) if v >= vols.sum() * fraction]
    return ops.merge(keep) if keep else m


def lattice_solid(m, kind="Gyroid", cell=10.0, thickness=1.0, quality="normal"):
    """Turn the whole object into lattice (no outer skin)."""
    bb = m.computeBoundingBox()
    block = lattice_block((bb.min.x, bb.min.y, bb.min.z), (bb.max.x, bb.max.y, bb.max.z), kind, cell, thickness)
    return _drop_crumbs(ops.boolean(block, m, "Intersect (A and B)"))


# ================================================================ deformers (lattice modifier)
def _axis_ix(axis):
    return "XYZ".index(axis)


def _densify(m, steps=60):
    """Deformers move points; a coarse model (e.g. a 12-triangle box) needs extra points to bend."""
    target = ops.diag(m) / steps
    if float(m.averageEdgeLength()) > target * 1.5 or m.topology.numValidVerts() < 2000:
        return ops.subdivide(m, target, smooth=False)
    return m


def bend(m, axis: str, angle_deg: float, bend_dir: str = "auto"):
    """Bend the object along its length (axis) by a total angle."""
    m = _densify(m)
    v, f = to_numpy(m)
    v = v.astype(np.float64)
    a = _axis_ix(axis)
    others = [i for i in range(3) if i != a]
    b = others[1] if bend_dir == "auto" else _axis_ix(bend_dir)
    lo, hi = v[:, a].min(), v[:, a].max()
    L = hi - lo
    theta = math.radians(angle_deg)
    if abs(theta) < 1e-9 or L <= 0:
        return copy(m)
    R = L / theta
    c = (v[:, b].min() + v[:, b].max()) / 2
    t = (v[:, a] - lo) / L * theta
    r = R - (v[:, b] - c)
    out = v.copy()
    out[:, a] = lo + r * np.sin(t)
    out[:, b] = c + R - r * np.cos(t)
    return from_numpy(out, f)


def twist(m, axis: str, angle_deg: float):
    """Twist around an axis: the far end turns by angle (degrees)."""
    m = _densify(m)
    v, f = to_numpy(m)
    v = v.astype(np.float64)
    a = _axis_ix(axis)
    p, q = [i for i in range(3) if i != a]
    lo, hi = v[:, a].min(), v[:, a].max()
    cp, cq = (v[:, p].min() + v[:, p].max()) / 2, (v[:, q].min() + v[:, q].max()) / 2
    t = (v[:, a] - lo) / ((hi - lo) or 1) * math.radians(angle_deg)
    x, y = v[:, p] - cp, v[:, q] - cq
    out = v.copy()
    out[:, p] = cp + x * np.cos(t) - y * np.sin(t)
    out[:, q] = cq + x * np.sin(t) + y * np.cos(t)
    return from_numpy(out, f)


def taper(m, axis: str, end_scale_pct: float):
    """Scale cross-sections linearly along an axis: 100 % at the start, end_scale at the far end."""
    m = _densify(m)
    v, f = to_numpy(m)
    v = v.astype(np.float64)
    a = _axis_ix(axis)
    p, q = [i for i in range(3) if i != a]
    lo, hi = v[:, a].min(), v[:, a].max()
    cp, cq = (v[:, p].min() + v[:, p].max()) / 2, (v[:, q].min() + v[:, q].max()) / 2
    s = 1 + (v[:, a] - lo) / ((hi - lo) or 1) * (end_scale_pct / 100 - 1)
    out = v.copy()
    out[:, p] = cp + (v[:, p] - cp) * s
    out[:, q] = cq + (v[:, q] - cq) * s
    return from_numpy(out, f)


def lattice_deform(m, grid_moves: np.ndarray):
    """Free-form (cage) deformation: grid_moves is an (nx, ny, nz, 3) array of control-point
    displacements (mm) over the object's bounding box; trilinear (Bernstein) blending."""
    m = _densify(m)
    v, f = to_numpy(m)
    v = v.astype(np.float64)
    lo, hi = v.min(axis=0), v.max(axis=0)
    u = (v - lo) / np.where(hi - lo > 0, hi - lo, 1)
    nx, ny, nz, _ = grid_moves.shape
    from math import comb

    def bern(n, t):
        return np.stack([comb(n - 1, i) * t ** i * (1 - t) ** (n - 1 - i) for i in range(n)], axis=1)

    bx, by, bz = bern(nx, u[:, 0]), bern(ny, u[:, 1]), bern(nz, u[:, 2])
    disp = np.einsum("pi,pj,pk,ijkc->pc", bx, by, bz, grid_moves)
    return from_numpy(v + disp, f)


# ================================================================ segment / place / arrange
def segment_by_edges(m, angle_deg=40.0, min_faces=None):
    """Split into separate objects along sharp edges (e.g. the faces of a mechanical part)."""
    m = packed(m)
    v, f = to_numpy(m)
    f = f.astype(np.int64)
    nf = len(f)
    tri = v[f].astype(np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e.sort(axis=1)
    fid = np.tile(np.arange(nf), 3)
    key = e[:, 0] * (len(v) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    ks, fs = key[order], fid[order]
    same = ks[1:] == ks[:-1]
    a, b = fs[:-1][same], fs[1:][same]
    smooth = (n[a] * n[b]).sum(axis=1) >= math.cos(math.radians(angle_deg))
    g = sparse.coo_matrix((np.ones(smooth.sum()), (a[smooth], b[smooth])), shape=(nf, nf))
    k, lab = connected_components(g, directed=False)
    if min_faces is None:
        min_faces = max(1, nf // 20000)  # ignore specks, but keep small flat faces of simple parts
    parts = []
    for i in range(k):
        mask = lab == i
        if mask.sum() >= min_faces:
            p = m.cloneRegion(ops._fbs(mask))
            p.pack()
            parts.append(p)
    parts.sort(key=lambda x: -x.topology.numValidFaces())
    return parts


def place_on(obj, target, direction="down"):
    """Move obj straight down (or along -Z) until it rests on target's surface."""
    v, _ = to_numpy(obj)
    sel = v[np.argsort(v[:, 2])[: min(len(v), 4000)]]  # the lowest vertices are the ones that touch
    tp = mr.MeshPart(target)
    best = None
    down = mr.Vector3f(0, 0, -1)
    for p in sel:
        hit = mr.rayMeshIntersect(tp, mr.Line3f(mr.Vector3f(*map(float, p)), down))
        if hit:
            d = hit.distanceAlongLine
            best = d if best is None else min(best, d)
    if best is None:
        raise RuntimeError("Nothing of the target is below the object. Move it over the target first.")
    return ops.translate(obj, 0, 0, -best)


def arrange_on_bed(meshes, bed=256.0, gap=5.0):
    """Lay objects out side by side on a square bed (by their footprints), all resting on Z=0.
    Returns new meshes in the same order; raises if they do not fit."""
    sizes = []
    for m in meshes:
        bb = m.computeBoundingBox()
        sizes.append((bb.size().x, bb.size().y))
    order = sorted(range(len(meshes)), key=lambda i: -sizes[i][1])
    x = y = row_h = 0.0
    pos = {}
    for i in order:
        w, h = sizes[i]
        if x + w > bed and x > 0:
            x, y = 0.0, y + row_h + gap
            row_h = 0.0
        pos[i] = (x, y)
        x += w + gap
        row_h = max(row_h, h)
    total_h = y + row_h
    used_w = max(pos[i][0] + sizes[i][0] for i in pos)
    off_x, off_y = -used_w / 2, -total_h / 2  # centre the layout on the bed (bed centre = origin)
    out = []
    for i, m in enumerate(meshes):
        bb = m.computeBoundingBox()
        px, py = pos[i]
        out.append(ops.translate(m, off_x + px - bb.min.x, off_y + py - bb.min.y, -bb.min.z))
    fits = used_w <= bed and total_h <= bed
    return out, fits, (used_w, total_h)


# ================================================================ wall thickness of shell models
def outer_faces(m, samples=30000, cavity_dist=None, log=print):
    """For a model that is already a shell (helmet, mask, vase): which triangles belong to the
    OUTSIDE skin? A ray shot outwards from an outside triangle escapes (or hits a nearby fold of
    the outside); from an inside triangle it crosses the cavity and hits the far wall.
    Rays are shot from a sample of triangles and the answer is spread over the surface."""
    m = packed(m)
    v, f = to_numpy(m)
    f = f.astype(np.int64)
    nf = len(f)
    tri = v[f].astype(np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    cen = tri.mean(axis=1)
    diag = ops.diag(m)
    if cavity_dist is None:
        cavity_dist = diag * 0.08
    rng = np.random.default_rng(0)
    seeds = rng.choice(nf, size=min(samples, nf), replace=False)
    mp = mr.MeshPart(m)
    label = np.zeros(len(seeds), bool)  # True = outside skin
    for i, s in enumerate(seeds):
        o = cen[s] + n[s] * (diag * 1e-5)
        hit = mr.rayMeshIntersect(mp, mr.Line3f(mr.Vector3f(*o), mr.Vector3f(*n[s])))
        label[i] = (not hit) or hit.distanceAlongLine < cavity_dist
    log(f"ray test: {label.mean() * 100:.0f} % of {len(seeds):,} samples face outwards")
    # spread the sample answers over the surface: every triangle takes the label of the nearest sample
    # measured ALONG the surface (so the answer never jumps through the wall)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e.sort(axis=1)
    fid = np.tile(np.arange(nf), 3)
    key = e[:, 0] * (len(v) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    ks, fs = key[order], fid[order]
    same = ks[1:] == ks[:-1]
    a, b = fs[:-1][same], fs[1:][same]
    w = np.linalg.norm(cen[a] - cen[b], axis=1) + 1e-9
    g = sparse.coo_matrix((w, (a, b)), shape=(nf, nf)).tocsr()
    from scipy.sparse.csgraph import dijkstra
    _, _, src = dijkstra(g, directed=False, indices=seeds, min_only=True, return_predecessors=True)
    seed_pos = -np.ones(nf, np.int64)
    seed_pos[seeds] = np.arange(len(seeds))
    out = np.zeros(nf, bool)
    ok = src >= 0
    out[ok] = label[seed_pos[src[ok]]]
    return out


def outer_envelope(m, log=print):
    """The solid enclosed by the outside skin only (cavity filled, openings capped)."""
    m = packed(m)
    mask = outer_faces(m, log=log)
    sheet = m.cloneRegion(ops._fbs(mask))
    sheet.pack()
    parts = ops.split_parts(sheet)
    sheet = parts[0]  # the big outside skin; drops stray flecks
    log(f"outside skin: {sheet.topology.numValidFaces():,} triangles, {len(ops.holes(sheet))} opening(s) to cap")
    env = ops.fill_holes(sheet)
    if env.volume() < 0:
        env.topology.flipOrientation()
    return env


def set_wall_thickness(m, wall, quality="normal", log=print):
    """Shell models (already hollow): keep the outside exactly and make the wall 'wall' mm thick
    by removing material that is deeper than that from the outside. Works on solid models too
    (then it is the same as Hollow)."""
    env = outer_envelope(m, log=log)
    core = ops.inner_cavity(env, wall, quality)
    log(f"removing everything deeper than {wall} mm from the outside")
    return ops.boolean(m, core, "Subtract (A - B)")


# ================================================================ surface distance
def geodesic(m, p0, p1):
    """Shortest path over the surface between two points. Returns (Nx3 path, length mm)."""
    def get(obj, name):
        x = getattr(obj, name)
        return x() if callable(x) else x

    a = m.projectPoint(mr.Vector3f(*map(float, p0)))
    b = m.projectPoint(mr.Vector3f(*map(float, p1)))
    ma = a.mtp(m.topology) if callable(a.mtp) else a.mtp
    mb = b.mtp(m.topology) if callable(b.mtp) else b.mtp
    path = mr.computeGeodesicPath(m, ma, mb, mr.GeodesicPathApprox.FastMarching)
    pa, pb = get(get(a, "proj"), "point"), get(get(b, "proj"), "point")
    pts = [np.array([pa.x, pa.y, pa.z])]
    for ep in path:
        q = m.edgePoint(ep)
        pts.append(np.array([q.x, q.y, q.z]))
    pts.append(np.array([pb.x, pb.y, pb.z]))
    pts = np.array(pts)
    return pts, float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
