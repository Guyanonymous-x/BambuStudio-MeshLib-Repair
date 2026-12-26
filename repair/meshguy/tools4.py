"""MeshGuy: the rest of the MeshInspector ribbons - surface path cut, text on mesh,
selection helpers, alignment, point-cloud editing, lines (polylines), CT voxels,
G-code viewing, distance maps, extra feature fits, multi clone and slice diagnostics."""
from __future__ import annotations

import math
import os

import numpy as np
import meshlib.mrmeshpy as mr
import meshlib.mrmeshnumpy as mn
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import ops, tools, tools2, tools3
from .ops import to_numpy, from_numpy, packed, copy


# ================================================================ helpers
def _mtp(m, p):
    pr = m.projectPoint(mr.Vector3f(*map(float, p)))
    return pr.mtp(m.topology) if callable(pr.mtp) else pr.mtp


def _rot_between(a, b):
    """Rotation matrix turning unit vector a onto unit vector b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(np.dot(a, b))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        p = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        k = np.cross(a, p)
        k /= np.linalg.norm(k)
        return 2 * np.outer(k, k) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def apply_matrix(m, R=np.eye(3), t=np.zeros(3)):
    v, f = to_numpy(m)
    v = v.astype(np.float64) @ np.asarray(R).T + np.asarray(t)
    if np.linalg.det(R) < 0:
        f = f[:, ::-1]
    return from_numpy(v, f)


def face_data(m):
    v, f = to_numpy(packed(m))
    tri = v[f].astype(np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    n /= (2 * area[:, None] + 1e-12)
    return v, f, tri.mean(axis=1), n, area


def catmull_rom(pts, closed=False, per_seg=12):
    p = np.asarray(pts, float)
    if len(p) < 3:
        return p
    if closed:
        p = np.vstack([p[-1], p, p[0], p[1]])
    else:
        p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0, 1, per_seg, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(p[-2])
    return np.array(out)


# ================================================================ Mesh Cut & Measure
def surface_contour(m, pts, closed=True, spline=False):
    """Path over the surface through the clicked points (geodesic between them, or a smooth
    spline projected onto the surface). Returns (OneMeshContour, polyline Nx3, length mm)."""
    pts = np.asarray(pts, float)
    if spline and len(pts) >= 3:
        pts = catmull_rom(pts, closed, 10)
    mt = mr.std_vector_MeshTriPointT_float()
    for p in pts:
        mt.append(_mtp(m, p))
    cont = mr.convertMeshTriPointsToClosedContour(m, mt) if closed else mr.convertMeshTriPointsToMeshContour(m, mt)
    oc = mr.OneMeshContours()
    oc.push_back(cont)
    coords = mr.extractMeshContours(oc)
    poly = np.array([[q.x, q.y, q.z] for q in coords[0]]) if len(coords) else pts
    length = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum()) if len(poly) > 1 else 0.0
    return cont, poly, length


def cut_along_path(m, pts, closed=True, spline=False):
    """Cut the surface along the path. Returns (cut mesh, list of face masks for the pieces,
    left-side mask). The pieces are ordered big to small."""
    m = copy(packed(m))
    cont, poly, length = surface_contour(m, pts, closed, spline)
    oc = mr.OneMeshContours()
    oc.push_back(cont)
    res = mr.cutMesh(m, oc)
    cut_edges = mr.UndirectedEdgeBitSet()
    cut_edges.resize(m.topology.undirectedEdgeSize(), False)
    left = None
    for path in res.resultCut:
        for e in path:
            cut_edges.set(e.undirected(), True)
    try:
        left_fbs = mr.fillContourLeft(m.topology, res.resultCut[0])
    except Exception:
        left_fbs = None
    m2 = copy(m)
    m2.pack() if False else None
    comps = mr.MeshComponents.getAllComponents(mr.MeshPart(m), mr.MeshComponents.FaceIncidence.PerEdge, cut_edges)
    nf = m.topology.faceSize()
    masks = []
    for c in comps:
        arr = np.asarray(mn.getNumpyBitSet(c), bool)
        mk = np.zeros(nf, bool)
        mk[:min(nf, len(arr))] = arr[:nf]
        masks.append(mk)
    if left_fbs is not None:
        arr = np.asarray(mn.getNumpyBitSet(left_fbs), bool)
        left = np.zeros(nf, bool)
        left[:min(nf, len(arr))] = arr[:nf]
    # keep only valid faces and convert to packed order
    valid = np.asarray(mn.getNumpyBitSet(m.topology.getValidFaces()), bool)[:nf]
    order = np.flatnonzero(valid)
    m.pack()
    masks = [mk[order] for mk in masks]
    left = None if left is None else left[order]
    areas = [face_area_sum(m, mk) for mk in masks]
    masks = [mk for _, mk in sorted(zip(areas, masks), key=lambda t: -t[0])]
    return m, masks, left, poly, length


def face_area_sum(m, mask):
    _, _, _, _, area = face_data(m)
    return float(area[mask[:len(area)]].sum())


# ================================================================ text on mesh
def text_on_surface(target, point, normal, text, height, depth, engrave, font="Noto Sans", up=(0, 0, 1)):
    """Emboss (raise) or engrave (cut) text at a clicked point, facing out along the surface normal."""
    t = tools.text_mesh(text, height, depth + 0.4, font)  # z = 0 .. depth+0.4, centred in x/y
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    R1 = _rot_between([0, 0, 1], n)
    # keep the text upright: rotate about the normal so text +Y follows the projected 'up'
    up = np.asarray(up, float)
    up_p = up - n * np.dot(up, n)
    if np.linalg.norm(up_p) < 1e-6:
        up_p = np.array([0, 1.0, 0]) - n * n[1]
    y_now = R1 @ np.array([0, 1.0, 0])
    ang = math.atan2(np.dot(np.cross(y_now, up_p), n), np.dot(y_now, up_p))
    R2 = _rot_between([1, 0, 0], [1, 0, 0])
    c, s = math.cos(ang), math.sin(ang)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    R2 = np.eye(3) + s * K + (1 - c) * K @ K
    R = R2 @ R1
    sink = depth if engrave else 0.4
    pos = np.asarray(point, float) - n * sink
    placed = apply_matrix(t, R, pos)
    return ops.boolean(target, placed, "Subtract (A - B)" if engrave else "Union (A + B)")


# ================================================================ re-position, mesh to voxels
def reposition(m, iterations=3):
    """Even out triangle shapes by sliding points along the surface (shape kept)."""
    orig = copy(packed(m))
    r = ops.smooth(orig, iterations, 0.5, keep_volume=False)
    v, f = to_numpy(r)
    d = ops.deviation(orig, r)
    nrm = mn.toNumpyArray(mr.computePerVertNormals(r))[:len(v)]
    v = v - nrm * d[:, None]  # pull every point back onto the original surface
    return from_numpy(v, f)


class Volume:
    """Voxel volume: data[z, y, x] (float32), spacing (sx, sy, sz) mm, origin (x, y, z) mm."""

    def __init__(self, data, spacing=(1, 1, 1), origin=(0, 0, 0), name="volume"):
        self.data = np.ascontiguousarray(data, np.float32)
        self.spacing = np.asarray(spacing, float)
        self.origin = np.asarray(origin, float)
        self.name = name

    @property
    def shape(self):
        return self.data.shape

    def stats(self):
        d = self.data
        return {"shape (z,y,x)": tuple(int(x) for x in d.shape), "spacing mm": tuple(round(float(x), 4) for x in self.spacing),
                "min": float(d.min()), "max": float(d.max()), "mean": float(d.mean()), "std": float(d.std())}

    def to_pv(self):
        import pyvista as pv
        g = pv.ImageData(dimensions=self.data.shape[::-1], spacing=tuple(self.spacing), origin=tuple(self.origin))
        g.point_data["values"] = self.data.ravel(order="C")
        return g


def mesh_to_volume(m, voxel=None, max_voxels=8_000_000):
    """Signed-distance voxels of a mesh (negative inside)."""
    bb = m.computeBoundingBox()
    lo = np.array([bb.min.x, bb.min.y, bb.min.z])
    hi = np.array([bb.max.x, bb.max.y, bb.max.z])
    size = hi - lo
    voxel = voxel or float((np.prod(size + 1e-9) / 2e6) ** (1 / 3))
    pad = 2 * voxel
    n = np.ceil((size + 2 * pad) / voxel).astype(int) + 1
    while np.prod(n) > max_voxels:
        voxel *= 1.2
        pad = 2 * voxel
        n = np.ceil((size + 2 * pad) / voxel).astype(int) + 1
    org = lo - pad
    zs, ys, xs = [org[i] + np.arange(n[i]) * voxel for i in (2, 1, 0)]
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()].astype(np.float32)
    d = mr.findSignedDistances(m, mn.fromNumpyArray(pts))
    vals = np.array(d.vec, np.float32).reshape(Z.shape)
    return Volume(vals, (voxel,) * 3, org, "voxels")


def volume_to_mesh(vol, iso, less_inside=False):
    p = mr.MarchingCubesParams()
    p.iso = float(iso)
    p.lessInside = bool(less_inside)
    sv = mn.simpleVolumeFrom3Darray(np.ascontiguousarray(np.transpose(vol.data, (2, 1, 0))))  # -> [x, y, z]
    sv.voxelSize = mr.Vector3f(*map(float, vol.spacing))
    m = mr.marchingCubes(sv, p)
    if m.topology.numValidFaces() == 0:
        raise RuntimeError("No surface at that level. Pick a value between the volume's min and max.")
    return ops.translate(m, *(vol.origin - vol.spacing * 0.5 + vol.spacing * 0.5))


# ================================================================ selection helpers
def project_to_screen(points, M, w, h):
    """World points -> display pixels using a VTK composite projection matrix (4x4)."""
    P = np.c_[points, np.ones(len(points))] @ np.asarray(M).T
    ndc = P[:, :3] / P[:, 3:4]
    return np.c_[(ndc[:, 0] + 1) * 0.5 * w, (ndc[:, 1] + 1) * 0.5 * h], ndc[:, 2]


def in_polygon(xy, poly):
    from matplotlib.path import Path
    return Path(np.asarray(poly)).contains_points(xy)


def boundary_faces(cache):
    cnt = np.bincount(np.concatenate([cache.pa, cache.pb]), minlength=cache.nf)
    return cnt < 3


def not_smooth_faces(cache, angle_deg=30.0):
    bad = (cache.fn[cache.pa] * cache.fn[cache.pb]).sum(axis=1) < math.cos(math.radians(angle_deg))
    out = np.zeros(cache.nf, bool)
    out[cache.pa[bad]] = True
    out[cache.pb[bad]] = True
    return out


def small_area_faces(m, max_area):
    _, _, _, _, area = face_data(m)
    return area < max_area


def small_components(m, max_area):
    m = packed(m)
    nf = m.topology.numValidFaces()
    out = np.zeros(nf, bool)
    for c in mr.MeshComponents.getAllComponents(mr.MeshPart(m)):
        if m.area(c) < max_area:
            arr = np.asarray(mn.getNumpyBitSet(c), bool)[:nf]
            out[:len(arr)] |= arr
    return out


def partition_labels(m, angle_deg=40.0):
    """Label every face with the smooth patch it belongs to (patches end at sharp edges)."""
    v, f, cen, n, _ = face_data(m)
    nf = len(f)
    f = f.astype(np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e.sort(axis=1)
    fid = np.tile(np.arange(nf), 3)
    key = e[:, 0] * (len(v) + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    ks, fs = key[o], fid[o]
    s = ks[1:] == ks[:-1]
    a, b = fs[:-1][s], fs[1:][s]
    ok = (n[a] * n[b]).sum(axis=1) >= math.cos(math.radians(angle_deg))
    g = sparse.coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(nf, nf))
    return connected_components(g, directed=False)[1]


def label_colors(labels, mesh):
    rng = np.random.default_rng(7)
    pal = rng.integers(60, 255, size=(labels.max() + 1, 3)).astype(np.uint8)
    v, f = to_numpy(packed(mesh))
    col = np.zeros((len(v), 3), np.uint8)
    col[f[:, 0]] = pal[labels]
    col[f[:, 1]] = pal[labels]
    col[f[:, 2]] = pal[labels]
    return col


def collision_masks(a, b):
    fa, fb = mr.findCollidingTriangleBitsets(mr.MeshPart(packed(a)), mr.MeshPart(packed(b)))
    na, nb = packed(a).topology.numValidFaces(), packed(b).topology.numValidFaces()
    ma = np.zeros(na, bool)
    mb = np.zeros(nb, bool)
    xa = np.asarray(mn.getNumpyBitSet(fa), bool)[:na]
    xb = np.asarray(mn.getNumpyBitSet(fb), bool)[:nb]
    ma[:len(xa)] = xa
    mb[:len(xb)] = xb
    return ma, mb


# ================================================================ alignment
def _icp_once(flt, ref, R0=np.eye(3), t0=np.zeros(3), iters=60):
    xf0 = mr.AffineXf3f(mr.Matrix3f(*[mr.Vector3f(*map(float, r)) for r in R0]), mr.Vector3f(*map(float, t0)))
    samp = max(ops.diag(ref) / 200, 1e-3)
    icp = mr.ICP(mr.MeshOrPointsXf(mr.MeshOrPoints(flt), xf0), mr.MeshOrPointsXf(mr.MeshOrPoints(ref), mr.AffineXf3f()), samp)
    pr = mr.ICPProperties()
    pr.iterLimit = int(iters)
    icp.setParams(pr)
    xf = icp.calculateTransformation()
    rms = math.sqrt(max(icp.getMeanSqDistToPoint(), 0.0))
    A = xf.A
    R = np.array([[A.x.x, A.x.y, A.x.z], [A.y.x, A.y.y, A.y.z], [A.z.x, A.z.y, A.z.z]])
    t = np.array([xf.b.x, xf.b.y, xf.b.z])
    return R, t, rms


def _pca(m):
    v, _ = to_numpy(m)
    c = v.mean(axis=0)
    _, vec = np.linalg.eigh(np.cov((v - c).T))
    return c, vec[:, ::-1]


def register(flt, ref, global_search=False, log=print):
    """Move 'flt' onto 'ref' (best fit of the surfaces). global_search tries many starting
    orientations (for scans that start far apart or turned around)."""
    starts = [(np.eye(3), np.zeros(3))]
    if global_search:
        cf, af = _pca(flt)
        cr, ar = _pca(ref)
        starts = []
        for sx in (1, -1):
            for sy in (1, -1):
                for perm in ((0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)):
                    B = af[:, perm] * np.array([sx, sy, 1])
                    if np.linalg.det(B) < 0:
                        B[:, 2] *= -1
                    R = ar @ B.T
                    starts.append((R, cr - R @ cf))
    best = None
    for R0, t0 in starts:
        R, t, rms = _icp_once(flt, ref, R0, t0)
        if best is None or rms < best[2]:
            best = (R, t, rms)
    log(f"best fit: average gap {best[2]:.4f} mm ({len(starts)} start(s) tried)")
    return apply_matrix(flt, best[0], best[1]), best[2]


def freeform_align(flt, ref, grid=5, rounds=4, stiffness=0.005, log=print):
    """Rigid best fit, then bend 'flt' smoothly (cage deformation) so its surface hugs 'ref'."""
    cur, rms = register(flt, ref, False, log)
    rv, _ = to_numpy(ref)
    tree = cKDTree(rv)
    from math import comb
    for _ in range(rounds):
        v, f = to_numpy(cur)
        v = v.astype(np.float64)
        idx = np.random.default_rng(0).choice(len(v), size=min(len(v), 20000), replace=False)
        lo, hi = v.min(axis=0), v.max(axis=0)
        u = (v - lo) / np.where(hi - lo > 0, hi - lo, 1)
        B = [np.stack([comb(grid - 1, i) * u[:, k] ** i * (1 - u[:, k]) ** (grid - 1 - i) for i in range(grid)], axis=1)
             for k in range(3)]
        W = np.einsum("pi,pj,pk->pijk", B[0], B[1], B[2]).reshape(len(v), -1)
        _, nn = tree.query(v[idx])
        target = rv[nn] - v[idx]
        Ws = W[idx]
        A = Ws.T @ Ws + stiffness * len(idx) * np.eye(Ws.shape[1])
        C = np.linalg.solve(A, Ws.T @ target)
        cur = from_numpy(v + W @ C, f)
    d = np.abs(ops.deviation(ref, cur))
    log(f"freeform fit: average gap {np.nanmean(d):.4f} mm")
    return cur


def align_321(m, p1, p2, p3):
    """3-2-1 align from three clicked points: p1 -> origin, p1->p2 -> +X, p3 sets the XY plane."""
    p1, p2, p3 = map(lambda p: np.asarray(p, float), (p1, p2, p3))
    x = p2 - p1
    x /= np.linalg.norm(x)
    z = np.cross(x, p3 - p1)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return apply_matrix(m, R, -R @ p1)


def selection_plane(m, mask):
    v, f, cen, n, area = face_data(m)
    pts = v[np.unique(f[mask].ravel())].astype(np.float64)
    c = pts.mean(axis=0)
    nn = np.linalg.svd(pts - c, full_matrices=False)[2][2]
    if np.dot(nn, (n[mask] * area[mask, None]).sum(axis=0)) < 0:
        nn = -nn  # point outwards like the faces
    return c, nn


def align_selection_down(m, mask):
    """Rotate so the selected flat area faces straight down, then put it on the bed."""
    c, nn = selection_plane(m, mask)
    R = _rot_between(nn, [0, 0, -1])
    out = apply_matrix(m, R, c - R @ c)
    return ops.drop_to_floor(out)


def make_axis(m, mask, axis):
    """Turn the object so the selected area's normal points along +X, +Y or +Z."""
    c, nn = selection_plane(m, mask)
    target = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[axis]
    R = _rot_between(nn, target)
    return apply_matrix(m, R, c - R @ c)


# ================================================================ feature fits (extra)
def fit_point(pts):
    return {"position": pts.mean(axis=0)}


def fit_line(pts):
    c = pts.mean(axis=0)
    d = np.linalg.svd(pts - c, full_matrices=False)[2][0]
    t = (pts - c) @ d
    off = pts - c - np.outer(t, d)
    return {"point": c, "direction": d, "length": float(np.ptp(t)),
            "rms": float(np.sqrt(np.mean((off ** 2).sum(axis=1))))}


def fit_cone(pts, normals):
    nc = normals - normals.mean(axis=0)
    w, vec = np.linalg.eigh(nc.T @ nc)
    axis = vec[:, 0]
    s = normals @ axis
    if s.mean() < 0:
        axis, s = -axis, -s
    half = math.degrees(math.asin(np.clip(abs(s.mean()), 0, 1)))
    # apex: every surface point satisfies n . (p - apex) = 0
    apex = np.linalg.lstsq(normals, (normals * pts).sum(axis=1), rcond=None)[0]
    h = (pts - apex) @ axis
    resid = (normals * (pts - apex)).sum(axis=1)
    return {"apex": apex, "axis": axis, "half_angle_deg": half, "height": float(np.ptp(h)),
            "rms": float(np.sqrt(np.mean(resid ** 2)))}


def refine_fit(kind, m, mask, k=2.0, rounds=3):
    """Fit, drop points far from the fitted shape, fit again (ignores bumps and edges)."""
    v, f, cen, n, area = face_data(m)
    sel = mask.copy()
    res = None
    for _ in range(rounds):
        res = tools.fit_feature(kind, m, sel) if kind in ("Plane", "Sphere", "Cylinder", "Circle") else None
        if res is None or "rms" not in res or res["rms"] == 0:
            break
        if kind == "Plane":
            d = np.abs((cen - res["centre"]) @ res["normal"])
        elif kind == "Sphere":
            d = np.abs(np.linalg.norm(cen - res["centre"], axis=1) - res["radius"])
        elif kind == "Cylinder":
            q = cen - res["axis_point"]
            d = np.abs(np.linalg.norm(q - np.outer(q @ res["axis"], res["axis"]), axis=1) - res["radius"])
        else:
            break
        keep = sel & (d <= k * res["rms"] + 1e-9)
        if keep.sum() < 10 or keep.sum() == sel.sum():
            break
        sel = keep
    return res, int(sel.sum())


def dense_bbox(m):
    """Tightest rotated box around the object (oriented bounding box)."""
    import trimesh
    v, _ = to_numpy(m)
    hull = mr.makeConvexHull(m)
    hv, _ = to_numpy(hull)
    T, ext = trimesh.bounds.oriented_bounds(hv)
    T = np.linalg.inv(T)
    return T, np.asarray(ext)


# ================================================================ point-cloud editing
C3 = tools3.Cloud


def cloud_keep(c, mask):
    return C3(c.points[mask], None if c.normals is None else c.normals[mask],
              None if c.colors is None else c.colors[mask])


def cloud_outlier_mask(c, k=16, sigma=2.0):
    d, _ = cKDTree(c.points).query(c.points, k=k + 1)
    mean = d[:, 1:].mean(axis=1)
    return mean >= mean.mean() + sigma * mean.std()


def cloud_boundary_mask(c, k=20, factor=0.4):
    """Points on the edge of a scan: their neighbours all lie to one side."""
    d, idx = cKDTree(c.points).query(c.points, k=k + 1)
    nb = c.points[idx[:, 1:]]
    off = np.linalg.norm(nb.mean(axis=1) - c.points, axis=1)
    return off > factor * d[:, 1:].mean(axis=1)


def cloud_smooth(c, k=16, strength=1.0):
    """Reduce scanner noise: move each point towards the best-fit plane of its neighbours."""
    _, idx = cKDTree(c.points).query(c.points, k=k)
    nb = c.points[idx]
    cen = nb.mean(axis=1)
    X = nb - cen[:, None, :]
    cov = np.einsum("pki,pkj->pij", X, X)
    _, vec = np.linalg.eigh(cov)
    nrm = vec[:, :, 0]
    dist = ((c.points - cen) * nrm).sum(axis=1)
    return C3(c.points - strength * dist[:, None] * nrm, c.normals, c.colors)


def cloud_flip_normals(c):
    return C3(c.points, None if c.normals is None else -c.normals, c.colors)


def cloud_combine(clouds):
    pts = np.vstack([c.points for c in clouds])
    nrm = np.vstack([c.normals for c in clouds]) if all(c.normals is not None for c in clouds) else None
    col = np.vstack([c.colors for c in clouds]) if all(c.colors is not None for c in clouds) else None
    return C3(pts, nrm, col)


def cloud_components(c, gap=None):
    gap = gap or tools3.cloud_spacing(c) * 4
    pairs = cKDTree(c.points).query_pairs(gap, output_type="ndarray")
    g = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(c.n, c.n))
    k, lab = connected_components(g, directed=False)
    parts = [cloud_keep(c, lab == i) for i in range(k)]
    return sorted([p for p in parts if p.n > 0], key=lambda p: -p.n)


def cloud_hull(c):
    pc = c.to_mr()
    return mr.makeConvexHull(pc)


def cloud_fusion(clouds, spacing=None):
    """Merge several scans into one surface (combine, thin, normals, build mesh)."""
    allc = cloud_combine(clouds)
    spacing = spacing or tools3.cloud_spacing(allc) * 1.5
    allc = tools3.cloud_downsample(allc, spacing)
    allc = tools3.cloud_normals(allc)
    return tools3.cloud_to_mesh(allc)


def terrain_to_mesh(c):
    """2.5D surface for terrain / height scans: triangulate in XY, keep the heights."""
    from scipy.spatial import Delaunay
    tri = Delaunay(c.points[:, :2])
    return from_numpy(c.points, tri.simplices)


def cloud_descriptor_colors(c, k=16):
    """Colour points by local roughness (blue = flat, red = rough/edges)."""
    _, idx = cKDTree(c.points).query(c.points, k=k)
    nb = c.points[idx]
    X = nb - nb.mean(axis=1)[:, None, :]
    w = np.linalg.eigvalsh(np.einsum("pki,pkj->pij", X, X))
    rough = w[:, 0] / (w.sum(axis=1) + 1e-12)
    t = np.clip(rough / (np.percentile(rough, 98) + 1e-12), 0, 1)
    import matplotlib
    col = (matplotlib.colormaps["coolwarm"](t)[:, :3] * 255).astype(np.uint8)
    return C3(c.points, c.normals, col), rough


# ================================================================ lines (polylines)
class Lines:
    def __init__(self, polys, closed=None):
        self.polys = [np.asarray(p, float) for p in polys if len(p) >= 2]
        self.closed = list(closed) if closed is not None else [bool(np.allclose(p[0], p[-1])) for p in self.polys]

    def copy(self):
        return Lines([p.copy() for p in self.polys], list(self.closed))

    def length(self):
        return float(sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in self.polys))

    def bbox(self):
        a = np.vstack(self.polys)
        return a.min(axis=0), a.max(axis=0)

    def info(self):
        lo, hi = self.bbox()
        return {"lines": len(self.polys), "closed": sum(self.closed), "points": sum(len(p) for p in self.polys),
                "total length mm": round(self.length(), 3), "size": tuple(round(float(x), 3) for x in hi - lo)}

    def to_pv(self):
        import pyvista as pv
        pts, cells, k = [], [], 0
        for p in self.polys:
            pts.append(p)
            cells += [len(p)] + list(range(k, k + len(p)))
            k += len(p)
        return pv.PolyData(np.vstack(pts), lines=np.array(cells))


def lines_derivative(L):
    """Per-line turning: total turn angle and sharpest corner (degrees)."""
    out = []
    for p in L.polys:
        d = np.diff(p, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
        ang = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(axis=1), -1, 1))) if len(d) > 1 else np.zeros(1)
        out.append((float(ang.sum()), float(ang.max())))
    return out


def rdp(p, eps):
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    if L < 1e-12:
        d = np.linalg.norm(p - a, axis=1)
    else:
        d = np.linalg.norm(np.cross(p - a, ab / L), axis=1)
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([rdp(p[:i + 1], eps)[:-1], rdp(p[i:], eps)])
    return np.vstack([a, b])


def lines_simplify(L, tol):
    return Lines([rdp(p, tol) for p in L.polys], L.closed)


def resample(p, step):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] == 0:
        return p
    t = np.linspace(0, s[-1], max(2, int(math.ceil(s[-1] / step)) + 1))
    return np.c_[[np.interp(t, s, p[:, k]) for k in range(3)]].T


def lines_subdivide(L, step):
    return Lines([resample(p, step) for p in L.polys], L.closed)


def lines_smooth(L, passes=3):
    out = []
    for p, cl in zip(L.polys, L.closed):
        q = p.copy()
        for _ in range(passes):
            if cl:
                q = (np.roll(q, 1, 0) + 2 * q + np.roll(q, -1, 0)) / 4
            else:
                q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
        out.append(q)
    return Lines(out, L.closed)


def lines_to_spline(L, per_seg=8):
    return Lines([catmull_rom(p[:-1] if cl and np.allclose(p[0], p[-1]) else p, cl, per_seg) for p, cl in
                  zip(L.polys, L.closed)], L.closed)


def lines_flip(L):
    return Lines([p[::-1].copy() for p in L.polys], L.closed)


def lines_offset(L, dist):
    """Offset lines in their XY plane. Closed outlines grow (+) or shrink (-); open lines get
    an outline at that distance all round (like a band of width 2 x distance)."""
    from matplotlib.path import Path

    def to_mr(q):
        c = mr.std_vector_Vector2_float()
        keep = np.r_[True, np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1) > 1e-6]  # no repeated points
        for x, y in q[keep, :2]:
            c.append(mr.Vector2f(float(x), float(y)))
        return c

    closed_loops = [p if np.allclose(p[0], p[-1]) else np.vstack([p, p[:1]])
                    for p, cl in zip(L.polys, L.closed) if cl or np.allclose(p[0], p[-1])]
    open_lines = [p for p, cl in zip(L.polys, L.closed) if not (cl or np.allclose(p[0], p[-1]))]
    out = []
    zs = [float(p[:, 2].mean()) for p in L.polys] or [0.0]
    z = float(np.mean(zs))
    if closed_loops:
        cont = mr.std_vector_std_vector_Vector2_float()
        for i, q in enumerate(closed_loops):
            # MeshLib grows CLOCKWISE outlines outwards: outer outlines clockwise, holes counter-clockwise
            depth = sum(Path(o[:, :2]).contains_point(q[0, :2]) for j, o in enumerate(closed_loops) if j != i)
            xy = q[:, :2]
            signed = 0.5 * np.sum(xy[:-1, 0] * xy[1:, 1] - xy[1:, 0] * xy[:-1, 1])
            if (signed < 0) != (depth % 2 == 0):
                q = q[::-1]
            cont.append(to_mr(q))
        out += [np.array([[q.x, q.y, z] for q in c]) for c in mr.offsetContours(cont, float(dist))]
    if open_lines:
        cont = mr.std_vector_std_vector_Vector2_float()
        for q in open_lines:
            cont.append(to_mr(q))
        prm = mr.OffsetContoursParams()
        prm.type = mr.OffsetContoursParams.Type.Shell
        out += [np.array([[q.x, q.y, z] for q in c]) for c in mr.offsetContours(cont, abs(float(dist)), prm)]
    out = [o for o in out if len(o) >= 2]
    if not out:
        raise RuntimeError("The offset removed everything (the shape is smaller than the offset).")
    return Lines(out, [True] * len(out))


def lines_tube(L, radius, sides=16):
    import pyvista as pv
    meshes = []
    for p in L.polys:
        line = pv.PolyData(np.asarray(p, float), lines=np.r_[len(p), np.arange(len(p))])
        t = line.tube(radius=radius, n_sides=sides, capping=True).triangulate().clean()
        faces = t.faces.reshape(-1, 4)[:, 1:]
        meshes.append(from_numpy(t.points, faces))
    if len(meshes) == 1:
        return meshes[0]
    try:
        return ops.unite_many(meshes)
    except Exception:
        return ops.merge(meshes)  # overlapping tubes that cannot be united: keep them as one object


def lines_to_plate(L, thickness):
    """Closed outlines -> flat filled shape (holes inside outlines stay holes), extruded upwards."""
    from matplotlib.path import Path
    loops = [p for p, cl in zip(L.polys, L.closed) if cl]
    cont = mr.std_vector_std_vector_Vector2_float()
    z = 0.0
    for i, p in enumerate(loops):
        q = p if np.allclose(p[0], p[-1]) else np.vstack([p, p[:1]])
        # nesting depth decides solid (even) or hole (odd); solids counter-clockwise, holes clockwise
        depth = sum(Path(o[:, :2]).contains_point(q[0, :2]) for j, o in enumerate(loops) if j != i)
        xy = q[:, :2]
        signed = 0.5 * np.sum(xy[:-1, 0] * xy[1:, 1] - xy[1:, 0] * xy[:-1, 1])
        if (signed > 0) != (depth % 2 == 0):
            q = q[::-1]
        c = mr.std_vector_Vector2_float()
        for x, y, _ in q:
            c.append(mr.Vector2f(float(x), float(y)))
        cont.append(c)
        z = float(p[:, 2].min())
    if not len(cont):
        raise RuntimeError("Lines to mesh needs closed outlines.")
    flat = mr.triangulateContours(cont)
    v, f = to_numpy(flat)
    v[:, 2] = z
    flat = from_numpy(v, f)
    if flat.volume() < 0 or True:
        pass
    m = copy(flat)
    mr.addBaseToPlanarMesh(m, float(-thickness)) if False else None
    # extrude: top copy + bottom copy + side walls (via extrude_base on the open flat sheet)
    top = ops.translate(flat, 0, 0, thickness)
    return tools.extrude_base(top, z)


def lines_to_points(L, step):
    return C3(np.vstack([resample(p, step) for p in L.polys]))


def lines_distance_map(L, path, px_per_mm=4.0):
    """Rasterise the lines (top view) into a PNG: white = line, fading with distance."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import distance_transform_edt
    lo, hi = L.bbox()
    pad = 5
    w = int((hi[0] - lo[0] + 2 * pad) * px_per_mm) + 1
    h = int((hi[1] - lo[1] + 2 * pad) * px_per_mm) + 1
    img = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(img)
    for p in L.polys:
        xy = [((x - lo[0] + pad) * px_per_mm, (hi[1] - y + pad) * px_per_mm) for x, y, _ in p]
        dr.line(xy, fill=255, width=1)
    d = distance_transform_edt(np.asarray(img) == 0) / px_per_mm
    out = (np.clip(1 - d / (pad * 2), 0, 1) * 65535).astype(np.uint16)
    Image.fromarray(out).save(path)
    return w, h


def lines_export_svg(L, path):
    lo, hi = L.bbox()
    w, h = hi[0] - lo[0], hi[1] - lo[1]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.3f}mm" height="{h:.3f}mm" '
             f'viewBox="0 0 {w:.3f} {h:.3f}">']
    for p, cl in zip(L.polys, L.closed):
        pts = " ".join(f"{x - lo[0]:.3f},{hi[1] - y:.3f}" for x, y, _ in p)
        tag = "polygon" if cl else "polyline"
        parts.append(f'<{tag} points="{pts}" fill="none" stroke="black" stroke-width="0.1"/>')
    parts.append("</svg>")
    open(path, "w").write("\n".join(parts))


def lines_export_dxf(L, path):
    out = ["0", "SECTION", "2", "ENTITIES"]
    for p, cl in zip(L.polys, L.closed):
        out += ["0", "POLYLINE", "8", "0", "66", "1", "70", "9" if cl else "8"]
        for x, y, z in p:
            out += ["0", "VERTEX", "8", "0", "10", f"{x:.4f}", "20", f"{y:.4f}", "30", f"{z:.4f}", "70", "32"]
        out += ["0", "SEQEND"]
    out += ["0", "ENDSEC", "0", "EOF"]
    open(path, "w").write("\n".join(out))


def mesh_boundaries(m):
    segs = []
    m = packed(m)
    for e0 in ops.holes(m):
        pts, e = [], e0
        while True:
            p = m.orgPnt(e)
            pts.append((p.x, p.y, p.z))
            e = m.topology.prev(e.sym())
            if e == e0 or len(pts) > 5_000_000:
                break
        pts.append(pts[0])
        segs.append(np.array(pts))
    return Lines(segs, [True] * len(segs))


def mesh_isolines(m, axis="Z", step=5.0):
    """Contour lines every 'step' mm along an axis (like a topographic map)."""
    k = "XYZ".index(axis)
    bb = m.computeBoundingBox()
    lo, hi = [bb.min.x, bb.min.y, bb.min.z][k], [bb.max.x, bb.max.y, bb.max.z][k]
    polys = []
    for pos in np.arange(math.ceil(lo / step) * step, hi, step):
        lines, _, _ = tools.section(m, axis, float(pos))
        polys += lines
    return Lines(polys)


def points_to_lines(c, max_gap=None):
    """Chain points into a polyline by always stepping to the nearest unused point."""
    pts = c.points
    max_gap = max_gap or tools3.cloud_spacing(c) * 5
    tree = cKDTree(pts)
    used = np.zeros(len(pts), bool)
    polys = []
    start = int(np.argmin(pts[:, 0]))
    while not used.all():
        cur = start
        chain = [cur]
        used[cur] = True
        while True:
            d, idx = tree.query(pts[cur], k=min(16, len(pts)))
            nxt = next((j for dd, j in zip(np.atleast_1d(d), np.atleast_1d(idx)) if not used[j] and dd <= max_gap), None)
            if nxt is None:
                break
            chain.append(nxt)
            used[nxt] = True
            cur = nxt
        if len(chain) > 1:
            polys.append(pts[chain])
        rest = np.flatnonzero(~used)
        if not len(rest):
            break
        start = int(rest[0])
    return Lines(polys)


# ================================================================ CT / voxels
def open_dicom(folder):
    dv = mr.VoxelsLoad.loadDicomFolder(folder, 4)
    vol = dv.vol
    arr = mn.getNumpy3Darray(vol)  # [x, y, z]
    vs = vol.voxelSize
    data = np.transpose(arr, (2, 1, 0))
    return Volume(data, (vs.x, vs.y, vs.z), (0, 0, 0), os.path.basename(folder))


def open_raw(path, dims_xyz, dtype="uint16", spacing=(1, 1, 1), little_endian=True, header=0):
    dt = np.dtype(dtype).newbyteorder("<" if little_endian else ">")
    nx, ny, nz = dims_xyz
    data = np.fromfile(path, dtype=dt, offset=header, count=nx * ny * nz).reshape(nz, ny, nx)
    return Volume(data.astype(np.float32), spacing, (0, 0, 0), os.path.basename(path))


def open_tiff(path_or_folder, spacing=(1, 1, 1)):
    from PIL import Image
    slices = []
    if os.path.isdir(path_or_folder):
        files = sorted(f for f in os.listdir(path_or_folder) if f.lower().endswith((".tif", ".tiff", ".png")))
        for f in files:
            slices.append(np.asarray(Image.open(os.path.join(path_or_folder, f)).convert("F")))
    else:
        im = Image.open(path_or_folder)
        i = 0
        while True:
            try:
                im.seek(i)
            except EOFError:
                break
            slices.append(np.asarray(im.convert("F")))
            i += 1
    if not slices:
        raise RuntimeError("No TIFF slices found.")
    return Volume(np.stack(slices), spacing, (0, 0, 0), os.path.basename(path_or_folder.rstrip("\\/")))


def vol_crop(vol, lo_frac, hi_frac):
    nz, ny, nx = vol.shape
    lo = (np.array(lo_frac) * [nx, ny, nz]).astype(int)
    hi = np.maximum(lo + 1, (np.array(hi_frac) * [nx, ny, nz]).astype(int))
    d = vol.data[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    return Volume(d, vol.spacing, vol.origin + lo * vol.spacing, vol.name + " crop")


def vol_normalize(vol):
    d = vol.data
    lo, hi = float(d.min()), float(d.max())
    return Volume((d - lo) / ((hi - lo) or 1), vol.spacing, vol.origin, vol.name)


def vol_resample(vol, factor):
    from scipy.ndimage import zoom
    return Volume(zoom(vol.data, factor, order=1), vol.spacing / factor, vol.origin, vol.name)


def vol_segment(vol, lo, hi, largest_only=True):
    from scipy.ndimage import label
    mask = (vol.data >= lo) & (vol.data <= hi)
    if largest_only and mask.any():
        lab, n = label(mask)
        if n > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            mask = lab == np.argmax(sizes)
    return Volume(mask.astype(np.float32), vol.spacing, vol.origin, vol.name + " segment")


def vol_binary(a, b, op, ta=0.5, tb=0.5):
    if a.shape != b.shape:
        from scipy.ndimage import zoom
        bd = zoom(b.data, np.array(a.shape) / np.array(b.shape), order=0)
    else:
        bd = b.data
    A, B = a.data >= ta, bd >= tb
    r = {"Union": A | B, "Intersection": A & B, "A minus B": A & ~B, "Difference (XOR)": A ^ B}[op]
    return Volume(r.astype(np.float32), a.spacing, a.origin, f"{a.name} {op} {b.name}")


def vol_profile(vol, p0, p1, n=400):
    from scipy.ndimage import map_coordinates
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = np.linspace(0, 1, n)
    pts = p0 + np.outer(t, p1 - p0)
    idx = (pts - vol.origin) / vol.spacing  # x, y, z voxel coords
    vals = map_coordinates(vol.data, [idx[:, 2], idx[:, 1], idx[:, 0]], order=1, mode="nearest")
    return t * np.linalg.norm(p1 - p0), vals


def vol_path(vol, p0, p1, max_voxels=2_000_000, bright=True):
    """Cheapest path through the voxels between two points (follows bright, or dark, structures)."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.ndimage import zoom
    d = vol.data
    f = 1.0
    if d.size > max_voxels:
        f = (max_voxels / d.size) ** (1 / 3)
        d = zoom(d, f, order=1)
    sp = vol.spacing / f
    nz, ny, nx = d.shape
    v = (d - d.min()) / ((d.max() - d.min()) or 1)
    cost = (1.0 - v if bright else v) + 0.02
    idx = np.arange(d.size).reshape(d.shape)
    rows, cols, w = [], [], []
    for dz, dy, dx in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        a = idx[:nz - dz, :ny - dy, :nx - dx].ravel()
        b = idx[dz:, dy:, dx:].ravel()
        rows.append(a)
        cols.append(b)
        w.append((cost.ravel()[a] + cost.ravel()[b]) / 2)
    g = sparse.coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(d.size, d.size)).tocsr()

    def vox(p):
        q = np.clip(np.round((np.asarray(p) - vol.origin) / sp).astype(int), 0, [nx - 1, ny - 1, nz - 1])
        return int(idx[q[2], q[1], q[0]])

    s, e = vox(p0), vox(p1)
    _, pred = dijkstra(g, directed=False, indices=s, return_predecessors=True)
    path = [e]
    while path[-1] != s and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    path = path[::-1]
    zz, yy, xx = np.unravel_index(path, d.shape)
    pts = vol.origin + np.c_[xx, yy, zz] * sp
    return Lines([pts])


def ct_reconstruct(proj_folder, angles_deg=180.0, max_px=256):
    """Parallel-beam filtered back projection: a folder of projection images taken at equal
    angle steps over 'angles_deg' -> voxel volume (each image row is one slice)."""
    from PIL import Image
    files = sorted(f for f in os.listdir(proj_folder) if f.lower().endswith((".png", ".tif", ".tiff", ".jpg", ".bmp")))
    if len(files) < 8:
        raise RuntimeError("Need at least 8 projection images.")
    projs = []
    for f in files:
        im = Image.open(os.path.join(proj_folder, f)).convert("F")
        if im.size[0] > max_px:
            im = im.resize((max_px, int(im.size[1] * max_px / im.size[0])))
        projs.append(np.asarray(im))
    P = np.stack(projs)  # [angle, row(z), col(det)]
    na, nz, nd = P.shape
    th = np.radians(np.linspace(0, angles_deg, na, endpoint=False))
    freqs = np.fft.fftfreq(nd)
    ramp = np.abs(freqs)
    Pf = np.real(np.fft.ifft(np.fft.fft(P, axis=2) * ramp, axis=2))
    xs = np.arange(nd) - nd / 2
    X, Y = np.meshgrid(xs, xs)
    vol = np.zeros((nz, nd, nd), np.float32)
    for i, t in enumerate(th):
        s = X * math.cos(t) + Y * math.sin(t) + nd / 2
        s0 = np.clip(np.floor(s).astype(int), 0, nd - 2)
        w = s - s0
        vol += ((1 - w)[None] * Pf[i][:, s0] + w[None] * Pf[i][:, s0 + 1]).astype(np.float32)
    vol *= math.pi / na
    return Volume(vol, (1, 1, 1), (0, 0, 0), "CT reconstruction")


# ================================================================ G-code
def parse_gcode(path):
    """Read G-code (3D printer or CNC). Returns Lines for cutting/extruding moves and for travel."""
    pos = np.zeros(3)
    absolute = True
    cut, travel = [], []
    cur, cur_kind = [], None
    e_abs, last_e = True, 0.0

    def flush():
        nonlocal cur
        if len(cur) > 1:
            (cut if cur_kind == "cut" else travel).append(np.array(cur))
        cur = []

    for raw in open(path, errors="ignore"):
        line = raw.split(";")[0].split("(")[0].strip().upper()
        if not line:
            continue
        words = {}
        for tok in line.split():
            if len(tok) > 1 and tok[0].isalpha():
                try:
                    words.setdefault(tok[0], float(tok[1:]))
                except ValueError:
                    pass
        g = words.get("G")
        if g == 90:
            absolute = True
        elif g == 91:
            absolute = False
        if "M" in words and words["M"] in (82, 83):
            e_abs = words["M"] == 82
        if g not in (0, 1, 2, 3):
            continue
        new = pos.copy()
        for i, ax in enumerate("XYZ"):
            if ax in words:
                new[i] = words[ax] if absolute else pos[i] + words[ax]
        if "E" in words:
            e = words["E"]
            extruding = (e > last_e) if e_abs else (e > 0)
            last_e = e if e_abs else last_e
            kind = "cut" if extruding else "travel"
        else:
            kind = "travel" if g == 0 else "cut"
        if kind != cur_kind:
            flush()
            cur_kind = kind
            cur = [pos.copy()]
        cur.append(new.copy())
        pos = new
    flush()
    return Lines(cut), Lines(travel)


def swept_volume(path_pts, radius, voxel=None, max_voxels=20_000_000):
    """Space the tool sweeps through while following the path (a ball/cylinder of 'radius')."""
    from scipy.ndimage import distance_transform_edt
    p = np.asarray(path_pts, float)
    lo, hi = p.min(axis=0) - radius * 2, p.max(axis=0) + radius * 2
    voxel = voxel or max(radius / 4, float((np.prod(hi - lo) / max_voxels) ** (1 / 3)))
    n = np.ceil((hi - lo) / voxel).astype(int) + 1
    while np.prod(n) > max_voxels:
        voxel *= 1.2
        n = np.ceil((hi - lo) / voxel).astype(int) + 1
    dense = np.vstack([resample(p[i:i + 2], voxel * 0.5) for i in range(len(p) - 1)]) if len(p) > 1 else p
    ij = np.round((dense - lo) / voxel).astype(int)
    grid = np.ones(n[::-1], bool)  # [z, y, x]
    grid[ij[:, 2], ij[:, 1], ij[:, 0]] = False
    dist = distance_transform_edt(grid) * voxel
    return volume_to_mesh(Volume(dist, (voxel,) * 3, lo), radius, less_inside=True)


# ================================================================ distance maps (height-map images)
def read_height_png(path):
    from PIL import Image
    a = np.asarray(Image.open(path)).astype(np.float64)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    top = 65535.0 if a.max() > 255 else 255.0
    return a / top


def dmap_boolean(path_a, path_b, op, out):
    from PIL import Image
    a, b = read_height_png(path_a), read_height_png(path_b)
    if a.shape != b.shape:
        from scipy.ndimage import zoom
        b = zoom(b, np.array(a.shape) / np.array(b.shape), order=1)
    r = {"Union (max)": np.maximum(a, b), "Intersection (min)": np.minimum(a, b),
         "Subtract (A - B)": np.clip(a - b, 0, 1), "Add": np.clip(a + b, 0, 1)}[op]
    Image.fromarray((r * 65535).astype(np.uint16)).save(out)
    return r.shape


def dmap_isolines(path, z_min, z_max, width_mm, levels=10):
    import contourpy
    a = read_height_png(path)[::-1]
    h, w = a.shape
    z = z_min + a * (z_max - z_min)
    cell = width_mm / (w - 1)
    gen = contourpy.contour_generator(np.arange(w) * cell, np.arange(h) * cell, z)
    polys = []
    for lev in np.linspace(z_min, z_max, levels + 2)[1:-1]:
        for seg in gen.lines(lev):
            polys.append(np.c_[seg, np.full(len(seg), lev)])
    return Lines(polys)


def dmap_to_mesh(path, z_min, z_max, width_mm, solid=True, max_px=800):
    from PIL import Image
    a = read_height_png(path)
    h, w = a.shape
    if w > max_px:
        from scipy.ndimage import zoom
        a = zoom(a, max_px / w, order=1)
        h, w = a.shape
    z = z_min + a[::-1] * (z_max - z_min)
    if solid:
        return tools3.heightfield_solid(z, width_mm / (w - 1))
    cell = width_mm / (w - 1)
    X, Y = np.meshgrid(np.arange(w) * cell, np.arange(h) * cell)
    V = np.c_[X.ravel(), Y.ravel(), z.ravel()]
    idx = np.arange(w * h).reshape(h, w)
    a_, b_, c_, d_ = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    return from_numpy(V, np.r_[np.c_[a_, b_, c_], np.c_[a_, c_, d_]])


# ================================================================ nesting extras
def multi_clone(m, count):
    return [copy(m) for _ in range(int(count))]


def slicestack(m, layer=0.2, out_png=None):
    """Layer-by-layer check: area of every layer, and 'islands' = parts of a layer that rest on
    nothing in the layer below (they need supports). Returns a dict and saves a chart if asked."""
    bb = m.computeBoundingBox()
    zs = np.arange(bb.min.z + layer / 2, bb.max.z, layer)
    areas, loops, islands = [], [], []
    prev = None
    from matplotlib.path import Path
    for z in zs:
        lines, _, area = tools.section(m, "Z", float(z))
        areas.append(area)
        loops.append(len(lines))
        cur = [Path(p[:, :2]) for p in lines if len(p) > 3]
        isl = 0
        if prev is not None:
            for P in cur:
                c = P.vertices.mean(axis=0)
                if not any(Q.contains_point(c) for Q in prev):
                    isl += 1
        islands.append(isl)
        prev = cur
    areas = np.array(areas)
    jumps = np.flatnonzero(np.abs(np.diff(areas)) > 0.25 * np.maximum(areas[:-1], 1))
    res = {"layers": len(zs), "max area mm2": float(areas.max()) if len(areas) else 0,
           "layers with new islands": int(np.count_nonzero(islands)),
           "first island at z": float(zs[np.flatnonzero(islands)[0]]) if any(islands) else None,
           "sudden area changes": int(len(jumps))}
    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(zs, areas, lw=1)
        for z in zs[np.flatnonzero(islands)]:
            ax.axvline(z, color="red", lw=0.5, alpha=0.5)
        ax.set_xlabel("height Z (mm)")
        ax.set_ylabel("layer area (mm²)")
        ax.set_title("Slice stack: layer area (red = new islands needing support)")
        fig.tight_layout()
        fig.savefig(out_png, dpi=90)
        plt.close(fig)
    return res
