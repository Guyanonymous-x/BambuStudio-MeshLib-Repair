"""Mesh operations for MeshGuy, built on MeshLib (mrmeshpy).

Every function takes MeshLib meshes and returns NEW meshes (inputs are never
changed), so the caller can keep the originals for undo.
"""
from __future__ import annotations

import math

import numpy as np
import meshlib.mrmeshpy as mr
import meshlib.mrmeshnumpy as mn

# ---------------------------------------------------------------- GPU (CUDA)
try:
    import meshlib.mrcudapy as _mc

    try:
        _info = _mc.getRuntimeInfo() if hasattr(_mc, "getRuntimeInfo") else None
        CUDA_OK = bool(_info) if _info is not None else bool(_mc.isCudaAvailable())
    except Exception:
        CUDA_OK = bool(_mc.isCudaAvailable())
except Exception:  # no NVIDIA card / driver: CPU only
    _mc = None
    CUDA_OK = False

USE_GPU = CUDA_OK  # the UI can switch this off


def gpu_status() -> str:
    if not CUDA_OK:
        return "GPU: not available (CPU, all cores)"
    return "GPU: NVIDIA CUDA on" if USE_GPU else "GPU: off (CPU, all cores)"


# ---------------------------------------------------------------- conversion
def copy(m: mr.Mesh) -> mr.Mesh:
    return mr.Mesh(m)


def to_numpy(m: mr.Mesh):
    """(verts float32 Nx3, faces int32 Mx3) of the valid part of the mesh."""
    m = copy(m)
    m.pack()
    return mn.getNumpyVerts(m), mn.getNumpyFaces(m.topology)


def from_numpy(verts, faces) -> mr.Mesh:
    verts = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
    faces = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
    return mn.meshFromFacesVerts(faces, verts)


def _mp(m):
    return mr.MeshPart(m)


def diag(m: mr.Mesh) -> float:
    return float(m.computeBoundingBox().diagonal())


def auto_voxel(m: mr.Mesh, quality: str = "normal") -> float:
    """Voxel size for voxel-based ops. quality: draft / normal / fine / ultra."""
    n = {"draft": 1e6, "normal": 5e6, "fine": 2e7, "ultra": 6e7}.get(quality, 5e6)
    v = float(mr.suggestVoxelSize(_mp(m), n))
    if not math.isfinite(v) or v <= 0:
        # flat or line-like objects (zero volume box): size the voxels from the diagonal instead
        steps = {"draft": 150, "normal": 300, "fine": 600, "ultra": 1000}.get(quality, 300)
        v = diag(m) / steps
    return v


# ---------------------------------------------------------------- analysis
def holes(m: mr.Mesh):
    return list(m.topology.findHoleRepresentiveEdges())


def analyze(m: mr.Mesh, self_intersections: bool = True) -> dict:
    bb = m.computeBoundingBox()
    size = bb.size()
    info = {
        "vertices": m.topology.numValidVerts(),
        "triangles": m.topology.numValidFaces(),
        "size": (size.x, size.y, size.z),
        "min": (bb.min.x, bb.min.y, bb.min.z),
        "area": m.area(),
        "holes": len(holes(m)),
        "parts": mr.MeshComponents.getNumComponents(_mp(m)),
    }
    info["closed"] = info["holes"] == 0
    info["volume"] = m.volume() if info["closed"] else None
    if self_intersections:
        try:
            info["self_intersections"] = len(mr.findSelfCollidingTriangles(_mp(m)))
        except Exception:
            info["self_intersections"] = None
    return info


def self_intersecting_faces(m: mr.Mesh) -> np.ndarray:
    """Indices (packed numbering) of triangles that cut through other triangles."""
    m = copy(m)
    m.pack()
    pairs = mr.findSelfCollidingTriangles(_mp(m))
    idx = set()
    for p in pairs:
        idx.add(int(p.aFace))
        idx.add(int(p.bFace))
    return np.fromiter(idx, dtype=np.int64)


def hole_edges_xyz(m: mr.Mesh) -> np.ndarray:
    """Line segments (Kx2x3) around every hole, for display."""
    segs = []
    top = m.topology
    for e0 in holes(m):
        e = e0
        guard = 0
        while True:
            segs.append(((m.orgPnt(e).x, m.orgPnt(e).y, m.orgPnt(e).z),
                         (m.destPnt(e).x, m.destPnt(e).y, m.destPnt(e).z)))
            e = top.prev(e.sym())
            guard += 1
            if e == e0 or guard > 5_000_000:
                break
    return np.array(segs, dtype=np.float32).reshape(-1, 2, 3)


# ---------------------------------------------------------------- repair
def fill_holes(m: mr.Mesh) -> mr.Mesh:
    m = copy(m)
    params = mr.FillHoleParams()
    params.metric = mr.getUniversalMetric(m)
    for e in holes(m):
        mr.fillHole(m, e, params)
    return m


def fix_degeneracies(m: mr.Mesh) -> mr.Mesh:
    m = copy(m)
    p = mr.FixMeshDegeneraciesParams()
    p.maxDeviation = diag(m) * 1e-5
    p.tinyEdgeLength = diag(m) * 1e-6
    mr.fixMeshDegeneracies(m, p)
    return m


def _count_self(m):
    try:
        return len(mr.findSelfCollidingTriangles(_mp(m)))
    except Exception:
        return 1  # a check that could not run must not count as "no crossings"


def fix_self_intersections(m: mr.Mesh, quality: str = "fine", method: str = "local") -> mr.Mesh:
    """local: cut out and re-fill only the bad areas (keeps the rest untouched).
    voxel: rebuild the whole surface through voxels (always works, loses fine detail)."""
    if method == "local":
        for meth in ("CutAndFill", "SelfBoolean", "Relax"):
            mm = copy(m)
            s = mr.SelfIntersections.Settings()
            s.method = getattr(mr.SelfIntersections.Settings.Method, meth)
            try:
                mr.localFixSelfIntersections(mm, s)
            except Exception:
                continue
            if _count_self(mm) == 0:
                return mm
    m = copy(m)
    v = auto_voxel(m, quality)
    mr.fixSelfIntersections(m, v)
    return simplify_voxel_result(m, v)


def simplify_voxel_result(m: mr.Mesh, voxel: float) -> mr.Mesh:
    """Voxel tools make far more triangles than needed; remove the excess
    while staying within a quarter voxel of the result."""
    s = mr.DecimateSettings()
    s.strategy = mr.DecimateStrategy.MinimizeError
    s.maxError = voxel * 0.25
    s.packMesh = True
    s.subdivideParts = 64
    mr.decimateMesh(m, s)
    return m


def remove_small_parts(m: mr.Mesh, keep_fraction: float = 0.01) -> mr.Mesh:
    """Delete loose parts whose area is below keep_fraction of the largest part."""
    m = copy(m)
    comps = mr.MeshComponents.getAllComponents(_mp(m))
    if len(comps) <= 1:
        return m
    areas = [m.area(c) for c in comps]
    limit = max(areas) * keep_fraction
    dead = mr.FaceBitSet()
    dead.resize(m.topology.faceSize(), False)
    for c, a in zip(comps, areas):
        if a < limit:
            dead |= c
    m.deleteFaces(dead)
    m.pack()
    return m


def flip_normals(m: mr.Mesh) -> mr.Mesh:
    m = copy(m)
    m.topology.flipOrientation()
    return m


def make_watertight(m: mr.Mesh, quality: str = "fine") -> mr.Mesh:
    """Rebuild the surface through voxels: always closed and printable.
    Small detail below the voxel size is lost, so use 'fine' or 'ultra'."""
    p = mr.OffsetParameters()
    p.voxelSize = auto_voxel(m, quality)
    p.signDetectionMode = mr.SignDetectionMode.HoleWindingRule
    if USE_GPU and _mc is not None:
        try:
            p.fwn = _mc.FastWindingNumber(m)
        except Exception:
            pass
    return simplify_voxel_result(mr.offsetMesh(_mp(m), 0.0, p), p.voxelSize)


def auto_repair(m: mr.Mesh, log=print) -> mr.Mesh:
    """The usual print-prep sequence: degenerate triangles, holes, self-intersections, debris."""
    m = fix_degeneracies(m)
    log("fixed degenerate triangles")
    n = len(holes(m))
    if n:
        m = fill_holes(m)
        log(f"filled {n} hole(s)")
    try:
        k = len(mr.findSelfCollidingTriangles(_mp(m)))
    except Exception:
        k = 0
    if k:
        m = fix_self_intersections(m)
        log(f"fixed {k} self-intersecting triangle pair(s)")
    before = mr.MeshComponents.getNumComponents(_mp(m))
    m = remove_small_parts(m, 0.001)
    after = mr.MeshComponents.getNumComponents(_mp(m))
    if after < before:
        log(f"removed {before - after} tiny loose part(s)")
    return m


# ---------------------------------------------------------------- booleans
BOOL_OPS = {
    "Union (A + B)": mr.BooleanOperation.Union,
    "Subtract (A - B)": mr.BooleanOperation.DifferenceAB,
    "Subtract (B - A)": mr.BooleanOperation.DifferenceBA,
    "Intersect (A and B)": mr.BooleanOperation.Intersection,
}


def boolean(a: mr.Mesh, b: mr.Mesh, op_name: str) -> mr.Mesh:
    res = mr.boolean(copy(a), copy(b), BOOL_OPS[op_name])
    if not res.valid():
        raise RuntimeError(f"Boolean failed: {res.errorString}. "
                           "Try Repair > Auto repair (or Make watertight) on both objects first.")
    return res.mesh


def unite_many(meshes) -> mr.Mesh:
    vec = mr.std_vector_Mesh_const_ptr()
    for m in meshes:
        vec.append(copy(m))
    return mr.uniteManyMeshes(vec)


def merge(meshes) -> mr.Mesh:
    """Combine into one object without changing geometry."""
    out = mr.Mesh()
    for m in meshes:
        out.addMesh(m)
    return out


def split_parts(m: mr.Mesh) -> list:
    comps = mr.MeshComponents.getAllComponents(_mp(m))
    out = []
    for c in comps:
        part = m.cloneRegion(c)
        part.pack()
        out.append(part)
    out.sort(key=lambda x: -x.topology.numValidFaces())
    return out


# ---------------------------------------------------------------- cutting
AXES = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}


def _trim(m: mr.Mesh, normal, d: float) -> mr.Mesh:
    m = copy(m)
    p = mr.TrimWithPlaneParams()
    p.plane = mr.Plane3f(mr.Vector3f(*normal), float(d))
    mr.trimWithPlane(m, p)
    m.pack()
    return m


def plane_cut(m: mr.Mesh, axis: str, position: float, cap: bool = True):
    """Cut at axis = position. Returns (below, above); cut faces closed if cap."""
    n = AXES[axis]
    above = _trim(m, n, position)
    below = _trim(m, tuple(-x for x in n), -position)
    if cap:
        above = fill_holes(above) if above.topology.numValidFaces() else above
        below = fill_holes(below) if below.topology.numValidFaces() else below
    return below, above


# ---------------------------------------------------------------- offsets
def offset(m: mr.Mesh, distance: float, quality: str = "normal") -> mr.Mesh:
    """Grow (+) or shrink (-) the whole surface by distance (mm)."""
    p = mr.OffsetParameters()
    p.voxelSize = min(auto_voxel(m, quality), abs(distance) / 2 if distance else 1e9)
    if holes(m):
        p.signDetectionMode = mr.SignDetectionMode.HoleWindingRule
    if USE_GPU and _mc is not None:
        try:
            p.fwn = _mc.FastWindingNumber(m)
        except Exception:
            pass
    return simplify_voxel_result(mr.offsetMesh(_mp(m), float(distance), p), p.voxelSize)


def _gparams(m, distance, quality):
    p = mr.GeneralOffsetParameters()
    p.voxelSize = min(auto_voxel(m, quality), abs(distance) / 2)
    if holes(m):
        p.signDetectionMode = mr.SignDetectionMode.HoleWindingRule
    return p


def thicken(m: mr.Mesh, thickness: float, quality: str = "normal") -> mr.Mesh:
    """Turn a surface into a solid wall of the given thickness.
    Closed object: wall grows outwards from the surface.
    Open sheet (has holes): a closed solid plate thickness wide, centred on the sheet."""
    t = abs(float(thickness))
    if holes(m):
        p = mr.OffsetParameters()
        p.voxelSize = min(auto_voxel(m, quality), t / 4)
        p.signDetectionMode = mr.SignDetectionMode.Unsigned
        return simplify_voxel_result(mr.offsetMesh(_mp(m), t / 2, p), p.voxelSize)
    p = _gparams(m, t, quality)
    return simplify_voxel_result(mr.thickenMesh(m, t, p), p.voxelSize)


def inner_cavity(m: mr.Mesh, wall: float, quality: str = "normal", min_fraction: float = 0.01) -> mr.Mesh:
    """The solid that lies more than 'wall' inside the surface (what hollowing removes).
    Tiny pockets (thin areas like ears, fingers) are dropped so those stay solid."""
    inner = offset(m, -abs(float(wall)), quality)
    parts = split_parts(inner)
    if len(parts) > 1:
        vols = [abs(p.volume()) for p in parts]
        keep = [p for p, v in zip(parts, vols) if v >= max(vols) * min_fraction]
        inner = merge(keep)
    return inner


def hollow(m: mr.Mesh, wall: float, quality: str = "normal") -> mr.Mesh:
    """Keep the outer surface exactly and remove the inside, leaving a wall of the given
    thickness. Done as a boolean (solid minus inward offset), so thin areas stay solid and
    no self-intersections are created."""
    if holes(m):
        p = _gparams(m, wall, quality)
        return simplify_voxel_result(mr.thickenMesh(m, -abs(float(wall)), p), p.voxelSize)
    cav = inner_cavity(m, wall, quality)
    if cav.topology.numValidFaces() == 0:
        return copy(m)  # thinner than 2 x wall everywhere: nothing to remove
    return boolean(m, cav, "Subtract (A - B)")


def hollow_halves(m: mr.Mesh, axis: str, position: float, wall: float, quality: str = "normal"):
    """Cut a solid into two halves that are open shells: each half keeps its outer surface
    with a 'wall' thick skin; the cut side stays OPEN (only the thin rim of the wall is closed).
    Works on solid models and on models that are already shells (one wall, measured from outside)."""
    from .tools2 import set_wall_thickness
    shell = set_wall_thickness(m, wall, quality, log=lambda *_: None)
    bb = m.computeBoundingBox()
    pad = float(bb.diagonal()) * 0.1 + 1
    lo = np.array([bb.min.x, bb.min.y, bb.min.z]) - pad
    hi = np.array([bb.max.x, bb.max.y, bb.max.z]) + pad
    k = "XYZ".index(axis)
    out = []
    for side in (0, 1):
        blo, bhi = lo.copy(), hi.copy()
        if side == 0:
            bhi[k] = position
        else:
            blo[k] = position
        box = mr.makeCube(mr.Vector3f(*(bhi - blo)), mr.Vector3f(*blo))
        out.append(boolean(shell, box, "Intersect (A and B)"))
    return out[0], out[1]


def close_gaps(m: mr.Mesh, gap: float, quality: str = "normal") -> mr.Mesh:
    """Grow then shrink by gap: closes cracks and slots narrower than 2*gap, keeps the size."""
    p = mr.OffsetParameters()
    p.voxelSize = min(auto_voxel(m, quality), gap / 2)
    if holes(m):
        p.signDetectionMode = mr.SignDetectionMode.HoleWindingRule
    return simplify_voxel_result(mr.doubleOffsetMesh(_mp(m), float(gap), -float(gap), p), p.voxelSize)


def round_off(m: mr.Mesh, radius: float, quality: str = "normal") -> mr.Mesh:
    """Shrink then grow by radius: rounds sharp outer edges and removes thin spikes."""
    p = mr.OffsetParameters()
    p.voxelSize = min(auto_voxel(m, quality), radius / 2)
    if holes(m):
        p.signDetectionMode = mr.SignDetectionMode.HoleWindingRule
    return simplify_voxel_result(mr.doubleOffsetMesh(_mp(m), -float(radius), float(radius), p), p.voxelSize)


# ---------------------------------------------------------------- density
def decimate(m: mr.Mesh, keep_percent: float = 50.0, max_error: float = 0.0) -> mr.Mesh:
    """Reduce triangle count to keep_percent of the current count.
    max_error (mm) > 0 stops earlier if the surface would move more than that."""
    m = copy(m)
    n = m.topology.numValidFaces()
    s = mr.DecimateSettings()
    s.strategy = mr.DecimateStrategy.MinimizeError
    s.maxDeletedFaces = max(0, int(n - n * keep_percent / 100.0))
    s.maxError = float(max_error) if max_error > 0 else diag(m)
    s.packMesh = True
    s.subdivideParts = 64
    mr.decimateMesh(m, s)
    return m


def subdivide(m: mr.Mesh, max_edge: float, smooth: bool = True) -> mr.Mesh:
    m = copy(m)
    s = mr.SubdivideSettings()
    s.maxEdgeLen = float(max_edge)
    s.maxEdgeSplits = 50_000_000
    s.maxDeviationAfterFlip = float(max_edge) * 0.1
    if smooth:
        s.smoothMode = True
    mr.subdivideMesh(m, s)
    return m


def remesh(m: mr.Mesh, edge: float) -> mr.Mesh:
    """Even, regular triangles of roughly the given edge length."""
    m = copy(m)
    s = mr.RemeshSettings()
    s.targetEdgeLen = float(edge)
    s.maxEdgeSplits = 50_000_000
    s.useCurvature = True
    s.finalRelaxIters = 2
    s.packMesh = True
    mr.remesh(m, s)
    return m


def smooth(m: mr.Mesh, iterations: int = 5, strength: float = 0.5, keep_volume: bool = True) -> mr.Mesh:
    m = copy(m)
    p = mr.MeshRelaxParams()
    p.iterations = int(iterations)
    p.force = float(strength)
    if hasattr(p, "hardSmoothTetrahedrons"):
        p.hardSmoothTetrahedrons = True
    if keep_volume and hasattr(mr, "relaxKeepVolume"):
        mr.relaxKeepVolume(m, p)
    else:
        mr.relax(m, p)
    return m


# ---------------------------------------------------------------- transforms
def _apply(m: mr.Mesh, fn, flip=False) -> mr.Mesh:
    v, f = to_numpy(m)
    v = fn(v.astype(np.float64)).astype(np.float32)
    if flip:
        f = f[:, ::-1]
    return from_numpy(v, f)


def translate(m, dx, dy, dz):
    return _apply(m, lambda v: v + np.array([dx, dy, dz]))


def scale(m, sx, sy, sz, about="center"):
    bb = m.computeBoundingBox()
    c = bb.center() if about == "center" else bb.min
    c = np.array([c.x, c.y, c.z])
    flip = (sx * sy * sz) < 0
    return _apply(m, lambda v: (v - c) * np.array([sx, sy, sz]) + c, flip)


def rotate(m, axis: str, degrees: float):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    R = {"X": [[1, 0, 0], [0, c, -s], [0, s, c]],
         "Y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         "Z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
    R = np.array(R)
    bb = m.computeBoundingBox().center()
    ctr = np.array([bb.x, bb.y, bb.z])
    return _apply(m, lambda v: (v - ctr) @ R.T + ctr)


def mirror(m, axis: str):
    k = "XYZ".index(axis)
    bb = m.computeBoundingBox().center()
    ctr = np.array([bb.x, bb.y, bb.z])
    sc = np.ones(3)
    sc[k] = -1
    return _apply(m, lambda v: (v - ctr) * sc + ctr, flip=True)


def drop_to_floor(m):
    bb = m.computeBoundingBox()
    return translate(m, 0, 0, -bb.min.z)


def center_xy(m, x=0.0, y=0.0):
    c = m.computeBoundingBox().center()
    return translate(m, x - c.x, y - c.y, 0)


def lay_flat_largest(m):
    """Rotate so the biggest flat area faces down (good print orientation start)."""
    v, f = to_numpy(m)
    tri = v[f].astype(np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    ok = area > 0
    n = n[ok] / area[ok, None]
    area = area[ok]
    q = np.round(n * 50) / 50  # bucket similar directions
    keys, inv = np.unique(q, axis=0, return_inverse=True)
    sums = np.bincount(inv.ravel(), weights=area)
    best = keys[np.argmax(sums)]
    best = best / np.linalg.norm(best)
    target = np.array([0.0, 0.0, -1.0])
    axis = np.cross(best, target)
    s = np.linalg.norm(axis)
    cth = float(np.dot(best, target))
    if s < 1e-9:
        R = np.eye(3) if cth > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / s
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + s * K + (1 - cth) * K @ K
    out = _apply(m, lambda vv: vv @ R.T)
    return drop_to_floor(out)


UNIT_SCALE = {"cm → mm (×10)": 10.0, "m → mm (×1000)": 1000.0, "inch → mm (×25.4)": 25.4,
              "mm → cm (÷10)": 0.1, "mm → inch (÷25.4)": 1 / 25.4}


# ---------------------------------------------------------------- measure / compare
def deviation(ref: mr.Mesh, test: mr.Mesh) -> np.ndarray:
    """Signed distance (mm) from every vertex of test (packed order) to ref.
    Positive = outside ref, negative = inside. Uses the GPU when available."""
    t = copy(test)
    t.pack()
    projector = None
    if USE_GPU and _mc is not None:
        try:
            projector = _mc.PointsToMeshProjector()
        except Exception:
            projector = None
    if projector is not None:
        d = mr.findSignedDistances(ref, t, mr.MeshProjectionParameters(), projector)
    else:
        d = mr.findSignedDistances(ref, t)
    return np.array(d.vec, dtype=np.float32)


def min_distance(a: mr.Mesh, b: mr.Mesh) -> float:
    r = mr.findSignedDistance(_mp(a), _mp(b))
    return float(r.signedDist)


def curvature(m: mr.Mesh) -> np.ndarray:
    mm = copy(m)
    mm.pack()
    return mn.getNumpyMeanCurvature(mm)


def thickness_map(m: mr.Mesh) -> np.ndarray:
    """Approximate wall thickness at each vertex (packed order): distance to the
    opposite side along the inward normal. Thin areas are risky to print."""
    mm = copy(m)
    mm.pack()
    d = np.array(mr.computeRayThicknessAtVertices(mm).vec, dtype=np.float32)
    d[~np.isfinite(d) | (d > 1e30)] = np.nan
    return d


def convex_hull(m: mr.Mesh) -> mr.Mesh:
    return mr.makeConvexHull(m)


# ---------------------------------------------------------------- primitives
def primitive(kind: str, size: float = 20.0) -> mr.Mesh:
    r = size / 2
    if kind == "Cube":
        m = mr.makeCube(mr.Vector3f(size, size, size), mr.Vector3f(-r, -r, 0))
        return m
    if kind == "Sphere":
        m = mr.makeSphere(_sphere_params(r))
    elif kind == "Cylinder":
        m = mr.makeCylinder(r, size, 96)
    elif kind == "Cone":
        m = mr.makeCone(r, size, 96)
    elif kind == "Torus":
        m = mr.makeTorus(r * 0.7, r * 0.3, 96, 48)
    else:
        raise ValueError(kind)
    return drop_to_floor(m)


def _sphere_params(r):
    p = mr.SphereParams()
    p.radius = r
    p.numMeshVertices = 20000
    return p


# ================================================================ face regions
# Masks are numpy bool arrays over the faces of a PACKED mesh (same order as to_numpy).
def packed(m: mr.Mesh) -> mr.Mesh:
    """Return m itself if already packed, else a packed copy (so face ids = mask index)."""
    if m.topology.faceSize() == m.topology.numValidFaces() and m.topology.vertSize() == m.topology.numValidVerts():
        return m
    m = copy(m)
    m.pack()
    return m


def _fbs(mask) -> "mr.FaceBitSet":
    return mn.faceBitSetFromBools(np.ascontiguousarray(mask, dtype=bool))


def _vert_mask(f, mask, nverts):
    vm = np.zeros(nverts, bool)
    vm[f[mask].ravel()] = True
    return vm


def delete_region(m, mask, fill=False):
    m = copy(packed(m))
    m.deleteFaces(_fbs(mask))
    m.pack()
    return fill_holes(m) if fill else m


def separate_region(m, mask):
    """(rest, extracted part)."""
    m = packed(m)
    part = m.cloneRegion(_fbs(mask))
    part.pack()
    return delete_region(m, mask), part


def copy_region(m, mask):
    part = packed(m).cloneRegion(_fbs(mask))
    part.pack()
    return part


def smooth_region(m, mask, iterations=5, strength=0.5):
    m = copy(packed(m))
    p = mr.MeshRelaxParams()
    p.region = mr.getIncidentVerts(m.topology, _fbs(mask))
    p.iterations = int(iterations)
    p.force = float(strength)
    mr.relaxKeepVolume(m, p) if hasattr(mr, "relaxKeepVolume") else mr.relax(m, p)
    return m


def decimate_region(m, mask, keep_percent=50.0):
    m = copy(packed(m))
    s = mr.DecimateSettings()
    s.region = _fbs(mask)
    s.strategy = mr.DecimateStrategy.MinimizeError
    s.maxDeletedFaces = int(mask.sum() * (1 - keep_percent / 100.0))
    s.maxError = diag(m)
    s.packMesh = True
    mr.decimateMesh(m, s)
    return m


def subdivide_region(m, mask, max_edge):
    m = copy(packed(m))
    s = mr.SubdivideSettings()
    s.region = _fbs(mask)
    s.maxEdgeLen = float(max_edge)
    s.maxEdgeSplits = 20_000_000
    s.smoothMode = True
    mr.subdivideMesh(m, s)
    m.pack()
    return m


def remesh_region(m, mask, edge):
    m = copy(packed(m))
    s = mr.RemeshSettings()
    s.region = _fbs(mask)
    s.targetEdgeLen = float(edge)
    s.maxEdgeSplits = 20_000_000
    s.packMesh = True
    mr.remesh(m, s)
    m.pack()
    return m


def flatten_region(m, mask):
    """Project the selected area onto its best-fit plane (same triangles)."""
    v, f = to_numpy(packed(m))
    vm = _vert_mask(f, mask, len(v))
    pts = v[vm].astype(np.float64)
    c = pts.mean(axis=0)
    n = np.linalg.svd(pts - c, full_matrices=False)[2][2]
    v = v.astype(np.float64)
    v[vm] -= np.outer((v[vm] - c) @ n, n)
    return from_numpy(v, f)


def push_region(m, mask, distance):
    """Move the selected area along its average normal (+ out / - in), with soft edges."""
    v, f = to_numpy(packed(m))
    v = v.astype(np.float64)
    tri = v[f[mask]]
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(axis=0)
    nn /= (np.linalg.norm(nn) or 1)
    vm = _vert_mask(f, mask, len(v))
    # vertices on the selection border move half as far, for a softer step
    border = _vert_mask(f, ~mask, len(v)) & vm
    w = vm.astype(np.float64)
    w[border] = 0.5
    v += np.outer(w * distance, nn)
    return from_numpy(v, f)


def selection_area(m, mask):
    return float(m.area(_fbs(mask))) if mask is not None and mask.any() else 0.0


# ================================================================ point clouds / scans
POINT_EXT = {".xyz", ".pts", ".asc", ".csv", ".e57", ".las", ".laz", ".xyzn"}


def load_points(path):
    return mr.loadPoints(path)


def points_to_mesh(path_or_cloud) -> mr.Mesh:
    """Turn a scanned point cloud into a triangle surface."""
    pc = mr.loadPoints(path_or_cloud) if isinstance(path_or_cloud, str) else path_or_cloud
    m = mr.triangulatePointCloud(pc)
    if m is None:
        raise RuntimeError("Could not build a surface from these points.")
    return m


def dicom_to_mesh(folder: str, iso: float | None = None, voxel_mm: float = 0.0):
    """CT/MRI scan folder (DICOM) -> surface at the iso density (default: halfway)."""
    vol = mr.VoxelsLoad.loadDicomFolder(folder, 4)
    v = vol.vol
    lo, hi = float(v.min), float(v.max)
    p = mr.MarchingCubesParams()
    p.iso = (lo + hi) / 2 if iso is None else float(iso)
    p.lessInside = False
    m = mr.marchingCubes(v, p)
    return m, (lo, hi)
