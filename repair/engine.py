"""MeshLib repair engine for Bambu Studio.

Two ways in:
  manual(v, f, settings)  run exactly the ticked steps, with every parameter under user control
  auto(v, f, settings)    work through gentle -> strong repairs until the result PASSES verify()

Nothing here reports success on trust: verify() re-checks the finished triangles with plain
numpy (the same edge rules a slicer uses) plus MeshLib's self-intersection test. If a check
cannot be run it counts as failed, never as passed.
"""
from __future__ import annotations

import math
import struct

import meshlib.mrmeshnumpy as mn
import meshlib.mrmeshpy as mr
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

# ================================================================ settings (drives the window too)
# step key, label, on by default, help, [(param, label, kind, default, low, high, unit, help)]
STEPS = [
    ("clean", "Remove broken and duplicate triangles", True,
     "Triangles with missing corners, corners used twice, or exact copies of another triangle.", []),
    ("weld", "Join split points", True,
     "Points that should be one point but are stored separately leave hairline cracks.",
     [("distance", "Join points closer than", "mm", 0.001, 0.0, 5.0, "mm",
       "0 joins only points at exactly the same place.")]),
    ("winding", "Make triangle directions agree", True,
     "Turns single triangles that face the opposite way to their neighbours.", []),
    ("parts", "Remove loose crumbs", True,
     "Deletes separate pieces smaller than the limit. Larger pieces are always kept.",
     [("max_size", "Delete pieces smaller than", "mm", 0.4, 0.0, 1000.0, "mm", "Box diagonal of the piece.")]),
    ("slivers", "Repair zero-area and needle triangles", True, "",
     [("aspect", "Needle ratio over", "number", 10000.0, 10.0, 1e9, "", "Lower repairs more triangles."),
      ("deviation", "Surface may move at most", "mm", 0.005, 0.0, 5.0, "mm", "")]),
    ("holes", "Fill holes", True, "",
     [("max_perimeter", "Only holes with an edge length up to", "mm", 0.0, 0.0, 1e6, "mm", "0 fills every hole."),
      ("method", "Fill method", ["automatic", "flat", "smooth"], "automatic", None, None, "",
       "Flat uses the fewest triangles. Smooth continues the curve around the hole. Automatic picks by size."),
      ("smooth_over", "Automatic: smooth when edge length over", "mm", 10.0, 0.0, 1e6, "mm", "")]),
    ("outward", "Turn inside-out pieces the right way", True,
     "Inner walls of hollow models are recognised and left alone.", []),
    ("unite", "Join overlapping pieces into one solid", True,
     "Pieces that cut into each other become one clean solid.", []),
    ("selfint", "Repair self-intersections", True, "",
     [("method", "Method", ["automatic", "cut and refill", "self boolean", "relax", "rebuild"], "automatic",
       None, None, "", "Automatic tries each local method, gentlest result first. Rebuild remakes the whole surface."),
      ("expand", "Repair area around each crossing", "count", 3, 1, 20, "rings", "Larger is stronger, less local."),
      ("relax", "Relax passes", "count", 5, 1, 100, "", ""),
      ("touching", "Also repair triangles that only touch", "bool", False, None, None, "", "")]),
    ("tunnels", "Close tiny tunnels", False, "Off by default: real holes through a model are tunnels too.",
     [("max_length", "Loop shorter than", "mm", 2.0, 0.01, 1000.0, "mm", "")]),
    ("thicken", "Give flat sheets a thickness", False,
     "For open surfaces with no thickness, which cannot be printed as they are.",
     [("thickness", "Thickness", "mm", 1.2, 0.1, 50.0, "mm", "")]),
    ("rebuild", "Rebuild the whole surface", False,
     "Always gives a closed skin. Detail smaller than the resolution is lost.",
     [("resolution", "Resolution", "mm", 0.0, 0.0, 20.0, "mm", "0 chooses from the model size.")]),
    ("separate", "Part pieces that only touch along an edge", True,
     "Moves the touching line apart by a hair, so every edge belongs to one piece.",
     [("gap", "Gap", "mm", 0.01, 0.001, 1.0, "mm", "")]),
    ("simplify", "Reduce triangle count", False, "",
     [("keep", "Keep", "number", 50.0, 1.0, 100.0, "%", ""),
      ("deviation", "Surface may move at most", "mm", 0.02, 0.0, 5.0, "mm", "")]),
]
AUTO_DEFAULTS = {"allow_rebuild": True, "max_lost_share": 0.01, "crumb_size": 0.4, "thicken_sheets": False,
                 "sheet_thickness": 1.2}


def default_settings() -> dict:
    out = {}
    for key, _, enabled, _, params in STEPS:
        out[key] = {"on": enabled, **{param[0]: param[3] for param in params}}
    out["skip_holes"] = []   # [[x, y, z], ...] centres of holes the user wants left open
    out["skip_parts"] = []   # [[x, y, z], ...] centres of pieces that must not be deleted
    out["auto"] = dict(AUTO_DEFAULTS)
    return out


def merge_settings(given: dict | None) -> dict:
    out = default_settings()
    for key, val in (given or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key].update(val)
        else:
            out[key] = val
    return out


def _quiet(percent, text):
    return None


class Cancelled(Exception):
    pass


# ================================================================ exchange file: indexed triangles
MAGIC = b"MGM1"


def read_mesh(path):
    with open(path, "rb") as fh:
        if fh.read(4) != MAGIC:
            raise ValueError("not a mesh exchange file")
        nv, nf = struct.unpack("<II", fh.read(8))
        v = np.fromfile(fh, "<f4", nv * 3).reshape(-1, 3)
        f = np.fromfile(fh, "<i4", nf * 3).reshape(-1, 3)
    if len(v) != nv or len(f) != nf or (nf and (f.min() < 0 or f.max() >= nv)):
        raise ValueError("mesh exchange file is damaged")
    return v, f


def write_mesh(path, v, f):
    with open(path, "wb") as fh:
        fh.write(MAGIC + struct.pack("<II", len(v), len(f)))
        np.ascontiguousarray(v, "<f4").tofile(fh)
        np.ascontiguousarray(f, "<i4").tofile(fh)


# ================================================================ plain-numpy checks
def _weld_exact(v, f):
    v = np.asarray(v, np.float32) + 0.0  # turns -0.0 into 0.0 so both compare equal
    uniq, inv = np.unique(v, axis=0, return_inverse=True)
    return uniq, inv.ravel()[f]


def _edges(f):
    """All directed edges with their face; sorted so equal undirected edges are neighbours."""
    f = np.asarray(f, np.int64)
    nf = len(f)
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    face = np.tile(np.arange(nf), 3)
    key = np.minimum(a, b) * (int(f.max()) + 1 if nf else 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    return key[order], (a < b)[order], face[order], a[order], b[order]


def edge_report(v, f) -> dict:
    """What a slicer sees after joining identical points."""
    if not len(f):
        return {"open_edges": 0, "nonmanifold_edges": 0, "misaligned_edges": 0, "collapsed": 0, "empty": True}
    _, w = _weld_exact(v, f)
    bad = (w[:, 0] == w[:, 1]) | (w[:, 1] == w[:, 2]) | (w[:, 0] == w[:, 2])
    w = w[~bad]
    if not len(w):
        return {"open_edges": 0, "nonmanifold_edges": 0, "misaligned_edges": 0, "collapsed": int(bad.sum()), "empty": True}
    key, forward, _, _, _ = _edges(w)
    _, start, count = np.unique(key, return_index=True, return_counts=True)
    fwd = np.add.reduceat(forward.astype(np.int64), start)
    return {"open_edges": int((count == 1).sum()), "nonmanifold_edges": int((count > 2).sum()),
            "misaligned_edges": int(((count == 2) & (fwd != 1)).sum()), "collapsed": int(bad.sum()), "empty": False}


def _signed_volume(v, f):
    t = np.asarray(v, np.float64)[f]
    t = t - t.reshape(-1, 3).mean(axis=0)
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def _to_mr(v, f):
    return mn.meshFromFacesVerts(np.ascontiguousarray(f, np.int32), np.ascontiguousarray(v, np.float32))


def _to_np(m):
    m = mr.Mesh(m)
    m.pack()
    return mn.getNumpyVerts(m).astype(np.float32), mn.getNumpyFaces(m.topology).astype(np.int32)


def _pairs(m, touching=False):
    """Crossing triangle pairs. Raises if the check cannot run."""
    return mr.findSelfCollidingTriangles(mr.MeshPart(m), touchIsIntersection=bool(touching))


def verify(v, f) -> dict:
    """Independent pass/fail check of finished triangles."""
    rep = edge_report(v, f)
    rep["triangles"] = int(len(f))
    problems = []
    if rep["empty"]:
        return {**rep, "self_intersections": None, "volume": 0.0, "ok": False, "problems": ["no surface left"]}
    if not np.isfinite(v).all():
        problems.append("invalid coordinates")
    for key, text in (("open_edges", "open edge"), ("nonmanifold_edges", "edge shared by 3+ triangles"),
                      ("misaligned_edges", "edge with triangles facing opposite ways"), ("collapsed", "collapsed triangle")):
        if rep[key]:
            problems.append(f"{rep[key]:,} x {text}")
    try:
        rep["self_intersections"] = int(len(_pairs(_to_mr(v, f))))
        if rep["self_intersections"]:
            problems.append(f"{rep['self_intersections']:,} crossing triangle pairs")
    except Exception as exc:
        rep["self_intersections"] = None
        problems.append(f"self-intersection check could not run ({exc})")
    rep["volume"] = _signed_volume(v, f)
    size = float(np.linalg.norm(np.ptp(v, axis=0)))
    if rep["volume"] <= size ** 3 * 1e-9:
        problems.append("encloses no volume (inside-out or no thickness)")
    rep["ok"] = not problems
    rep["problems"] = problems
    return rep


# ================================================================ pieces and nesting
def _components(m):
    return list(mr.MeshComponents.getAllComponents(mr.MeshPart(m)))


def _split(m):
    out = []
    for region in _components(m):
        part = m.cloneRegion(region)
        part.pack()
        out.append(part)
    return out


def _box(m):
    bb = m.computeBoundingBox()
    return np.array([bb.min.x, bb.min.y, bb.min.z]), np.array([bb.max.x, bb.max.y, bb.max.z])


def _closed(m):
    return len(m.topology.findHoleRepresentiveEdges()) == 0


def _containers(parts):
    """For each piece, the indices of closed pieces that fully surround it."""
    boxes = [_box(p) for p in parts]
    closed = [_closed(p) for p in parts]
    out = []
    for i, (lo, hi) in enumerate(boxes):
        inside = []
        probe = None
        for j, (lo2, hi2) in enumerate(boxes):
            if i == j or not closed[j] or (lo < lo2).any() or (hi > hi2).any():
                continue
            if probe is None:
                pts = _to_np(parts[i])[0]
                probe = pts[np.linspace(0, len(pts) - 1, min(9, len(pts))).astype(int)]
            other = parts[j]
            # distance sign is relative to the container's own direction, so correct for that
            sign = 1.0 if other.volume() > 0 else -1.0
            dist = np.array(mr.findSignedDistances(other, mn.fromNumpyArray(np.ascontiguousarray(probe))).vec)
            if (dist * sign < 0).all():
                inside.append(j)
        out.append(inside)
    return out


def _merge(parts):
    out = mr.Mesh()
    for p in parts:
        out.addMesh(p)
    return out


def _flipped(m):
    m = mr.Mesh(m)
    m.topology.flipOrientation()
    m.invalidateCaches()
    return m


def _hole_infos(m):
    out = []
    for e0 in m.topology.findHoleRepresentiveEdges():
        pts, e = [], e0
        while len(pts) < 5_000_000:
            p = m.orgPnt(e)
            pts.append((p.x, p.y, p.z))
            e = m.topology.prev(e.sym())
            if e == e0:
                break
        pts = np.array(pts)
        out.append({"edge": e0, "centre": pts.mean(axis=0), "perimeter": float(m.holePerimeter(e0)), "points": pts})
    return out


def _listed(centre, wanted, tol):
    return any(np.linalg.norm(np.asarray(w, float) - centre) <= tol for w in wanted)


# ================================================================ inspection (for the window)
def inspect(v, f, settings=None) -> dict:
    """Everything that is wrong with a mesh, itemised so single holes / pieces can be chosen."""
    s = merge_settings(settings)
    rep = verify(v, f)
    v1, f1, tidy = _tidy(v, f, s)
    out = {"verify": rep, "tidy": tidy, "holes": [], "parts": [], "areas": [], "needles": 0,
           "shared_edges": np.zeros((0, 2, 3), np.float32), "crossing_faces": np.zeros((0, 3, 3), np.float32)}
    if not len(f1):
        return out
    m = _to_mr(v1, f1)
    for h in _hole_infos(m):
        out["holes"].append({"centre": h["centre"].tolist(), "perimeter": h["perimeter"], "points": h["points"]})
    out["holes"].sort(key=lambda h: -h["perimeter"])
    parts = _split(m)
    # an open outer wall still encloses its inner wall: judge what is inside what with the holes closed
    around = _containers([_lidded(p) for p in parts]) if len(parts) <= 400 else [[] for _ in parts]
    for p, inside in zip(parts, around):
        lo, hi = _box(p)
        closed = _closed(p)
        out["parts"].append({"centre": ((lo + hi) / 2).tolist(), "size": float(np.linalg.norm(hi - lo)),
                             "triangles": p.topology.numValidFaces(), "closed": closed,
                             "volume": float(p.volume()) if closed else None, "inside_others": len(inside),
                             "inside_out": bool(closed and not inside and p.volume() < 0)})
    out["parts"].sort(key=lambda p: -p["size"])
    vv, ff = _to_np(m)
    pm = _to_mr(vv, ff)
    pv_, pf = _to_np(pm)
    out["areas"] = _crossing_areas(pv_, pf, pm)
    if out["areas"]:
        out["crossing_faces"] = pv_[pf[np.concatenate([area["faces"] for area in out["areas"]])]]
    out["needles"] = int(mr.findDegenerateFaces(mr.MeshPart(pm), float(s["slivers"]["aspect"])).count())
    key, _, _, a, b = _edges(f1)
    _, start, count = np.unique(key, return_index=True, return_counts=True)
    shared = start[count > 2]
    if len(shared):
        out["shared_edges"] = np.stack([v1[a[shared]], v1[b[shared]]], axis=1)
    return out


def _lidded(m):
    if _closed(m):
        return m
    out = mr.Mesh(m)
    try:
        for edge in out.topology.findHoleRepresentiveEdges():
            mr.fillHole(out, edge)
    except Exception:
        return m
    return out


def _tidy(v, f, s):
    """What every other check and repair builds on. Returns how much of each was needed."""
    v1, f1, _ = step_clean(v, f, s)
    broken = len(f) - len(f1)
    used = len(np.unique(f1)) if len(f1) else 0
    v2, f2, _ = step_weld(v1, f1, s)
    split = used - (len(np.unique(f2)) if len(f2) else 0)
    v3, f3, _ = step_winding(v2, f2, s)
    turned = int((f3 != f2).any(axis=1).sum()) if len(f2) else 0
    return v3, f3, {"broken": broken, "split": split, "turned": turned}


def _crossing_areas(v, f, m):
    """Crossing triangles, grouped into the separate places where they occur (largest first)."""
    pairs = np.array([(int(pair.aFace), int(pair.bFace)) for pair in _pairs(m)], np.int64).reshape(-1, 2)
    if not len(pairs):
        return []
    faces, at = np.unique(pairs, return_inverse=True)
    at = at.reshape(-1, 2)
    n, corners = len(faces), f[faces]
    points, spot = np.unique(corners, return_inverse=True)
    spot = spot.reshape(-1, 3)
    # triangles belong together when they cross or share a corner
    rows = np.concatenate([at[:, 0], np.repeat(np.arange(n), 3)])
    cols = np.concatenate([at[:, 1], n + spot.ravel()])
    size = n + len(points)
    _, lab = connected_components(sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size)), directed=False)
    areas = []
    for one in np.unique(lab[:n]):
        mine = faces[lab[:n] == one]
        t = v[f[mine]]
        lo, hi = t.min(axis=(0, 1)), t.max(axis=(0, 1))
        areas.append({"faces": mine, "centre": ((lo + hi) / 2).tolist(), "low": lo, "high": hi, "size": float(np.linalg.norm(hi - lo)),
                      "pairs": int((lab[at[:, 0]] == one).sum())})
    areas.sort(key=lambda area: -area["pairs"])
    return areas


# ================================================================ repair only what was chosen in the report
def repair_chosen(v, f, chosen, settings=None, progress=_quiet, cancelled=lambda: False):
    """chosen: {kind: "all" or a list of entries from inspect()}, with these kinds:
    tidy, pieces (deleted), needles, holes, inside_out, crossings, shared_edges."""
    s = merge_settings(settings)
    notes = []
    kinds = [kind for kind in ("tidy", "pieces", "needles", "holes", "inside_out", "crossings", "shared_edges") if chosen.get(kind)]
    v, f, tidy = _tidy(v, f, s)
    for name, text in (("broken", "removed {:,} broken or duplicate triangle(s)"), ("split", "joined {:,} split point(s)"),
                       ("turned", "turned {:,} triangle(s) to match their neighbours")):
        if tidy[name]:
            notes.append(text.format(tidy[name]))
    for i, kind in enumerate(kinds):
        if cancelled():
            raise Cancelled()
        progress(int(90 * i / len(kinds)), "Repairing")
        items = chosen[kind]
        every = items == "all"
        note = ""
        if kind == "needles":
            v, f, note = step_slivers(v, f, s)
        elif kind == "holes":
            one = merge_settings(s)
            one["holes"]["max_perimeter"] = 0
            one["skip_holes"] = []
            if not every:
                wanted = [h["centre"] for h in items]
                one["skip_holes"] = [h["centre"].tolist() for h in _hole_infos(_to_mr(v, f)) if not _listed(h["centre"], wanted, 0.02)]
            v, f, note = step_holes(v, f, one)
        elif kind in ("pieces", "inside_out"):
            v, f, note = _chosen_pieces(v, f, None if every else [p["centre"] for p in items], kind == "pieces")
        elif kind == "crossings":
            if every:
                for step in (step_unite, step_selfint):
                    v, f, part = step(v, f, s)
                    if part:
                        notes.append(part)
            else:
                v, f, note = _repair_areas(v, f, items, s)
        elif kind == "shared_edges":
            v, f, note = step_separate(v, f, s)
        if note:
            notes.append(note)
    progress(95, "Checking the result")
    return v, f, {"steps": notes, "verify": verify(v, f)}


def _chosen_pieces(v, f, centres, delete):
    m = _to_mr(v, f)
    parts = _split(m)
    if centres is None:
        if delete:
            raise ValueError("choose which pieces to delete")
        return step_outward(v, f, default_settings())
    out, n = [], 0
    for p in parts:
        lo, hi = _box(p)
        if _listed((lo + hi) / 2, centres, 1e-3):
            n += 1
            if delete:
                continue
            p = _flipped(p)
        out.append(p)
    if not out:
        raise ValueError("that would delete the whole model")
    if not n:
        return v, f, ""
    return (*_to_np(_merge(out)), f"deleted {n:,} piece(s)" if delete else f"turned {n:,} piece(s) the right way")


def _repair_areas(v, f, items, s):
    """Cut out only the chosen crossing places and close them again; everything else stays as it is."""
    v, f = _to_np(_to_mr(v, f))
    m = _to_mr(v, f)
    areas = [area for area in _crossing_areas(v, f, m)
             if any((area["low"] <= item["high"] + 1e-3).all() and (area["high"] >= item["low"] - 1e-3).all() for item in items)]
    if not areas:
        return v, f, ""
    before = len(_pairs(m))
    goal = before - sum(area["pairs"] for area in areas)
    kept_open = [h["centre"].tolist() for h in _hole_infos(m)]
    rings = max(int(s["selfint"]["expand"]), 1)
    best = (before, v, f)
    for grow in dict.fromkeys((rings, 1, rings * 2)):
        cut = np.zeros(len(f), bool)
        cut[np.concatenate([area["faces"] for area in areas])] = True
        for _ in range(grow):
            near = np.zeros(len(v), bool)
            near[f[cut]] = True
            cut |= near[f].any(axis=1)
        if cut.all():
            continue
        rest = f[~cut]
        # cutting can leave crumbs hanging in the gap
        _, lab = connected_components(sparse.coo_matrix((np.ones(len(rest) * 2), (rest[:, [0, 1]].ravel(), rest[:, [1, 2]].ravel())),
                                                        shape=(len(v),) * 2), directed=False)
        piece = lab[rest[:, 0]]
        count = np.bincount(piece)
        touched = np.zeros(len(count), bool)
        rim = np.zeros(len(v), bool)
        rim[f[cut]] = True
        touched[piece[rim[rest].any(axis=1)]] = True
        rest = rest[~(touched & (count < 0.01 * len(f)))[piece]]
        if not len(rest):
            continue
        one = merge_settings(s)
        one["holes"]["max_perimeter"] = 0
        one["skip_holes"] = kept_open
        try:
            vv, ff, _ = step_holes(v, rest, one)
            vv, ff = _to_np(_to_mr(vv, ff))
            left = len(_pairs(_to_mr(vv, ff)))
            if left < best[0] and change(v, f, vv, ff, 20000)["lost_visible_share"] <= s["auto"]["max_lost_share"]:
                best = (left, vv, ff)
        except Exception:
            continue
        if best[0] <= goal:
            break
    left, vv, ff = best
    if left >= before:
        return v, f, "the chosen crossing place(s) cannot be repaired alone without losing shape: use 'Repair all of this type' or the automatic repair"
    return vv, ff, f"repaired {before - left:,} crossing triangle pair(s) in {len(areas):,} chosen place(s)"


# ================================================================ the steps: (v, f, settings) -> (v, f, note)
def step_clean(v, f, s):
    v = np.asarray(v, np.float32)
    f = np.asarray(f, np.int64).reshape(-1, 3)
    ok = np.isfinite(v).all(axis=1)[f].all(axis=1)
    ok &= (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    g = f[ok]
    if len(g):
        _, first = np.unique(np.sort(g, axis=1), axis=0, return_index=True)
        g = g[np.sort(first)]
    n = len(f) - len(g)
    v = np.where(np.isfinite(v), v, 0).astype(np.float32)
    return v, g.astype(np.int32), f"removed {n:,} broken or duplicate triangle(s)" if n else ""


def step_weld(v, f, s):
    tol = float(s["weld"]["distance"])
    before = len(np.unique(f)) if len(f) else 0
    v, f = _weld_exact(v, f)
    if tol > 0 and len(v):
        # join chains of close points, but never collapse more than the tolerance allows
        from scipy.spatial import cKDTree
        pairs = cKDTree(v).query_pairs(tol, output_type="ndarray")
        if len(pairs):
            g = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(v),) * 2)
            _, lab = connected_components(g, directed=False)
            _, rep = np.unique(lab, return_index=True)
            f = rep[lab][f]
    v, f, _ = step_clean(v, f, s)
    n = before - (len(np.unique(f)) if len(f) else 0)
    return v, f, f"joined {n:,} split point(s)" if n else ""


def step_winding(v, f, s):
    """Turn single triangles so neighbours agree (two-sided graph; works on millions of triangles)."""
    nf = len(f)
    if not nf:
        return v, f, ""
    key, forward, face, _, _ = _edges(f)
    _, start, count = np.unique(key, return_index=True, return_counts=True)
    two = start[count == 2]
    a, b = face[two], face[two + 1]
    clash = forward[two] == forward[two + 1]
    if not clash.any():
        return v, f, ""
    other = np.where(clash, nf, 0)
    rows = np.concatenate([a, a + nf])
    cols = np.concatenate([b + other, b + nf - other])
    g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * nf, 2 * nf))
    _, lab = connected_components(g, directed=False)
    up, down = lab[:nf], lab[nf:]
    _, patch = connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(nf, nf)), directed=False)
    _, first = np.unique(patch, return_index=True)
    turn = (up != up[first][patch]) & (up != down)  # up == down: a Moebius-like patch, leave alone
    # turn the smaller side of each patch
    total = np.bincount(patch)
    turned = np.bincount(patch, weights=turn)
    turn ^= (turned * 2 > total)[patch] & (up != down)
    f = f.copy()
    f[turn] = f[turn][:, ::-1]
    return v, f, f"turned {int(turn.sum()):,} triangle(s) to match their neighbours"


def step_parts(v, f, s):
    m = _to_mr(v, f)
    limit = float(s["parts"]["max_size"])
    comps = _components(m)
    sizes, centres = [], []
    for region in comps:
        bb = m.computeBoundingBox(region)
        sizes.append(float(bb.diagonal()))
        mid = bb.center()
        centres.append(np.array([mid.x, mid.y, mid.z]))
    if len(comps) < 2:
        return v, f, ""
    biggest = int(np.argmax(sizes))
    keep = [p for i, p in enumerate(comps)
            if i == biggest or sizes[i] >= limit or _listed(centres[i], s["skip_parts"], max(limit, 1e-3) * 0.5)]
    n = len(comps) - len(keep)
    if not n:
        return v, f, ""
    region = mr.FaceBitSet()
    region.resize(m.topology.faceSize(), False)
    for part in keep:
        region |= part
    m = m.cloneRegion(region)
    return (*_to_np(m), f"removed {n:,} loose crumb(s) under {limit:g} mm")


def step_slivers(v, f, s):
    m = _to_mr(v, f)
    aspect = float(s["slivers"]["aspect"])
    n = mr.findDegenerateFaces(mr.MeshPart(m), aspect).count()
    if not n:
        return v, f, ""
    p = mr.FixMeshDegeneraciesParams()
    p.maxDeviation = float(s["slivers"]["deviation"])
    p.tinyEdgeLength = min(p.maxDeviation, 1e-4)
    p.criticalTriAspectRatio = aspect
    mr.fixMeshDegeneracies(m, p)
    left = mr.findDegenerateFaces(mr.MeshPart(m), aspect).count()
    return (*_to_np(m), f"repaired {n - left:,} of {n:,} needle / zero-area triangle(s)")


def step_holes(v, f, s):
    m = _to_mr(v, f)
    hs = _hole_infos(m)
    if not hs:
        return v, f, ""
    c = s["holes"]
    tol = max(float(s["weld"]["distance"]) * 5, 0.05)
    edge = float(m.averageEdgeLength())
    done = skipped = 0
    for h in hs:
        if (c["max_perimeter"] > 0 and h["perimeter"] > c["max_perimeter"]) or _listed(h["centre"], s["skip_holes"], tol):
            skipped += 1
            continue
        smooth = c["method"] == "smooth" or (c["method"] == "automatic" and h["perimeter"] > c["smooth_over"]
                                             and len(h["points"]) > 12 and _is_curved(h["points"]))
        flat = mr.FillHoleParams()
        flat.metric = mr.getUniversalMetric(m)
        if smooth:
            try:
                ns = mr.FillHoleNicelySettings()
                ns.triangulateParams.metric = mr.getUniversalMetric(m)
                ns.subdivideSettings.maxEdgeLen = edge * 1.5
                ns.smoothCurvature = c["method"] == "smooth" or not _creased(m, h["edge"])
                mr.fillHoleNicely(m, h["edge"], ns)
                done += 1
                continue
            except Exception:
                pass
        mr.fillHole(m, h["edge"], flat)
        done += 1
    note = f"filled {done:,} hole(s)" + (f", left {skipped:,} open as asked" if skipped else "")
    return (*_to_np(m), note)


def _is_curved(pts):
    """A flat rim (a cut, a missing base) should get a flat lid, not a bulge."""
    d = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False)
    return d[2] > d[0] * 0.08


def _creased(m, e0, angle=30):
    """Does the rim run over a sharp edge of the part? Continuing the slope there would bulge out into the air."""
    normals, e = [], e0
    while len(normals) < 5_000_000:
        face = m.topology.right(e)
        if face.valid():
            n = m.normal(face)
            normals.append((n.x, n.y, n.z))
        e = m.topology.prev(e.sym())
        if e == e0:
            break
    normals = np.array(normals)
    return len(normals) > 1 and bool(((normals * np.roll(normals, 1, axis=0)).sum(axis=1) < np.cos(np.radians(angle))).any())


def step_outward(v, f, s):
    m = _to_mr(v, f)
    parts = _split(m)
    around = _containers(parts)
    turn = [False] * len(parts)
    for i, p in enumerate(parts):
        if not around[i] and _closed(p):
            turn[i] = p.volume() < 0
    # an inner wall is only wrong if the piece around it was wrong too
    for i, inside in enumerate(around):
        if inside:
            outer = [j for j in inside if not around[j]]
            turn[i] = bool(outer) and turn[outer[0]]
    if not any(turn):
        return v, f, ""
    m = _merge([_flipped(p) if t else p for p, t in zip(parts, turn)])
    return (*_to_np(m), f"turned {sum(turn):,} inside-out piece(s) the right way")


def step_unite(v, f, s):
    m = _to_mr(v, f)
    parts = _split(m)
    if len(parts) < 2 or not len(_pairs(m)):
        return v, f, ""
    if not all(_closed(p) for p in parts):
        return v, f, "overlapping pieces not joined: some pieces are still open"
    around = _containers(parts)
    groups = []
    for i, p in enumerate(parts):
        if p.volume() > 0:
            # keep each solid together with its own inner walls
            own = [parts[j] for j, inside in enumerate(around) if parts[j].volume() < 0 and i in inside
                   and i == min(inside, key=lambda k: parts[k].volume() if parts[k].volume() > 0 else math.inf)]
            groups.append(_merge([p, *own]) if own else p)
    vec = mr.std_vector_Mesh_const_ptr()
    for g in groups:
        vec.append(g)
    try:
        out = mr.uniteManyMeshes(vec)
    except Exception as exc:
        return v, f, f"overlapping pieces not joined ({exc})"
    return (*_to_np(out), f"joined {len(groups):,} pieces into {mr.MeshComponents.getNumComponents(mr.MeshPart(out)):,}")


def step_selfint(v, f, s):
    c = s["selfint"]
    m = _to_mr(v, f)
    n = len(_pairs(m, c["touching"]))
    if not n:
        return v, f, ""
    if c["method"] == "rebuild":
        return _rebuild(v, f, 0.0, f"rebuilt the surface to remove {n:,} crossing(s)")
    names = {"cut and refill": "CutAndFill", "self boolean": "SelfBoolean", "relax": "Relax"}
    todo = [names[c["method"]]] if c["method"] in names else ["CutAndFill", "SelfBoolean", "Relax"]
    best, used = (n, v, f), None
    for name in todo:
        work = mr.Mesh(m)
        p = mr.SelfIntersections.Settings()
        p.method = getattr(mr.SelfIntersections.Settings.Method, name)
        p.maxExpand = int(c["expand"])
        p.relaxIterations = int(c["relax"])
        p.touchIsIntersection = bool(c["touching"])
        try:
            mr.localFixSelfIntersections(work, p)
            vv, ff = _to_np(work)
            left = len(_pairs(_to_mr(vv, ff), c["touching"]))
        except Exception:
            continue
        if left < best[0]:
            best, used = (left, vv, ff), name
        if left == 0:
            break
    left, vv, ff = best
    if used is None:
        return v, f, f"{n:,} crossing triangle pair(s): no local method improved them"
    return vv, ff, f"repaired {n - left:,} of {n:,} crossing triangle pair(s)"


def step_tunnels(v, f, s):
    m = _to_mr(v, f)
    p = mr.DetectTunnelSettings()
    p.maxTunnelLength = float(s["tunnels"]["max_length"])
    n = mr.detectTunnelFaces(mr.MeshPart(m), p).count()
    if not n:
        return v, f, ""
    faces = mr.FaceBitSet()
    faces |= m.topology.getValidFaces()
    mr.eliminateTunnels(m, faces, detectSettings=p)
    left = mr.detectTunnelFaces(mr.MeshPart(m), p).count()
    return (*_to_np(m), "closed tiny tunnels" if left < n else "tiny tunnels found but could not be closed")


def _auto_resolution(v, count=2e7):
    size = np.maximum(np.ptp(v, axis=0), 1e-6)
    size = np.maximum(size, size.max() * 0.02)
    return float((np.prod(size) / count) ** (1 / 3))


def _rebuild(v, f, res, note=None):
    """Closed skin around everything the surface encloses. Regions that are wrapped inside-out
    (twisted models) count as solid too, instead of vanishing."""
    res = float(res) or _auto_resolution(v)
    parts = []
    for faces in (f, f[:, ::-1]):
        vv, ff = _rebuild_one(v, faces, res)
        if len(ff) and _signed_volume(vv, ff) > (4 * res) ** 3:
            parts.append((vv, ff))
    if not parts:
        raise RuntimeError("the surface encloses nothing to rebuild")
    if len(parts) == 2:
        # the two halves meet edge to edge: grow each a little so they fuse, then rebuild as one
        both = _merge([_to_mr(*p) for p in parts])
        p = mr.OffsetParameters()
        p.voxelSize = res
        p.signDetectionMode = mr.SignDetectionMode.HoleWindingRule
        parts = [_to_np(_thin_out(mr.doubleOffsetMesh(mr.MeshPart(both), res * 1.5, -res * 1.5, p), res))]
    return (*parts[0], note or f"rebuilt the whole surface at {res:.3f} mm")


def _thin_out(m, res):
    d = mr.DecimateSettings()
    d.strategy = mr.DecimateStrategy.MinimizeError
    d.maxError = res * 0.2
    d.packMesh = True
    mr.decimateMesh(m, d)
    return m


def _rebuild_one(v, f, res):
    m = _to_mr(v, f)
    p = mr.OffsetParameters()
    p.voxelSize = res
    p.signDetectionMode = mr.SignDetectionMode.HoleWindingRule
    return _to_np(_thin_out(mr.offsetMesh(mr.MeshPart(m), 0.0, p), res))


def step_rebuild(v, f, s):
    return _rebuild(v, f, s["rebuild"]["resolution"])


def step_thicken(v, f, s):
    m = _to_mr(v, f)
    if _closed(m) and abs(m.volume()) > 0:
        return v, f, ""
    t = float(s["thicken"]["thickness"])
    p = mr.OffsetParameters()
    p.voxelSize = max(t / 6, _auto_resolution(v))
    p.signDetectionMode = mr.SignDetectionMode.Unsigned
    out = mr.offsetMesh(mr.MeshPart(m), t / 2, p)
    d = mr.DecimateSettings()
    d.maxError = p.voxelSize * 0.2
    d.packMesh = True
    mr.decimateMesh(out, d)
    return (*_to_np(out), f"gave the open surface a thickness of {t:g} mm")


def step_separate(v, f, s):
    """Edges shared by 3+ triangles because separate folds touch: move each fold in by a hair."""
    v, f = _to_np(_to_mr(v, f))  # MeshLib keeps touching folds apart as separate points
    _, place = np.unique(v + np.float32(0), axis=0, return_inverse=True)
    place = place.ravel()
    key, _, _, a, b = _edges(place[f])
    _, start, count = np.unique(key, return_index=True, return_counts=True)
    shared = start[count > 2]
    if not len(shared):
        return v, f, ""
    spots = np.zeros(place.max() + 1, bool)
    spots[a[shared]] = spots[b[shared]] = True
    move = spots[place]
    t = v[f].astype(np.float64)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = np.zeros((len(v), 3))
    for k in range(3):
        np.add.at(vn, f[:, k], n)
    vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-30
    gap = max(float(s["separate"]["gap"]), 2 * float(s["weld"]["distance"]))
    v = v.astype(np.float64)
    v[move] -= vn[move] * gap
    return v.astype(np.float32), f, f"parted {len(shared):,} edge(s) where pieces only touched ({gap:g} mm)"


def step_simplify(v, f, s):
    m = _to_mr(v, f)
    n = len(f)
    d = mr.DecimateSettings()
    d.strategy = mr.DecimateStrategy.MinimizeError
    d.maxError = float(s["simplify"]["deviation"])
    d.maxDeletedFaces = int(n * (1 - float(s["simplify"]["keep"]) / 100))
    d.packMesh = True
    mr.decimateMesh(m, d)
    return (*_to_np(m), f"reduced {n:,} to {m.topology.numValidFaces():,} triangles")


RUN = {"clean": step_clean, "weld": step_weld, "winding": step_winding, "parts": step_parts, "slivers": step_slivers,
       "holes": step_holes, "outward": step_outward, "unite": step_unite, "selfint": step_selfint,
       "tunnels": step_tunnels, "separate": step_separate, "thicken": step_thicken, "rebuild": step_rebuild, "simplify": step_simplify}
LABEL = {step[0]: step[1] for step in STEPS}
# sheets must be thickened before holes are filled, otherwise their rim is taken for a hole
ORDER = ["clean", "weld", "winding", "parts", "thicken", "slivers", "holes", "outward", "unite", "selfint",
         "tunnels", "rebuild", "simplify", "separate"]


# ================================================================ how far did the surface move?
def change(v0, f0, v1, f1, samples=60000):
    """Largest and typical distance between old and new surface, measured both ways."""
    a, b = _to_mr(v0, f0), _to_mr(v1, f1)

    def one_way(src_v, src_f, ref):
        t = src_v[src_f].astype(np.float64)
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        if area.sum() <= 0:
            return np.zeros(1)
        rng = np.random.default_rng(0)
        t = t[rng.choice(len(t), samples, p=area / area.sum())]
        r = np.sqrt(rng.random((samples, 1)))
        q = rng.random((samples, 1))
        pts = t[:, 0] * (1 - r) + t[:, 1] * r * (1 - q) + t[:, 2] * r * q
        d = mr.findSignedDistances(ref, mn.fromNumpyArray(np.ascontiguousarray(pts, np.float32)))
        return np.array(d.vec)

    added, lost = np.abs(one_way(v1, f1, a)), one_way(v0, f0, b)
    # old surface now OUTSIDE the result = visible shape that disappeared (buried surface does not count)
    outside = np.maximum(lost, 0)
    lost = np.abs(lost)
    return {"added_max": float(added.max()), "lost_max": float(lost.max()),
            "lost_visible": float(outside.max()),
            "lost_visible_share": float((outside > np.linalg.norm(np.ptp(v0, axis=0)) * 0.002).mean()),
            "typical": float(np.median(np.concatenate([added, lost]))),
            "p99": float(np.percentile(np.concatenate([added, lost]), 99))}


# ================================================================ manual and automatic
def manual(v, f, settings=None, progress=_quiet, cancelled=lambda: False):
    """Run exactly the ticked steps, once each, in a safe order."""
    s = merge_settings(settings)
    todo = [key for key in ORDER if s[key]["on"]]
    notes = []
    for i, key in enumerate(todo):
        if cancelled():
            raise Cancelled()
        progress(int(90 * i / max(len(todo), 1)), LABEL[key])
        if not len(f):
            break
        try:
            v, f, note = RUN[key](v, f, s)
        except Exception as exc:
            note = f"{LABEL[key]}: did not work ({exc})"
        if note:
            notes.append(note)
    progress(95, "Checking the result")
    return v, f, {"steps": notes, "verify": verify(v, f)}


def _auto_settings(s):
    out = default_settings()
    out["parts"]["max_size"] = s["auto"]["crumb_size"]
    out["thicken"].update(on=s["auto"]["thicken_sheets"], thickness=s["auto"]["sheet_thickness"])
    return out


def auto(v, f, settings=None, progress=_quiet, cancelled=lambda: False):
    """Repair until the result passes verify(): untouched -> local repairs -> rebuild."""
    s = merge_settings(settings)
    v0, f0 = np.asarray(v, np.float32), np.asarray(f, np.int32)
    first = verify(v0, f0)
    tried, best = [], None

    def check():
        if cancelled():
            raise Cancelled()

    def finish(v1, f1, rep, notes, how):
        base_v, base_f, _ = step_clean(v0, f0, s)
        rep_change = change(base_v, base_f, v1, f1) if len(base_f) and len(f1) else None
        if rep_change and rep_change["lost_visible_share"] > s["auto"]["max_lost_share"]:
            rep["warning"] = (f"about {rep_change['lost_visible_share'] * 100:.0f} % of the original surface is no longer "
                              f"there (up to {rep_change['lost_visible']:.2f} mm away) - please compare before printing")
        return v1, f1, {"steps": notes, "verify": rep, "before": first, "how": how, "tried": tried, "change": rep_change}

    if first["ok"]:
        v1, f1, note = step_parts(v0, f0, _auto_settings(s))  # loose crumbs are clean solids too
        if note:
            rep = verify(v1, f1)
            if rep["ok"]:
                return finish(v1, f1, rep, [note], "only crumbs removed")
        return finish(v0, f0, first, ["nothing to repair"], "untouched")

    def consider(v1, f1, notes, how):
        nonlocal best
        rep = verify(v1, f1)
        share = 0.0
        if rep["ok"]:  # clean is not enough: the visible shape must still be there
            base_v, base_f, _ = step_clean(v0, f0, s)
            share = change(base_v, base_f, v1, f1, 20000)["lost_visible_share"] if len(base_f) else 0.0
        kept = share <= s["auto"]["max_lost_share"]
        tried.append({"how": how, "ok": rep["ok"] and kept,
                      "problems": rep["problems"] or ([] if kept else [f"lost {share * 100:.0f} % of the visible surface"])})
        score = (not rep["ok"], round(share, 2), (rep["open_edges"] + rep["nonmanifold_edges"] + rep["misaligned_edges"]
                                 + rep["collapsed"] + (rep["self_intersections"] if rep["self_intersections"] is not None else 10 ** 9)))
        if len(f1) and (best is None or score < best[0]):
            best = (score, v1, f1, rep, notes, how)
        return rep["ok"] and kept

    local = _auto_settings(s)
    v1, f1, notes = v0, f0, []
    for round_no in range(3):  # one repair can expose the next problem, so go round again
        check()
        base = 5 + round_no * 15
        v1, f1, info = manual(v1, f1, local, lambda pct, text: progress(base + pct * 15 // 100, text), cancelled)
        notes = notes + info["steps"]
        if consider(v1, f1, notes, f"local repair, round {round_no + 1}"):
            return finish(*best[1:])
        if tried[-1]["problems"][0].startswith("lost"):
            break  # clean, but part of the shape is gone: more local rounds cannot bring it back
        local["selfint"]["expand"] = 3 * (round_no + 2)
        local["thicken"]["on"] = False
    # an open sheet has nothing to enclose: rebuilding would invent a shape, so say so instead
    if best is not None and any("encloses no volume" in p for p in best[3]["problems"]) and not s["auto"]["thicken_sheets"]:
        best[3]["problems"].append("this looks like a flat or open surface: turn on 'give flat sheets a thickness'")
        return finish(*best[1:])
    if s["auto"]["allow_rebuild"]:
        for i, count in enumerate((6e7, 2e7, 8e6)):
            check()
            progress(55 + i * 12, "Rebuilding the surface")
            try:
                src_v, src_f, _ = step_weld(*step_clean(v0, f0, local)[:2], local)
                src_v, src_f, _ = step_winding(src_v, src_f, local)
                src_v, src_f, crumb = step_parts(src_v, src_f, local)
                vr, fr, note = _rebuild(src_v, src_f, _auto_resolution(src_v, count))
                tidy = _auto_settings(s)
                tidy["holes"]["method"] = "flat"
                vr, fr, info = manual(vr, fr, tidy, _quiet, cancelled)
            except Cancelled:
                raise
            except Exception as exc:
                tried.append({"how": f"rebuild {i + 1}", "ok": False, "problems": [str(exc)]})
                continue
            if consider(vr, fr, [n for n in [crumb, note, *info["steps"]] if n], f"rebuilt surface, try {i + 1}"):
                return finish(*best[1:])
    if best is None:
        return finish(v0, f0, first, ["no repair produced a usable surface"], "failed")
    return finish(*best[1:])
