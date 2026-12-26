"""Mesh Healer: inspect a mesh for every common problem, then repair the chosen
types locally (Local Repair) or rebuild the whole surface (Auto Repair)."""
from __future__ import annotations

import numpy as np
import meshlib.mrmeshpy as mr
import meshlib.mrmeshnumpy as mn

from . import ops
from .ops import _mp, packed, copy, holes, to_numpy, from_numpy

KEYS = ("parts", "holes", "selfint", "flipped", "degenerate", "tunnels", "thin", "undercuts")


def defaults(m: mr.Mesh) -> dict:
    """Settings scaled to the model. 'resolution' is the voxel size used by repairs."""
    res = ops.auto_voxel(m, "fine") * (2e7 / 1e7) ** (1 / 3)  # ~1e7 voxels; safe for flat models too
    return {
        "resolution": res,
        "small_part": res * 10,   # loose parts smaller than this (box diagonal, mm) are 'small'
        "small_hole": res * 30,   # holes with a shorter perimeter (mm) are 'small'
        "tunnel_len": res * 20,   # tunnel loops shorter than this (mm) are 'small tunnels'
        "min_wall": 0.8,          # walls thinner than this (mm) are flagged
        "aspect": 1e4,            # triangles thinner than this aspect ratio count as zero-area
        "undercut_dir": (0.0, 0.0, 1.0),
    }


def _mask(m, bs, n):
    out = np.zeros(n, bool)
    if bs is None or bs.size() == 0:
        return out
    arr = np.asarray(mn.getNumpyBitSet(bs), dtype=bool)
    k = min(n, len(arr))
    out[:k] = arr[:k]
    return out


def _small_components(m, limit):
    comps = mr.MeshComponents.getAllComponents(_mp(m))
    small = [c for c in comps if float(m.computeBoundingBox(c).diagonal()) < limit]
    return comps, small


def flipped_parts(m: mr.Mesh):
    """Find loose parts that are inside-out (normals pointing inwards).
    Closed part: its volume comes out negative. Open part: most of its triangles face
    inwards according to MeshLib's ray test. Returns (face mask, number of parts)."""
    n = m.topology.numValidFaces()
    mask = np.zeros(n, bool)
    try:
        dis = _mask(m, mr.findDisorientedFaces(m), n)
    except Exception:
        dis = np.zeros(n, bool)
    count = 0
    comps = list(mr.MeshComponents.getAllComponents(_mp(m)))
    closed = [len(m.topology.findHoleRepresentiveEdges(c)) == 0 for c in comps]
    wrong = [c_ok and m.volume(c) < 0 for c, c_ok in zip(comps, closed)]
    if any(wrong) and 1 < len(comps) <= 400:
        # the inner wall of a hollow part faces inwards on purpose: only wrong if the wall around it is too
        import engine
        around = engine._containers([m.cloneRegion(c) for c in comps])
        outer = list(wrong)
        for i, inside in enumerate(around):
            if closed[i] and inside:
                top = [j for j in inside if not around[j]]
                wrong[i] = bool(top) and outer[top[0]]
    for c, c_closed, c_wrong in zip(comps, closed, wrong):
        cm = _mask(m, c, n)
        if not cm.any():
            continue
        bad = c_wrong if c_closed else (dis[cm].mean() > 0.5)
        if bad:
            mask |= cm
            count += 1
    return mask, count


def inspect(m: mr.Mesh, s: dict, which=KEYS, log=print) -> dict:
    """Count every problem type; masks are per face (packed order) for highlighting."""
    m = packed(m)
    nf = m.topology.numValidFaces()
    mp = _mp(m)
    r = {"nf": nf}
    if "parts" in which:
        comps, small = _small_components(m, s["small_part"])
        mask = np.zeros(nf, bool)
        for c in small:
            mask |= _mask(m, c, nf)
        r["parts"] = (len(comps) - len(small), len(small))
        r["parts_mask"] = mask
    if "holes" in which:
        large = small = 0
        for e in holes(m):
            if float(m.holePerimeter(e)) < s["small_hole"]:
                small += 1
            else:
                large += 1
        r["holes"] = (large, small)
    if "selfint" in which:
        pairs = mr.findSelfCollidingTriangles(mp)
        mask = np.zeros(nf, bool)
        for p in pairs:
            mask[int(p.aFace)] = True
            mask[int(p.bFace)] = True
        r["selfint"] = len(pairs)
        r["selfint_mask"] = mask
    if "flipped" in which:
        mask, nparts = flipped_parts(m)
        r["flipped"] = nparts
        r["flipped_mask"] = mask
    if "degenerate" in which:
        mask = _mask(m, mr.findDegenerateFaces(mp, float(s["aspect"])), nf)
        r["degenerate"] = int(mask.sum())
        r["degenerate_mask"] = mask
    if "tunnels" in which:
        ts = mr.DetectTunnelSettings()
        ts.maxTunnelLength = float(s["tunnel_len"])
        try:
            fbs = mr.detectTunnelFaces(mp, ts)
            mask = _mask(m, fbs, nf)
            n = mr.MeshComponents.getNumComponents(mr.MeshPart(m, fbs)) if mask.any() else 0
        except Exception as e:
            log(f"tunnel check skipped: {e}")
            mask, n = np.zeros(nf, bool), 0
        r["tunnels"] = int(n)
        r["tunnels_mask"] = mask
    if "thin" in which:
        t = ops.thickness_map(m)
        _, f = to_numpy(m)
        thin_v = np.nan_to_num(t, nan=1e9) < float(s["min_wall"])
        mask = thin_v[f].any(axis=1)
        r["thin"] = int(mask.sum())
        r["thin_mask"] = mask
    if "undercuts" in which:
        fp = mr.FixUndercuts.FindParams()
        fp.upDirection = mr.Vector3f(*s["undercut_dir"])
        out = mr.FaceBitSet()
        mr.FixUndercuts.find(m, fp, out)
        mask = _mask(m, out, nf)
        r["undercuts"] = int(mask.sum())
        r["undercuts_mask"] = mask
    return r


def _fill_all_holes(m, s):
    hs = holes(m)
    fp = mr.FillHoleParams()
    fp.metric = mr.getUniversalMetric(m)
    edge = float(m.averageEdgeLength())
    for e in hs:
        if float(m.holePerimeter(e)) < s["small_hole"]:
            mr.fillHole(m, e, fp)
            continue
        try:  # big holes: fill with smooth, evenly sized triangles that follow the curvature
            ns = mr.FillHoleNicelySettings()
            ns.triangulateParams.metric = mr.getUniversalMetric(m)
            ns.subdivideSettings.maxEdgeLen = edge * 1.5
            ns.smoothCurvature = True
            mr.fillHoleNicely(m, e, ns)
        except Exception:
            mr.fillHole(m, e, fp)
    return len(hs)


def repair(m: mr.Mesh, checks: set, s: dict, log=print) -> mr.Mesh:
    """Local repair: fix only the checked problem types; the rest of the surface is untouched."""
    m = copy(packed(m))
    res = float(s["resolution"])
    if "degenerate" in checks:
        p = mr.FixMeshDegeneraciesParams()
        p.maxDeviation = res * 0.1
        p.tinyEdgeLength = res * 0.01
        p.criticalTriAspectRatio = float(s["aspect"])
        mr.fixMeshDegeneracies(m, p)
        m.pack()
        log("removed zero-area / sliver triangles")
    if "flipped" in checks:
        bad, k = flipped_parts(m)
        if k:
            v, f = to_numpy(m)
            f = f.copy()
            f[bad] = f[bad][:, ::-1]
            m = from_numpy(v, f)
            log(f"turned {k} inside-out part(s) the right way")
    if "parts" in checks:
        comps, small = _small_components(m, s["small_part"])
        if small and len(small) < len(comps):
            dead = mr.FaceBitSet()
            dead.resize(m.topology.faceSize(), False)
            for c in small:
                dead |= c
            m.deleteFaces(dead)
            m.pack()
            log(f"removed {len(small)} small loose part(s)")
    if "tunnels" in checks:
        ts = mr.DetectTunnelSettings()
        ts.maxTunnelLength = float(s["tunnel_len"])
        try:
            mr.eliminateTunnels(m, mr.FaceBitSet(), ts)
            m.pack()
            log("closed small tunnels")
        except Exception as e:
            log(f"tunnels not fixed: {e}")
    if "holes" in checks:
        n = _fill_all_holes(m, s)
        if n:
            m.pack()
            log(f"filled {n} hole(s)")
    if "selfint" in checks:
        n = ops._count_self(m)
        if n:
            fixed = ops.fix_self_intersections(m, "fine", "local")
            if ops._count_self(fixed):
                fixed = copy(m)
                mr.fixSelfIntersections(fixed, res)
                fixed = ops.simplify_voxel_result(fixed, res)
            m = fixed
            log(f"fixed {n} self-intersecting triangle pair(s)")
    if "undercuts" in checks:
        fp = mr.FixUndercuts.FindParams()
        fp.upDirection = mr.Vector3f(*s["undercut_dir"])
        fx = mr.FixUndercuts.FixParams()
        fx.findParameters = fp
        fx.voxelSize = res
        fx.smooth = True
        mr.FixUndercuts.fix(m, fx)
        m = ops.simplify_voxel_result(m, res)
        log("filled undercuts with vertical walls")
    if "degenerate" in checks and ("selfint" in checks or "holes" in checks or "tunnels" in checks):
        # the other repairs can leave slivers along their seams: clean them up once more
        p = mr.FixMeshDegeneraciesParams()
        p.maxDeviation = res * 0.1
        p.tinyEdgeLength = res * 0.01
        p.criticalTriAspectRatio = float(s["aspect"])
        mr.fixMeshDegeneracies(m, p)
        m.pack()
    return m


def auto(m: mr.Mesh, s: dict, log=print) -> mr.Mesh:
    """Auto repair: rebuild the whole surface at the repair resolution. The result is always
    closed, clean and printable; detail smaller than the resolution is smoothed away."""
    m = packed(m)
    res = float(s["resolution"])
    comps, small = _small_components(m, s["small_part"])
    if small and len(small) < len(comps):
        m = copy(m)
        dead = mr.FaceBitSet()
        dead.resize(m.topology.faceSize(), False)
        for c in small:
            dead |= c
        m.deleteFaces(dead)
        m.pack()
    p = mr.OffsetParameters()
    p.voxelSize = res
    p.signDetectionMode = mr.SignDetectionMode.HoleWindingRule
    if ops.USE_GPU and ops._mc is not None:
        try:
            p.fwn = ops._mc.FastWindingNumber(m)
        except Exception:
            pass
    out = ops.simplify_voxel_result(mr.offsetMesh(_mp(m), 0.0, p), res)
    log(f"rebuilt the surface at {res:.3f} mm resolution")
    return out


def delete_selection(m: mr.Mesh, mask) -> mr.Mesh:
    return ops.delete_region(m, mask)
