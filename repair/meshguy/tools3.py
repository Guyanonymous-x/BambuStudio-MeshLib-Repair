"""MeshGuy: colours, point clouds, shape nesting, height maps / lithophanes and CNC toolpaths."""
from __future__ import annotations

import math
import os

import numpy as np
import meshlib.mrmeshpy as mr
import meshlib.mrmeshnumpy as mn
from scipy.spatial import cKDTree

from . import ops
from .ops import to_numpy, from_numpy


# ================================================================ colours (per vertex, RGB uint8)
def colors_from_file(path, mesh, yup_converted=False):
    """Read vertex colours (or texture colours) from a file and match them to mesh's vertices.
    yup_converted: the mesh was turned from Y-up to Z-up on import (match in that frame).
    Returns an (N, 3) uint8 array or None if the file has no colour."""
    if yup_converted:
        v, f = to_numpy(mesh)
        unrot = from_numpy(np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1), f)  # back to the file's frame
        return colors_from_file(path, unrot, False)
    ext = os.path.splitext(path)[1].lower()
    src_v, src_c = None, None
    if ext == ".3mf":
        try:
            c3 = colors_from_3mf(path, mesh)
            if c3 is not None:
                return c3
        except Exception:
            pass
    try:
        import trimesh
        loaded = trimesh.load(path, force="scene", process=False)
        vs, cs = [], []
        for node in loaded.graph.nodes_geometry:
            tf, gname = loaded.graph[node]
            g = loaded.geometry[gname]
            vis = getattr(g, "visual", None)
            if vis is None or not hasattr(g, "vertices"):
                continue
            col = None
            if vis.kind == "texture":
                try:
                    col = vis.to_color().vertex_colors  # sample the texture at each vertex
                except Exception:
                    col = None
            elif vis.kind in ("vertex", "face"):
                col = vis.vertex_colors
            if col is None or len(col) != len(g.vertices):
                continue
            vs.append(trimesh.transformations.transform_points(np.asarray(g.vertices, float), tf))
            cs.append(np.asarray(col)[:, :3])
        if vs:
            src_v, src_c = np.vstack(vs), np.vstack(cs).astype(np.uint8)
    except Exception:
        pass
    if src_v is None and ext in (".fbx", ".dae", ".3ds", ".blend", ".x3d", ".usd", ".usdz", ".lwo", ".ase"):
        try:
            import assimp_py as ai
            sc = ai.import_file(path, ai.Process_Triangulate | ai.Process_PreTransformVertices)
            vs, cs = [], []
            for m in sc.meshes:
                if m.colors and len(m.colors) and len(m.colors[0]):
                    v = np.asarray(m.vertices, float).reshape(-1, 3)
                    c = np.asarray(m.colors[0], float).reshape(-1, 4)[:, :3]
                    if len(c) == len(v):
                        vs.append(v)
                        cs.append((np.clip(c, 0, 1) * 255).astype(np.uint8))
            if vs:
                src_v, src_c = np.vstack(vs), np.vstack(cs)
        except Exception:
            pass
    if src_v is None:
        return None
    if np.all(src_c == src_c[0]) and tuple(src_c[0]) in ((102, 102, 102), (255, 255, 255), (200, 200, 200)):
        return None  # trimesh default grey/white: the file has no real colour
    return transfer_colors(src_v, src_c, mesh)


def transfer_colors(src_points, src_colors, mesh):
    v, _ = to_numpy(mesh)
    _, idx = cKDTree(src_points).query(v, k=1)
    return np.asarray(src_colors, dtype=np.uint8)[idx]


def carry_colors(old_mesh, old_colors, new_mesh):
    """Keep colours through an edit: same vertex count = same order; otherwise nearest old vertex."""
    if old_colors is None:
        return None
    if new_mesh.topology.numValidVerts() == len(old_colors):
        return old_colors
    ov, _ = to_numpy(old_mesh)
    return transfer_colors(ov, old_colors, new_mesh)


def project_colors(src_mesh, src_colors, dst_mesh):
    """Copy colours from one object onto another (each point takes the nearest coloured point)."""
    sv, _ = to_numpy(src_mesh)
    return transfer_colors(sv, src_colors, dst_mesh)


def paint_faces(mesh, colors, face_mask, rgb):
    """Colour the vertices of the selected faces."""
    v, f = to_numpy(ops.packed(mesh))
    out = np.full((len(v), 3), 200, np.uint8) if colors is None else colors.copy()
    out[np.unique(f[face_mask].ravel())] = np.asarray(rgb, np.uint8)
    return out


def save_colored(path, items):
    """items: (name, mesh, colors|None). PLY / OBJ / GLB / 3MF keep vertex colours."""
    import trimesh
    ext = os.path.splitext(path)[1].lower()
    if ext == ".3mf":
        return _save_3mf_colored(path, items)
    meshes = []
    for name, m, c in items:
        v, f = to_numpy(m)
        tm = trimesh.Trimesh(v, f, process=False)
        if c is not None and len(c) == len(v):
            tm.visual = trimesh.visual.ColorVisuals(tm, vertex_colors=np.c_[c, np.full(len(c), 255, np.uint8)])
        meshes.append((name, tm))
    if ext in (".glb", ".3mf"):
        sc = trimesh.Scene()
        for name, tm in meshes:
            sc.add_geometry(tm, node_name=name, geom_name=name)
        data = sc.export(file_type=ext[1:])
    else:
        tm = trimesh.util.concatenate([t for _, t in meshes]) if len(meshes) > 1 else meshes[0][1]
        data = tm.export(file_type=ext[1:])
    with open(path, "wb" if isinstance(data, bytes) else "w") as fh:
        fh.write(data)


def _save_3mf_colored(path, items, max_colors=64):
    """3MF with the standard colour-group extension: each triangle gets a colour
    (the colours are reduced to at most max_colors so slicers can map them to filaments)."""
    import zipfile
    from xml.sax.saxutils import escape
    ns = 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" ' \
         'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"'
    res, build = [], []
    oid = 1
    for name, m, c in items:
        v, f = to_numpy(m)
        if c is not None and len(c) == len(v):
            fc = c[f].mean(axis=1)
            # reduce to a palette (simple quantisation on a coarse RGB grid, then most common)
            q = (np.round(fc / 32) * 32).clip(0, 255).astype(np.uint8)
            pal, inv = np.unique(q, axis=0, return_inverse=True)
            inv = inv.ravel()
            if len(pal) > max_colors:
                counts = np.bincount(inv)
                keep = np.argsort(-counts)[:max_colors]
                _, near = cKDTree(pal[keep].astype(float)).query(pal.astype(float))
                inv = near[inv]
                pal = pal[keep]
            gid = oid
            oid += 1
            res.append(f'<m:colorgroup id="{gid}">' + "".join(
                f'<m:color color="#{r:02X}{g:02X}{b:02X}"/>' for r, g, b in pal) + "</m:colorgroup>")
            tri = "".join(f'<triangle v1="{a}" v2="{b}" v3="{d}" pid="{gid}" p1="{k}"/>'
                          for (a, b, d), k in zip(f, inv))
        else:
            tri = "".join(f'<triangle v1="{a}" v2="{b}" v3="{d}"/>' for a, b, d in f)
        verts = "".join(f'<vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>' for x, y, z in v)
        res.append(f'<object id="{oid}" type="model" name="{escape(name)}"><mesh><vertices>{verts}</vertices>'
                   f'<triangles>{tri}</triangles></mesh></object>')
        build.append(f'<item objectid="{oid}"/>')
        oid += 1
    model = (f'<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" {ns}>'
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


def colors_from_3mf(path, mesh):
    """Read 3MF colour groups (per triangle) back as vertex colours."""
    import re
    import zipfile
    with zipfile.ZipFile(path) as z:
        name = next((n for n in z.namelist() if n.lower().endswith(".model")), None)
        if name is None:
            return None
        xml = z.read(name).decode("utf-8", "ignore")
    groups = {}
    for gid, body in re.findall(r'<m:colorgroup id="(\d+)">(.*?)</m:colorgroup>', xml, re.S):
        groups[gid] = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in re.findall(r'color="(#[0-9A-Fa-f]{6,8})"', body)]
    if not groups:
        return None
    pts, cols = [], []
    for obj in re.findall(r"<object[^>]*>(.*?)</object>", xml, re.S):
        vs = np.array(re.findall(r'<vertex x="([-\d.eE+]+)" y="([-\d.eE+]+)" z="([-\d.eE+]+)"', obj), float)
        for a, b, c, pid, p1 in re.findall(r'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"(?: pid="(\d+)" p1="(\d+)")?', obj):
            if pid in groups:
                col = groups[pid][int(p1)]
                for vi in (a, b, c):
                    pts.append(vs[int(vi)])
                    cols.append(col)
    if not pts:
        return None
    return transfer_colors(np.array(pts), np.array(cols, np.uint8), mesh)


# ================================================================ point clouds (kept as points)
class Cloud:
    def __init__(self, points, normals=None, colors=None):
        self.points = np.asarray(points, np.float32)
        self.normals = None if normals is None else np.asarray(normals, np.float32)
        self.colors = colors

    def to_mr(self):
        pc = mn.pointCloudFromPoints(self.points, self.normals) if self.normals is not None \
            else mn.pointCloudFromPoints(self.points)
        return pc

    @property
    def n(self):
        return len(self.points)

    def bbox(self):
        return self.points.min(axis=0), self.points.max(axis=0)


def load_cloud(path):
    pc = mr.loadPoints(path)
    pts = mn.toNumpyArray(pc.points)
    nrm = mn.toNumpyArray(pc.normals) if pc.hasNormals() else None
    valid = mn.getNumpyBitSet(pc.validPoints).astype(bool)[:len(pts)]
    return Cloud(pts[valid], None if nrm is None else nrm[valid])


def save_cloud(cloud, path):
    if path.lower().endswith((".xyz", ".txt", ".csv")):
        data = cloud.points if cloud.normals is None else np.c_[cloud.points, cloud.normals]
        np.savetxt(path, data, fmt="%.6f", delimiter="," if path.lower().endswith(".csv") else " ")
    else:
        mr.savePoints(cloud.to_mr(), path)


def cloud_spacing(cloud):
    d, _ = cKDTree(cloud.points).query(cloud.points[:: max(1, cloud.n // 5000)], k=2)
    return float(np.median(d[:, 1]))


def cloud_downsample(cloud, spacing):
    """Keep points at least 'spacing' mm apart (voxel-grid thinning)."""
    key = np.floor(cloud.points / spacing).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    idx.sort()
    return Cloud(cloud.points[idx], None if cloud.normals is None else cloud.normals[idx],
                 None if cloud.colors is None else cloud.colors[idx])


def cloud_remove_outliers(cloud, k=16, sigma=2.0):
    """Statistical outlier removal: drop points whose average neighbour distance is unusually large."""
    d, _ = cKDTree(cloud.points).query(cloud.points, k=k + 1)
    mean = d[:, 1:].mean(axis=1)
    keep = mean < mean.mean() + sigma * mean.std()
    return Cloud(cloud.points[keep], None if cloud.normals is None else cloud.normals[keep],
                 None if cloud.colors is None else cloud.colors[keep]), int((~keep).sum())


def cloud_normals(cloud, radius=None):
    radius = radius or cloud_spacing(cloud) * 4
    n = mn.toNumpyArray(mr.makeOrientedNormals(cloud.to_mr(), float(radius)))
    return Cloud(cloud.points, n[:cloud.n], cloud.colors)


def cloud_to_mesh(cloud):
    m = mr.triangulatePointCloud(cloud.to_mr())
    if m is None or m.topology.numValidFaces() == 0:
        raise RuntimeError("Could not build a surface from these points.")
    return m


def mesh_to_cloud(mesh, spacing=None):
    """Sample a mesh surface as a point cloud (vertices, thinned to 'spacing' if given)."""
    v, _ = to_numpy(mesh)
    nrm = mn.toNumpyArray(mr.computePerVertNormals(ops.packed(mesh)))[:len(v)]
    c = Cloud(v, nrm)
    return cloud_downsample(c, spacing) if spacing else c


# ================================================================ true-shape nesting
def _footprint(v, f, step):
    """Rasterise the XY shadow of triangles onto a grid (cell = step mm). Returns (mask, origin_xy)."""
    from PIL import Image, ImageDraw
    xy = v[:, :2]
    lo = xy.min(axis=0)
    size = np.ceil((xy.max(axis=0) - lo) / step).astype(int) + 2
    img = Image.new("1", (int(size[0]), int(size[1])), 0)
    dr = ImageDraw.Draw(img)
    g = (xy - lo) / step + 1
    for t in g[f]:
        dr.polygon([tuple(p) for p in t], fill=1, outline=1)
    return np.array(img, dtype=bool), lo - step  # rows = y, cols = x


def nest_on_bed(meshes, bed_x=256.0, bed_y=256.0, gap=3.0, step=1.0, angles=(0, 90, 180, 270), log=print):
    """Pack objects by their real outline (not just their box) onto the bed, trying several
    rotations around Z. Returns (new meshes, list of placed flags)."""
    from scipy.ndimage import binary_dilation
    from scipy.signal import fftconvolve
    W, H = int(bed_x / step), int(bed_y / step)
    occ = np.zeros((H, W), bool)
    r = max(1, int(round(gap / step)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = xx * xx + yy * yy <= r * r
    prepared = []
    for i, m in enumerate(meshes):
        n = m.topology.numValidFaces()
        light = m if n <= 30000 else ops.decimate(m, 100 * 30000 / n)
        v, f = to_numpy(light)
        c = m.computeBoundingBox().center()
        prepared.append((i, v.astype(np.float64), f, np.array([c.x, c.y])))
    prepared.sort(key=lambda t: -np.ptp(t[1][:, 0]) * np.ptp(t[1][:, 1]))  # biggest first
    out = list(meshes)
    placed = [False] * len(meshes)
    for i, v, f, cxy in prepared:
        best = None
        for ang in angles:
            a = math.radians(ang)
            R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            vr = v.copy()
            vr[:, :2] = (v[:, :2] - cxy) @ R.T          # rotated about the object's centre
            mask, org = _footprint(vr, f, step)        # org = world xy of mask cell (0, 0)
            mask = np.pad(mask, r)                       # room for the gap around the outline
            org = org - r * step
            if mask.shape[0] > H or mask.shape[1] > W:
                continue
            grown = binary_dilation(mask, structure=disk)
            hit = fftconvolve(occ.astype(np.float32), grown[::-1, ::-1].astype(np.float32), mode="valid")
            free = np.argwhere(hit < 0.5)
            if not len(free):
                continue
            k = np.lexsort((free[:, 1], free[:, 0]))[0]   # lowest row, then leftmost: packs into a corner
            y0, x0 = free[k]
            score = (y0 + mask.shape[0], x0 + mask.shape[1])
            if best is None or score < best[0]:
                best = (score, ang, y0, x0, grown, org)
        if best is None:
            log(f"object {i + 1} does not fit on the bed")
            continue
        _, ang, y0, x0, grown, org = best
        occ[y0:y0 + grown.shape[0], x0:x0 + grown.shape[1]] |= grown
        # rotated-and-centred frame -> bed: grid cell (x0, y0) is where mask cell (0, 0) goes
        tx = -bed_x / 2 + x0 * step - org[0]
        ty = -bed_y / 2 + y0 * step - org[1]
        mm = ops.translate(meshes[i], -cxy[0], -cxy[1], 0)
        if ang:
            mm = ops.rotate(mm, "Z", ang)  # rotates about the box centre, which is now (0, 0) in XY
        mm = ops.translate(mm, tx, ty, -mm.computeBoundingBox().min.z)
        out[i] = mm
        placed[i] = True
    return out, placed


# ================================================================ height maps, reliefs, lithophanes
def image_to_relief(path, width_mm=100.0, min_mm=0.6, max_mm=3.0, dark_is_thick=True, px_per_mm=5.0,
                    max_px=700, border_mm=0.0):
    """Image -> solid plate whose thickness follows the image brightness.
    dark_is_thick=True gives a LITHOPHANE (print it standing, light behind it);
    False gives a relief / embossed plaque (bright = high)."""
    from PIL import Image
    img = Image.open(path).convert("L")
    w, h = img.size
    nx = int(min(max_px, width_mm * px_per_mm))
    ny = max(2, int(round(nx * h / w)))
    img = img.resize((nx, ny), Image.LANCZOS)
    g = np.asarray(img, np.float64)[::-1] / 255.0  # row 0 = bottom (y = 0)
    t = (1.0 - g) if dark_is_thick else g
    z = min_mm + t * (max_mm - min_mm)
    if border_mm > 0:
        b = max(1, int(border_mm / (width_mm / (nx - 1))))
        z[:b, :] = z[-b:, :] = z[:, :b] = z[:, -b:] = max_mm
    return heightfield_solid(z, width_mm / (nx - 1))


def heightfield_solid(z, cell):
    """Closed solid: top surface z[y, x], flat bottom at 0, vertical sides."""
    ny, nx = z.shape
    X, Y = np.meshgrid(np.arange(nx) * cell, np.arange(ny) * cell)
    top = np.c_[X.ravel(), Y.ravel(), z.ravel()]
    bot = np.c_[X.ravel(), Y.ravel(), np.zeros(nx * ny)]
    V = np.vstack([top, bot])
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    ft = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    off = nx * ny
    fb = np.r_[np.c_[a, c, b], np.c_[a, d, c]] + off
    ring = np.r_[idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0]]
    nxt = np.roll(ring, -1)
    fs = np.r_[np.c_[ring, ring + off, nxt], np.c_[nxt, ring + off, nxt + off]]
    return from_numpy(V, np.r_[ft, fb, fs])


def mesh_height_map(mesh, path, px_per_mm=4.0, max_px=2000):
    """Top-down height map of a mesh saved as a 16-bit greyscale PNG (white = highest).
    Returns (width_px, height_px, z_min, z_max)."""
    from PIL import Image
    bb = mesh.computeBoundingBox()
    sx, sy = bb.size().x, bb.size().y
    nx = int(min(max_px, max(8, sx * px_per_mm)))
    ny = int(min(max_px, max(8, sy * px_per_mm)))
    xs = np.linspace(bb.min.x, bb.max.x, nx)
    ys = np.linspace(bb.min.y, bb.max.y, ny)
    mp = mr.MeshPart(mesh)
    z = np.full((ny, nx), np.nan)
    top = bb.max.z + 1
    down = mr.Vector3f(0, 0, -1)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            hit = mr.rayMeshIntersect(mp, mr.Line3f(mr.Vector3f(float(x), float(y), float(top)), down))
            if hit:
                z[j, i] = top - hit.distanceAlongLine
    lo, hi = np.nanmin(z), np.nanmax(z)
    img = np.where(np.isnan(z), 0, (z - lo) / ((hi - lo) or 1) * 65535).astype(np.uint16)[::-1]
    Image.fromarray(img).save(path)
    return nx, ny, float(lo), float(hi)


# ================================================================ CNC toolpaths -> G-code
TOOLPATHS = ("Constant Z (roughing / waterline)", "Lacing along X (finishing)", "Lacing along Y (finishing)",
             "Constant cusp (finishing)")


def toolpath(mesh, kind, mill_radius=3.0, ball=True, step=1.0, safe_z=None, feed=600.0, plunge=150.0,
             voxel=None):
    """Milling toolpath over the top of the model. Returns (list of GCommand, polyline points Nx3)."""
    mp = mr.MeshPart(mesh)
    params = mr.ConstantCuspParams() if kind.startswith("Constant cusp") else mr.ToolPathParams()
    params.millRadius = float(mill_radius)
    params.flatTool = not ball
    params.sectionStep = float(step)
    params.voxelSize = float(voxel or max(mill_radius / 8, ops.auto_voxel(mesh, "normal")))
    params.baseFeed = float(feed)
    params.plungeFeed = float(plunge)
    params.retractFeed = float(feed * 2)
    if safe_z is not None:
        params.safeZ = float(safe_z)
    if kind.startswith("Constant Z"):
        res = mr.constantZToolPath(mp, params)
    elif kind.startswith("Lacing along X"):
        res = mr.lacingToolPath(mp, params, mr.Axis.X)
    elif kind.startswith("Lacing along Y"):
        res = mr.lacingToolPath(mp, params, mr.Axis.Y)
    else:
        res = mr.constantCuspToolPath(mp, params)
    cmds = list(res.commands)
    pos = np.zeros(3)
    pts = []
    for c in cmds:
        for k, val in enumerate((c.x, c.y, c.z)):
            if not math.isnan(val):
                pos[k] = val
        pts.append(pos.copy())
    return cmds, np.array(pts)


def gcode_text(cmds, name="MeshGuy toolpath"):
    lines = [f"; {name}", "; generated by MeshGuy (MeshLib toolpaths)", "G21 ; mm", "G90 ; absolute", "G17"]
    feed = None
    # safety: start with a rapid move up to the first safe height; skip any cutting moves before it
    first_rapid = next((i for i, c in enumerate(cmds) if "FastLinear" in str(c.type) and not math.isnan(c.z)), 0)
    if first_rapid:
        lines.append(f"G0 Z{cmds[first_rapid].z:.4f} ; safe height")
        cmds = cmds[first_rapid + 1:]
    for c in cmds:
        t = str(c.type).split(".")[-1].split(":")[0]
        code = {"FastLinear": "G0", "Linear": "G1", "ArcCW": "G2", "ArcCCW": "G3"}.get(t, "G1")
        parts = [code]
        for ax, val in (("X", c.x), ("Y", c.y), ("Z", c.z)):
            if not math.isnan(val):
                parts.append(f"{ax}{val:.4f}")
        if code in ("G2", "G3"):
            ac = c.arcCenter
            parts += [f"I{ac.x:.4f}", f"J{ac.y:.4f}"]
        if code != "G0" and not math.isnan(c.feed) and c.feed > 0 and c.feed != feed:
            feed = c.feed
            parts.append(f"F{feed:.0f}")
        if len(parts) > 1:
            lines.append(" ".join(parts))
    lines.append("M2")
    return "\n".join(lines) + "\n"
