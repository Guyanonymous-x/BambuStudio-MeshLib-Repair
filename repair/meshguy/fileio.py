"""Loading and saving for MeshGuy.

Import: STL, OBJ, PLY, OFF, 3MF, CTM, DRC, STEP via MeshLib/trimesh, plus
        FBX, glTF/GLB, DAE (Collada), 3DS, BLEND, X3D, DXF, LWO, ASE, MD5,
        X, USD and more via Assimp (the library Unreal/Blender-style formats need).
Export: 3MF (keeps separate objects, for Bambu Studio etc.), STL, OBJ, PLY,
        OFF, GLB.
"""
from __future__ import annotations

import os

import numpy as np
import meshlib.mrmeshpy as mr

from . import ops

MESHLIB_LOAD = {".stl", ".obj", ".ply", ".off", ".ctm", ".drc", ".step", ".stp", ".mrmesh"}
TRIMESH_LOAD = {".3mf", ".gltf", ".glb"}
ASSIMP_LOAD = {".fbx", ".dae", ".3ds", ".blend", ".x3d", ".dxf", ".lwo", ".lws", ".ase", ".md5mesh",
               ".x", ".usd", ".usda", ".usdc", ".usdz", ".ifc", ".ms3d", ".cob", ".ac", ".bvh", ".irrmesh",
               ".nff", ".smd", ".mdl", ".md2", ".md3", ".ogex", ".q3o", ".ter", ".raw", ".hmp", ".b3d", ".amf"}
# formats commonly exported Y-up (game engines / Blender exports); we rotate to Z-up for printing
Y_UP = {".gltf", ".glb", ".fbx", ".dae", ".usd", ".usda", ".usdc", ".usdz", ".x3d", ".md5mesh", ".x", ".smd", ".b3d"}

ALL_LOAD = sorted(MESHLIB_LOAD | TRIMESH_LOAD | ASSIMP_LOAD | ops.POINT_EXT)
SAVE_FORMATS = [("3MF (Bambu / Prusa / Orca)", ".3mf"), ("STL binary", ".stl"), ("OBJ", ".obj"),
                ("PLY", ".ply"), ("OFF", ".off"), ("GLB (glTF binary)", ".glb")]


def open_filter() -> str:
    main = " ".join("*" + e for e in ALL_LOAD)
    return (f"All 3D files ({main});;3MF (*.3mf);;STL (*.stl);;OBJ (*.obj);;"
            "FBX (*.fbx);;glTF (*.gltf *.glb);;Collada (*.dae);;Blender (*.blend);;"
            "STEP (*.step *.stp);;PLY (*.ply);;Point clouds / scans (*.xyz *.pts *.asc *.csv *.e57 *.las *.laz *.ply);;"
            "All files (*.*)")


def save_filter() -> str:
    return ";;".join(f"{n} (*{e})" for n, e in SAVE_FORMATS)


def _yup_to_zup(m: mr.Mesh) -> mr.Mesh:
    # (x, y, z) Y-up  ->  (x, -z, y) Z-up
    v, f = ops.to_numpy(m)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
    return ops.from_numpy(v, f)


def load(path: str, y_up_convert: bool = True):
    """Return list of (name, mr.Mesh)."""
    ext = os.path.splitext(path)[1].lower()
    base = os.path.splitext(os.path.basename(path))[0]
    if ext in ops.POINT_EXT:
        items = [(base, ops.points_to_mesh(path))]
    elif ext in MESHLIB_LOAD:
        try:
            items = [(base, mr.loadMesh(path))]
            if ext == ".ply" and items[0][1].topology.numValidFaces() == 0:
                items = [(base, ops.points_to_mesh(path))]  # PLY scan with points only
        except Exception:
            items = _load_assimp(path, base) if ext not in {".step", ".stp"} else None
            if items is None:
                raise
    elif ext in TRIMESH_LOAD:
        try:
            items = _load_trimesh(path, base)
        except Exception:
            items = _load_assimp(path, base)
    else:
        items = _load_assimp(path, base)
    items = [(n, m) for n, m in items if m.topology.numValidFaces() > 0]
    if not items:
        raise RuntimeError("The file contains no triangle meshes.")
    import re
    generic = re.compile(r"^(geometry|mesh|object|defaultobject|node)?[_ ]?\d*$", re.I)
    if len(items) == 1:
        items = [(base, items[0][1])]
    else:
        items = [(f"{base} {i + 1}" if generic.match(str(n) or "") else str(n), m)
                 for i, (n, m) in enumerate(items)]
    if y_up_convert and ext in Y_UP:
        items = [(n, _yup_to_zup(m)) for n, m in items]
    return items


def _load_trimesh(path, base):
    import trimesh
    scene = trimesh.load(path, force="scene", process=False)
    out = []
    for node in scene.graph.nodes_geometry:
        tf, gname = scene.graph[node]
        g = scene.geometry[gname]
        if not hasattr(g, "faces") or len(g.faces) == 0:
            continue
        v = trimesh.transformations.transform_points(np.asarray(g.vertices, dtype=np.float64), tf)
        name = str(node) if node not in (None, "") else gname
        out.append((name or base, ops.from_numpy(v, np.asarray(g.faces))))
    return out


def _load_assimp(path, base):
    import assimp_py as ai
    flags = (ai.Process_Triangulate | ai.Process_JoinIdenticalVertices | ai.Process_PreTransformVertices
             | ai.Process_SortByPType | ai.Process_FindDegenerates)
    scene = ai.import_file(path, flags)
    out = []
    for i, mesh in enumerate(scene.meshes):
        v = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
        idx = np.asarray(mesh.indices, dtype=np.int64).ravel()
        if idx.size < 3 or idx.size % 3:
            continue  # points / lines only
        f = idx.reshape(-1, 3)
        name = mesh.name or f"{base}_{i + 1}"
        out.append((name, ops.from_numpy(v, f)))
    return out


def save(path: str, items, merge_single: bool = True):
    """items: list of (name, mr.Mesh). 3MF/GLB keep separate objects; other
    formats get one combined mesh."""
    ext = os.path.splitext(path)[1].lower()
    if not items:
        raise RuntimeError("Nothing to save.")
    if ext in (".3mf", ".glb"):
        import trimesh
        scene = trimesh.Scene()
        used = set()
        for name, m in items:
            v, f = ops.to_numpy(m)
            nm = name
            k = 2
            while nm in used:
                nm = f"{name}_{k}"
                k += 1
            used.add(nm)
            scene.add_geometry(trimesh.Trimesh(v, f, process=False), node_name=nm, geom_name=nm)
        data = scene.export(file_type=ext[1:])
        with open(path, "wb") as fh:
            fh.write(data)
        return
    m = items[0][1] if len(items) == 1 else ops.merge([x[1] for x in items])
    mr.saveMesh(m, path)
