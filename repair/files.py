"""Reading and writing models, and the saved repair settings."""
from __future__ import annotations

import json
import os
import zipfile
from xml.etree import ElementTree
from xml.sax.saxutils import quoteattr

import numpy as np

import engine

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = os.path.join(os.path.dirname(HERE), "settings.json")  # inside the add-on's own folder
LOADS = (".stl", ".obj", ".3mf", ".ply", ".off", ".mgm")
SAVES = (".3mf", ".stl", ".obj", ".ply")


def load(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mgm":
        return engine.read_mesh(path)
    if ext == ".3mf":
        return _load_3mf(path)
    import meshlib.mrmeshpy as mr
    v, f = engine._to_np(mr.loadMesh(path))
    if not len(f):
        raise ValueError("the file holds no triangles")
    return v, f


def save(path, v, f):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mgm":
        return engine.write_mesh(path, v, f)
    if ext == ".3mf":
        return _save_3mf(path, v, f)
    if ext not in SAVES:
        raise ValueError(f"cannot save {ext or 'without a file type'}")
    import meshlib.mrmeshpy as mr
    mr.saveMesh(engine._to_mr(v, f), path)


def _tag(el):
    return el.tag.rsplit("}", 1)[-1]


def _matrix(text):
    m = np.eye(4)
    if text:
        m[:3, :] = np.array(text.split(), float).reshape(4, 3).T
    return m


def _load_3mf(path):
    """All printed objects of a 3MF as one mesh (also files that keep objects in separate parts)."""
    vs, fs, off = [], [], 0
    with zipfile.ZipFile(path) as z:
        names = {n.lower().lstrip("/"): n for n in z.namelist()}
        parts = {}

        def part(name):
            key = name.lower().lstrip("/")
            if key not in parts:
                parts[key] = ElementTree.fromstring(z.read(names[key]))
            return key, parts[key]

        main = "3d/3dmodel.model" if "3d/3dmodel.model" in names else next(n for n in names if n.endswith(".model"))
        scale = {"micron": 0.001, "centimeter": 10, "inch": 25.4, "foot": 304.8, "meter": 1000}

        def add(key, root, oid, m, depth=0):
            nonlocal off
            if depth > 16:
                raise ValueError("3MF components are nested too deeply")
            obj = next((o for o in root.iter() if _tag(o) == "object" and o.get("id") == oid), None)
            if obj is None or obj.get("type", "model") not in ("model", "solidsupport"):
                return
            for child in obj:
                if _tag(child) == "mesh":
                    v = np.array([(p.get("x"), p.get("y"), p.get("z")) for p in child.iter() if _tag(p) == "vertex"], float)
                    f = np.array([(t.get("v1"), t.get("v2"), t.get("v3")) for t in child.iter() if _tag(t) == "triangle"], np.int64)
                    if not len(f):
                        continue
                    if np.linalg.det(m[:3, :3]) < 0:
                        f = f[:, ::-1]
                    vs.append(v @ m[:3, :3].T + m[:3, 3])
                    fs.append(f + off)
                    off += len(v)
                elif _tag(child) == "components":
                    for comp in child:
                        other = next((val for name, val in comp.attrib.items() if name.rsplit("}", 1)[-1] == "path"), None)
                        k2, r2 = part(other) if other else (key, root)
                        add(k2, r2, comp.get("objectid"), m @ _matrix(comp.get("transform")), depth + 1)

        key, root = part(main)
        unit = np.diag([scale.get(root.get("unit"), 1)] * 3 + [1])
        for item in (i for i in root.iter() if _tag(i) == "item"):
            add(key, root, item.get("objectid"), unit @ _matrix(item.get("transform")))
    if not fs:
        raise ValueError("the 3MF holds no printable objects")
    return np.vstack(vs).astype(np.float32), np.vstack(fs).astype(np.int32)


def _save_3mf(path, v, f):
    name = quoteattr(os.path.splitext(os.path.basename(path))[0])
    head = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
            f'<object id="1" type="model" name={name}><mesh><vertices>')
    # %.9g keeps every float32 exact, so points that were joined stay joined
    verts = "".join('<vertex x="%.9g" y="%.9g" z="%.9g"/>' % tuple(p) for p in v.tolist())
    tris = "".join('<triangle v1="%d" v2="%d" v3="%d"/>' % tuple(t) for t in f.tolist())
    model = (head + verts + "</vertices><triangles>" + tris +
             '</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
                   'relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-'
                   '3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.'
                   'microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", model)


def load_settings(path=None):
    path = path or SETTINGS
    try:
        with open(path, encoding="utf-8") as fh:
            saved = json.load(fh)
    except (OSError, ValueError):
        saved = {}
    # choices about single holes / pieces belong to one model and are never remembered
    saved.pop("skip_holes", None)
    saved.pop("skip_parts", None)
    return engine.merge_settings(saved)


def save_settings(settings, path=None):
    keep = {key: val for key, val in settings.items() if key not in ("skip_holes", "skip_parts")}
    with open(path or SETTINGS, "w", encoding="utf-8") as fh:
        json.dump(keep, fh, indent=1)
