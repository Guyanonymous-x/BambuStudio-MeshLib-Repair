"""Make broken STL models, simple to complex, for testing inside Bambu Studio.

python make_models.py <folder>      writes the STLs and 'what is wrong.txt'
Every model is checked: the fault it is named after must really be in the file that was written.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repair"))
sys.path.insert(0, HERE)
import meshlib.mrmeshpy as mr
import numpy as np

import engine
import files
from test_engine import cube, flip, join, sphere


def without(mesh, *picks):
    """Remove the triangles whose middle lies in one of the (centre, radius) balls."""
    verts, faces = mesh
    mid = verts[faces].mean(axis=1)
    gone = np.zeros(len(faces), bool)
    for centre, radius in picks:
        gone |= np.linalg.norm(mid - np.float32(centre), axis=1) < radius
    assert gone.any()
    return verts, faces[~gone]


def crumple(mesh, centre, radius, amount, seed):
    verts, faces = mesh
    verts = verts.copy()
    near = np.linalg.norm(verts - np.float32(centre), axis=1) < radius
    verts[near] += np.random.default_rng(seed).normal(0, amount, (int(near.sum()), 3)).astype(np.float32)
    return verts, faces


def solid(*parts, cut=()):
    """A clean solid from shapes, finely meshed so that later damage is local."""
    out = engine._to_mr(*parts[0])
    for part in parts[1:]:
        out = mr.boolean(out, engine._to_mr(*part), mr.BooleanOperation.Union).mesh
    for part in cut:
        out = mr.boolean(out, engine._to_mr(*part), mr.BooleanOperation.DifferenceAB).mesh
    settings = mr.SubdivideSettings()
    settings.maxEdgeLen = 2.0
    settings.maxEdgeSplits = 200000
    mr.subdivideMesh(out, settings)
    return engine._to_np(out)


def tube(radius, height, at=(0, 0, 0)):
    out = engine._to_np(mr.makeCylinder(radius, height, 48))
    return out[0] + np.float32(at), out[1]


def bracket():
    """An L bracket with two screw holes and a boss."""
    foot = cube(1)[0] * np.float32([60, 40, 6]), cube(1)[1]
    back = cube(1)[0] * np.float32([6, 40, 50]), cube(1)[1]
    low = foot[0].min(axis=0)
    foot = foot[0] - low, foot[1]
    back = back[0] - back[0].min(axis=0), back[1]
    return solid(foot, back, tube(7, 14, (40, 20, 3)), cut=(tube(3, 40, (40, 20, -5)), tube(3, 40, (20, 10, -5)), tube(3, 40, (20, 30, -5))))


def models():
    ball = sphere(20)
    fin_v, fin_f = cube(20)
    hollow = join(sphere(20), flip(sphere(16)))
    part = bracket()
    yield "01 basic - cube with a missing side", (fin_v, fin_f[2:]), "open", "a hole"
    yield "02 basic - ball with three holes", without(ball, ((20, 0, 0), 3), ((0, 20, 0), 5), ((0, 0, 20), 2)), "open", "three holes of different size"
    yield "03 basic - ball inside-out", flip(ball), "inside_out", "the whole surface faces inwards"
    wrong_v, wrong_f = sphere(20)
    wrong_f = wrong_f.copy()
    wrong_f[::9] = wrong_f[::9][:, ::-1]
    yield "04 basic - every ninth triangle turned", (wrong_v, wrong_f), "turned", "triangles facing the wrong way"
    yield "05 basic - duplicate triangles", (ball[0], np.vstack([ball[1], ball[1][::20]])), "broken", "triangles stored twice"
    yield "06 basic - two overlapping cubes", join(cube(20), cube(20, (11, 7, 5))), "crossing", "two pieces cut through each other"
    yield "07 basic - cubes sharing one edge", join(cube(20), cube(20, (20, 20, 0))), "shared", "an edge used by four triangles"
    yield "08 basic - healthy ball (nothing wrong)", ball, None, "nothing: must come back unchanged"
    yield "09 medium - crumpled in two places", crumple(crumple(sphere(20, res=96), (20, 0, 0), 3, 0.9, 3), (0, 20, 0), 3, 0.9, 4), "crossing", "crossings in two separate places"
    yield "10 medium - hollow ball with a hole in the outer wall", without(hollow, ((20, 0, 0), 3)), "open", "a hole in the outer wall; the inner wall is correct"
    yield "11 medium - ball with loose crumbs", join(ball, *[cube(0.2, (24 + num, 0, 0)) for num in range(12)]), "crumbs", "twelve 0.2 mm crumbs"
    yield "12 complex - bracket, five holes and a crumple", crumple(without(
        part, ((60, 10, 3), 4), ((60, 30, 3), 3), ((0, 20, 40), 6), ((3, 40, 25), 3), ((30, 0, 3), 2.5)), (6, 20, 40), 5, 1.2, 5), \
        "open crossing", "five holes and a crumpled patch"
    mixed = join(crumple(without(part, ((60, 20, 3), 4), ((0, 10, 30), 5)), (6, 30, 35), 5, 1.0, 6), flip(sphere(8, (40, 20, 30))),
                 cube(14, (55, 5, 0)), *[cube(0.2, (70 + num, 0, 10)) for num in range(6)])
    mixed_f = mixed[1].copy()
    mixed_f[5:len(part[1]):37] = mixed_f[5:len(part[1]):37][:, ::-1]
    mixed = mixed[0], np.vstack([mixed_f, mixed_f[:200:9]])
    yield "13 complex - everything at once", mixed, "open crossing inside_out turned broken crumbs", \
        "holes, crossings, an inside-out ball, an overlapping block, crumbs, turned and duplicate triangles"
    big = sphere(40, res=400)
    big = crumple(without(big, *[((40 * np.cos(num), 40 * np.sin(num), 0), 1.5) for num in range(6)]), (0, 0, 40), 4, 0.12, 7)
    yield "14 complex - 320,000 triangles, six holes and a crumple", big, "open crossing", "a large model: also a speed test"


def faults(found):
    kinds = set()
    if found["holes"]:
        kinds.add("open")
    if found["areas"]:
        kinds.add("crossing")
    if any(part["inside_out"] for part in found["parts"]):
        kinds.add("inside_out")
    if found["tidy"]["turned"]:
        kinds.add("turned")
    if found["tidy"]["broken"]:
        kinds.add("broken")
    if len(found["shared_edges"]):
        kinds.add("shared")
    if sum(part["size"] < 0.4 for part in found["parts"]) > 1:
        kinds.add("crumbs")
    return kinds


def write_stl(path, verts, faces):
    """Exactly the given triangles: a normal saver would tidy some of the faults away."""
    tris = verts[faces].astype("<f4")
    rows = np.zeros(len(faces), np.dtype([("normal", "<f4", 3), ("tri", "<f4", (3, 3)), ("extra", "<u2")]))
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    rows["normal"] = normal / (np.linalg.norm(normal, axis=1)[:, None] + 1e-30)
    rows["tri"] = tris
    with open(path, "wb") as sink:
        sink.write(b"broken test model".ljust(80) + np.uint32(len(faces)).tobytes() + rows.tobytes())


def read_stl(path):
    with open(path, "rb") as source:
        source.seek(84)
        rows = np.frombuffer(source.read(), np.dtype([("normal", "<f4", 3), ("tri", "<f4", (3, 3)), ("extra", "<u2")]))
    return rows["tri"].reshape(-1, 3).copy(), np.arange(len(rows) * 3, dtype=np.int32).reshape(-1, 3)


def main():
    folder = sys.argv[1]
    os.makedirs(folder, exist_ok=True)
    notes, bad = [], []
    for name, (verts, faces), wanted, text in models():
        path = os.path.join(folder, name + ".stl")
        write_stl(path, np.asarray(verts, np.float32), faces)
        points, tris = read_stl(path)
        found = engine.inspect(*engine._weld_exact(points, tris))
        have = faults(found)
        good = set((wanted or "").split()) <= have if wanted else found["verify"]["ok"]
        if not good:
            bad.append(name)
        print("ok  " if good else "FAIL", f"{name}: {len(faces):,} triangles; found {sorted(have)}; {'; '.join(found['verify']['problems'])}")
        notes.append(f"{name}\n    {text}\n    {len(faces):,} triangles\n")
    with open(os.path.join(folder, "what is wrong.txt"), "w", encoding="utf-8") as sink:
        sink.write("\n".join(notes))
    print("\nFAILED: " + ", ".join(bad) if bad else "\nALL MODELS ARE AS BROKEN AS THEY SHOULD BE")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
