"""Broken models with known faults -> the engine must return a model that passes, keep its shape,
and leave healthy models alone. Run with the Python that has MeshLib."""
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "repair"))
import meshlib.mrmeshpy as mr
import numpy as np

import engine as E


def np_mesh(m):
    return E._to_np(m)


def sphere(radius=20, at=(0, 0, 0), res=64):
    v, f = np_mesh(mr.makeUVSphere(radius, res, res))
    return v + np.float32(at), f


def cube(size=20, at=(0, 0, 0)):
    v, f = np_mesh(mr.makeCube(mr.Vector3f(size, size, size), mr.Vector3f(-size / 2, -size / 2, -size / 2)))
    return v + np.float32(at), f


def join(*meshes):
    vs, fs, off = [], [], 0
    for v, f in meshes:
        vs.append(v)
        fs.append(f + off)
        off += len(v)
    return np.vstack(vs).astype(np.float32), np.vstack(fs).astype(np.int32)


def flip(mesh):
    return mesh[0], mesh[1][:, ::-1].copy()


BALL = 4 / 3 * np.pi * 20 ** 3
rng = np.random.default_rng(3)


def holes():
    v, f = sphere()
    keep = np.ones(len(f), bool)
    keep[200:260] = False
    keep[4000:4004] = False
    return v, f[keep]


def missing_base():
    v, f = sphere()
    return v, f[v[f][:, :, 2].mean(axis=1) > -10]


def unwelded_cracks():
    v, f = sphere()
    soup = v[f].reshape(-1, 3) + rng.normal(0, 1e-5, (len(f) * 3, 3))
    return soup.astype(np.float32), np.arange(len(f) * 3, dtype=np.int32).reshape(-1, 3)


def random_winding():
    v, f = sphere()
    turn = rng.random(len(f)) < 0.3
    f = f.copy()
    f[turn] = f[turn][:, ::-1]
    return v, f


def duplicates_and_bad():
    v, f = sphere()
    extra = np.vstack([f[:50], f[100:120][:, ::-1], np.repeat(f[:10, :1], 3, axis=1)])
    return v, np.vstack([f, extra]).astype(np.int32)


def nan_points():
    v, f = join(sphere(), sphere(1, (50, 0, 0), 16))
    v = v.copy()
    v[-3:] = np.nan
    return v, f


def t_junction():
    # one cube face split differently from its neighbour: an edge shared by 3 triangles after welding
    v, f = cube()
    v = np.vstack([v, [[0, 0, 30]]]).astype(np.float32)
    f = np.vstack([f, [[int(f[0][0]), int(f[0][1]), len(v) - 1]]]).astype(np.int32)
    return v, f


def cubes_sharing_edge():
    return join(cube(20), cube(20, (20, 20, 0)))


def twisted():
    v, f = np_mesh(mr.makeTorusWithSelfIntersections(20, 6, 96, 48))
    return v, f


def noise_crossings():
    v, f = sphere(20, res=96)
    v = v.copy()
    pick = rng.choice(len(v), 150, replace=False)
    v[pick] += rng.normal(0, 1.5, (150, 3)).astype(np.float32)  # points thrown across their neighbours
    assert E.verify(v, f)["self_intersections"], "the test model must really have crossings"
    return v, f


def everything():
    a = holes()
    b = flip(cube(18, (22, 0, 0)))
    c = cube(0.2, (60, 0, 0))
    v, f = join(a, b, c)
    turn = rng.random(len(f)) < 0.05
    f = f.copy()
    f[turn] = f[turn][:, ::-1]
    return v, f


def hollow_ball():
    return join(sphere(20), flip(sphere(17)))


# name, mesh, expected volume (None = do not check), tolerance, expected 'untouched'
CASES = [
    ("healthy ball", sphere(), BALL, 0.01, True),
    ("healthy hollow ball", hollow_ball(), BALL * (1 - (17 / 20) ** 3), 0.01, True),
    ("healthy two separate pieces", join(sphere(), cube(20, (60, 0, 0))), BALL + 8000, 0.01, True),
    ("holes", holes(), BALL, 0.01, False),
    ("missing flat base", missing_base(), 28400, 0.03, False),
    ("unwelded cracks", unwelded_cracks(), BALL, 0.01, False),
    ("random triangle directions", random_winding(), BALL, 0.01, False),
    ("whole model inside-out", flip(sphere()), BALL, 0.01, False),
    ("hollow, all inside-out", flip(hollow_ball()), BALL * (1 - (17 / 20) ** 3), 0.01, False),
    ("duplicate and broken triangles", duplicates_and_bad(), BALL, 0.01, False),
    ("invalid coordinates", nan_points(), None, 0, False),
    ("extra fin on a cube", t_junction(), 8000, 0.05, False),
    ("cubes touching along an edge", cubes_sharing_edge(), 16000, 0.03, False),
    ("two overlapping balls", join(sphere(), sphere(20, (15, 0, 0))), None, 0, False),
    ("twisted ring", twisted(), None, 0, False),
    ("spiky crossings", noise_crossings(), None, 0, False),
    ("everything at once", everything(), None, 0, False),
]


MAY_LOSE = ("extra fin on a cube",)  # the fin has no thickness, so removing it is the repair


def main():
    """No argument: everything. 'k/n': only every n-th case, so parts can run side by side."""
    failed = []
    part, parts = (int(x) for x in sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
    for name, (v, f), volume, tol, untouched in CASES[part::parts]:
        began = time.time()
        try:
            v1, f1, rep = E.auto(v, f)
            check = E.verify(v1, f1)
            why = list(check["problems"])
            if volume and abs(check["volume"] - volume) > tol * volume:
                why.append(f"volume {check['volume']:.0f}, expected {volume:.0f}")
            if name.startswith("cubes touching") and "rebuilt" in rep["how"]:
                why.append("rebuilt a whole model for one touching edge")
            if name not in MAY_LOSE and rep["verify"].get("warning"):
                why.append(rep["verify"]["warning"])
            if untouched and rep["how"] != "untouched":
                why.append(f"healthy model was changed ({rep['how']})")
            moved = rep["change"]
            print(f"{'ok  ' if not why else 'FAIL'} {name:32s} {rep['how']:24s} {len(f):7,} -> {len(f1):7,} tris  vol {check['volume']:9.0f}  "
                  f"added {moved['added_max']:.2f} lost visible {moved['lost_visible']:.2f} mm ({moved['lost_visible_share'] * 100:.1f} %)  {time.time() - began:.1f}s")
            for note in rep["steps"]:
                print("        -", note)
            if len(rep["tried"]) > 1:
                for step in rep["tried"][:-1]:
                    print("        . not good enough:", step["how"], step["problems"])
            for text in why:
                print("        !!", text)
            if why:
                failed.append(name)
        except Exception:
            failed.append(name)
            print("FAIL", name)
            traceback.print_exc()

    if part:
        print("FAILED:" if failed else "ALL PASSED", failed or "")
        return bool(failed)
    # a flat sheet cannot be made printable without inventing a thickness: must say so, not pretend
    sheet = np.float32([[0, 0, 0], [30, 0, 0], [30, 30, 0], [0, 30, 0]]), np.int32([[0, 1, 2], [0, 2, 3]])
    _, _, rep = E.auto(*sheet)
    print("ok  " if not rep["verify"]["ok"] else "FAIL", "flat sheet is reported, not faked:", rep["verify"]["problems"])
    if rep["verify"]["ok"]:
        failed.append("flat sheet")
    _, _, rep = E.auto(*sheet, {"auto": {"thicken_sheets": True, "sheet_thickness": 1.2}})
    print("ok  " if rep["verify"]["ok"] else "FAIL", f"flat sheet with 1.2 mm thickness: volume {rep['verify']['volume']:.0f} (about 1080)")
    if not rep["verify"]["ok"]:
        failed.append("thickened sheet")

    # manual control: only fill the holes that were asked for
    v, f = holes()
    found = E.inspect(v, f)["holes"]
    left_open = found[0]["centre"]
    v1, f1, rep = E.manual(v, f, {"skip_holes": [left_open]})
    remaining = E.inspect(v1, f1)["holes"]
    good = len(remaining) == 1 and np.linalg.norm(np.array(remaining[0]["centre"]) - left_open) < 0.5
    print("ok  " if good else "FAIL", f"manual: kept 1 chosen hole of {len(found)} open;", rep["steps"])
    if not good:
        failed.append("choose holes")
    print("\nFAILED:" if failed else "\nALL PASSED", failed or "")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
