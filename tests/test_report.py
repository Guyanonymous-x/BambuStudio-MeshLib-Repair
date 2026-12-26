"""The scan report: every fault listed, and repairing one entry leaves the others alone."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repair"))
sys.path.insert(0, HERE)
import numpy as np

import engine
import test_engine as models


def two_crossings():
    """A ball with two separate crumpled spots."""
    verts, faces = models.sphere(res=96)
    verts = verts.copy()
    rng = np.random.default_rng(3)
    for axis in ([1, 0, 0], [0, 1, 0]):
        near = np.linalg.norm(verts - 20 * np.float32(axis), axis=1) < 3.0
        verts[near] += rng.normal(0, 0.9, (near.sum(), 3)).astype(np.float32)
    return verts, faces


def rounded(holes):
    return [round(hole["perimeter"], 2) for hole in holes]


def pairs_at_y(areas):
    return sorted(area["pairs"] for area in areas if area["centre"][1] > 12)


def far_points(verts):
    return {tuple(point) for point in verts[verts[:, 0] < 10].tolist()}


def main():
    bad = []

    def check(name, good, detail=""):
        print("ok  " if good else "FAIL", name, detail)
        if not good:
            bad.append(name)

    verts, faces = models.holes()
    found = engine.inspect(verts, faces)
    verts1, faces1, rep = engine.repair_chosen(verts, faces, {"holes": [found["holes"][1]]})
    left = engine.inspect(verts1, faces1)
    check("one hole closed, two left", rounded(left["holes"]) == rounded([found["holes"][0], found["holes"][2]]), rep["steps"])
    _, _, rep = engine.repair_chosen(verts, faces, {"holes": "all"})
    check("all holes closed", rep["verify"]["ok"], rep["steps"])

    verts, faces = two_crossings()
    found = engine.inspect(verts, faces)
    chosen = [area for area in found["areas"] if area["centre"][0] > 12]
    check("crossings are listed by place", chosen and pairs_at_y(found["areas"]), f"{len(found['areas'])} places")
    verts1, faces1, rep = engine.repair_chosen(verts, faces, {"crossings": chosen})
    left = engine.inspect(verts1, faces1)
    gone = not [area for area in left["areas"] if area["centre"][0] > 12]
    check("only the chosen crossing place is repaired",
          gone and pairs_at_y(left["areas"]) == pairs_at_y(found["areas"]) and not left["holes"], rep["steps"])
    check("nothing else moved", far_points(verts1) == far_points(engine._to_np(engine._to_mr(verts, faces))[0]))
    _, _, rep = engine.repair_chosen(verts, faces, {"crossings": "all"})
    check("all crossings repaired", rep["verify"]["ok"], rep["steps"])

    verts, faces = models.join(models.sphere(), models.flip(models.cube(10, (60, 0, 0))), models.cube(5, (90, 0, 0)))
    found = engine.inspect(verts, faces)
    wrong = [part for part in found["parts"] if part["inside_out"]]
    check("the inside-out piece is found", len(wrong) == 1 and len(found["parts"]) == 3)
    verts1, faces1, rep = engine.repair_chosen(verts, faces, {"inside_out": wrong})
    check("it is turned", rep["verify"]["ok"], rep["steps"])
    small = min(found["parts"], key=lambda part: part["size"])
    verts2, faces2, rep = engine.repair_chosen(verts1, faces1, {"pieces": [small]})
    check("one chosen piece is deleted", len(engine.inspect(verts2, faces2)["parts"]) == 2 and len(faces2) == len(faces1) - 12, rep["steps"])

    hollow, walls = models.hollow_ball()
    middle = hollow[walls].mean(axis=1)
    keep = np.linalg.norm(middle - np.float32([20, 0, 0]), axis=1) > 2.5  # opens the outer wall only
    found = engine.inspect(hollow, walls[keep])
    check("the inner wall of an open hollow model is not called inside-out",
          len(found["holes"]) == 1 and len(found["parts"]) == 2 and not [part for part in found["parts"] if part["inside_out"]])
    _, _, rep = engine.repair_chosen(hollow, walls[keep], {"holes": "all"})
    check("closing its hole keeps it hollow", rep["verify"]["ok"] and rep["verify"]["volume"] < 0.6 * models.BALL, rep["steps"])

    found = engine.inspect(*models.cubes_sharing_edge())
    check("shared edge is listed", len(found["shared_edges"]) == 1)
    _, _, rep = engine.repair_chosen(*models.cubes_sharing_edge(), {"shared_edges": "all"})
    check("shared edge is repaired", rep["verify"]["ok"], rep["steps"])
    found = engine.inspect(*models.duplicates_and_bad())
    check("broken triangles are counted", found["tidy"]["broken"] == 80, found["tidy"])
    _, _, rep = engine.repair_chosen(*models.duplicates_and_bad(), {"tidy": "all"})
    check("broken triangles are removed", rep["verify"]["ok"], rep["steps"])
    print("\nFAILED: " + ", ".join(bad) if bad else "\nALL PASSED")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
