"""Check STL files that Bambu Studio exported after repairing the test models.

python check_exported.py <folder with exported files> <folder with the broken originals>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repair"))
sys.path.insert(0, HERE)
import engine
from make_models import read_stl


def main():
    after, before = sys.argv[1:3]
    exported = sorted(name for name in os.listdir(after) if name.lower().endswith(".stl"))
    bad = 0
    for name in sorted(item for item in os.listdir(before) if item.endswith(".stl")):
        found = [item for item in exported if item.startswith(name[:-4])]
        if not found:
            print("FAIL", name, "was not exported")
            bad += 1
            continue
        _, faces0, info = engine.auto(*engine._weld_exact(*read_stl(os.path.join(before, name))))
        verts1, faces1 = engine._weld_exact(*read_stl(os.path.join(after, found[0])))
        rep = engine.verify(verts1, faces1)
        # Bambu may have moved or turned the object, so compare with the same repair done outside Bambu
        same = abs(rep["volume"] / info["verify"]["volume"] - 1) < 1e-3 and abs(len(faces1) - len(faces0)) <= 0.02 * len(faces0)
        good = rep["ok"] and rep["volume"] > 0 and same
        bad += not good
        print("ok  " if good else "FAIL", f"{name[:-4]}: {len(faces1):,} triangles, volume {rep['volume']:,.0f}", "" if good else rep)
    print("FAILED" if bad else "ALL PASSED")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
