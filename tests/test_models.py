"""Automatic repair of every STL in a folder, started the way Bambu Studio does it.

python test_models.py <folder> [k/n]     k/n: only every n-th model, so parts can run side by side
"""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repair"))
sys.path.insert(0, HERE)
import engine
from make_models import read_stl

MAIN = os.path.join(HERE, "..", "repair", "main.py")


def main():
    folder = sys.argv[1]
    part, parts = (int(num) for num in sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1)
    bad = []
    names = sorted(name for name in os.listdir(folder) if name.endswith(".stl"))[part::parts]
    with tempfile.TemporaryDirectory(dir=os.environ.get("REPAIR_TMP")) as tmp:
        for name in names:
            verts, faces = engine._weld_exact(*read_stl(os.path.join(folder, name)))
            source, target, state = (os.path.join(tmp, item) for item in ("in.mgm", "out.mgm", "state.txt"))
            for path in (target, state):
                if os.path.exists(path):
                    os.remove(path)
            engine.write_mesh(source, verts, faces)
            began = time.time()
            code = subprocess.run([sys.executable, "-I", MAIN, "--auto", "--in", source, "--out", target, "--status", state,
                                   "--stop", os.path.join(tmp, "stop")], timeout=110).returncode
            took = time.time() - began
            good, text = code == 0, open(state, encoding="utf-8").read().split("\t")[-1]
            if good:
                verts1, faces1 = engine.read_mesh(target)
                rep, moved = engine.verify(verts1, faces1), engine.change(verts, faces, verts1, faces1)
                good = rep["ok"] and moved["lost_visible_share"] <= 0.01 and ("healthy" not in name or len(faces1) == len(faces)) \
                    and ("crumbs" not in name or len(faces1) == len(faces) - 12 * 12)
                grown = max((verts.min(0) - verts1.min(0)).max(), (verts1.max(0) - verts.max(0)).max())  # nothing may bulge out
                good = good and grown < 0.05
                text = f"{len(faces):,} -> {len(faces1):,} triangles, volume {rep['volume']:,.0f}, visible surface lost {moved['lost_visible_share'] * 100:.1f} %, grown {max(grown, 0):.2f} mm"
            print("ok  " if good else "FAIL", f"{name[:-4]}: {text}, {took:.1f} s", flush=True)
            if not good:
                bad.append(name)
    print("FAILED: " + ", ".join(bad) if bad else "ALL PASSED")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
