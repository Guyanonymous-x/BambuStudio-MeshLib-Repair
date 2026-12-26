"""Start main.py exactly the way the changed Bambu Studio does and check the answer."""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repair"))
sys.path.insert(0, HERE)
import numpy as np

import engine
import files
import test_engine as models

MAIN = os.path.abspath(os.environ.get("REPAIR_MAIN", os.path.join(HERE, "..", "repair", "main.py")))
PYTHONW = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")


def bambu(folder, mesh, stop_after=None):
    paths = {key: os.path.join(folder, name) for key, name in
             (("in", "in.mgm"), ("out", "out.mgm"), ("status", "status.txt"), ("stop", "stop"))}
    for path in paths.values():
        if os.path.exists(path):
            os.remove(path)
    engine.write_mesh(paths["in"], *mesh)
    began = time.time()
    proc = subprocess.Popen([PYTHONW, "-I", MAIN, "--auto", "--in", paths["in"], "--out", paths["out"],
                             "--status", paths["status"], "--stop", paths["stop"]])
    seen = []
    while proc.poll() is None:
        if os.path.exists(paths["status"]):
            try:
                line = open(paths["status"], encoding="utf-8").read()
                if line and (not seen or seen[-1] != line):
                    seen.append(line)
            except OSError:
                pass
        if stop_after is not None and time.time() - began > stop_after:
            open(paths["stop"], "w").close()
        assert time.time() - began < 100, "took too long"
        time.sleep(0.03)
    last = open(paths["status"], encoding="utf-8").read() if os.path.exists(paths["status"]) else ""
    out = engine.read_mesh(paths["out"]) if os.path.exists(paths["out"]) else None
    return proc.returncode, last, out, seen


def main():
    bad = []

    def check(name, good, detail=""):
        print("ok  " if good else "FAIL", name, detail)
        if not good:
            bad.append(name)

    with tempfile.TemporaryDirectory(dir=os.environ.get("REPAIR_TMP")) as top:
        folder = os.path.join(top, "Prüf Ordner with spaces")  # user folders look like this
        os.makedirs(folder)
        code, last, out, seen = bambu(folder, models.everything())
        check("broken model comes back repaired", code == 0 and out is not None and engine.verify(*out)["ok"], repr(last))
        check("progress is reported", len(seen) > 2 and all("\t" in line for line in seen), f"{len(seen)} updates")
        sheet = np.float32([[0, 0, 0], [30, 0, 0], [30, 30, 0], [0, 30, 0]]), np.int32([[0, 1, 2], [0, 2, 3]])
        code, last, out, _ = bambu(folder, sheet)
        check("unrepairable model is refused with a reason", code == 1 and out is None and "thickness" in last, repr(last[:160]))
        code, last, out, _ = bambu(folder, models.twisted(), stop_after=3)
        check("cancel stops it and returns nothing", code == 2 and out is None)

        # files used without Bambu Studio: nothing may change on the way through
        v, f = models.sphere()
        for ext in files.SAVES:
            path = os.path.join(folder, "ball" + ext)
            files.save(path, v, f)
            v1, f1 = files.load(path)
            rep = engine.verify(v1, f1)
            check(f"{ext} survives saving and loading", rep["ok"] and len(f1) == len(f) and abs(rep["volume"] - models.BALL) < 0.01 * models.BALL)
        damaged = os.path.join(folder, "damaged.mgm")
        engine.write_mesh(damaged, v, f)
        with open(damaged, "r+b") as fh:
            fh.truncate(5000)
        try:
            files.load(damaged)
            check("damaged file is refused", False)
        except ValueError:
            check("damaged file is refused", True)
    print("\nFAILED: " + ", ".join(bad) if bad else "\nALL PASSED")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
