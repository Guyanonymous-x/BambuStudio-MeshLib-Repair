"""Drive the real window (MeshGuy as opened by Bambu Studio): scan, repair single entries, use other
MeshGuy tools, undo, hand back."""
import os
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repair"))
sys.path.insert(0, HERE)
import numpy as np
from PySide6 import QtCore, QtWidgets

import engine
import files
import test_engine as models
import window

SHOTS = os.environ.get("REPAIR_SHOTS")


def main():
    bad, boxes = [], []

    def check(name, good, detail=""):
        print("ok  " if good else "FAIL", name, detail)
        if not good:
            bad.append(name)

    # message boxes would wait for a person: record them and answer Yes
    for kind in ("warning", "critical", "question", "information"):
        setattr(QtWidgets.QMessageBox, kind, staticmethod(lambda *a, kind=kind, **k: boxes.append((kind, a[2])) or QtWidgets.QMessageBox.Yes))
    app = QtWidgets.QApplication([])
    window.ui.style(app)
    with tempfile.TemporaryDirectory(dir=os.environ.get("REPAIR_TMP")) as tmp:
        paths = {name: os.path.join(tmp, name) for name in ("in.mgm", "out.mgm", "status.txt", "stop", "settings.json")}
        engine.write_mesh(paths["in.mgm"], *models.holes())
        args = types.SimpleNamespace(source=paths["in.mgm"], model=None, out=paths["out.mgm"], stop=paths["stop"],
                                     settings=paths["settings.json"], status=paths["status.txt"])
        win = window.Window(args, lambda *a: None)
        win.show()

        def settle():
            began = time.time()
            while time.time() - began < 0.4 or win.worker is not None:
                app.processEvents()
                assert time.time() - began < 60, "window hangs"
                time.sleep(0.01)

        def shot(name):
            if SHOTS:
                settle()
                win.screen().grabWindow(win.winId()).save(os.path.join(SHOTS, name))

        settle()
        page = win.report
        check("object arrives and is scanned by itself", page.found and len(page.found["holes"]) == 3 and "Needs repair" in page.verdict.text())
        names = [win.toolbox.itemText(place).replace("&&", "&") for place in range(win.toolbox.count())]
        check("every MeshGuy tool page is there", len(names) >= 25 and "Mesh Healer" in names, f"{len(names)} pages")
        check("every engine option has a control", all(set(par[0] for par in step[4]) <= set(win.steps.controls[step[0]]) for step in engine.STEPS))
        holes = page.tree.topLevelItem(0)
        page.tree.setCurrentItem(holes.child(0))
        shot("window_before.png")
        holes.child(0).setCheckState(0, QtCore.Qt.Unchecked)
        page.run_steps()
        settle()
        check("unticked hole stays open, others filled", len(page.found["holes"]) == 1)
        win.undo()
        settle()
        check("undo brings the holes back", len(page.found["holes"]) == 3)
        text = page.text()
        check("the report names every hole and its place", "Holes: 3" in text and text.count("mm around, at ") == 3 and "needs repair" in text)
        acts = dict(page.actions_for(page.tree.topLevelItem(0).child(2)))
        check("right-click offers one and all", list(acts) == ["Repair only this one", "Repair all of this type"], list(acts))
        acts["Repair only this one"]()
        settle()
        check("right-click repairs only that hole", len(page.found["holes"]) == 2)
        for place in range(2):
            page.tree.topLevelItem(0).child(place).setCheckState(0, QtCore.Qt.Unchecked)
        check("nothing ticked, nothing to repair", not page.btn_chosen.isEnabled(), page.ticked())
        page.tree.topLevelItem(0).child(0).setCheckState(0, QtCore.Qt.Checked)
        page.btn_chosen.click()
        settle()
        check("ticked entry repaired from the report", len(page.found["holes"]) == 1 and not page.found["verify"]["ok"])
        for _ in range(2):
            win.undo()
            settle()
        check("both can be undone", len(page.found["holes"]) == 3)
        page.btn_auto.click()
        settle()
        check("automatic repair reaches error free", page.found["verify"]["ok"] and "Error free" in page.verdict.text())
        shot("window_after.png")
        before = page.found["verify"]["volume"]
        win.show_tab("tools")
        shot("window_tools.png")
        win.run_each("Scale", lambda mesh: window.ui.ops.scale(mesh, 2, 2, 2)) if hasattr(window.ui.ops, "scale") else None
        settle()
        win.show_tab("report")
        settle()
        if hasattr(window.ui.ops, "scale"):
            check("the report follows other MeshGuy tools", abs(page.found["verify"]["volume"] / before - 8) < 0.01)
        win.undo()
        settle()
        check("the report follows undo", abs(page.found["verify"]["volume"] / before - 1) < 0.01)
        win.steps.controls["holes"]["method"].setCurrentText("smooth")
        win.btn_done.click()
        settle()
        check("repaired model handed to Bambu Studio", win.result == 0 and engine.verify(*engine.read_mesh(paths["out.mgm"]))["ok"])
        check("settings are remembered", files.load_settings(paths["settings.json"])["holes"]["method"] == "smooth")
        check("no unexpected messages", not boxes, boxes)

        engine.write_mesh(paths["in.mgm"], *models.noise_crossings())
        win = window.Window(args, lambda *a: None)
        page = win.report
        win.show()
        settle()
        check("crossing triangles are shown", len(page.found["crossing_faces"]) > 10)
        page.tree.setCurrentItem(page.tree.topLevelItem(1).child(0))
        shot("window_crossings.png")
        win.close()
        check("closing the window means cancelled", win.result == 2)
    print("\nFAILED: " + ", ".join(bad) if bad else "\nALL PASSED")
    return bool(bad)


def real_start():
    """main.py --window as its own program: 'Use in Bambu Studio' must end with code 0, closing with 2."""
    import subprocess
    bad = False
    for press, wanted in (("done", 0), ("close", 2)):
        with tempfile.TemporaryDirectory(dir=os.environ.get("REPAIR_TMP")) as tmp:
            engine.write_mesh(os.path.join(tmp, "in.mgm"), *models.sphere())
            starter = os.path.join(tmp, "start.py")
            with open(starter, "w", encoding="utf-8") as fh:
                fh.write(f"""import sys
sys.path.insert(0, {os.path.dirname(os.path.abspath(window.__file__))!r})
import main, window
from PySide6 import QtCore
make = window.Window
def patched(*args):
    win = make(*args)
    timer = QtCore.QTimer(win)
    timer.timeout.connect(lambda: win.worker is None and win.report.found and (win.btn_done.click() if {press!r} == 'done' else win.close()))
    timer.start(500)
    return win
window.Window = patched
main.leave(main.main(['--window', '--in', {os.path.join(tmp, 'in.mgm')!r}, '--out', {os.path.join(tmp, 'out.mgm')!r},
                      '--settings', {os.path.join(tmp, 's.json')!r}]))
""")
            code = subprocess.run([sys.executable, "-I", starter], timeout=60, capture_output=True).returncode
            wrote = os.path.exists(os.path.join(tmp, "out.mgm"))
            good = code == wanted and wrote == (wanted == 0)
            print("ok  " if good else "FAIL", f"window as its own program, {press}: exit code {code}, wanted {wanted}")
            bad |= not good
    return bad


if __name__ == "__main__":
    import main as program
    code = real_start()
    code = main() or code
    program.leave(code)
