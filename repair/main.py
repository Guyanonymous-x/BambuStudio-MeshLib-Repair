"""Entry point. Bambu Studio starts this program for every repair:

  main.py --auto   --in a.mgm --out b.mgm --status s.txt --stop flag
  main.py --window --in a.mgm --out b.mgm --status s.txt --stop flag

It can also be used on its own:
  main.py                      open the repair window
  main.py --window model.stl   open the window with a model
  main.py --auto model.stl --out fixed.3mf [--settings my.json] [--report report.json]

Exit codes: 0 repaired, 1 could not be repaired (reason in the status file), 2 cancelled.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

REPAIRED, FAILED, CANCELLED = 0, 1, 2


class Status:
    """Progress for the caller: the file always holds one complete '<percent>\\t<message>' line."""

    def __init__(self, path):
        self.path = path

    def __call__(self, percent, text):
        if self.path:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(f"{int(percent)}\t{str(text)[:1500]}")
            try:
                os.replace(tmp, self.path)
            except OSError:
                pass  # the reader has it open right now; the next update will get through
        elif sys.stdout:
            print(f"{int(percent):3d}%  {text}", flush=True)


def final_status(status, percent, text):
    """The last message matters (it is shown to the user), so make sure it arrives."""
    import time
    for _ in range(20):
        status(percent, text)
        if not status.path:
            return
        try:
            with open(status.path, encoding="utf-8") as fh:
                if fh.read() == f"{int(percent)}\t{str(text)[:1500]}":
                    return
        except OSError:
            pass
        time.sleep(0.05)


def summary(report):
    check = report["verify"]
    if check["ok"]:
        return "Repaired and checked: no errors found"
    return "Not fully repaired: " + "; ".join(check["problems"])


def ask_keep(text):
    """Automatic repair worked but the shape changed: let the user decide."""
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841 (must stay alive)
    box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "MeshLib repair",
                                "The model is now free of errors, but its shape changed:\n\n" + text +
                                "\n\nKeep the repaired model?")
    box.setStandardButtons(QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
    box.setWindowFlag(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.WindowStaysOnTopHint)
    return box.exec() == QtWidgets.QMessageBox.Yes


def main(argv=None):
    ap = argparse.ArgumentParser(description="Repair 3D models with MeshLib")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--auto", action="store_true", help="repair and verify without questions")
    mode.add_argument("--window", action="store_true", help="open the repair window")
    ap.add_argument("model", nargs="?", help="model file (when used on its own)")
    ap.add_argument("--in", dest="source")
    ap.add_argument("--out")
    ap.add_argument("--status")
    ap.add_argument("--stop")
    ap.add_argument("--settings", help="JSON file with repair settings")
    ap.add_argument("--report", help="write a JSON report")
    args = ap.parse_args(argv)
    status = Status(args.status)
    try:
        if not args.auto:
            os.environ.setdefault("PYVISTA_USERDATA_PATH", os.path.join(os.path.dirname(HERE), "settings", "pyvista"))
            import window
            return window.run(args, status)
        import engine
        import files
        source = args.source or args.model
        if not source or not args.out:
            ap.error("--auto needs a model and --out")
        status(1, "Reading the model")
        v, f = files.load(source)
        settings = files.load_settings(args.settings)
        v, f, report = engine.auto(v, f, settings, status, lambda: bool(args.stop and os.path.exists(args.stop)))
        if args.report:
            with open(args.report, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=1, default=str)
        if not report["verify"]["ok"]:
            final_status(status, 100, summary(report) + ". The model was not changed. Try 'Scan object for errors...' for full control.")
            return FAILED
        warning = report["verify"].get("warning")
        if warning and args.status and not ask_keep(warning):
            return CANCELLED
        files.save(args.out, v, f)
        final_status(status, 100, summary(report) + (f" (note: {warning})" if warning else ""))
        return REPAIRED
    except SystemExit:
        raise
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            return CANCELLED
        final_status(status, 100, f"MeshLib repair failed: {exc}")
        return FAILED


def leave(code):
    """End at once with this exact code. The graphics libraries can crash while Windows unloads them,
    and the caller would mistake that for a failed repair."""
    for stream in (sys.stdout, sys.stderr):
        if stream:
            stream.flush()
    import ctypes
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.TerminateProcess.argtypes = (ctypes.c_void_p, ctypes.c_uint)
    kernel.TerminateProcess(kernel.GetCurrentProcess(), int(code))


if __name__ == "__main__":
    try:
        result = main()
    except SystemExit as exc:
        result = exc.code if isinstance(exc.code, int) else FAILED
    leave(result)
