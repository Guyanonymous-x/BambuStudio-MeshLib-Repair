"""MeshGuy opened from Bambu Studio: the object arrives by itself, the scan report starts at once, every
MeshGuy tool can be used on it, and one button puts the result back into Bambu Studio."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ["QT_API"] = "pyside6"
import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

import engine
import files
from meshguy import tools3, ui, ui_improve
from report import ReportPage, StepsPage


def settings_folder():
    """Inside the add-on; a protected install folder falls back to the system's temp folder."""
    folder = os.path.join(os.path.dirname(files.HERE), "settings")
    try:
        os.makedirs(folder, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            return folder
    except OSError:
        folder = os.path.join(tempfile.gettempdir(), "meshlib_repair", "settings")
        os.makedirs(folder, exist_ok=True)
        return folder


class Window(ui.MainWindow):
    def __init__(self, args, status):
        folder = settings_folder()
        ui.SETTINGS_FILE = os.path.join(folder, "MeshGuy.ini")
        ui_improve.AUTOSAVE = os.path.join(folder, "autosave.mgp")
        self.from_bambu = bool(args.source)
        super().__init__(files=[args.model] if args.model else [])
        self.args, self.tell = args, status
        self.result = 2  # cancelled unless accepted
        self.repair_file = args.settings or os.path.join(folder, "repair.json")
        settings = files.load_settings(self.repair_file)
        self.report = ReportPage(self, settings)
        self.steps = StepsPage(settings, self.report.run_steps)
        self._own_tabs()
        self.setWindowTitle("MeshGuy" + (" - object from Bambu Studio" if self.from_bambu else ""))
        if self.from_bambu:
            self._bambu_bar()
            self.show_bed = False  # an object from Bambu Studio is centred on its own middle
            self._draw_bed()
            QtCore.QTimer.singleShot(0, self._receive)

    def _own_tabs(self):
        """Report, repair steps and MeshGuy's tools as three tabs on the right, each with the full height."""
        tools = self.findChild(QtWidgets.QDockWidget, "tools")
        self.docks = {}
        for name, title, page in (("report", "Scan Report", self.report), ("steps", "Repair Steps", self.steps)):
            dock = QtWidgets.QDockWidget(title, self)
            dock.setObjectName(name)
            dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            scroll.setMinimumWidth(400)
            dock.setWidget(scroll)
            self.addDockWidget(Qt.RightDockWidgetArea, dock)
            self.tabifyDockWidget(tools, dock)
            self.docks[name] = dock
        self.docks["tools"] = tools
        tools.setWindowTitle("All Tools")
        self.setTabPosition(Qt.RightDockWidgetArea, QtWidgets.QTabWidget.North)
        self.show_tab("report")
        self.docks["report"].visibilityChanged.connect(lambda on: self._follow() if on else self.report.clear_marks())

    def show_tab(self, name):
        self.docks[name].show()
        self.docks[name].raise_()

    def report_open(self):
        return self.docks["report"].isVisible() and not self.report.visibleRegion().isEmpty()

    def _bambu_bar(self):
        bar = self.addToolBar("Bambu Studio")
        bar.setObjectName("bambu")
        bar.setMovable(False)
        text = QtWidgets.QLabel("  Work on the object, then hand it back. Closing this window changes nothing in Bambu Studio.")
        text.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        bar.addWidget(text)
        self.btn_done = QtWidgets.QPushButton("  Use in Bambu Studio  ")
        self.btn_done.setMinimumHeight(32)
        self.btn_done.setStyleSheet("QPushButton { background:#2e9e3a; color:white; font-weight:600; border-radius:4px; }"
                                    "QPushButton:disabled { background:#555; color:#aaa; }")
        self.btn_done.setToolTip("Everything that is visible goes back as this one object")
        self.btn_done.clicked.connect(self.hand_back)
        bar.addWidget(self.btn_done)

    def offer_recovery(self):
        if not self.from_bambu:  # the object that is being opened comes first
            super().offer_recovery()

    # ---------------------------------------------------------------- object in, object out
    def _receive(self):
        try:
            verts, faces = files.load(self.args.source)
            obj = self.add_obj("Object from Bambu Studio", engine._to_mr(verts, faces))
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "MeshGuy", f"The object could not be read:\n\n{exc}")
            self.close()
            return
        self.tell(1, "MeshGuy is open")
        self.refresh_all(select={obj.uid}, fit=True)

    def hand_back(self):
        if self.worker is not None:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Something is still running. Wait for it, or press Stop.")
            return
        shown = [engine._to_np(obj.mesh) for obj in self.meshes() if obj.visible]
        shown = [(verts, faces) for verts, faces in shown if len(faces)]
        if not shown:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "There is no visible object to hand back.")
            return
        offsets = np.cumsum([0] + [len(verts) for verts, _ in shown[:-1]])
        verts = np.vstack([part[0] for part in shown])
        faces = np.vstack([part[1] + off for part, off in zip(shown, offsets)]).astype(np.int32)

        def done(rep):
            if not rep["ok"]:
                answer = QtWidgets.QMessageBox.question(
                    self, "MeshGuy", "The object still has problems:\n\n" + "\n".join(rep["problems"]) + "\n\nUse it in Bambu Studio anyway?")
                if answer != QtWidgets.QMessageBox.Yes:
                    return
            try:
                files.save(self.args.out, verts, faces)
            except Exception as exc:
                QtWidgets.QMessageBox.critical(self, "MeshGuy", f"The object could not be handed back:\n\n{exc}")
                return
            self.result = 0
            self.close()

        self.run_job("Final check", lambda _log: engine.verify(verts, faces), done)

    def replace_mesh(self, uid, mesh):
        """New geometry for one object, as one undo step."""
        self.push_undo()
        for obj in self.objs:
            if obj.uid == uid:
                obj.colors = tools3.carry_colors(obj.mesh, obj.colors, mesh)
                obj.mesh, obj.scalars, obj.overlay, obj.face_sel = mesh, None, "", None
        self.refresh_all()

    # ---------------------------------------------------------------- keep the report in step with every tool
    def repair_settings(self):
        settings = engine.default_settings()
        self.steps.read(settings)
        self.report.read_auto(settings)
        self.report.skipped(settings)
        return settings

    def _follow(self):
        report = getattr(self, "report", None)
        if report is not None:
            report.scan_soon()

    def refresh_all(self, select=None, fit=False):
        super().refresh_all(select, fit)
        self._follow()

    def _selection_changed(self):
        super()._selection_changed()
        self._follow()

    def _next_job(self):
        super()._next_job()
        if self.worker is None:
            self._follow()

    def closeEvent(self, event):
        self.report.stop_flag.set()
        for thread in list(getattr(self, "_threads", ())):
            thread.wait(5000)
        try:
            files.save_settings(self.repair_settings(), self.repair_file)
        except OSError:
            pass
        super().closeEvent(event)


def run(args, status):
    QtWidgets.QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("MeshGuy")
    ui.style(app)
    win = Window(args, status)
    if args.stop:  # Bambu Studio's own Cancel button
        timer = QtCore.QTimer(win)
        timer.timeout.connect(lambda: os.path.exists(args.stop) and win.close())
        timer.start(300)
    win.show()
    win.raise_()
    win.activateWindow()
    app.exec()
    return win.result if win.from_bambu else 0
