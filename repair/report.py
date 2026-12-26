"""Two pages for MeshGuy's tool panel: the scan report (every fault, repair one / one type / all)
and the repair steps with all their settings. Geometry work is done by engine.py."""
from __future__ import annotations

import threading

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

import engine
import files

RED, YELLOW, ORANGE, GREEN = "#ff5a5a", "#ffff40", "#ffb03b", "#4cc26a"
KIND, ITEM = Qt.UserRole + 1, Qt.UserRole


def small(text):
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color: palette(mid); font-size: 11px;")
    return label


class StepsPage(QtWidgets.QWidget):
    """One box per repair step, generated from engine.STEPS."""

    def __init__(self, settings, run):
        super().__init__()
        self.controls = {}
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(small("The ticked steps run once each, from top to bottom, on the scanned object."))
        go = QtWidgets.QPushButton("Run the ticked steps")
        go.setMinimumHeight(32)
        go.clicked.connect(run)
        reset = QtWidgets.QPushButton("Defaults")
        reset.clicked.connect(lambda: self.apply(engine.default_settings()))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(go, 1)
        row.addWidget(reset)
        lay.addLayout(row)
        for key, label, _, text, params in engine.STEPS:
            box = QtWidgets.QGroupBox(label)
            box.setCheckable(True)
            box.setToolTip(text)
            form = QtWidgets.QFormLayout(box)
            if text:
                form.addRow(small(text))
            self.controls[key] = {"on": box}
            for name, title, kind, default, low, high, unit, tip in params:
                if isinstance(kind, list):
                    widget = QtWidgets.QComboBox()
                    widget.addItems(kind)
                elif kind == "bool":
                    widget = QtWidgets.QCheckBox()
                elif kind == "count":
                    widget = QtWidgets.QSpinBox()
                    widget.setRange(int(low), int(high))
                else:
                    widget = QtWidgets.QDoubleSpinBox()
                    widget.setDecimals(3 if kind == "mm" else 1)
                    widget.setRange(low, high)
                    widget.setStepType(QtWidgets.QAbstractSpinBox.AdaptiveDecimalStepType)
                if unit and hasattr(widget, "setSuffix"):
                    widget.setSuffix(f" {unit}")
                widget.setToolTip(tip)
                form.addRow(title, widget)
                self.controls[key][name] = widget
            lay.addWidget(box)
        lay.addStretch(1)
        self.apply(settings)

    def apply(self, settings):
        for key, widgets in self.controls.items():
            for name, widget in widgets.items():
                val = settings[key][name]
                if isinstance(widget, QtWidgets.QComboBox):
                    widget.setCurrentText(str(val))
                elif isinstance(widget, (QtWidgets.QCheckBox, QtWidgets.QGroupBox)):
                    widget.setChecked(bool(val))
                else:
                    widget.setValue(val)

    def read(self, settings):
        for key, widgets in self.controls.items():
            for name, widget in widgets.items():
                if isinstance(widget, QtWidgets.QComboBox):
                    settings[key][name] = widget.currentText()
                elif isinstance(widget, (QtWidgets.QCheckBox, QtWidgets.QGroupBox)):
                    settings[key][name] = widget.isChecked()
                else:
                    settings[key][name] = widget.value()


class ReportPage(QtWidgets.QWidget):
    progressed = QtCore.Signal(int, str)

    def __init__(self, win, settings):
        super().__init__()
        self.win = win                  # MeshGuy's main window
        self.uid = None                 # the scanned object ...
        self.mesh = None                # ... and the exact mesh the report belongs to
        self.found = None
        self.marks, self.focus = [], []
        self.stop_flag = threading.Event()
        self.pending = False
        self._build(settings["auto"])
        self.progressed.connect(self._progress)

    # ---------------------------------------------------------------- layout
    def _build(self, auto):
        lay = QtWidgets.QVBoxLayout(self)
        self.btn_auto = QtWidgets.QPushButton("Auto repair until error free")
        self.btn_auto.setMinimumHeight(38)
        self.btn_auto.setStyleSheet("QPushButton { background:#2f6fd0; color:white; font-weight:600; border-radius:4px; }"
                                    "QPushButton:disabled { background:#555; color:#aaa; }")
        self.btn_auto.clicked.connect(self.run_auto)
        lay.addWidget(self.btn_auto)
        box = QtWidgets.QGroupBox("Automatic repair may")
        form = QtWidgets.QFormLayout(box)
        self.auto_rebuild = QtWidgets.QCheckBox("rebuild the surface if local repairs are not enough")
        self.auto_rebuild.setChecked(bool(auto["allow_rebuild"]))
        form.addRow(self.auto_rebuild)
        self.auto_crumb = QtWidgets.QDoubleSpinBox()
        self.auto_crumb.setRange(0, 1000)
        self.auto_crumb.setValue(float(auto["crumb_size"]))
        self.auto_crumb.setSuffix(" mm")
        form.addRow("delete loose crumbs under", self.auto_crumb)
        self.auto_sheet = QtWidgets.QCheckBox("give flat sheets a thickness of")
        self.auto_sheet.setChecked(bool(auto["thicken_sheets"]))
        self.auto_thick = QtWidgets.QDoubleSpinBox()
        self.auto_thick.setRange(0.1, 50)
        self.auto_thick.setValue(float(auto["sheet_thickness"]))
        self.auto_thick.setSuffix(" mm")
        form.addRow(self.auto_sheet, self.auto_thick)
        lay.addWidget(box)
        self.verdict = QtWidgets.QLabel("Open or select an object to scan it.")
        self.verdict.setWordWrap(True)
        self.verdict.setTextFormat(Qt.RichText)
        lay.addWidget(self.verdict)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setMinimumHeight(300)
        self.tree.setHeaderLabels(["Scan report", "Size"])
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.currentItemChanged.connect(self._highlight)
        self.tree.itemChanged.connect(lambda *_: self.tick())
        lay.addWidget(self.tree, 1)
        self.btn_chosen = QtWidgets.QPushButton("Repair the ticked entries")
        self.btn_chosen.setMinimumHeight(32)
        self.btn_chosen.clicked.connect(lambda: self.run_chosen(self.ticked()))
        lay.addWidget(self.btn_chosen)
        row = QtWidgets.QHBoxLayout()
        self.btn_scan = QtWidgets.QPushButton("Scan again")
        self.btn_scan.clicked.connect(lambda: self.scan(force=True))
        self.btn_report = QtWidgets.QPushButton("Save report…")
        self.btn_report.clicked.connect(self.ask_save)
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_flag.set)
        for button in (self.btn_scan, self.btn_report, self.btn_stop):
            row.addWidget(button)
        lay.addLayout(row)
        self.bar = QtWidgets.QProgressBar()
        self.bar.hide()
        lay.addWidget(self.bar)
        lay.addWidget(small("Click an entry to see it on the model. Tick whole error types or single places, or right-click one "
                            "to repair just that. A ticked piece is deleted. The tools under 'All Tools' work on the same object, "
                            "and this report follows along."))
        self.tick()

    def tick(self):
        idle = not self.bar.isVisibleTo(self)
        have = idle and self.found is not None
        for button in (self.btn_auto, self.btn_report):
            button.setEnabled(have)
        self.btn_scan.setEnabled(idle)
        self.btn_chosen.setEnabled(have and bool(self.ticked()))

    def read_auto(self, settings):
        settings["auto"].update(allow_rebuild=self.auto_rebuild.isChecked(), crumb_size=self.auto_crumb.value(),
                                thicken_sheets=self.auto_sheet.isChecked(), sheet_thickness=self.auto_thick.value())

    # ---------------------------------------------------------------- jobs (through MeshGuy's own queue)
    def _progress(self, percent, text):
        self.bar.setValue(percent)
        self.win.status.showMessage(text)

    def _job(self, title, work, done):
        self.stop_flag.clear()
        self.bar.setValue(0)
        self.bar.show()
        self.btn_stop.setEnabled(True)
        self.tick()

        def guarded(_log):
            try:
                return "ok", work(lambda pct, text: self.progressed.emit(int(pct), str(text)), self.stop_flag.is_set)
            except engine.Cancelled:
                return "stopped", None
            except Exception as exc:
                return "failed", str(exc) or type(exc).__name__

        def ended(result):
            how, value = result
            self.bar.hide()
            self.btn_stop.setEnabled(False)
            self.win.status.clearMessage()
            if how == "ok":
                done(value)
            elif how == "stopped":
                self.win.log(f"{title}: stopped, nothing was changed")
            else:
                self.win.log(f"{title}: {value}")
                QtWidgets.QMessageBox.warning(self.win, "MeshGuy", f"{title} did not work:\n\n{value}")
            self.tick()

        self.win.run_job(title, guarded, ended)

    def target(self):
        chosen = self.win.selected() or [obj for obj in self.win.meshes() if obj.uid == self.uid] or self.win.meshes()
        return chosen[0] if chosen else None

    def scan_soon(self):
        """Something changed: scan again if this page is open and the object is not the one already scanned."""
        if not self.pending:
            self.pending = True
            QtCore.QTimer.singleShot(0, self._scan_if_needed)

    def _scan_if_needed(self):
        self.pending = False
        if self.win.report_open() and self.win.worker is None:
            self.scan()

    def scan(self, force=False):
        obj = self.target()
        if obj is None:
            self.uid = self.mesh = self.found = None
            self.clear_marks()
            self.tree.clear()
            self.verdict.setText("Open or select an object to scan it.")
            self.tick()
            return
        if not force and obj.uid == self.uid and obj.mesh is self.mesh:
            if not self.marks:
                self.draw_marks()
            return
        uid, mesh, settings = obj.uid, obj.mesh, self.win.repair_settings()
        verts, faces = engine._to_np(mesh)

        def done(found):
            self.show_found(uid, mesh, found)

        self._job("Scan", lambda progress, stopped: engine.inspect(verts, faces, settings), done)

    def _repair(self, title, work):
        """work(verts, faces, settings, progress, stopped) -> (verts, faces, notes, warning, change)"""
        obj = self.target()
        if obj is None:
            return
        uid, settings = obj.uid, self.win.repair_settings()
        verts, faces = engine._to_np(obj.mesh)

        def job(progress, stopped):
            verts1, faces1, notes, warning, moved = work(verts, faces, settings, progress, stopped)
            if not len(faces1):
                raise ValueError("these settings would remove the whole model, so nothing was changed")
            return verts1, faces1, notes, warning, moved, engine.inspect(verts1, faces1, settings)

        def done(value):
            verts1, faces1, notes, warning, moved, found = value
            mesh = engine._to_mr(verts1, faces1)
            self.win.replace_mesh(uid, mesh)
            for text in notes or ["nothing needed changing"]:
                self.win.log("   " + text)
            if moved:
                self.win.log(f"   new surface up to {moved['added_max']:.3f} mm from the old one; "
                             f"{moved['lost_visible_share'] * 100:.1f} % of the visible surface lost")
            self.show_found(uid, mesh, found)
            if warning:
                self.win.log("   ATTENTION: " + warning)
                QtWidgets.QMessageBox.warning(self.win, "MeshGuy", warning)

        self._job(title, job, done)

    def run_auto(self):
        def work(verts, faces, settings, progress, stopped):
            verts1, faces1, rep = engine.auto(verts, faces, settings, progress, stopped)
            return verts1, faces1, rep["steps"], rep["verify"].get("warning"), rep.get("change")

        self._repair("Automatic repair", work)

    def run_steps(self):
        def work(verts, faces, settings, progress, stopped):
            verts1, faces1, rep = engine.manual(verts, faces, settings, progress, stopped)
            return verts1, faces1, rep["steps"], None, engine.change(verts, faces, verts1, faces1) if len(faces1) else None

        self._repair("Repair steps", work)

    def run_chosen(self, chosen):
        if not chosen:
            return

        def work(verts, faces, settings, progress, stopped):
            verts1, faces1, rep = engine.repair_chosen(verts, faces, chosen, settings, progress, stopped)
            return verts1, faces1, rep["steps"], None, engine.change(verts, faces, verts1, faces1)

        self._repair("Chosen repairs", work)

    # ---------------------------------------------------------------- the report
    def show_found(self, uid, mesh, found):
        self.uid, self.mesh, self.found = uid, mesh, found
        rep = found["verify"]
        count = f"{mesh.topology.numValidFaces():,} triangles"
        if rep["ok"]:
            self.verdict.setText(f"<b style='color:{GREEN}'>Error free</b> - closed, no crossings, all edges correct.<br>"
                                 f"{count}, volume {rep['volume'] / 1000:,.2f} cm³")
        else:
            self.verdict.setText(f"<b style='color:{RED}'>Needs repair</b><br>" + "<br>".join(rep["problems"]) + f"<br>{count}")
        self.tree.blockSignals(True)
        self.tree.clear()
        tidy = found["tidy"]
        wrong = [part for part in found["parts"] if part["inside_out"]]
        self._group("holes", "Holes", len(found["holes"]), found["holes"],
                    lambda num, hole: (f"Hole {num}", f"{hole['perimeter']:.2f} mm around"))
        self._group("crossings", "Places where the surface crosses itself", len(found["areas"]), found["areas"],
                    lambda num, area: (f"Crossing {num} ({len(area['faces']):,} triangles)", f"{area['size']:.2f} mm"))
        self._group("inside_out", "Inside-out pieces", len(wrong), wrong, self._piece)
        self._group("shared_edges", "Edges shared by more than two triangles", len(found["shared_edges"]))
        self._group("tidy", "Broken, duplicate, split or wrongly facing triangles", sum(tidy.values()))
        self._group("needles", "Needle and zero-area triangles", found["needles"])
        self._group("pieces", "Separate pieces (not an error)", len(found["parts"]), found["parts"], self._piece, error=False)
        self.tree.blockSignals(False)
        self.draw_marks()
        self.tick()

    @staticmethod
    def _piece(num, part):
        name = "Inner wall" if part["inside_others"] % 2 else "Piece"
        extra = ("" if part["closed"] else ", open") + (", inside-out" if part["inside_out"] else "")
        return f"{name} {num}{extra} ({part['triangles']:,} triangles)", f"{part['size']:.2f} mm"

    def _group(self, kind, title, count, items=(), describe=None, error=True):
        top = QtWidgets.QTreeWidgetItem([f"{title}: {count:,}", ""])
        top.setData(0, KIND, kind)
        top.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        if error:
            top.setForeground(0, QtGui.QColor(ORANGE if count else GREEN))
        self.tree.addTopLevelItem(top)
        if not count:
            return
        top.setFlags(top.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
        state = Qt.Checked if error else Qt.Unchecked
        rows = []
        for num, item in enumerate(items, 1):
            row = QtWidgets.QTreeWidgetItem(list(describe(num, item)))
            row.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            row.setCheckState(0, state)
            row.setData(0, ITEM, (kind, item))
            rows.append(row)
        top.addChildren(rows)
        if not rows:
            top.setCheckState(0, state)
        top.setExpanded(error and 0 < len(rows) <= 50)

    def groups(self):
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

    def ticked(self):
        """{kind: "all" or the ticked entries}, as the engine wants it."""
        chosen = {}
        for top in self.groups():
            kind = top.data(0, KIND)
            rows = [top.child(i) for i in range(top.childCount())]
            if not rows:
                if top.flags() & Qt.ItemIsUserCheckable and top.checkState(0) == Qt.Checked:
                    chosen[kind] = "all"
                continue
            picked = [row.data(0, ITEM)[1] for row in rows if row.checkState(0) == Qt.Checked]
            if picked:
                chosen[kind] = "all" if len(picked) == len(rows) and kind != "pieces" else picked
        return chosen

    def skipped(self, settings):
        """Unticked holes stay open and pieces marked 'keep' stay, also when whole steps are run."""
        for top in self.groups():
            for i in range(top.childCount()):
                kind, item = top.child(i).data(0, ITEM)
                if kind == "holes" and top.child(i).checkState(0) != Qt.Checked:
                    settings["skip_holes"].append(item["centre"])
                if kind == "pieces" and item.get("keep"):
                    settings["skip_parts"].append(item["centre"])

    def _menu(self, pos):
        row = self.tree.itemAt(pos)
        if row is None or self.win.worker is not None:
            return
        menu = QtWidgets.QMenu(self)
        for text, act in self.actions_for(row):
            menu.addAction(text, act)
        if not menu.isEmpty():
            menu.exec(self.tree.viewport().mapToGlobal(pos))

    def actions_for(self, row):
        top = row.parent() or row
        kind = top.data(0, KIND)
        if not top.flags() & Qt.ItemIsUserCheckable:
            return []
        acts = []
        if row is not top:
            rows = [one for one in self.tree.selectedItems() if one.parent() is top]
            rows = rows if row in rows else [row]
            items = [one.data(0, ITEM)[1] for one in rows]
            many = f"these {len(items)}" if len(items) > 1 else "only this one"
            if kind == "pieces":
                keep = not items[0].get("keep")

                def mark():
                    for one, item in zip(rows, items):
                        item["keep"] = keep
                        font = one.font(0)
                        font.setBold(keep)
                        one.setFont(0, font)
                acts.append((f"Delete {many}", lambda: self.run_chosen({kind: items})))
                acts.append(("Always keep (never treat as a crumb)" if keep else "Treat like any other piece", mark))
            else:
                acts.append((f"Repair {many}", lambda: self.run_chosen({kind: items})))
        if kind != "pieces":
            acts.append(("Repair all of this type", lambda: self.run_chosen({kind: "all"})))
        return acts

    def text(self):
        rep = self.found["verify"]
        lines = ["MeshLib scan report", f"{self.mesh.topology.numValidFaces():,} triangles", "",
                 "Result: error free" if rep["ok"] else "Result: needs repair - " + "; ".join(rep["problems"]), ""]
        for top in self.groups():
            lines.append(top.text(0))
            for i in range(top.childCount()):
                row = top.child(i)
                where = ", ".join(f"{val:.2f}" for val in row.data(0, ITEM)[1]["centre"])
                lines.append(f"    {row.text(0)}, {row.text(1)}, at {where}")
        lines += ["", "Log:", self.win.log_box.toPlainText()]
        return "\n".join(lines) + "\n"

    def ask_save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save scan report", "scan report.txt", "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as sink:
                sink.write(self.text())

    # ---------------------------------------------------------------- marks in the 3D view
    def _add(self, group, data, color, width=4):
        group.append(self.win.plotter.add_mesh(data, color=color, line_width=width, pickable=False, lighting=False,
                                               reset_camera=False, render=False))

    def _clear(self, group):
        for actor in group:
            self.win.plotter.remove_actor(actor, render=False)
        group.clear()

    def clear_marks(self):
        self._clear(self.marks)
        self._clear(self.focus)
        self.win.plotter.render()

    @staticmethod
    def _lines(loops):
        points = np.vstack(loops)
        cells, start = [], 0
        for loop in loops:
            num = len(loop)
            cells.append(np.concatenate([[num + 1], np.arange(start, start + num), [start]]))
            start += num
        return pv.PolyData(points, lines=np.concatenate(cells))

    @staticmethod
    def _corners(tris):
        cells = np.hstack([np.full((len(tris), 1), 3), np.arange(len(tris) * 3).reshape(-1, 3)])
        return pv.PolyData(tris.reshape(-1, 3), cells.ravel())

    def draw_marks(self):
        self._clear(self.marks)
        self._clear(self.focus)
        obj = next((one for one in self.win.objs if one.uid == self.uid), None)
        if self.found and obj is not None and obj.visible:
            if self.found["holes"]:
                self._add(self.marks, self._lines([hole["points"] for hole in self.found["holes"]]), RED)
            if len(self.found["shared_edges"]):
                self._add(self.marks, self._lines(list(self.found["shared_edges"])), RED)
            if len(self.found["crossing_faces"]):
                self._add(self.marks, self._corners(self.found["crossing_faces"]), RED)
        self.win.plotter.render()

    def _highlight(self, row, _previous):
        self._clear(self.focus)
        data = row.data(0, ITEM) if row is not None else None
        if data:
            kind, item = data
            if kind == "holes":
                self._add(self.focus, self._lines([item["points"]]), YELLOW, 8)
            elif kind == "crossings":
                start = 0
                for area in self.found["areas"]:
                    if area is item:
                        break
                    start += len(area["faces"])
                self._add(self.focus, self._corners(self.found["crossing_faces"][start:start + len(item["faces"])]), YELLOW)
            if kind != "holes":
                half = max(item["size"], 1e-3) / np.sqrt(3) * 0.55
                mid = item["centre"]
                self._add(self.focus, pv.Box([val for num in mid for val in (num - half, num + half)]).extract_all_edges(), YELLOW, 3)
            self.look_at(item["centre"])
        self.win.plotter.render()

    def look_at(self, point):
        """Turn the camera so that this place faces the user, at the same distance as before."""
        box = self.mesh.computeBoundingBox()
        low, high = (np.array([end.x, end.y, end.z]) for end in (box.min, box.max))
        centre = (low + high) / 2
        out = np.asarray(point, float) - centre
        length = np.linalg.norm(out)
        if length < 1e-6 * np.linalg.norm(high - low):
            return
        out /= length
        camera = self.win.plotter.camera
        distance = camera.distance
        camera.up = (0, 1, 0) if abs(out[2]) > 0.95 else (0, 0, 1)
        camera.position = tuple(centre + out * distance)
        camera.focal_point = tuple(centre)
        self.win.plotter.renderer.ResetCameraClippingRange()
