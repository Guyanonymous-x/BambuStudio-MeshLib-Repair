"""MeshGuy window: print-prep improvements, Bambu hand-off, projects, batch, search, fast display."""
from __future__ import annotations

import os
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import fileio, healer, ops, tools2, tools3, tools5

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUTOSAVE = os.path.join(ROOT, "settings", "autosave.mgp")


def _dspin(val, lo, hi, step=0.1, dec=2, suffix=" mm"):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(val)
    w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


class ImproveMixin:
    # ================================================================ setup
    def add_improve_pages(self):
        self.toolbox.insertItem(1, self._page_printprep(), "Print Prep (Make Printable, Orient, Split)")
        self._build_search()
        self.dirty = False
        self.project_path = None
        self.proxy_cache = {}
        self.autosave_timer = QtCore.QTimer(self)
        self.autosave_timer.timeout.connect(self.autosave)
        self.autosave_timer.start(5 * 60 * 1000)
        QtCore.QTimer.singleShot(800, self.offer_recovery)

    def add_improve_menus(self, fm, vm):
        first = fm.actions()[0] if fm.actions() else None
        acts = []
        for text, fn, sc in [("Open project…", self.open_project, "Ctrl+Shift+O"),
                             ("Save project", self.save_project, "Ctrl+Alt+S"),
                             ("Save project as…", lambda: self.save_project(as_new=True), None)]:
            a = QtGui.QAction(text, self)
            if sc:
                a.setShortcut(sc)
            a.triggered.connect(fn)
            acts.append(a)
        self.recent_menu = QtWidgets.QMenu("Recent files", self)
        fm.insertActions(first, acts)
        fm.insertMenu(first, self.recent_menu)
        fm.insertSeparator(first)
        self._rebuild_recent()
        fm.addSeparator()
        self._act(fm, "Send to Bambu Studio", self.send_to_bambu, "Ctrl+B")
        self._act(fm, "Save painted 3MF for Bambu (colours → filaments)…", self.save_painted)
        self._act(fm, "Set Bambu Studio location…", self.locate_bambu)
        self._act(fm, "Batch processing…", self.batch_dialog)
        self._act(fm, "Open G-code as 3D objects…", self.gcode_to_objects)
        vm.addSeparator()
        self.fast_act = QtGui.QAction("Fast display for big models (over 1 million triangles)", self, checkable=True)
        self.fast_act.setChecked(self.settings.value("fast_display", "true") == "true")
        self.fast_act.toggled.connect(self._fast_toggled)
        vm.addAction(self.fast_act)

    # ================================================================ 10. fast display
    def _fast_toggled(self, on):
        self.settings.setValue("fast_display", "true" if on else "false")
        self.proxy_cache.clear()
        self.refresh_all()

    def display_polydata(self, o):
        from .ui import to_polydata
        n = o.mesh.topology.numValidFaces()
        plain = o.face_sel is None and o.scalars is None and o.colors is None and not o.overlay
        busy = (getattr(self, "brush", None) is not None and self.brush.active) or getattr(self, "handle_mode", None) \
            or getattr(self, "cage", None)
        if getattr(self, "fast_act", None) is None or not self.fast_act.isChecked() or n <= 1_000_000 or not plain or busy:
            return to_polydata(o.mesh)
        hit = self.proxy_cache.get(o.uid)
        if hit is not None and hit[0] is o.mesh:
            return hit[1].copy()
        light = ops.decimate(o.mesh, 100 * 400_000 / n, ops.diag(o.mesh) * 0.0003)
        pd = to_polydata(light)
        self.proxy_cache[o.uid] = (o.mesh, pd)
        self.status.showMessage(f"{o.name}: showing a light copy ({light.topology.numValidFaces():,} of {n:,} triangles); "
                                "all tools use the full model")
        return pd.copy()

    # ================================================================ 9. search box
    def _build_search(self):
        dock = self.toolbox.parent()
        while dock is not None and not isinstance(dock, QtWidgets.QDockWidget):
            dock = dock.parent()
        if dock is None:
            return
        inner = dock.widget()
        wrap = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 0, 0)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search tools…  (Ctrl+F)")
        self.search.setClearButtonEnabled(True)
        lay.addWidget(self.search)
        lay.addWidget(inner)
        dock.setWidget(wrap)
        self.search_index = {}
        for i in range(self.toolbox.count()):
            page = self.toolbox.widget(i)
            title = self.toolbox.itemText(i).replace("&&", "&")
            self.search_index[title] = ("page", i, None)
            for b in page.findChildren(QtWidgets.QPushButton):
                t = b.text().strip()
                if t and len(t) > 2:
                    self.search_index.setdefault(f"{t}   —   {title}", ("button", i, b))
        for menu in self.menuBar().findChildren(QtWidgets.QMenu):
            for a in menu.actions():
                t = a.text().replace("&", "").strip()
                if t and not a.isSeparator() and a.menu() is None:
                    self.search_index.setdefault(f"{t}   —   {menu.title().replace('&', '')} menu", ("action", -1, a))
        comp = QtWidgets.QCompleter(sorted(self.search_index), self)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        comp.setFilterMode(Qt.MatchContains)
        comp.setMaxVisibleItems(15)
        self.search.setCompleter(comp)
        comp.activated.connect(self._search_go)
        self.search.returnPressed.connect(lambda: self._search_go(self.search.text()))
        sc = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+F"), self)
        sc.activated.connect(lambda: (self.search.setFocus(), self.search.selectAll()))

    def _search_go(self, text):
        hit = self.search_index.get(text)
        if hit is None:
            matches = [k for k in self.search_index if text.lower() in k.lower()]
            if not matches:
                return
            hit = self.search_index[matches[0]]
        kind, page, obj = hit
        if kind == "action":
            obj.trigger()
            return
        self.toolbox.setCurrentIndex(page)
        if kind == "button":
            area = obj.parent()
            while area is not None and not isinstance(area, QtWidgets.QScrollArea):
                area = area.parent()
            if area is not None:
                area.ensureWidgetVisible(obj)
            obj.setFocus()
            old = obj.styleSheet()
            obj.setStyleSheet("QPushButton { background: #ffd75e; color: black; }")
            QtCore.QTimer.singleShot(1500, lambda: obj.setStyleSheet(old))
            self.status.showMessage("Found it – press Space or click to run")

    # ================================================================ print prep page (1, 4, 5, 6)
    def _page_printprep(self):
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        b = QtWidgets.QPushButton("Make printable…  (one click: repair, check, scale, orient, place, save)")
        b.setMinimumHeight(36)
        b.setStyleSheet("QPushButton { background:#2f6fd0; color:white; border-radius:4px; }")
        b.clicked.connect(self.make_printable_dialog)
        f.addRow(b)
        f.addRow(QtWidgets.QLabel("<b>Auto-orient</b>"))
        self.or_angle = _dspin(45, 10, 80, 5, 0, " °")
        f.addRow("Overhang angle", self.or_angle)
        bb = QtWidgets.QPushButton("Auto-orient for fewest supports")
        bb.clicked.connect(lambda: self.run_each("Auto-orient", lambda m, log: tools5.auto_orient(m, self.or_angle.value(), log),
                                                 pass_log=True))
        f.addRow(bb)
        bb = QtWidgets.QPushButton("Show areas that need support")
        bb.clicked.connect(self.show_supports)
        f.addRow(bb)
        f.addRow(QtWidgets.QLabel("<b>Split for printing (with connectors)</b>"))
        self.sp_z = _dspin(256, 50, 2000, 10, 0)
        f.addRow("Printer height (bed width/depth from View → Bed size)", self.sp_z)
        self.sp_conn = QtWidgets.QComboBox()
        self.sp_conn.addItems(["Pegs (built in)", "Holes + loose pins", "None (flat glue faces)"])
        f.addRow("Connectors", self.sp_conn)
        self.sp_d = _dspin(6, 2, 50, 1)
        f.addRow("Peg / pin diameter", self.sp_d)
        self.sp_len = _dspin(12, 3, 100, 1)
        f.addRow("Peg / pin length", self.sp_len)
        self.sp_cl = _dspin(0.2, 0, 2, 0.05)
        f.addRow("Clearance (fit)", self.sp_cl)
        bb = QtWidgets.QPushButton("Split into pieces that fit the printer")
        bb.clicked.connect(self.do_split)
        f.addRow(bb)
        f.addRow(QtWidgets.QLabel("<b>Drain / vent holes (when hollowing)</b>"))
        self.dr_wall = _dspin(2.0, 0.2, 50, 0.2)
        f.addRow("Wall thickness", self.dr_wall)
        self.dr_n = QtWidgets.QSpinBox()
        self.dr_n.setRange(0, 8)
        self.dr_n.setValue(2)
        f.addRow("Drain holes (bottom)", self.dr_n)
        self.dr_d = _dspin(3.0, 0.5, 30, 0.5)
        f.addRow("Hole diameter", self.dr_d)
        self.dr_vent = QtWidgets.QCheckBox("Vent hole at the top")
        self.dr_vent.setChecked(True)
        f.addRow(self.dr_vent)
        bb = QtWidgets.QPushButton("Hollow with drain / vent holes")
        bb.clicked.connect(self.hollow_drain)
        f.addRow(bb)
        f.addRow(QtWidgets.QLabel("<b>Bambu Studio</b>"))
        bb = QtWidgets.QPushButton("Send to Bambu Studio (Ctrl+B)")
        bb.clicked.connect(self.send_to_bambu)
        f.addRow(bb)
        bb = QtWidgets.QPushButton("Save painted 3MF (colours → filaments)…")
        bb.clicked.connect(self.save_painted)
        f.addRow(bb)
        return w

    def show_supports(self):
        sel = self.need_selection()
        if not sel:
            return
        self.push_undo()
        for o in sel:
            o.mesh = ops.packed(o.mesh)
            mk = tools5.overhang_mask(o.mesh, self.or_angle.value())
            o.face_sel, o.scalars = mk, None
            _, _, _, _, area = __import__("meshguy.tools4", fromlist=["x"]).face_data(o.mesh)
            self.log(f"{o.name}: {int(mk.sum()):,} triangles ({area[mk].sum():,.0f} mm²) overhang more than "
                     f"{self.or_angle.value():.0f}° and need support (orange)")
        self.refresh_all()

    def do_split(self):
        sel = self.need_selection()
        if not sel:
            return
        bed = (self.bed_size, self.bed_size, self.sp_z.value())
        conn = ["pegs", "pins", "none"][self.sp_conn.currentIndex()]
        args = (bed, conn, self.sp_d.value(), self.sp_len.value(), self.sp_cl.value())
        jobs = [(o.uid, o.name, o.color, ops.copy(o.mesh)) for o in sel]

        def done(res):
            self.push_undo()
            for uid, name, color, (pieces, pins) in res:
                if len(pieces) < 2:
                    self.log(f"{name} already fits the printer")
                    continue
                self.objs = [x for x in self.objs if x.uid != uid]
                for i, p in enumerate(pieces):
                    self.add_obj(f"{name} piece {i + 1}", p, color if i == 0 else None)
                for i, p in enumerate(pins):
                    self.add_obj(f"{name} pin {i + 1}", p, "#c8c8c8")
                self.log(f"{name}: {len(pieces)} pieces" + (f" + {len(pins)} pins" if pins else ""))
            self.refresh_all()
            self.do_nest()

        self.run_job("Split for printing", lambda log: [(u, n, c, tools5.split_for_print(m, *args, log=log))
                                                        for u, n, c, m in jobs], done)

    def hollow_drain(self):
        wall, n, d, vent = self.dr_wall.value(), self.dr_n.value(), self.dr_d.value(), self.dr_vent.isChecked()

        def fn(m, log):
            h = tools2.set_wall_thickness(m, wall, self.quality(), log)
            if n or vent:
                h = tools5.add_drain_holes(h, m, wall, n, d, vent)
                log(f"{n} drain hole(s){' + vent' if vent else ''} of {d} mm")
            return h

        self.run_each("Hollow + drain holes", fn, pass_log=True)

    # ================================================================ 4. make printable wizard
    def make_printable_dialog(self):
        sel = self.need_selection()
        if not sel:
            return
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Make printable")
        f = QtWidgets.QFormLayout(dlg)
        rep = QtWidgets.QComboBox()
        rep.addItems(["Local repair (keeps detail)", "Auto repair (rebuild surface)", "No repair"])
        f.addRow("1. Repair", rep)
        scale_on = QtWidgets.QCheckBox("2. Scale so the height is")
        scale_h = _dspin(150, 1, 5000, 5)
        r2 = QtWidgets.QHBoxLayout()
        r2.addWidget(scale_on)
        r2.addWidget(scale_h)
        f.addRow(r2)
        fit = QtWidgets.QCheckBox("…or shrink to fit the printer if too big")
        fit.setChecked(True)
        f.addRow(fit)
        hol = QtWidgets.QCheckBox("3. Hollow with wall")
        hol_w = _dspin(2.0, 0.2, 50, 0.2)
        r3 = QtWidgets.QHBoxLayout()
        r3.addWidget(hol)
        r3.addWidget(hol_w)
        f.addRow(r3)
        drain = QtWidgets.QCheckBox("   with drain + vent holes")
        f.addRow(drain)
        orient = QtWidgets.QCheckBox("4. Auto-orient for fewest supports")
        orient.setChecked(True)
        f.addRow(orient)
        thin = QtWidgets.QCheckBox("5. Check walls thinner than")
        thin.setChecked(True)
        thin_w = _dspin(0.8, 0.1, 10, 0.1)
        r5 = QtWidgets.QHBoxLayout()
        r5.addWidget(thin)
        r5.addWidget(thin_w)
        f.addRow(r5)
        place = QtWidgets.QComboBox()
        place.addItems(["Nest on the bed", "Centre on the bed", "Leave where it is"])
        f.addRow("6. Place", place)
        save = QtWidgets.QCheckBox("7. Save 3MF")
        bambu = QtWidgets.QCheckBox("8. Open in Bambu Studio")
        f.addRow(save)
        f.addRow(bambu)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if not dlg.exec():
            return
        opts = dict(rep=rep.currentIndex(), scale=scale_h.value() if scale_on.isChecked() else None, fit=fit.isChecked(),
                    hollow=hol_w.value() if hol.isChecked() else None, drain=drain.isChecked(), orient=orient.isChecked(),
                    thin=thin_w.value() if thin.isChecked() else None, place=place.currentIndex(),
                    save=save.isChecked(), bambu=bambu.isChecked())
        save_path = None
        if opts["save"]:
            save_path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save printable 3MF",
                                                                 os.path.join(self.last_dir, sel[0].name + " printable.3mf"), "3MF (*.3mf)")
        self.make_printable(sel, opts, save_path)

    def make_printable(self, sel, opts, save_path=None):
        bed = self.bed_size
        bed_h = self.sp_z.value() if hasattr(self, "sp_z") else 256.0
        q = self.quality()
        jobs = [(o.uid, o.name, ops.copy(o.mesh)) for o in sel]

        def job(log):
            out = []
            for uid, name, m in jobs:
                s = healer.defaults(m)
                if opts["rep"] == 0:
                    m = healer.repair(m, {"parts", "holes", "selfint", "flipped", "degenerate"}, s, log=lambda *_: None)
                    r = healer.inspect(m, s, ("holes", "selfint"))
                    if r["holes"] != (0, 0) or r["selfint"]:
                        log(f"{name}: local repair left problems, rebuilding the surface")
                        m = healer.auto(m, s, log=lambda *_: None)
                    log(f"{name}: repaired")
                elif opts["rep"] == 1:
                    m = healer.auto(m, s, log=lambda *_: None)
                    log(f"{name}: surface rebuilt")
                if opts["scale"]:
                    h = m.computeBoundingBox().size().z
                    k = opts["scale"] / h if h else 1
                    m = ops.scale(m, k, k, k, about="min")
                    log(f"{name}: scaled ×{k:.3f}")
                if opts["hollow"]:
                    shell = tools2.set_wall_thickness(m, opts["hollow"], q, log=lambda *_: None)
                    if opts["drain"]:
                        shell = tools5.add_drain_holes(shell, m, opts["hollow"], 2, 3.0, True)
                    m = shell
                    log(f"{name}: hollowed ({opts['hollow']} mm wall)")
                if opts["orient"]:
                    m = tools5.auto_orient(m, log=lambda t: log(f"{name}: {t}"))
                if opts["fit"]:
                    sz = m.computeBoundingBox().size()
                    k = min(1.0, (bed - 4) / max(sz.x, 1e-9), (bed - 4) / max(sz.y, 1e-9), (bed_h - 2) / max(sz.z, 1e-9))
                    if k < 1:
                        m = ops.scale(m, k, k, k, about="min")
                        log(f"{name}: shrunk to {k * 100:.1f} % to fit the printer")
                if opts["thin"]:
                    t = ops.thickness_map(m)
                    thin = int(np.count_nonzero(np.nan_to_num(t, nan=1e9) < opts["thin"]))
                    log(f"{name}: {'no' if thin == 0 else thin} spot(s) thinner than {opts['thin']} mm")
                m = ops.drop_to_floor(m)
                out.append((uid, m))
            return out

        def done(res):
            self.push_undo()
            for uid, m in res:
                o = self._obj(uid)
                if o:
                    o.colors = tools3.carry_colors(o.mesh, o.colors, m)
                    o.mesh, o.face_sel, o.scalars = m, None, None
            self.refresh_all()
            if opts["place"] == 0:
                self.do_nest()
            elif opts["place"] == 1:
                for uid, _ in res:
                    o = self._obj(uid)
                    o.mesh = ops.drop_to_floor(ops.center_xy(o.mesh, 0, 0))
                self.refresh_all()

            def after():
                if self.worker is not None or getattr(self, "job_queue", []):
                    QtCore.QTimer.singleShot(200, after)
                    return
                if save_path:
                    objs = [self._obj(u) for u, _ in res]
                    fileio.save(save_path, [(o.name, o.mesh) for o in objs if o])
                    self.log(f"Saved {save_path}")
                if opts["bambu"]:
                    self.send_to_bambu(objs=[self._obj(u) for u, _ in res])
                self.log("Make printable: finished")

            QtCore.QTimer.singleShot(0, after)

        self.run_job("Make printable", job, done)

    # ================================================================ 2 & 3. Bambu Studio
    def locate_bambu(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Find bambu-studio.exe", "C:\\Program Files", "Bambu Studio (bambu-studio.exe);;Programs (*.exe)")
        if p:
            self.settings.setValue("bambu_exe", p)
            self.log(f"Bambu Studio: {p}")
        return p

    def send_to_bambu(self, objs=None):
        objs = [o for o in (objs or self.selected() or self.meshes()) if o is not None and o.mesh is not None]
        if not objs:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Nothing to send.")
            return
        exe = tools5.find_bambu(self.settings.value("bambu_exe", ""))
        if exe is None:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Bambu Studio was not found. Please point to bambu-studio.exe once.")
            exe = self.locate_bambu()
            if not exe:
                return
        out_dir = os.path.join(ROOT, "settings", "to_bambu")
        os.makedirs(out_dir, exist_ok=True)
        name = objs[0].name if len(objs) == 1 else "MeshGuy plate"
        safe = "".join(c if c not in '<>:"/\\|?*' else "_" for c in name)
        path = os.path.join(out_dir, f"{safe} {time.strftime('%H%M%S')}.3mf")
        if any(o.colors is not None for o in objs):
            pal = tools5.save_bambu_painted(path, [(o.name, ops.packed(o.mesh), o.colors) for o in objs])
            self.log("Painted for Bambu: " + ", ".join(f"filament {n} = {c}" for n, c, _ in pal))
        else:
            fileio.save(path, [(o.name, o.mesh) for o in objs])
        tools5.send_to_bambu(exe, path)
        self.log(f"Sent {len(objs)} object(s) to Bambu Studio ({os.path.basename(path)})")

    def save_painted(self):
        objs = [o for o in (self.selected() or self.meshes()) if o.colors is not None]
        if not objs:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Colour the objects first (Colours page).")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save painted 3MF", os.path.join(self.last_dir, objs[0].name + " painted.3mf"),
                                                        "3MF (*.3mf)")
        if path:
            pal = tools5.save_bambu_painted(path, [(o.name, ops.packed(o.mesh), o.colors) for o in objs])
            self.log(f"Saved {path}: " + ", ".join(f"filament {n} = {c} ({k:,} triangles)" for n, c, k in pal))

    # ================================================================ 7. projects, recent files, autosave
    def _rebuild_recent(self):
        self.recent_menu.clear()
        rec = [p for p in (self.settings.value("recent", []) or []) if isinstance(p, str)]
        if not rec:
            a = self.recent_menu.addAction("(none yet)")
            a.setEnabled(False)
        for p in rec[:12]:
            a = self.recent_menu.addAction(p)
            a.triggered.connect(lambda _=False, p=p: self.open_recent(p))

    def add_recent(self, path):
        rec = [p for p in (self.settings.value("recent", []) or []) if isinstance(p, str) and p != path]
        rec.insert(0, path)
        self.settings.setValue("recent", rec[:12])
        self._rebuild_recent()

    def open_recent(self, p):
        if not os.path.exists(p):
            self.log(f"Not found: {p}")
            return
        if p.lower().endswith(".mgp"):
            self.open_project(p)
        else:
            self.open_files([p])

    def save_project(self, as_new=False):
        path = self.project_path
        if as_new or not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save project", os.path.join(self.last_dir, "MeshGuy project.mgp"),
                                                            "MeshGuy project (*.mgp)")
            if not path:
                return
        objs = [o.clone_state() for o in self.objs]

        def done(_):
            self.project_path = path
            self.dirty = False
            self.add_recent(path)
            self.setWindowTitle(f"MeshGuy – {os.path.basename(path)}")
            self.log(f"Project saved: {path}")

        self.run_job("Save project", lambda log: tools5.save_project(path, objs), done)

    def open_project(self, path=None):
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open project", self.last_dir, "MeshGuy project (*.mgp)")
            if not path:
                return

        def done(items):
            self.push_undo()
            self.objs = []
            for d in items:
                o = self.add_obj(d["name"], d.get("mesh"), d["color"])
                o.visible = d["visible"]
                o.colors = d.get("colors")
                o.face_sel = d.get("face_sel")
                o.cloud, o.lines, o.vol = d.get("cloud"), d.get("lines"), d.get("vol")
            if path != AUTOSAVE:
                self.project_path = path
                self.add_recent(path)
                self.setWindowTitle(f"MeshGuy – {os.path.basename(path)}")
            self.dirty = False
            self.refresh_all(fit=True)
            self.log(f"Opened project {os.path.basename(path)}: {len(items)} object(s)")

        self.run_job("Open project", lambda log: tools5.load_project(path), done)

    def autosave(self):
        if not self.dirty or not self.objs or self.worker is not None:
            return
        objs = [o.clone_state() for o in self.objs]
        try:
            os.makedirs(os.path.dirname(AUTOSAVE), exist_ok=True)
            tools5.save_project(AUTOSAVE, objs)
            self.settings.setValue("autosave_pending", "true")
            self.status.showMessage(time.strftime("Autosaved %H:%M"))
        except Exception as e:
            self.log(f"Autosave failed: {e}")

    def offer_recovery(self):
        if self.settings.value("autosave_pending", "false") == "true" and os.path.exists(AUTOSAVE) and not self.objs:
            r = QtWidgets.QMessageBox.question(self, "MeshGuy",
                                               "MeshGuy did not close normally last time.\nRestore the autosaved work?")
            if r == QtWidgets.QMessageBox.Yes:
                self.open_project(AUTOSAVE)
        self.settings.setValue("autosave_pending", "false")

    def clean_exit(self):
        self.settings.setValue("autosave_pending", "false")

    # ================================================================ 8. batch processing
    def batch_dialog(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Batch processing")
        f = QtWidgets.QFormLayout(dlg)
        src = QtWidgets.QLineEdit(self.last_dir)
        b1 = QtWidgets.QPushButton("…")
        b1.clicked.connect(lambda: src.setText(QtWidgets.QFileDialog.getExistingDirectory(dlg, "Input folder", src.text()) or src.text()))
        r = QtWidgets.QHBoxLayout()
        r.addWidget(src)
        r.addWidget(b1)
        f.addRow("Input folder", r)
        dst = QtWidgets.QLineEdit(os.path.join(self.last_dir, "MeshGuy batch"))
        b2 = QtWidgets.QPushButton("…")
        b2.clicked.connect(lambda: dst.setText(QtWidgets.QFileDialog.getExistingDirectory(dlg, "Output folder", dst.text()) or dst.text()))
        r = QtWidgets.QHBoxLayout()
        r.addWidget(dst)
        r.addWidget(b2)
        f.addRow("Output folder", r)
        heal = QtWidgets.QComboBox()
        heal.addItems(["Local repair", "Auto repair (rebuild)", "No repair"])
        f.addRow("Repair", heal)
        hcb = QtWidgets.QCheckBox("Scale to height")
        hsp = _dspin(100, 1, 5000, 5)
        r = QtWidgets.QHBoxLayout()
        r.addWidget(hcb)
        r.addWidget(hsp)
        f.addRow(r)
        scb = QtWidgets.QCheckBox("Simplify to")
        ssp = _dspin(50, 1, 99, 5, 0, " %")
        r = QtWidgets.QHBoxLayout()
        r.addWidget(scb)
        r.addWidget(ssp)
        f.addRow(r)
        wcb = QtWidgets.QCheckBox("Single wall, thickness")
        wsp = _dspin(2, 0.2, 50, 0.2)
        r = QtWidgets.QHBoxLayout()
        r.addWidget(wcb)
        r.addWidget(wsp)
        f.addRow(r)
        ocb = QtWidgets.QCheckBox("Auto-orient")
        ocb.setChecked(True)
        f.addRow(ocb)
        fmt = QtWidgets.QComboBox()
        fmt.addItems([".3mf", ".stl", ".obj", ".ply"])
        f.addRow("Save as", fmt)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if not dlg.exec():
            return
        folder = src.text()
        files = [os.path.join(folder, x) for x in sorted(os.listdir(folder))
                 if os.path.splitext(x)[1].lower() in fileio.ALL_LOAD] if os.path.isdir(folder) else []
        if not files:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "No 3D files found in that folder.")
            return
        steps = {"heal": [None if False else "local", "auto", None][heal.currentIndex()],
                 "height": hsp.value() if hcb.isChecked() else None,
                 "simplify": ssp.value() if scb.isChecked() else None,
                 "hollow": wsp.value() if wcb.isChecked() else None, "orient": ocb.isChecked()}
        out, ext = dst.text(), fmt.currentText()
        self.run_job("Batch", lambda log: tools5.batch_process(files, out, steps, ext, log),
                     lambda r: self.log(f"Batch finished: {r[0]} done" + (f", failed: {', '.join(r[1])}" if r[1] else "")))
