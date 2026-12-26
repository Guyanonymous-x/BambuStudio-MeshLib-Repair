"""MeshGuy window: the remaining MeshInspector ribbon features (mixed into MainWindow)."""
from __future__ import annotations

import os

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import ops, tools, tools2, tools3, tools4

SEL_RGB = np.array([255, 140, 26], np.uint8)


def _dspin(val, lo, hi, step=0.1, dec=2, suffix=" mm"):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(val)
    w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


def _combo(items):
    w = QtWidgets.QComboBox()
    w.addItems(items)
    return w


def _note(text):
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: palette(mid); font-size: 11px;")
    return lab


class ImageDialog(QtWidgets.QDialog):
    def __init__(self, parent, title, png, text=""):
        super().__init__(parent)
        self.setWindowTitle(title)
        lay = QtWidgets.QVBoxLayout(self)
        if text:
            t = QtWidgets.QLabel(text)
            t.setWordWrap(True)
            lay.addWidget(t)
        lab = QtWidgets.QLabel()
        lab.setPixmap(QtGui.QPixmap(png))
        lay.addWidget(lab)
        b = QtWidgets.QPushButton("Close")
        b.clicked.connect(self.accept)
        lay.addWidget(b)


class ExtraMixin:
    # ================================================================ setup
    def add_extra_pages(self):
        self.toolbox.addItem(self._page_cut_measure(), "Mesh Cut && Measure (surface path)")
        self.toolbox.addItem(self._page_edit_extra(), "Text on Mesh, Cage Deform, Voxelize")
        self.toolbox.addItem(self._page_select_extra(), "More Selection Tools")
        self.toolbox.addItem(self._page_align(), "Align && Register")
        self.toolbox.addItem(self._page_inspect_extra(), "Features, Dense Box, Slice Stack")
        self.toolbox.addItem(self._page_points_extra(), "Point Cloud Editing")
        self.toolbox.addItem(self._page_lines(), "Lines")
        self.toolbox.addItem(self._page_ct(), "CT && Voxels")
        self.toolbox.addItem(self._page_gcode(), "G-code Viewer && Swept Volume")
        self.toolbox.addItem(self._page_dmaps(), "Distance Maps")
        self.path_pts = []
        self.cage = None
        self.rot_timer = QtCore.QTimer(self)
        self.rot_timer.timeout.connect(lambda: (self.plotter.camera.Azimuth(1.0), self.plotter.render()))
        self.view_renderers = []
        self.ct_slice = [0.5, 0.5, 0.5]

    def add_extra_menus(self, vm):
        vm.addSeparator()
        for name, fn in [("Back view", lambda: self.plotter.view_xz(negative=True)),
                         ("Bottom view", lambda: self.plotter.view_xy(negative=True)),
                         ("Left view", lambda: self.plotter.view_yz(negative=True)),
                         ("Invert view (look from the other side)", self.invert_view)]:
            self._act(vm, name, lambda fn=fn: (fn(), self.plotter.render()))
        vm.addSeparator()
        for name, mode in [("Single viewport", "single"), ("Two viewports side by side", "vertical"),
                           ("Two viewports stacked", "horizontal"), ("Four viewports (quad)", "quad")]:
            self._act(vm, name, lambda m=mode: self.set_viewports(m))
        vm.addSeparator()
        self.rot_act = QtGui.QAction("Rotator (turn the view slowly)", self, checkable=True)
        self.rot_act.toggled.connect(lambda on: self.rot_timer.start(30) if on else self.rot_timer.stop())
        vm.addAction(self.rot_act)
        self._act(vm, "Screenshot…", self.screenshot)
        self.theme_act = QtGui.QAction("Light theme", self, checkable=True)
        self.theme_act.setChecked(self.settings.value("theme", "dark") == "light")
        self.theme_act.toggled.connect(self.set_theme)
        vm.addAction(self.theme_act)
        if self.theme_act.isChecked():
            QtCore.QTimer.singleShot(0, lambda: self.set_theme(True))

    # ---------------------------------------------------------------- object helpers
    def _sel_all(self):
        ids = {it.data(Qt.UserRole) for it in self.list.selectedItems()}
        return [o for o in self.objs if o.uid in ids]

    def selected_lines(self):
        return [o for o in self._sel_all() if o.lines is not None]

    def selected_vols(self):
        return [o for o in self._sel_all() if o.vol is not None]

    def add_lines_obj(self, name, lines, color="#ffd75e"):
        o = self.add_obj(name, None, color)
        o.lines = lines
        return o

    def add_vol_obj(self, name, vol):
        o = self.add_obj(name, None, "#c8c8c8")
        o.vol = vol
        o.vol_mode = "slices"
        return o

    def need(self, items, what):
        if not items:
            QtWidgets.QMessageBox.information(self, "MeshGuy", f"Select {what} in the list first.")
        return items

    def draw_extra(self, o):
        """Draw lines and volume objects. Returns the actor list (or None if not handled)."""
        if o.lines is not None:
            a = self.plotter.add_mesh(o.lines.to_pv(), color=o.color, line_width=3, name=f"obj{o.uid}")
            a._mg_uid = o.uid
            return [a]
        if o.vol is not None:
            g = o.vol.to_pv()
            mode = getattr(o, "vol_mode", "slices")
            if mode == "volume":
                small = g if g.n_points <= 256 ** 3 else g.extract_subset(
                    (0, g.dimensions[0] - 1, 0, g.dimensions[1] - 1, 0, g.dimensions[2] - 1),
                    (2, 2, 2))
                a = self.plotter.add_volume(small, scalars="values", cmap="bone", opacity="sigmoid",
                                            show_scalar_bar=False, name=f"obj{o.uid}")
                a._mg_uid = o.uid
                return [a]
            if mode == "iso" and getattr(o, "vol_iso_mesh", None) is not None:
                a = self.plotter.add_mesh(o.vol_iso_mesh, color=o.color, name=f"obj{o.uid}")
                a._mg_uid = o.uid
                return [a]
            b = g.bounds
            pos = [b[0] + (b[1] - b[0]) * self.ct_slice[0], b[2] + (b[3] - b[2]) * self.ct_slice[1],
                   b[4] + (b[5] - b[4]) * self.ct_slice[2]]
            sl = g.slice_orthogonal(x=pos[0], y=pos[1], z=pos[2])
            a = self.plotter.add_mesh(sl, scalars="values", cmap="gray", show_scalar_bar=False, name=f"obj{o.uid}")
            a._mg_uid = o.uid
            out = [a]
            out.append(self.plotter.add_mesh(g.outline(), color="#888888", pickable=False, name=f"vo{o.uid}"))
            return out
        if o.cloud is not None and getattr(o, "pt_sel", None) is not None and len(o.pt_sel) == o.cloud.n:
            pc = pv.PolyData(o.cloud.points)
            base = o.cloud.colors if o.cloud.colors is not None else np.tile(
                np.array(QtGui.QColor(o.color).getRgb()[:3], np.uint8), (o.cloud.n, 1))
            col = base.copy()
            col[o.pt_sel] = SEL_RGB
            pc.point_data["RGB"] = col
            a = self.plotter.add_points(pc, scalars="RGB", rgb=True, point_size=4, name=f"obj{o.uid}")
            a._mg_uid = o.uid
            return [a]
        return None

    # ================================================================ box / lasso selection
    def shape_select(self, poly, remove=False):
        ren = self.plotter.renderer
        w, h = ren.GetSize()
        cam = ren.GetActiveCamera()
        Mv = cam.GetCompositeProjectionTransformMatrix(ren.GetTiledAspectRatio(), -1, 1)
        M = np.array([[Mv.GetElement(i, j) for j in range(4)] for i in range(4)])
        x0, y0 = ren.GetOrigin()
        poly = np.asarray(poly, float) - [x0, y0]
        campos = np.array(cam.GetPosition())
        facing_only = not self.br_through.isChecked()
        targets = self._sel_all() or [o for o in self.objs if o.visible]
        n_sel = 0
        self.push_undo()
        for o in targets:
            if not o.visible:
                continue
            if o.mesh is not None:
                c = self.brush.cache(o)
                xy, _ = tools4.project_to_screen(c.cent, M, w, h)
                inside = tools4.in_polygon(xy, poly)
                if facing_only:
                    inside &= ((campos - c.cent) * c.fn).sum(axis=1) > 0
                cur = o.face_sel if o.face_sel is not None and len(o.face_sel) == c.nf else np.zeros(c.nf, bool)
                o.face_sel = (cur & ~inside) if remove else (cur | inside)
                o.scalars = None
                n_sel += int(inside.sum())
            elif o.cloud is not None:
                xy, _ = tools4.project_to_screen(o.cloud.points, M, w, h)
                inside = tools4.in_polygon(xy, poly)
                cur = getattr(o, "pt_sel", None)
                cur = cur if cur is not None and len(cur) == o.cloud.n else np.zeros(o.cloud.n, bool)
                o.pt_sel = (cur & ~inside) if remove else (cur | inside)
                n_sel += int(inside.sum())
            self._draw(o)
        self.plotter.render()
        self.log(f"{'Removed' if remove else 'Selected'} {n_sel:,} triangles/points with the {self.brush.mode.lower()}")

    # ================================================================ Mesh Cut & Measure
    def _page_cut_measure(self):
        w, f = self._form()
        f.addRow(_note("Click points on a model to draw a path over its surface. The length is shown live. "
                       "Then cut along it."))
        self.cm_kind = _combo(["Geodesic line (shortest over the surface)", "Spline (smooth curve)"])
        f.addRow(self.cm_kind)
        self.cm_closed = QtWidgets.QCheckBox("Close path")
        self.cm_closed.setChecked(True)
        f.addRow(self.cm_closed)
        row = QtWidgets.QHBoxLayout()
        for t, fn in [("Start clicking points", self.cm_start), ("Undo point", self.cm_undo), ("Clear", self.cm_clear)]:
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        f.addRow(row)
        row = QtWidgets.QHBoxLayout()
        for t, fn in [("Import points…", self.cm_import), ("Export points…", self.cm_export)]:
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        f.addRow(row)
        f.addRow(QtWidgets.QLabel("<b>After cutting</b>"))
        self.cm_after = _combo(["Delete part of surface", "Select part of surface", "Keep both as separate objects"])
        f.addRow(self.cm_after)
        self.cm_part = _combo(["Smaller part", "Left part", "Right part", "None (just cut the edges)"])
        f.addRow("Part", self.cm_part)
        self._btn(f, "Cut mesh along path", self.cm_cut)
        self._btn(f, "Path → Lines object", self.cm_to_lines)
        self.cm_len = QtWidgets.QLabel("Path: –")
        f.addRow(self.cm_len)
        return w

    def cm_start(self):
        self.brush_off()
        sel = self.selected()
        self.cm_obj = sel[0] if sel else None
        self.brush.point_callback = self._cm_click
        self.log("Mesh Cut & Measure: click points on the model (Esc or 'Clear' to stop)")

    def _cm_click(self, o, p):
        if o.mesh is None:
            return
        if self.path_pts and self.cm_obj is not o:
            self.log("Path points must all be on the same model")
            return
        self.cm_obj = o
        self.path_pts.append(np.asarray(p, float))
        self.brush.point_callback = self._cm_click  # keep listening
        self._cm_update()

    def _cm_update(self):
        for a in getattr(self, "cm_actors", []):
            self.plotter.remove_actor(a, render=False)
        self.cm_actors = []
        o = self.cm_obj
        if o is None or not self.path_pts:
            self.cm_len.setText("Path: –")
            self.plotter.render()
            return
        r = float(o.mesh.computeBoundingBox().diagonal()) * 0.004
        for p in self.path_pts:
            self.cm_actors.append(self.plotter.add_mesh(pv.Sphere(radius=r, center=p), color="#dddddd", pickable=False))
        if len(self.path_pts) >= 2:
            try:
                closed = self.cm_closed.isChecked() and len(self.path_pts) >= 3
                _, poly, L = tools4.surface_contour(o.mesh, self.path_pts, closed, self.cm_kind.currentIndex() == 1)
                self.cm_poly = poly
                self.cm_actors.append(self.plotter.add_lines(np.repeat(poly, 2, axis=0)[1:-1], color="white", width=2))
                self.cm_len.setText(f"Path: {L:.3f} mm ({len(self.path_pts)} points)")
            except Exception as e:
                self.cm_len.setText(f"Path: could not follow the surface ({e})")
        self.plotter.render()

    def cm_undo(self):
        if self.path_pts:
            self.path_pts.pop()
            self._cm_update()

    def cm_clear(self):
        self.path_pts = []
        self.brush.point_callback = None
        self._cm_update()

    def cm_import(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import path points", self.last_dir, "Points (*.csv *.txt *.xyz)")
        if path:
            pts = np.loadtxt(path, delimiter="," if path.lower().endswith(".csv") else None)
            sel = self.selected()
            if not sel:
                QtWidgets.QMessageBox.information(self, "MeshGuy", "Select the model first.")
                return
            self.cm_obj = sel[0]
            self.path_pts = [np.asarray(p[:3], float) for p in np.atleast_2d(pts)]
            self._cm_update()

    def cm_export(self):
        if not self.path_pts:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export path points", os.path.join(self.last_dir, "path.csv"), "CSV (*.csv)")
        if path:
            np.savetxt(path, np.array(self.path_pts), delimiter=",", fmt="%.6f")
            self.log(f"Saved {len(self.path_pts)} path points to {path}")

    def cm_to_lines(self):
        if getattr(self, "cm_poly", None) is None:
            return
        self.push_undo()
        self.add_lines_obj("Surface path", tools4.Lines([self.cm_poly]))
        self.refresh_all()

    def cm_cut(self):
        o = self.cm_obj
        if o is None or len(self.path_pts) < 2:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Click at least two (closed path: three) points on a model first.")
            return
        pts = list(self.path_pts)
        closed = self.cm_closed.isChecked() and len(pts) >= 3
        spline = self.cm_kind.currentIndex() == 1
        after, part = self.cm_after.currentIndex(), self.cm_part.currentIndex()
        mesh = ops.copy(o.mesh)

        def done(res):
            m, masks, left, poly, L = res
            self.push_undo()
            if part == 3 or len(masks) < 2:
                chosen = None
            elif part == 0:
                chosen = masks[-1]
            elif part == 1:
                chosen = left if left is not None else masks[-1]
            else:
                chosen = ~left if left is not None else masks[0]
            o.colors = tools3.carry_colors(o.mesh, o.colors, m)
            if chosen is None:
                o.mesh, o.face_sel = m, None
            elif after == 0:
                o.mesh, o.face_sel = ops.delete_region(m, chosen), None
            elif after == 1:
                o.mesh, o.face_sel = m, chosen
            else:
                o.mesh, o.face_sel = ops.delete_region(m, chosen), None
                self.add_obj(o.name + " cut part", ops.copy_region(m, chosen))
            self.log(f"Cut {o.name} along a {L:.2f} mm path into {len(masks)} piece(s)")
            self.cm_clear()
            self.refresh_all()

        self.run_job("Cut along path", lambda log: tools4.cut_along_path(mesh, pts, closed, spline), done)

    # ================================================================ text on mesh, cage, voxelize, re-position
    def _page_edit_extra(self):
        w, f = self._form()
        f.addRow(QtWidgets.QLabel("<b>Text on Mesh</b>"))
        f.addRow(_note("Uses the text, font, height and depth from the Create Shapes & Text page."))
        self.tm_mode = _combo(["Emboss (raised)", "Engrave (cut in)"])
        f.addRow(self.tm_mode)
        self._btn(f, "Click where the text goes…", self.tm_start)
        f.addRow(QtWidgets.QLabel("<b>Lattice Modifier (cage)</b>"))
        self.cage_n = QtWidgets.QSpinBox()
        self.cage_n.setRange(2, 6)
        self.cage_n.setValue(3)
        f.addRow("Cage points per side", self.cage_n)
        row = QtWidgets.QHBoxLayout()
        for t, fn in [("Show cage", self.cage_start), ("Apply", self.cage_apply), ("Cancel", self.cage_cancel)]:
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        f.addRow(row)
        f.addRow(_note("Drag the yellow balls; the model bends smoothly with them. Apply keeps the shape."))
        f.addRow(QtWidgets.QLabel("<b>Other</b>"))
        self._btn(f, "Re-position (better triangles, same shape)", lambda: self.run_each("Re-position", tools4.reposition))
        self.vx_size = _dspin(0.0, 0.0, 100, 0.1, 3)
        f.addRow("Voxel size (0 = auto)", self.vx_size)
        self._btn(f, "Mesh to Voxels (CT && Voxels page tools)", self.mesh_to_voxels)
        self._btn(f, "Cut around selected area (= Separate painted faces)", lambda: self.region_to_new(move=True))
        return w

    def tm_start(self):
        self.brush_off()
        self.brush.point_callback = self._tm_click
        self.log("Text on Mesh: click the spot on the model where the text should be")

    def _tm_click(self, o, p):
        if o.mesh is None:
            return
        text = self.txt.text().strip()
        if not text:
            return
        import meshlib.mrmeshpy as mr
        m = ops.packed(o.mesh)
        proj = m.projectPoint(mr.Vector3f(*map(float, p)))
        mtp = proj.mtp(m.topology) if callable(proj.mtp) else proj.mtp
        nv = m.pseudonormal(mtp) if hasattr(m, "pseudonormal") else None
        n = np.array([nv.x, nv.y, nv.z]) if nv is not None else np.array([0, 0, 1.0])
        args = (ops.copy(m), np.asarray(p, float), n, text, self.txt_h.value(), self.txt_d.value(),
                self.tm_mode.currentIndex() == 1, self.txt_font.currentText())

        def done(res):
            self.push_undo()
            o.colors = tools3.carry_colors(o.mesh, o.colors, res)
            o.mesh, o.face_sel, o.scalars = res, None, None
            self.refresh_all()
            self.log(f"Text '{text}' {'engraved into' if args[6] else 'embossed on'} {o.name}")

        self.run_job("Text on mesh", lambda log: tools4.text_on_surface(*args), done)

    def cage_start(self):
        sel = self.need_selection()
        if not sel:
            return
        self.cage_cancel()
        o = sel[0]
        n = self.cage_n.value()
        bb = o.mesh.computeBoundingBox()
        lo = np.array([bb.min.x, bb.min.y, bb.min.z])
        hi = np.array([bb.max.x, bb.max.y, bb.max.z])
        g = np.stack(np.meshgrid(*[np.linspace(0, 1, n)] * 3, indexing="ij"), axis=-1)
        base = lo + g * (hi - lo)
        self.cage = {"obj": o, "n": n, "base": base, "moves": np.zeros_like(base), "mesh0": ops.copy(o.mesh)}
        centers = base.reshape(-1, 3)
        r = float(np.linalg.norm(hi - lo)) * 0.015

        def moved(point, idx):
            ii = np.unravel_index(idx, (n, n, n))
            self.cage["moves"][ii] = np.asarray(point) - self.cage["base"][ii]
            m = tools2.lattice_deform(self.cage["mesh0"], self.cage["moves"])
            acts = self.actors.get(o.uid)
            if acts:
                v, _ = ops.to_numpy(m)
                pd = acts[0].GetMapper().GetInput()
                if pd.GetNumberOfPoints() == len(v):
                    from vtk.util.numpy_support import vtk_to_numpy
                    vtk_to_numpy(pd.GetPoints().GetData())[:] = v
                    pd.GetPoints().Modified()
                else:
                    self.cage["obj"].mesh = m
                    self._draw(o)
            self.cage["preview"] = m
            self.plotter.render()

        self.cage["widgets"] = self.plotter.add_sphere_widget(moved, center=centers, radius=r, color="#ffd75e",
                                                              interaction_event="end", pass_widget=False)
        self.cage["mesh0"] = tools2._densify(self.cage["mesh0"])
        o.mesh = self.cage["mesh0"]
        self._draw(o)
        self.plotter.render()
        self.log("Cage shown: drag the yellow balls, then Apply")

    def cage_apply(self):
        if not self.cage:
            return
        o, m = self.cage["obj"], self.cage.get("preview")
        self.plotter.clear_sphere_widgets()
        if m is not None:
            self.push_undo()
            o.mesh, o.colors, o.face_sel = m, None, None
            self.log(f"Cage deformation applied to {o.name}")
        self.cage = None
        self.refresh_all()

    def cage_cancel(self):
        if not self.cage:
            return
        self.plotter.clear_sphere_widgets()
        self.cage["obj"].mesh = self.cage["mesh0"]
        self.cage = None
        self.refresh_all()

    def mesh_to_voxels(self):
        sel = self.need_selection()
        if not sel:
            return
        m, vs = ops.copy(sel[0].mesh), self.vx_size.value() or None

        def done(vol):
            self.push_undo()
            self.add_vol_obj(sel[0].name + " voxels", vol)
            self.refresh_all()
            self.log(f"Voxels {vol.shape} at {vol.spacing[0]:.3f} mm (values = distance to surface, negative inside)")

        self.run_job("Mesh to voxels", lambda log: tools4.mesh_to_volume(m, vs), done)

    # ================================================================ more selection
    def _page_select_extra(self):
        w, f = self._form()
        f.addRow(_note("Box and Lasso are on the Select & Sculpt page (drag in the view; Ctrl+drag removes). "
                       "These tools add to the painted (orange) selection of the selected object."))
        row = QtWidgets.QHBoxLayout()
        for t, mode in [("Box select", "Box"), ("Lasso select", "Lasso")]:
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(lambda _=False, m=mode: self._shape_mode(m))
            row.addWidget(b)
        f.addRow(row)
        self.sx_angle = _dspin(30, 1, 179, 5, 0, " °")
        f.addRow("Angle", self.sx_angle)
        self._btn(f, "Select region (click: grows until sharp edges)", self.select_region_start)
        self._btn(f, "Partitioner (colour smooth patches; click one to select)", self.partitioner)
        self._btn(f, "Select not-smooth triangles (sharper than angle)", lambda: self.change_selection(
            "Not smooth", lambda c, m: m | tools4.not_smooth_faces(c, self.sx_angle.value())))
        self._btn(f, "Select boundary triangles (open edges)", lambda: self.change_selection(
            "Boundary", lambda c, m: m | tools4.boundary_faces(c)))
        self._btn(f, "Select camera-facing triangles", self.select_camera_facing)
        self.sx_area = _dspin(1.0, 0.0001, 1e6, 0.5, 4, " mm²")
        f.addRow("Area limit", self.sx_area)
        self._btn(f, "Select tiny triangles (area below limit)", lambda: self._sel_mesh_fn(
            "Tiny triangles", lambda o: tools4.small_area_faces(o.mesh, self.sx_area.value())))
        self._btn(f, "Select small loose parts (area below limit)", lambda: self._sel_mesh_fn(
            "Small parts", lambda o: tools4.small_components(o.mesh, self.sx_area.value())))
        self._btn(f, "Collision detection (2 selected objects)", self.collisions)
        return w

    def _shape_mode(self, mode):
        self.toolbox.setCurrentWidget(self.brush_page)
        from .brush import MODES
        self._brush_clicked(1 + list(MODES).index(mode))

    def _sel_mesh_fn(self, title, fn):
        sel = self.need_selection()
        if not sel:
            return
        self.push_undo()
        for o in sel:
            o.mesh = ops.packed(o.mesh)
            mk = np.asarray(fn(o), bool)
            cur = o.face_sel if o.face_sel is not None and len(o.face_sel) == len(mk) else np.zeros(len(mk), bool)
            o.face_sel, o.scalars = cur | mk, None
            self._draw(o)
            self.log(f"{title}: {int(mk.sum()):,} triangles on {o.name}")
        self.plotter.render()

    def select_region_start(self):
        self.brush_off()

        def click(o, p):
            if o.mesh is None:
                return
            c = self.brush.cache(o)
            cell = int(np.argmin(np.linalg.norm(c.cent - p, axis=1)))
            seed = np.zeros(c.nf, bool)
            seed[cell] = True
            self.push_undo()
            cur = o.face_sel if o.face_sel is not None and len(o.face_sel) == c.nf else np.zeros(c.nf, bool)
            o.face_sel = cur | c.flood_smooth(seed, self.sx_angle.value())
            o.scalars = None
            self._draw(o)
            self.plotter.render()
            self.log(f"Region: {int(o.face_sel.sum()):,} triangles selected")

        self.brush.point_callback = click
        self.log("Select region: click on the model")

    def partitioner(self):
        sel = self.need_selection()
        if not sel:
            return
        o = sel[0]
        o.mesh = ops.packed(o.mesh)
        labels = tools4.partition_labels(o.mesh, self.sx_angle.value())
        self.push_undo()
        o.colors = tools4.label_colors(labels, o.mesh)
        o.face_sel = None
        self.refresh_all()
        self.log(f"Partitioner: {labels.max() + 1} patches (coloured). Click a patch to select it.")

        def click(oo, p):
            if oo is not o:
                return
            c = self.brush.cache(o)
            cell = int(np.argmin(np.linalg.norm(c.cent - p, axis=1)))
            mk = labels == labels[cell]
            cur = o.face_sel if o.face_sel is not None and len(o.face_sel) == c.nf else np.zeros(c.nf, bool)
            o.face_sel = cur | mk
            self._draw(o)
            self.plotter.render()
            self.brush.point_callback = click

        self.brush.point_callback = click

    def select_camera_facing(self):
        cam = np.array(self.plotter.camera.position)

        def fn(c, m):
            return m | (((cam - c.cent) * c.fn).sum(axis=1) > 0)

        self.change_selection("Camera-facing", fn)

    def collisions(self):
        sel = self.need_selection(2)
        if not sel:
            return
        a, b = sel[0], sel[1]
        ma, mb = tools4.collision_masks(a.mesh, b.mesh)
        self.push_undo()
        a.mesh, b.mesh = ops.packed(a.mesh), ops.packed(b.mesh)
        a.face_sel, b.face_sel = ma, mb
        self.refresh_all()
        self.log(f"Collision: {int(ma.sum()):,} triangles of {a.name} and {int(mb.sum()):,} of {b.name} cut into each other"
                 if ma.any() else f"No collision between {a.name} and {b.name}")

    # ================================================================ align & register
    def _page_align(self):
        w, f = self._form()
        self.al_ref = QtWidgets.QComboBox()
        f.addRow("Reference (stays put)", self.al_ref)
        f.addRow(_note("Select the object(s) to move in the list."))
        self._btn(f, "Registration (fine fit, objects roughly in place)", lambda: self.do_register(False))
        self._btn(f, "Global registration (any start position)", lambda: self.do_register(True))
        self._btn(f, "Freeform align (bend to fit the reference)", self.do_freeform)
        f.addRow(QtWidgets.QLabel("<b>From points / selection</b>"))
        self._btn(f, "3-2-1 align: click origin, X direction, plane point", self.align321_start)
        self._btn(f, "Align to plane: painted flat area → bottom", lambda: self.run_region(
            "Align to plane", lambda m, s: tools4.align_selection_down(m, s)))
        row = QtWidgets.QHBoxLayout()
        for ax in "XYZ":
            b = QtWidgets.QPushButton(f"Make {ax}")
            b.setToolTip(f"Turn so the painted area faces +{ax}")
            b.clicked.connect(lambda _=False, a=ax: self.run_region(f"Make {a}", lambda m, s, a=a: tools4.make_axis(m, s, a)))
            row.addWidget(b)
        f.addRow(row)
        f.addRow(_note("Align manually: use the drag handles (Ctrl+T) on the Move, Rotate & Scale page."))
        return w

    def _refresh_align_combo(self):
        cb = self.al_ref
        cur = cb.currentData()
        cb.clear()
        for o in self.meshes():
            cb.addItem(o.name, o.uid)
        i = cb.findData(cur)
        if i >= 0:
            cb.setCurrentIndex(i)

    def do_register(self, glob):
        ref = self._obj(self.al_ref.currentData())
        movers = [o for o in self.selected() if ref is None or o.uid != ref.uid]
        if ref is None or not movers:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Pick a reference and select the object(s) to move.")
            return
        rm = ops.copy(ref.mesh)
        jobs = [(o.uid, ops.copy(o.mesh)) for o in movers]

        def done(res):
            self.push_undo()
            for uid, (m, rms) in res:
                o = self._obj(uid)
                if o:
                    o.mesh, o.face_sel, o.scalars = m, None, None
                    self.log(f"Registered {o.name} to {ref.name}: average gap {rms:.4f} mm")
            self.refresh_all()

        self.run_job("Registration", lambda log: [(u, tools4.register(m, rm, glob, log)) for u, m in jobs], done)

    def do_freeform(self):
        ref = self._obj(self.al_ref.currentData())
        movers = [o for o in self.selected() if ref is None or o.uid != ref.uid]
        if ref is None or not movers:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Pick a reference and select the object(s) to bend.")
            return
        rm = ops.copy(ref.mesh)
        jobs = [(o.uid, ops.copy(o.mesh)) for o in movers]

        def done(res):
            self.push_undo()
            for uid, m in res:
                o = self._obj(uid)
                if o:
                    o.mesh, o.face_sel, o.scalars = m, None, None
            self.refresh_all()

        self.run_job("Freeform align", lambda log: [(u, tools4.freeform_align(m, rm, log=log)) for u, m in jobs], done)

    def align321_start(self):
        sel = self.need_selection()
        if not sel:
            return
        self.brush_off()
        self.al_pts = []
        target = sel[0]

        def click(o, p):
            self.al_pts.append(np.asarray(p, float))
            self._extra(self.plotter.add_mesh(pv.Sphere(radius=float(target.mesh.computeBoundingBox().diagonal()) * 0.006,
                                                        center=p), color=["red", "green", "blue"][len(self.al_pts) - 1],
                                              pickable=False))
            self.plotter.render()
            if len(self.al_pts) < 3:
                self.brush.point_callback = click
                return
            self.push_undo()
            target.mesh = tools4.align_321(target.mesh, *self.al_pts)
            target.face_sel = None
            self.clear_extras()
            self.refresh_all(fit=True)
            self.log(f"3-2-1 aligned {target.name}: first point at the origin, second along +X, third in the XY plane")

        self.brush.point_callback = click
        self.log("3-2-1 align: click 1) the origin, 2) a point along +X, 3) a point in the base plane")

    # ================================================================ inspect extras / nesting extras
    def _page_inspect_extra(self):
        w, f = self._form()
        self.fx_kind = _combo(["Point", "Line", "Cone", "Plane", "Sphere", "Cylinder", "Circle"])
        f.addRow("Feature (from painted area)", self.fx_kind)
        self._btn(f, "Fit feature", self.fit_extra)
        self._btn(f, "Refine feature (ignore outliers)", self.refine_extra)
        self._btn(f, "Show dense (tightest rotated) bounding box", self.dense_box)
        f.addRow(QtWidgets.QLabel("<b>Nesting extras</b>"))
        self.mc_n = QtWidgets.QSpinBox()
        self.mc_n.setRange(1, 500)
        self.mc_n.setValue(4)
        f.addRow("Copies", self.mc_n)
        self._btn(f, "Multi clone and nest on the bed", self.multi_clone)
        self.ss_layer = _dspin(0.2, 0.02, 5, 0.04, 2)
        f.addRow("Layer height", self.ss_layer)
        self._btn(f, "Slicestack diagnostics (islands, area jumps)", self.slicestack)
        return w

    def fit_extra(self):
        kind = self.fx_kind.currentText()
        if kind in ("Plane", "Sphere", "Cylinder", "Circle"):
            self.fit_kind.setCurrentText(kind)
            return self.do_fit()
        objs = self._region_objs()
        if not objs:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Paint part of the surface with the Select brush first.")
            return
        o = objs[0]
        v, f, cen, n, area = tools4.face_data(o.mesh)
        pts = v[np.unique(f[o.face_sel].ravel())].astype(np.float64)
        if kind == "Point":
            r = tools4.fit_point(pts)
            self._extra(self.plotter.add_mesh(pv.Sphere(radius=float(o.mesh.computeBoundingBox().diagonal()) * 0.006,
                                                        center=r["position"]), color="#ffd75e", pickable=False))
        elif kind == "Line":
            r = tools4.fit_line(pts)
            a, b = r["point"] - r["direction"] * r["length"] / 2, r["point"] + r["direction"] * r["length"] / 2
            self._extra(self.plotter.add_lines(np.array([a, b]), color="#ffd75e", width=4))
        else:
            r = tools4.fit_cone(cen[o.face_sel], n[o.face_sel])
            self._extra(self.plotter.add_mesh(pv.Sphere(radius=float(o.mesh.computeBoundingBox().diagonal()) * 0.006,
                                                        center=r["apex"]), color="#ffd75e", pickable=False))
        txt = ", ".join(f"{k} {np.round(v_, 3).tolist() if isinstance(v_, np.ndarray) else round(float(v_), 4)}"
                        for k, v_ in r.items())
        self.log(f"{kind} fit on {o.name}: {txt}")
        self.plotter.render()

    def refine_extra(self):
        kind = self.fx_kind.currentText()
        objs = self._region_objs()
        if not objs or kind not in ("Plane", "Sphere", "Cylinder"):
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Paint an area and choose Plane, Sphere or Cylinder.")
            return
        r, n = tools4.refine_fit(kind, objs[0].mesh, objs[0].face_sel)
        txt = ", ".join(f"{k} {np.round(v_, 3).tolist() if isinstance(v_, np.ndarray) else round(float(v_), 4)}"
                        for k, v_ in (r or {}).items())
        self.log(f"Refined {kind} ({n:,} triangles kept): {txt}")

    def dense_box(self):
        sel = self.need_selection()
        if not sel:
            return
        T, ext = tools4.dense_bbox(sel[0].mesh)
        box = pv.Box(bounds=(-ext[0] / 2, ext[0] / 2, -ext[1] / 2, ext[1] / 2, -ext[2] / 2, ext[2] / 2))
        box.transform(T, inplace=True)
        self._extra(self.plotter.add_mesh(box, style="wireframe", color="#7fd4ff", line_width=2, pickable=False))
        self.plotter.render()
        self.log(f"Dense bounding box of {sel[0].name}: {ext[0]:.2f} × {ext[1]:.2f} × {ext[2]:.2f} mm "
                 f"(volume {np.prod(ext):,.0f} mm³)")

    def multi_clone(self):
        sel = self.need_selection()
        if not sel:
            return
        n = self.mc_n.value()
        self.push_undo()
        for i in range(n):
            o = self.add_obj(f"{sel[0].name} clone {i + 1}", ops.copy(sel[0].mesh), sel[0].color)
            o.colors = sel[0].colors
        self.refresh_all()
        self.do_nest()

    def slicestack(self):
        sel = self.need_selection()
        if not sel:
            return
        m, layer = ops.copy(sel[0].mesh), self.ss_layer.value()
        png = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "settings", "slicestack.png")

        def done(r):
            txt = "<br>".join(f"{k}: {v}" for k, v in r.items())
            self.log("Slicestack: " + ", ".join(f"{k} {v}" for k, v in r.items()))
            ImageDialog(self, "Slicestack diagnostics", png, txt).exec()

        self.run_job("Slicestack", lambda log: tools4.slicestack(m, layer, png), done)

    # ================================================================ point cloud editing
    def _page_points_extra(self):
        w, f = self._form()
        f.addRow(_note("Select points with Box/Lasso (More Selection Tools) or the buttons below; selected points "
                       "turn orange."))
        grid = QtWidgets.QGridLayout()
        cmds = [("Select outliers", lambda c, s: s | tools4.cloud_outlier_mask(c)),
                ("Select boundary", lambda c, s: s | tools4.cloud_boundary_mask(c)),
                ("Invert points", lambda c, s: ~s), ("Clear points", lambda c, s: np.zeros(c.n, bool))]
        for i, (t, fn) in enumerate(cmds):
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(lambda _=False, fn=fn, t=t: self.cloud_sel(t, fn))
            grid.addWidget(b, i // 2, i % 2)
        f.addRow(grid)
        self._btn(f, "Delete selected points", self.cloud_delete_sel)
        self._btn(f, "Selection to object", self.cloud_sel_to_obj)
        self._btn(f, "Reduce noise (points)", lambda: self.run_cloud("Reduce noise", tools4.cloud_smooth))
        row = QtWidgets.QHBoxLayout()
        for t, fn in [("Flip normals", tools4.cloud_flip_normals),
                      ("Remove normals", lambda c: tools3.Cloud(c.points, None, c.colors))]:
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(lambda _=False, fn=fn, t=t: self.run_cloud(t, fn))
            row.addWidget(b)
        f.addRow(row)
        self._btn(f, "Remove colours (points)", lambda: self.run_cloud("Remove colours", lambda c: tools3.Cloud(c.points, c.normals, None)))
        self._btn(f, "Visualise descriptors (roughness colours)", lambda: self.run_cloud(
            "Descriptors", lambda c: tools4.cloud_descriptor_colors(c)[0]))
        self._btn(f, "Combine selected clouds", self.cloud_combine)
        self._btn(f, "To components (split by gaps)", self.cloud_components)
        self._btn(f, "Convex hull of points → mesh", lambda: self._cloud_to_mesh("hull", tools4.cloud_hull))
        self._btn(f, "Fusion: merge selected scans into one surface", self.cloud_fusion)
        self._btn(f, "Terrain to mesh (2.5D)", lambda: self._cloud_to_mesh("terrain", tools4.terrain_to_mesh))
        self._btn(f, "Points to lines", self.cloud_to_lines)
        return w

    def cloud_sel(self, title, fn):
        objs = self.need(self.selected_clouds(), "a point cloud")
        if not objs:
            return
        for o in objs:
            cur = getattr(o, "pt_sel", None)
            cur = cur if cur is not None and len(cur) == o.cloud.n else np.zeros(o.cloud.n, bool)
            o.pt_sel = np.asarray(fn(o.cloud, cur), bool)
            self._draw(o)
            self.log(f"{title}: {int(o.pt_sel.sum()):,} of {o.cloud.n:,} points selected")
        self.plotter.render()

    def cloud_delete_sel(self):
        objs = self.need(self.selected_clouds(), "a point cloud")
        self.push_undo()
        for o in objs:
            s = getattr(o, "pt_sel", None)
            if s is not None and s.any():
                o.cloud = tools4.cloud_keep(o.cloud, ~s)
                o.pt_sel = None
        self.refresh_all()

    def cloud_sel_to_obj(self):
        objs = self.need(self.selected_clouds(), "a point cloud")
        self.push_undo()
        for o in objs:
            s = getattr(o, "pt_sel", None)
            if s is not None and s.any():
                n = self.add_obj(o.name + " selection", None, o.color)
                n.cloud = tools4.cloud_keep(o.cloud, s)
        self.refresh_all()

    def cloud_combine(self):
        objs = self.need(self.selected_clouds(), "two or more point clouds")
        if len(objs) < 2:
            return
        self.push_undo()
        n = self.add_obj("combined points", None, objs[0].color)
        n.cloud = tools4.cloud_combine([o.cloud for o in objs])
        self.refresh_all()

    def cloud_components(self):
        objs = self.need(self.selected_clouds(), "a point cloud")
        if not objs:
            return
        o = objs[0]
        c = o.cloud

        def done(parts):
            self.push_undo()
            self.objs = [x for x in self.objs if x.uid != o.uid]
            for i, p in enumerate(parts):
                n = self.add_obj(f"{o.name} part {i + 1}", None)
                n.cloud = p
            self.refresh_all()
            self.log(f"{o.name}: {len(parts)} separate groups of points")

        self.run_job("Point components", lambda log: tools4.cloud_components(c), done)

    def _cloud_to_mesh(self, label, fn):
        objs = self.need(self.selected_clouds(), "a point cloud")
        if not objs:
            return
        jobs = [(o.name, o.cloud) for o in objs]

        def done(res):
            self.push_undo()
            for n, m in res:
                self.add_obj(f"{n} {label}", m)
            self.refresh_all()

        self.run_job(label, lambda log: [(n, fn(c)) for n, c in jobs], done)

    def cloud_fusion(self):
        objs = self.need(self.selected_clouds(), "the point clouds to merge")
        if not objs:
            return
        clouds = [o.cloud for o in objs]

        def done(m):
            self.push_undo()
            self.add_obj("fused surface", m)
            self.refresh_all()

        self.run_job("Fusion", lambda log: tools4.cloud_fusion(clouds), done)

    def cloud_to_lines(self):
        objs = self.need(self.selected_clouds(), "a point cloud")
        if not objs:
            return
        c = objs[0].cloud

        def done(L):
            self.push_undo()
            self.add_lines_obj(objs[0].name + " lines", L)
            self.refresh_all()

        self.run_job("Points to lines", lambda log: tools4.points_to_lines(c), done)

    # ================================================================ lines
    def _page_lines(self):
        w, f = self._form()
        f.addRow(QtWidgets.QLabel("<b>Make lines</b>"))
        self._btn(f, "Section of selected mesh → lines (Extrude/Section page settings)", self.lines_from_section)
        self._btn(f, "Open edges (hole outlines) → lines", lambda: self._lines_from_mesh("edges", tools4.mesh_boundaries))
        self.ln_step = _dspin(5.0, 0.01, 1000, 0.5)
        f.addRow("Step / spacing / tolerance", self.ln_step)
        self._btn(f, "Contour lines (isolines) every step along Z", lambda: self._lines_from_mesh(
            "isolines", lambda m: tools4.mesh_isolines(m, "Z", self.ln_step.value())))
        f.addRow(QtWidgets.QLabel("<b>Edit selected lines</b>"))
        grid = QtWidgets.QGridLayout()
        cmds = [("Info", None), ("Derivative", None),
                ("Simplify", lambda L: tools4.lines_simplify(L, self.ln_step.value() * 0.05)),
                ("Subdivide", lambda L: tools4.lines_subdivide(L, self.ln_step.value() * 0.2)),
                ("Reduce noise", tools4.lines_smooth), ("To spline", tools4.lines_to_spline),
                ("Flip orientation", tools4.lines_flip),
                ("Offset", lambda L: tools4.lines_offset(L, self.ln_off.value()))]
        for i, (t, fn) in enumerate(cmds):
            b = QtWidgets.QPushButton(t)
            if t == "Info":
                b.clicked.connect(self.lines_info)
            elif t == "Derivative":
                b.clicked.connect(self.lines_deriv)
            else:
                b.clicked.connect(lambda _=False, fn=fn, t=t: self.run_lines(t, fn))
            grid.addWidget(b, i // 2, i % 2)
        f.addRow(grid)
        self.ln_off = _dspin(2.0, -500, 500, 0.5)
        f.addRow("Offset distance", self.ln_off)
        row = QtWidgets.QHBoxLayout()
        for t, fn in [("To components", self.lines_split), ("Combine", self.lines_combine), ("Clone", self.duplicate_any)]:
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        f.addRow(row)
        f.addRow(QtWidgets.QLabel("<b>Convert</b>"))
        self.ln_rad = _dspin(1.0, 0.01, 100, 0.25)
        f.addRow("Tube radius / plate thickness", self.ln_rad)
        self._btn(f, "Extrusion body: tube along the lines", lambda: self._lines_to_mesh(
            "tube", lambda L: tools4.lines_tube(L, self.ln_rad.value())))
        self._btn(f, "Lines to mesh: filled plate from closed outlines", lambda: self._lines_to_mesh(
            "plate", lambda L: tools4.lines_to_plate(L, self.ln_rad.value())))
        self._btn(f, "Lines to points", self.lines_to_points)
        self._btn(f, "Lines to voxels", self.lines_to_voxels)
        self._btn(f, "Lines to distance map (PNG)…", self.lines_to_dmap)
        self._btn(f, "Export lines (SVG / DXF)…", self.lines_export)
        return w

    def _lines_from_mesh(self, label, fn):
        sel = self.need_selection()
        if not sel:
            return
        jobs = [(o.name, ops.copy(o.mesh)) for o in sel]

        def done(res):
            self.push_undo()
            for n, L in res:
                if L.polys:
                    self.add_lines_obj(f"{n} {label}", L)
                else:
                    self.log(f"{n}: no {label} found")
            self.refresh_all()

        self.run_job(label, lambda log: [(n, fn(m)) for n, m in jobs], done)

    def lines_from_section(self):
        axis, pos = self.sec_axis.currentText(), self.sec_pos.value()
        self._lines_from_mesh(f"section {axis}={pos:g}", lambda m: tools4.Lines(tools.section(m, axis, pos)[0]))

    def run_lines(self, title, fn):
        objs = self.need(self.selected_lines(), "a lines object")
        if not objs:
            return
        self.push_undo()
        for o in objs:
            try:
                o.lines = fn(o.lines)
            except Exception as e:
                self._error(title, str(e))
        self.refresh_all()
        self.log(f"{title}: done on {len(objs)} lines object(s)")

    def lines_info(self):
        for o in self.need(self.selected_lines(), "a lines object"):
            self.log(f"{o.name}: " + ", ".join(f"{k} {v}" for k, v in o.lines.info().items()))

    def lines_deriv(self):
        for o in self.need(self.selected_lines(), "a lines object"):
            d = tools4.lines_derivative(o.lines)
            self.log(f"{o.name}: " + "; ".join(f"line {i + 1}: turns {a:.1f}° in total, sharpest corner {b:.1f}°"
                                               for i, (a, b) in enumerate(d[:10])))

    def lines_split(self):
        objs = self.need(self.selected_lines(), "a lines object")
        self.push_undo()
        for o in objs:
            self.objs = [x for x in self.objs if x.uid != o.uid]
            for i, (p, cl) in enumerate(zip(o.lines.polys, o.lines.closed)):
                self.add_lines_obj(f"{o.name} {i + 1}", tools4.Lines([p], [cl]), o.color)
        self.refresh_all()

    def lines_combine(self):
        objs = self.need(self.selected_lines(), "two or more lines objects")
        if len(objs) < 2:
            return
        self.push_undo()
        polys, closed = [], []
        for o in objs:
            polys += o.lines.polys
            closed += o.lines.closed
        ids = {o.uid for o in objs}
        self.objs = [x for x in self.objs if x.uid not in ids]
        self.add_lines_obj("combined lines", tools4.Lines(polys, closed))
        self.refresh_all()

    def duplicate_any(self):
        sel = self._sel_all()
        if not sel:
            return
        self.push_undo()
        for o in sel:
            n = o.clone_state()
            n.uid = type(o)._next()
            n.name = o.name + " copy"
            if n.lines is not None:
                n.lines = n.lines.copy()
            self.objs.append(n)
        self.refresh_all()

    def _lines_to_mesh(self, label, fn):
        objs = self.need(self.selected_lines(), "a lines object")
        if not objs:
            return
        jobs = [(o.name, o.lines) for o in objs]

        def done(res):
            self.push_undo()
            for n, m in res:
                self.add_obj(f"{n} {label}", m)
            self.refresh_all()

        self.run_job(label, lambda log: [(n, fn(L)) for n, L in jobs], done)

    def lines_to_points(self):
        objs = self.need(self.selected_lines(), "a lines object")
        self.push_undo()
        for o in objs:
            n = self.add_obj(o.name + " points", None, o.color)
            n.cloud = tools4.lines_to_points(o.lines, max(self.ln_step.value() * 0.1, 0.01))
        self.refresh_all()

    def lines_to_voxels(self):
        objs = self.need(self.selected_lines(), "a lines object")
        if not objs:
            return
        L, r = objs[0].lines, self.ln_rad.value()

        def job(log):
            return tools4.mesh_to_volume(tools4.lines_tube(L, r))

        def done(vol):
            self.push_undo()
            self.add_vol_obj(objs[0].name + " voxels", vol)
            self.refresh_all()

        self.run_job("Lines to voxels", job, done)

    def lines_to_dmap(self):
        objs = self.need(self.selected_lines(), "a lines object")
        if not objs:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save distance map", os.path.join(self.last_dir, objs[0].name + " map.png"), "PNG (*.png)")
        if path:
            w, h = tools4.lines_distance_map(objs[0].lines, path)
            self.log(f"Distance map {w}×{h} px saved: {path}")

    def lines_export(self):
        objs = self.need(self.selected_lines(), "a lines object")
        if not objs:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export lines", os.path.join(self.last_dir, objs[0].name + ".svg"),
                                                        "SVG (*.svg);;DXF (*.dxf)")
        if not path:
            return
        L = tools4.Lines([p for o in objs for p in o.lines.polys], [c for o in objs for c in o.lines.closed])
        (tools4.lines_export_dxf if path.lower().endswith(".dxf") else tools4.lines_export_svg)(L, path)
        self.log(f"Exported {len(L.polys)} line(s) to {path}")

    # ================================================================ CT & voxels
    def _page_ct(self):
        w, f = self._form()
        row = QtWidgets.QHBoxLayout()
        for t, fn in [("Open DICOMs…", self.ct_open_dicom), ("Open RAW…", self.ct_open_raw), ("Open TIFF…", self.ct_open_tiff)]:
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        f.addRow(row)
        self.ct_view = _combo(["Slices", "Volume rendering", "Iso surface preview"])
        self.ct_view.currentIndexChanged.connect(self.ct_set_view)
        f.addRow("Show as", self.ct_view)
        self.ct_sl = []
        for ax in "XYZ":
            s = QtWidgets.QSlider(Qt.Horizontal)
            s.setRange(0, 1000)
            s.setValue(500)
            s.valueChanged.connect(self.ct_slices_moved)
            self.ct_sl.append(s)
            f.addRow(f"Slice {ax}", s)
        self.ct_iso = _dspin(0.5, -1e9, 1e9, 10, 3, "")
        f.addRow("ISO value", self.ct_iso)
        row = QtWidgets.QHBoxLayout()
        for t, fn in [("Preview ISO", self.ct_iso_preview), ("Voxels → mesh", self.ct_to_mesh)]:
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        f.addRow(row)
        self._btn(f, "Voxels inspector (statistics + histogram)", self.ct_inspect)
        self._btn(f, "Line graph: click two points on the slices", lambda: self.ct_two_clicks("graph"))
        self._btn(f, "Voxels path: click two points (follows bright)", lambda: self.ct_two_clicks("path"))
        f.addRow(QtWidgets.QLabel("<b>Box, segmentation, filters</b>"))
        self.ct_box = [_dspin(v, 0, 1, 0.05, 2, "") for v in (0, 0, 0, 1, 1, 1)]
        g = QtWidgets.QGridLayout()
        for i, (lab, s) in enumerate(zip(["X from", "Y from", "Z from", "X to", "Y to", "Z to"], self.ct_box)):
            g.addWidget(QtWidgets.QLabel(lab), i % 3, (i // 3) * 2)
            g.addWidget(s, i % 3, (i // 3) * 2 + 1)
        f.addRow(g)
        self._btn(f, "Set active voxel box (crop)", lambda: self.run_vol("Crop", lambda v: tools4.vol_crop(
            v, [s.value() for s in self.ct_box[:3]], [s.value() for s in self.ct_box[3:]])))
        self.ct_lo = _dspin(0.5, -1e9, 1e9, 10, 3, "")
        self.ct_hi = _dspin(1e6, -1e9, 1e9, 10, 3, "")
        f.addRow("Segment from", self.ct_lo)
        f.addRow("to", self.ct_hi)
        self._btn(f, "Voxels segmentation (keeps largest piece)", lambda: self.run_vol(
            "Segmentation", lambda v: tools4.vol_segment(v, self.ct_lo.value(), self.ct_hi.value()), new=True))
        row = QtWidgets.QHBoxLayout()
        for t, fn in [("Normalize", tools4.vol_normalize), ("Resample ×0.5", lambda v: tools4.vol_resample(v, 0.5)),
                      ("Resample ×2", lambda v: tools4.vol_resample(v, 2.0))]:
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(lambda _=False, fn=fn, t=t: self.run_vol(t, fn))
            row.addWidget(b)
        f.addRow(row)
        self.ct_bin = _combo(["Union", "Intersection", "A minus B", "Difference (XOR)"])
        f.addRow("Binary operation", self.ct_bin)
        self._btn(f, "Binary operation on 2 selected volumes", self.ct_binary)
        self.ct_ang = _dspin(180, 10, 360, 10, 0, " °")
        f.addRow("Projection range", self.ct_ang)
        self._btn(f, "CT reconstruction from projection images…", self.ct_recon)
        return w

    def _vol_selected(self):
        v = self.selected_vols()
        if not v:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Select a voxel volume in the list first.")
        return v

    def ct_add(self, vol):
        self.push_undo()
        o = self.add_vol_obj(vol.name, vol)
        st = vol.stats()
        self.ct_iso.setValue((st["min"] + st["max"]) / 2)
        self.ct_lo.setValue((st["min"] + st["max"]) / 2)
        self.ct_hi.setValue(st["max"])
        self.refresh_all(select={o.uid}, fit=True)
        self.log(f"Volume {vol.name}: " + ", ".join(f"{k} {v}" for k, v in st.items()))

    def ct_open_dicom(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "DICOM folder", self.last_dir)
        if d:
            self.run_job("Open DICOMs", lambda log: tools4.open_dicom(d), self.ct_add)

    def ct_open_raw(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "RAW voxel file", self.last_dir, "RAW (*.raw *.bin *.vol);;All (*.*)")
        if not path:
            return
        text, ok = QtWidgets.QInputDialog.getText(self, "RAW voxels", "Size X,Y,Z ; type (uint8/uint16/int16/float32) ; voxel mm",
                                                  text="256,256,256;uint16;1.0")
        if not ok:
            return
        try:
            dims, dt, vs = [s.strip() for s in text.split(";")]
            dims = tuple(int(x) for x in dims.split(","))
            vs = float(vs)
        except Exception:
            QtWidgets.QMessageBox.warning(self, "MeshGuy", "Write it like: 256,256,128;uint16;0.5")
            return
        self.run_job("Open RAW", lambda log: tools4.open_raw(path, dims, dt, (vs, vs, vs)), self.ct_add)

    def ct_open_tiff(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "TIFF stack (multi-page) – cancel to pick a folder", self.last_dir,
                                                        "TIFF (*.tif *.tiff)")
        if not path:
            path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder of TIFF slices", self.last_dir)
        if path:
            self.run_job("Open TIFF", lambda log: tools4.open_tiff(path), self.ct_add)

    def ct_set_view(self, i):
        for o in self.selected_vols() or [o for o in self.objs if o.vol is not None]:
            o.vol_mode = ["slices", "volume", "iso"][i]
            self._draw(o)
        self.plotter.render()

    def ct_slices_moved(self):
        self.ct_slice = [s.value() / 1000 for s in self.ct_sl]
        for o in self.objs:
            if o.vol is not None and getattr(o, "vol_mode", "slices") == "slices":
                self._draw(o)
        self.plotter.render()

    def ct_iso_preview(self):
        for o in self._vol_selected():
            try:
                m = tools4.volume_to_mesh(o.vol, self.ct_iso.value())
            except Exception as e:
                self._error("ISO", str(e))
                return
            from .ui import to_polydata
            o.vol_iso_mesh = to_polydata(m)
            o.vol_mode = "iso"
            self.ct_view.setCurrentIndex(2)
            self._draw(o)
        self.plotter.render()

    def ct_to_mesh(self):
        vols = self._vol_selected()
        if not vols:
            return
        iso = self.ct_iso.value()
        jobs = [(o.name, o.vol) for o in vols]

        def done(res):
            self.push_undo()
            for n, m in res:
                self.add_obj(f"{n} surface", m)
            self.refresh_all()

        self.run_job("Voxels to mesh", lambda log: [(n, tools4.volume_to_mesh(v, iso)) for n, v in jobs], done)

    def run_vol(self, title, fn, new=False):
        vols = self._vol_selected()
        if not vols:
            return
        jobs = [(o.uid, o.vol) for o in vols]

        def done(res):
            self.push_undo()
            for uid, v in res:
                o = self._obj(uid)
                if new:
                    self.add_vol_obj(v.name, v)
                elif o:
                    o.vol = v
            self.refresh_all()
            self.log(f"{title}: done")

        self.run_job(title, lambda log: [(u, fn(v)) for u, v in jobs], done)

    def ct_inspect(self):
        vols = self._vol_selected()
        if not vols:
            return
        v = vols[0].vol
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        png = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "settings", "histogram.png")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.hist(v.data.ravel()[:: max(1, v.data.size // 2_000_000)], bins=200, log=True)
        ax.set_xlabel("value")
        ax.set_title(v.name)
        fig.tight_layout()
        fig.savefig(png, dpi=90)
        plt.close(fig)
        ImageDialog(self, "Voxels inspector", png, "<br>".join(f"{k}: {val}" for k, val in v.stats().items())).exec()

    def ct_two_clicks(self, what):
        vols = self._vol_selected()
        if not vols:
            return
        self.ct_view.setCurrentIndex(0)
        o = vols[0]
        pts = []

        def click(oo, p):
            pts.append(np.asarray(p, float))
            self._extra(self.plotter.add_mesh(pv.Sphere(radius=float(np.max(o.vol.spacing)) * 2, center=p), color="red", pickable=False))
            self.plotter.render()
            if len(pts) < 2:
                self.brush.point_callback = click
                return
            if what == "graph":
                dist, vals = tools4.vol_profile(o.vol, pts[0], pts[1])
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                png = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "settings", "profile.png")
                fig, ax = plt.subplots(figsize=(7, 3.5))
                ax.plot(dist, vals)
                ax.set_xlabel("distance along the line (mm)")
                ax.set_ylabel("value")
                fig.tight_layout()
                fig.savefig(png, dpi=90)
                plt.close(fig)
                ImageDialog(self, "Voxels line graph", png).exec()
            else:
                self.run_job("Voxels path", lambda log: tools4.vol_path(o.vol, pts[0], pts[1]),
                             lambda L: (self.push_undo(), self.add_lines_obj(o.name + " path", L), self.refresh_all()))

        self.brush_off()
        self.brush.point_callback = click
        self.log("Click two points on the slices")

    def ct_binary(self):
        vols = self.selected_vols()
        if len(vols) < 2:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Select two volumes (A first).")
            return
        a, b, op = vols[0].vol, vols[1].vol, self.ct_bin.currentText()
        ta = (a.data.min() + a.data.max()) / 2
        tb = (b.data.min() + b.data.max()) / 2
        self.run_job("Binary operation", lambda log: tools4.vol_binary(a, b, op, ta, tb), self.ct_add)

    def ct_recon(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder of projection images", self.last_dir)
        if d:
            ang = self.ct_ang.value()
            self.run_job("CT reconstruction", lambda log: tools4.ct_reconstruct(d, ang), self.ct_add)

    # ================================================================ G-code
    def _page_gcode(self):
        w, f = self._form()
        f.addRow(QtWidgets.QLabel("<b>G-code → 3D objects</b>"))
        self.g2o_w = _dspin(0.0, 0.0, 5, 0.05, 3)
        f.addRow("Line width (0 = from the file)", self.g2o_w)
        self.g2o_fil = _dspin(1.75, 1.0, 3.0, 0.05, 2)
        f.addRow("Filament diameter", self.g2o_fil)
        self.g2o_fill = QtWidgets.QCheckBox("Fill solid (ignore infill pattern)")
        self.g2o_fill.setChecked(True)
        f.addRow(self.g2o_fill)
        self.g2o_sup = QtWidgets.QCheckBox("Leave out supports, brim and skirt")
        self.g2o_sup.setChecked(True)
        f.addRow(self.g2o_sup)
        self.g2o_split = QtWidgets.QCheckBox("Separate objects")
        self.g2o_split.setChecked(True)
        f.addRow(self.g2o_split)
        self._btn(f, "3D-printer G-code → objects…", self.gcode_to_objects,
                  "Rebuilds the printed objects from .gcode or a Bambu/Orca .gcode.3mf plate file.")
        self.g2o_margin = _dspin(2.0, 0, 100, 1)
        f.addRow("CNC stock margin", self.g2o_margin)
        self._btn(f, "CNC G-code → machined part (uses tool radius below)…", self.cnc_to_part)
        f.addRow(QtWidgets.QLabel("<b>View G-code</b>"))
        self._btn(f, "G-code visualizer: open G-code…", self.gc_open)
        f.addRow(_note("Shows cutting / printing moves (orange) and travel moves (grey) as Lines objects "
                       "(G-code to Lines)."))
        self._btn(f, "Toolpath (last calculated) → lines", self.gc_toolpath_lines)
        self.gc_r = _dspin(3.0, 0.05, 100, 0.5)
        f.addRow("Tool radius", self.gc_r)
        self._btn(f, "Swept volume of selected lines", self.gc_swept)
        self._btn(f, "CNC machine settings…", self.gc_settings)
        return w

    def gc_open(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open G-code", self.last_dir, "G-code (*.gcode *.nc *.ngc *.tap *.gc *.txt)")
        if not path:
            return

        def done(res):
            cut, travel = res
            self.push_undo()
            name = os.path.splitext(os.path.basename(path))[0]
            if cut.polys:
                self.add_lines_obj(name + " moves", cut, "#ff9a3c")
            if travel.polys:
                self.add_lines_obj(name + " travel", travel, "#777777")
            self.refresh_all(fit=True)
            self.log(f"G-code {name}: {cut.info()['total length mm']:.0f} mm of cutting/printing moves, "
                     f"{travel.info()['total length mm'] if travel.polys else 0:.0f} mm of travel")

        self.run_job("Open G-code", lambda log: tools4.parse_gcode(path), done)

    def gcode_to_objects(self, path=None):
        from . import tools6
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "G-code to objects", self.last_dir,
                                                            "Sliced files (*.gcode *.gco *.g *.gcode.3mf *.3mf *.bgcode *.txt)")
            if not path:
                return
        args = dict(line_width=self.g2o_w.value(), filament_d=self.g2o_fil.value(), fill_solid=self.g2o_fill.isChecked(),
                    skip_supports=self.g2o_sup.isChecked(), split_objects=self.g2o_split.isChecked())

        def done(items):
            self.push_undo()
            new = {self.add_obj(n, m).uid for n, m in items}
            self.refresh_all(select=new, fit=True)
            self.log(f"G-code → {len(items)} object(s). The shape follows the printed plastic (bead width), so "
                     "edges are rounded and sizes can be ~0.1–0.3 mm off.")

        self.run_job("G-code to objects", lambda log: tools6.gcode_to_objects(path, log=log, **args), done)

    def cnc_to_part(self):
        from . import tools6
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "CNC G-code to machined part", self.last_dir,
                                                        "G-code (*.nc *.ngc *.tap *.gcode *.gc *.txt)")
        if not path:
            return
        r, margin = self.gc_r.value(), self.g2o_margin.value()

        def done(m):
            self.push_undo()
            o = self.add_obj(os.path.splitext(os.path.basename(path))[0] + " machined", m)
            self.refresh_all(select={o.uid}, fit=True)

        self.run_job("CNC to part", lambda log: tools6.cnc_gcode_to_part(path, r, margin, log=log), done)

    def gc_toolpath_lines(self):
        if not getattr(self, "tp_cmds", None):
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Calculate a toolpath first (CNC Toolpaths page).")
            return
        _, pts = None, None
        import math
        pos, out = np.zeros(3), []
        for c in self.tp_cmds:
            for k, val in enumerate((c.x, c.y, c.z)):
                if not math.isnan(val):
                    pos[k] = val
            out.append(pos.copy())
        self.push_undo()
        self.add_lines_obj(self.tp_name + " toolpath", tools4.Lines([np.array(out)]), "#5fd0ff")
        self.refresh_all()

    def gc_swept(self):
        objs = self.need(self.selected_lines(), "a lines object (a toolpath)")
        if not objs:
            return
        pts = np.vstack(objs[0].lines.polys)
        r = self.gc_r.value()

        def done(m):
            self.push_undo()
            self.add_obj(objs[0].name + " swept volume", m)
            self.refresh_all()

        self.run_job("Swept volume", lambda log: tools4.swept_volume(pts, r), done)

    def gc_settings(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("CNC machine settings")
        f = QtWidgets.QFormLayout(dlg)
        s = self.settings
        rpm = QtWidgets.QSpinBox()
        rpm.setRange(0, 100000)
        rpm.setValue(int(s.value("cnc_rpm", 12000)))
        tool = QtWidgets.QSpinBox()
        tool.setRange(0, 99)
        tool.setValue(int(s.value("cnc_tool", 1)))
        cool = QtWidgets.QCheckBox("Coolant on (M8)")
        cool.setChecked(s.value("cnc_coolant", "false") == "true")
        head = QtWidgets.QLineEdit(s.value("cnc_header", ""))
        foot = QtWidgets.QLineEdit(s.value("cnc_footer", ""))
        f.addRow("Spindle speed (RPM)", rpm)
        f.addRow("Tool number", tool)
        f.addRow(cool)
        f.addRow("Extra start lines (use | between lines)", head)
        f.addRow("Extra end lines", foot)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec():
            s.setValue("cnc_rpm", rpm.value())
            s.setValue("cnc_tool", tool.value())
            s.setValue("cnc_coolant", "true" if cool.isChecked() else "false")
            s.setValue("cnc_header", head.text())
            s.setValue("cnc_footer", foot.text())
            self.log("CNC settings saved (used for the next G-code export)")

    def cnc_wrap(self, text):
        s = self.settings
        head = [f"T{int(s.value('cnc_tool', 1))} M6", f"S{int(s.value('cnc_rpm', 12000))} M3"]
        if s.value("cnc_coolant", "false") == "true":
            head.append("M8")
        head += [x for x in s.value("cnc_header", "").split("|") if x.strip()]
        foot = [x for x in s.value("cnc_footer", "").split("|") if x.strip()] + ["M5", "M9"]
        lines = text.rstrip("\n").split("\n")
        i = next((k for k, l in enumerate(lines) if l.startswith("G17")), 4) + 1
        lines = lines[:i] + head + lines[i:]
        lines = lines[:-1] + foot + lines[-1:]
        return "\n".join(lines) + "\n"

    # ================================================================ distance maps
    def _page_dmaps(self):
        w, f = self._form()
        f.addRow(_note("Distance maps are height images (16-bit PNG: white = high). Make one from a mesh on the "
                       "Height Maps page, or from lines on the Lines page."))
        self.dm_op = _combo(["Union (max)", "Intersection (min)", "Subtract (A - B)", "Add"])
        f.addRow("Boolean", self.dm_op)
        self._btn(f, "Distance map boolean (pick A, then B)…", self.dm_boolean)
        self.dm_w = _dspin(100, 1, 5000, 5)
        self.dm_z0 = _dspin(0, -1e4, 1e4, 1)
        self.dm_z1 = _dspin(10, -1e4, 1e4, 1)
        f.addRow("Width", self.dm_w)
        f.addRow("Height of black", self.dm_z0)
        f.addRow("Height of white", self.dm_z1)
        self.dm_lv = QtWidgets.QSpinBox()
        self.dm_lv.setRange(1, 200)
        self.dm_lv.setValue(10)
        f.addRow("Isoline levels", self.dm_lv)
        self._btn(f, "Distance map to isolines…", self.dm_iso)
        self.dm_solid = QtWidgets.QCheckBox("Solid (flat bottom)")
        self.dm_solid.setChecked(True)
        f.addRow(self.dm_solid)
        self._btn(f, "Distance map to mesh…", self.dm_mesh)
        return w

    def _pick_png(self, title):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, title, self.last_dir, "Images (*.png *.tif *.tiff *.jpg *.bmp)")
        return p

    def dm_boolean(self):
        a = self._pick_png("Distance map A")
        b = self._pick_png("Distance map B") if a else None
        if not b:
            return
        out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save result", os.path.join(self.last_dir, "map result.png"), "PNG (*.png)")
        if out:
            tools4.dmap_boolean(a, b, self.dm_op.currentText(), out)
            self.log(f"Distance map boolean saved: {out}")

    def dm_iso(self):
        p = self._pick_png("Distance map")
        if not p:
            return
        args = (p, self.dm_z0.value(), self.dm_z1.value(), self.dm_w.value(), self.dm_lv.value())
        self.run_job("Isolines", lambda log: tools4.dmap_isolines(*args),
                     lambda L: (self.push_undo(), self.add_lines_obj(os.path.basename(p) + " isolines", L), self.refresh_all(fit=True)))

    def dm_mesh(self):
        p = self._pick_png("Distance map")
        if not p:
            return
        args = (p, self.dm_z0.value(), self.dm_z1.value(), self.dm_w.value(), self.dm_solid.isChecked())
        self.run_job("Distance map to mesh", lambda log: tools4.dmap_to_mesh(*args),
                     lambda m: (self.push_undo(), self.add_obj(os.path.basename(p) + " mesh", m), self.refresh_all(fit=True)))

    # ================================================================ view extras
    def invert_view(self):
        self.plotter.camera.Azimuth(180)
        self.plotter.reset_camera_clipping_range()

    def screenshot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save screenshot", os.path.join(self.last_dir, "MeshGuy screenshot.png"),
                                                        "PNG (*.png);;JPEG (*.jpg)")
        if path:
            self.plotter.screenshot(path)
            self.log(f"Screenshot saved: {path}")

    def set_theme(self, light):
        self.settings.setValue("theme", "light" if light else "dark")
        app = QtWidgets.QApplication.instance()
        pal = QtGui.QPalette()
        cols = ([("Window", "#f2f2f2"), ("WindowText", "#202020"), ("Base", "#ffffff"), ("AlternateBase", "#ececec"),
                 ("Text", "#202020"), ("Button", "#e4e4e4"), ("ButtonText", "#202020"), ("Highlight", "#2f6fd0"),
                 ("HighlightedText", "#ffffff"), ("ToolTipBase", "#ffffe0"), ("ToolTipText", "#202020"), ("Mid", "#707070")]
                if light else
                [("Window", "#2b2d31"), ("WindowText", "#e6e6e6"), ("Base", "#1e1f22"), ("AlternateBase", "#2b2d31"),
                 ("Text", "#e6e6e6"), ("Button", "#3a3d43"), ("ButtonText", "#e6e6e6"), ("Highlight", "#4f9be8"),
                 ("HighlightedText", "#ffffff"), ("ToolTipBase", "#1e1f22"), ("ToolTipText", "#e6e6e6"), ("Mid", "#9a9a9a")])
        for role, col in cols:
            pal.setColor(getattr(QtGui.QPalette, role), QtGui.QColor(col))
        app.setPalette(pal)
        if light:
            self.plotter.set_background("#dfe3e8", top="#ffffff")
        else:
            self.plotter.set_background("#2b2d31", top="#45484f")
        self.plotter.render()

    def set_viewports(self, mode):
        rw = self.plotter.ren_win
        for r in self.view_renderers:
            rw.RemoveRenderer(r)
        self.view_renderers = []
        main = self.plotter.renderer
        import vtk
        if mode == "single":
            main.SetViewport(0, 0, 1, 1)
        else:
            if mode == "vertical":
                main.SetViewport(0, 0, 0.5, 1)
                ports = [((0.5, 0, 1, 1), "front")]
            elif mode == "horizontal":
                main.SetViewport(0, 0.5, 1, 1)
                ports = [((0, 0, 1, 0.5), "top")]
            else:
                main.SetViewport(0, 0.5, 0.5, 1)
                ports = [((0.5, 0.5, 1, 1), "top"), ((0, 0, 0.5, 0.5), "front"), ((0.5, 0, 1, 0.5), "right")]
            for vp, kind in ports:
                r = vtk.vtkRenderer()
                r.SetViewport(*vp)
                r.SetBackground(*main.GetBackground())
                r.SetBackground2(*main.GetBackground2())
                r.SetGradientBackground(main.GetGradientBackground())
                cam = r.GetActiveCamera()
                cam.ParallelProjectionOn()
                pos = {"top": (0, 0, 1), "front": (0, -1, 0), "right": (1, 0, 0)}[kind]
                cam.SetPosition(*pos)
                cam.SetFocalPoint(0, 0, 0)
                cam.SetViewUp(*((0, 1, 0) if kind == "top" else (0, 0, 1)))
                r._mg_kind = kind
                rw.AddRenderer(r)
                self.view_renderers.append(r)
            self.sync_viewports()
        self.plotter.render()
        self.log(f"Viewports: {mode}")

    def sync_viewports(self):
        if not getattr(self, "view_renderers", None):
            return
        main = self.plotter.renderer
        props = main.GetViewProps()
        props.InitTraversal()
        items = [props.GetNextProp() for _ in range(props.GetNumberOfItems())]
        for r in self.view_renderers:
            r.RemoveAllViewProps()
            for p in items:
                if p is not None and p.GetVisibility():
                    r.AddViewProp(p)
            r.ResetCamera()
