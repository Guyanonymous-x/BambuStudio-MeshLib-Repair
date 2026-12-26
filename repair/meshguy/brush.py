"""Brush painting in the 3D view: face selection and sculpting.

Left-drag paints with the current brush. Alt+left-drag (or the middle/right
buttons and the wheel) still move the camera while a brush is on.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import ops

SELECT_MODES = ("Select", "Deselect")
SCULPT_MODES = ("Smooth", "Inflate", "Deflate", "Flatten")
PAINT_MODES = ("Paint",)
SHAPE_MODES = ("Box", "Lasso")
MODES = SELECT_MODES + SCULPT_MODES + PAINT_MODES + SHAPE_MODES
SEL_COLOR = "#ff8c1a"


class MeshCache:
    """Per-mesh lookup structures, rebuilt whenever the mesh object changes."""

    def __init__(self, mesh):
        self.mesh_id = id(mesh)
        v, f = ops.to_numpy(mesh)
        self.v = v.astype(np.float64)
        self.f = f.astype(np.int64)
        nf, nv = len(f), len(v)
        tri = self.v[self.f]
        self.cent = tri.mean(axis=1)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1)
        ln[ln == 0] = 1
        self.fn = n / ln[:, None]
        self.ftree = cKDTree(self.cent)
        self.vtree = cKDTree(self.v)
        # face adjacency through shared edges
        e = np.concatenate([self.f[:, [0, 1]], self.f[:, [1, 2]], self.f[:, [2, 0]]])
        e.sort(axis=1)
        fid = np.tile(np.arange(nf), 3)
        key = e[:, 0] * np.int64(nv) + e[:, 1]
        order = np.argsort(key, kind="stable")
        ks, fs = key[order], fid[order]
        same = ks[1:] == ks[:-1]
        self.pa, self.pb = fs[:-1][same], fs[1:][same]
        self.nf = nf
        # vertex adjacency (for smoothing)
        vi = np.concatenate([e[:, 0], e[:, 1]])
        vj = np.concatenate([e[:, 1], e[:, 0]])
        A = sparse.csr_matrix((np.ones(len(vi)), (vi, vj)), shape=(nv, nv))
        A.data[:] = 1.0
        deg = np.asarray(A.sum(axis=1)).ravel()
        deg[deg == 0] = 1
        self.L = sparse.diags(1.0 / deg) @ A  # row-normalised: neighbour average

    # ---- selection helpers
    def faces_in_brush(self, hit_face, p, r, through=False):
        cand = np.array(self.ftree.query_ball_point(p, r), dtype=np.int64)
        if hit_face >= 0 and hit_face not in set(cand.tolist()):
            cand = np.append(cand, hit_face)
        if through or len(cand) < 2:
            return cand
        inc = np.zeros(self.nf, bool)
        inc[cand] = True
        k = inc[self.pa] & inc[self.pb]
        loc = -np.ones(self.nf, np.int64)
        loc[cand] = np.arange(len(cand))
        g = sparse.coo_matrix((np.ones(k.sum()), (loc[self.pa[k]], loc[self.pb[k]])), shape=(len(cand),) * 2)
        _, lab = connected_components(g, directed=False)
        return cand[lab == lab[loc[hit_face]]] if hit_face >= 0 else cand

    def grow(self, m):
        out = m.copy()
        out[self.pa[m[self.pb]]] = True
        out[self.pb[m[self.pa]]] = True
        return out

    def shrink(self, m):
        out = m.copy()
        out[self.pa[~m[self.pb]]] = False
        out[self.pb[~m[self.pa]]] = False
        # faces on an open border (fewer than 3 neighbours) also shrink away
        cnt = np.bincount(np.concatenate([self.pa, self.pb]), minlength=self.nf)
        out[cnt < 3] = False
        return out

    def whole_parts(self, m):
        g = sparse.coo_matrix((np.ones(len(self.pa)), (self.pa, self.pb)), shape=(self.nf, self.nf))
        _, lab = connected_components(g, directed=False)
        return np.isin(lab, np.unique(lab[m]))

    def flood_smooth(self, m, max_angle_deg):
        """Grow the selection across neighbours until an edge sharper than max_angle."""
        cosl = np.cos(np.radians(max_angle_deg))
        ok = (self.fn[self.pa] * self.fn[self.pb]).sum(axis=1) >= cosl
        a, b = self.pa[ok], self.pb[ok]
        g = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(self.nf, self.nf))
        _, lab = connected_components(g, directed=False)
        return np.isin(lab, np.unique(lab[m]))

    def overhangs(self, angle_deg):
        """Faces pointing down more steeply than angle_deg from vertical need support."""
        return self.fn[:, 2] < -np.sin(np.radians(90 - angle_deg))


class BrushController:
    def __init__(self, win):
        self.win = win
        self.mode = None            # None = brush off
        self.radius = 3.0
        self.strength = 0.5
        self.through = False
        self.caches: dict[int, MeshCache] = {}
        self.stroke_obj = None
        self.point_callback = None
        self.paint_rgb = (220, 40, 40)
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        # Observe the interactor itself at high priority (runs before whatever camera
        # style pyvista installs); setting the abort flag stops the camera from moving.
        self.iren = iren = win.plotter.iren.interactor
        self.tags = {
            "down": iren.AddObserver("LeftButtonPressEvent", self._down, 10.0),
            "up": iren.AddObserver("LeftButtonReleaseEvent", self._up, 10.0),
            "move": iren.AddObserver("MouseMoveEvent", self._move, 10.0),
        }
        self.cursor = None

    def _consume(self, which):
        self.iren.GetCommand(self.tags[which]).SetAbortFlag(1)

    # ---- caches
    def cache(self, o) -> MeshCache:
        c = self.caches.get(o.uid)
        if c is None or c.mesh_id != id(o.mesh):
            o.mesh = ops.packed(o.mesh)
            c = MeshCache(o.mesh)
            self.caches[o.uid] = c
        return c

    def forget(self, uid=None):
        if uid is None:
            self.caches.clear()
        else:
            self.caches.pop(uid, None)

    # ---- on / off
    def set_mode(self, mode):
        self.mode = mode if mode in MODES else None
        if self.mode is None:
            self._hide_cursor()
        self.win.plotter.render()

    @property
    def active(self):
        return self.mode is not None

    # ---- events
    def _pick(self):
        x, y = self.iren.GetEventPosition()
        ren = self.win.plotter.renderer
        if not self.picker.Pick(x, y, 0, ren):
            return None
        actor = self.picker.GetActor()
        uid = getattr(actor, "_mg_uid", None) if actor is not None else None
        if uid is None:
            # pyvista may hand back a different python wrapper: look it up
            for k, acts in self.win.actors.items():
                if acts and acts[0] is actor or (acts and actor is not None and acts[0].GetAddressAsString("vtkActor") == actor.GetAddressAsString("vtkActor")):
                    uid = k
                    break
        if uid is None:
            return None
        o = self.win._obj(uid)
        if o is None:
            return None
        return o, self.picker.GetCellId(), np.array(self.picker.GetPickPosition())

    def _alt(self):
        return bool(self.iren.GetAltKey())

    def _down(self, obj, ev):
        self.click_pos = self.iren.GetEventPosition()
        if not self.active or self._alt():
            return  # camera handles it
        if self.mode in SHAPE_MODES:  # rubber-band box / lasso selection
            self._consume("down")
            self.shape_pts = [self.iren.GetEventPosition()]
            self.shape_ctrl = bool(self.iren.GetControlKey())
            self._shape_overlay()
            return
        hit = self._pick()
        if hit is None:
            return  # clicked empty space: rotate as normal
        o = hit[0]
        if o.mesh is None:
            return  # point clouds are not painted or sculpted
        self._consume("down")
        self.win.push_undo()
        self.stroke_obj = o
        c = self.cache(o)
        if self.mode in PAINT_MODES:
            if o.colors is None or len(o.colors) != len(c.v):
                from PySide6.QtGui import QColor
                q = QColor(o.color)
                o.colors = np.tile(np.array([q.red(), q.green(), q.blue()], np.uint8), (len(c.v), 1))
            else:
                o.colors = o.colors.copy()  # undo keeps the old array
            o.face_sel = None
            o.scalars = None
            self.win._draw(o)
        elif self.mode in SELECT_MODES:
            if o.face_sel is None or len(o.face_sel) != c.nf:
                o.face_sel = np.zeros(c.nf, bool)
                o.scalars = None
                self.win._draw(o)
            else:
                o.face_sel = o.face_sel.copy()  # undo keeps the old array
        else:
            self.work_v = c.v.copy()
            o.scalars = None
            if o.face_sel is not None:
                o.face_sel = None
            self.win._draw(o)
        self._apply(hit)

    def _shape_poly(self):
        pts = np.array(self.shape_pts, float)
        if self.mode == "Box" and len(pts) >= 2:
            (x0, y0), (x1, y1) = pts[0], pts[-1]
            return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return pts

    def _shape_overlay(self):
        poly = self._shape_poly()
        if getattr(self, "shape_actor", None) is None:
            self.shape_pd = vtk.vtkPolyData()
            mapper = vtk.vtkPolyDataMapper2D()
            mapper.SetInputData(self.shape_pd)
            self.shape_actor = vtk.vtkActor2D()
            self.shape_actor.SetMapper(mapper)
            self.shape_actor.GetProperty().SetColor(1.0, 0.85, 0.35)
            self.shape_actor.GetProperty().SetLineWidth(1.5)
            self.win.plotter.renderer.AddActor2D(self.shape_actor)
        pts = vtk.vtkPoints()
        for x, y in poly:
            pts.InsertNextPoint(float(x), float(y), 0)
        lines = vtk.vtkCellArray()
        n = len(poly)
        if n >= 2:
            lines.InsertNextCell(n + 1)
            for i in range(n):
                lines.InsertCellPoint(i)
            lines.InsertCellPoint(0)
        self.shape_pd.SetPoints(pts)
        self.shape_pd.SetLines(lines)
        self.shape_pd.Modified()
        self.shape_actor.SetVisibility(True)
        self.win.plotter.render()

    def _move(self, obj, ev):
        if getattr(self, "shape_pts", None):
            self._consume("move")
            self.shape_pts.append(self.iren.GetEventPosition())
            self._shape_overlay()
            return
        if self.stroke_obj is not None:
            self._consume("move")
            hit = self._pick()
            if hit is not None and hit[0] is self.stroke_obj:
                self._apply(hit)
            return
        if self.active:
            hit = self._pick()
            self._show_cursor(hit[2] if hit else None)

    def _up(self, obj, ev):
        if getattr(self, "shape_pts", None):
            self._consume("up")
            poly = self._shape_poly()
            self.shape_pts = None
            if getattr(self, "shape_actor", None) is not None:
                self.shape_actor.SetVisibility(False)
            if len(poly) >= 3 and np.ptp(poly[:, 0]) > 2 and np.ptp(poly[:, 1]) > 2:
                self.win.shape_select(poly, remove=self.shape_ctrl)
            self.win.plotter.render()
            return
        if self.stroke_obj is None:
            # a click without dragging selects the object under the mouse
            x, y = self.iren.GetEventPosition()
            cx, cy = getattr(self, "click_pos", (-99, -99))
            if abs(x - cx) + abs(y - cy) <= 3:
                hit = self._pick()
                if hit and self.point_callback is not None:
                    self.point_callback(hit[0], hit[2])  # tools that ask for points on a model
                    return
                self.win.object_clicked(hit[0] if hit else None)
            return
        self._consume("up")
        o = self.stroke_obj
        self.stroke_obj = None
        if self.mode in SCULPT_MODES:
            c = self.cache(o)
            o.mesh = ops.from_numpy(self.work_v, c.f)  # same vertices, so colours stay valid
            self.forget(o.uid)
            self.win.log(f"{self.mode} brush on {o.name}")
        elif self.mode in PAINT_MODES:
            self.win.log(f"Painted colour on {o.name}")
        else:
            self.win.selection_painted(o)
        self.win._update_totals()

    # ---- painting
    def _apply(self, hit):
        o, cell, p = hit
        c = self.cache(o)
        r = self.radius
        if self.mode in PAINT_MODES:
            faces = c.faces_in_brush(cell, p, r, self.through)
            idx = np.unique(c.f[faces].ravel())
            o.colors[idx] = np.asarray(self.paint_rgb, np.uint8)
            acts = self.win.actors.get(o.uid)
            if acts:
                arr = acts[0].GetMapper().GetInput().GetPointData().GetArray("RGB")
                if arr is not None:
                    from vtk.util.numpy_support import vtk_to_numpy
                    vtk_to_numpy(arr)[:] = o.colors
                    arr.Modified()
                    self.win.plotter.render()
        elif self.mode in SELECT_MODES:
            faces = c.faces_in_brush(cell, p, r, self.through)
            o.face_sel[faces] = self.mode == "Select"
            self._push_sel(o)
        else:
            idx = np.array(c.vtree.query_ball_point(p, r), dtype=np.int64)
            if idx.size == 0:
                return
            v = self.work_v
            d = np.linalg.norm(v[idx] - p, axis=1) / r
            w = (1 - d * d) ** 2 * self.strength  # smooth falloff to the brush edge
            if self.mode == "Smooth":
                avg = c.L[idx] @ v
                v[idx] += (avg - v[idx]) * w[:, None]
            elif self.mode in ("Inflate", "Deflate"):
                n = self._vnormals(c, v, idx)
                sgn = 1 if self.mode == "Inflate" else -1
                v[idx] += n * (sgn * w * r * 0.05)[:, None]
            elif self.mode == "Flatten":
                pts = v[idx]
                ctr = pts.mean(axis=0)
                nrm = np.linalg.svd(pts - ctr, full_matrices=False)[2][2]
                v[idx] -= np.outer(((pts - ctr) @ nrm) * w, nrm)
            self._push_points(o, v)

    def _vnormals(self, c, v, idx):
        # average normals of the faces around each vertex (approximate, from cached faces)
        fids = c.ftree.query_ball_point(v[idx], self.radius * 0.5 + 1e-9)
        tri = v[c.f]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        out = np.zeros((len(idx), 3))
        for k, fl in enumerate(fids):
            if fl:
                out[k] = fn[fl].sum(axis=0)
        ln = np.linalg.norm(out, axis=1)
        ln[ln == 0] = 1
        return out / ln[:, None]

    def _push_sel(self, o):
        acts = self.win.actors.get(o.uid)
        if not acts:
            return
        pd = acts[0].GetMapper().GetInput()
        arr = pd.GetCellData().GetArray("sel")
        if arr is None:
            return
        from vtk.util.numpy_support import vtk_to_numpy
        vtk_to_numpy(arr)[:] = o.face_sel.astype(np.uint8)
        arr.Modified()
        self.win.plotter.render()

    def _push_points(self, o, v):
        acts = self.win.actors.get(o.uid)
        if not acts:
            return
        pd = acts[0].GetMapper().GetInput()
        from vtk.util.numpy_support import vtk_to_numpy
        vtk_to_numpy(pd.GetPoints().GetData())[:] = v.astype(np.float32)
        pd.GetPoints().Modified()
        pd.Modified()
        self.win.plotter.render()

    # ---- cursor
    def _show_cursor(self, p):
        if p is None:
            self._hide_cursor()
            self.win.plotter.render()
            return
        if self.cursor is None:
            s = pv.Sphere(radius=1.0, theta_resolution=24, phi_resolution=12)
            self.cursor = self.win.plotter.add_mesh(s, color="white", style="wireframe", opacity=0.35,
                                                    pickable=False, name="brush_cursor", line_width=1)
        self.cursor.SetVisibility(True)
        self.cursor.SetScale(self.radius)
        self.cursor.SetPosition(*p)
        self.win.plotter.render()

    def _hide_cursor(self):
        if self.cursor is not None:
            self.cursor.SetVisibility(False)
