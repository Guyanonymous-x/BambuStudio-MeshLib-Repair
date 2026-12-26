"""MeshGuy main window (Qt + VTK viewer, MeshLib geometry)."""
from __future__ import annotations

import os
import sys
import time
import traceback
from dataclasses import dataclass, field

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from pyvistaqt import QtInteractor

from . import ops, fileio, healer, tools, tools2, tools3, tools4
from .ui_extra import ExtraMixin
from .ui_improve import ImproveMixin
from .brush import BrushController, MODES as BRUSH_MODES, SEL_COLOR

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(APP_DIR)
SETTINGS_FILE = os.path.join(ROOT_DIR, "settings", "MeshGuy.ini")

PALETTE = ["#4f9be8", "#e8a54f", "#6cc26c", "#d66bd6", "#e86060", "#5fd0c8", "#c8c85f", "#9a8cf0"]
QUALITIES = ["draft", "normal", "fine", "ultra"]


# ------------------------------------------------------------------ data
@dataclass
class Obj:
    name: str
    mesh: object
    color: str
    visible: bool = True
    scalars: np.ndarray | None = None      # per-vertex colour map
    scalar_label: str = ""
    overlay: str = ""                       # "" | "selfint" | "holes"
    face_sel: np.ndarray | None = None      # brush-selected faces (packed order)
    colors: np.ndarray | None = None        # per-vertex RGB (packed order)
    cloud: object = None                    # tools3.Cloud for point-cloud objects (mesh is None)
    lines: object = None                    # tools4.Lines for polyline objects
    vol: object = None                      # tools4.Volume for voxel objects
    pt_sel: np.ndarray | None = None        # selected points of a cloud
    uid: int = field(default_factory=lambda: Obj._next())

    _counter = 0

    @staticmethod
    def _next():
        Obj._counter += 1
        return Obj._counter

    def clone_state(self):
        return Obj(self.name, self.mesh, self.color, self.visible, self.scalars, self.scalar_label,
                   self.overlay, self.face_sel, self.colors, self.cloud, self.lines, self.vol, self.pt_sel, self.uid)


def to_polydata(mesh) -> pv.PolyData:
    v, f = ops.to_numpy(mesh)
    cells = np.empty((len(f), 4), dtype=np.int64)
    cells[:, 0] = 3
    cells[:, 1:] = f
    return pv.PolyData(v.astype(np.float32), cells.ravel())


# ------------------------------------------------------------------ worker
class Worker(QtCore.QThread):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    log = QtCore.Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.log.emit))
        except Exception as e:
            self.failed.emit(f"{e}\n\n{traceback.format_exc(limit=4)}")


def dspin(val, lo, hi, step=0.1, dec=2, suffix=" mm"):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(val)
    w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


def combo(items, current=None):
    w = QtWidgets.QComboBox()
    w.addItems(items)
    if current:
        w.setCurrentText(current)
    return w


def note(text):
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: palette(mid); font-size: 11px;")
    return lab


# ------------------------------------------------------------------ main window
class MainWindow(ImproveMixin, ExtraMixin, QtWidgets.QMainWindow):
    def __init__(self, files=()):
        super().__init__()
        os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
        self.settings = QtCore.QSettings(SETTINGS_FILE, QtCore.QSettings.IniFormat)
        self.setWindowTitle("MeshGuy")
        self.setAcceptDrops(True)
        self.objs: list[Obj] = []
        self.actors: dict[int, list] = {}
        self.undo_stack: list = []
        self.redo_stack: list = []
        self.worker = None
        self.last_dir = self.settings.value("last_dir", os.path.expanduser("~"))

        self._build_view()
        self._build_object_panel()
        self._build_tools()
        self._build_menus()
        self.add_improve_pages()
        self.status = self.statusBar()
        self.gpu_label = QtWidgets.QLabel(ops.gpu_status())
        self.status.addPermanentWidget(self.gpu_label)
        self.resize(1500, 900)
        g = self.settings.value("geometry")
        if g is not None:
            self.restoreGeometry(g)
        QtCore.QTimer.singleShot(50, lambda: self.open_files(list(files)) if files else None)

    # ---------------------------------------------------------- layout
    def _build_view(self):
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#2b2d31", top="#45484f")
        self.plotter.add_axes()
        self.plotter.enable_anti_aliasing("ssaa")
        self.setCentralWidget(self.plotter.interactor)
        self.show_edges = False
        self.show_bed = self.settings.value("show_bed", "true") == "true"
        self.bed_size = float(self.settings.value("bed_size", 256))
        self.bed_actors = []
        self._draw_bed()
        self.brush = BrushController(self)
        esc = QtGui.QShortcut(QtGui.QKeySequence(Qt.Key_Escape), self)
        esc.setContext(Qt.ApplicationShortcut)
        esc.activated.connect(lambda: (self.brush_off(), self.stop_handles(), setattr(self.brush, "point_callback", None)))
        self.clipboard = []
        self.paste_count = 0
        self.handle_mode = None
        self.handle_widget = None
        self.handle_uids = []
        self.measure_widget = None
        self.angle_widget = None
        self.extra_actors = []
        self.plane_preview = None

    def _draw_bed(self):
        for a in self.bed_actors:
            self.plotter.remove_actor(a)
        self.bed_actors = []
        if not self.show_bed:
            return
        s = self.bed_size
        plane = pv.Plane(center=(0, 0, -0.01), direction=(0, 0, 1), i_size=s, j_size=s,
                         i_resolution=int(s // 16), j_resolution=int(s // 16))
        self.bed_actors.append(self.plotter.add_mesh(plane, color="#3b3e45", show_edges=True,
                                                     edge_color="#55585f", pickable=False, opacity=0.8))

    def _build_object_panel(self):
        dock = QtWidgets.QDockWidget("Objects", self)
        dock.setObjectName("objects")
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.list = QtWidgets.QListWidget()
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self._selection_changed)
        self.list.itemChanged.connect(self._item_changed)
        self.list.itemDoubleClicked.connect(lambda it: self.list.editItem(it))
        lay.addWidget(self.list, 2)
        row = QtWidgets.QHBoxLayout()
        for text, fn in [("Colour", self.pick_color), ("Duplicate", self.duplicate), ("Delete", self.delete_selected)]:
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        row2 = QtWidgets.QHBoxLayout()
        for text, fn in [("Merge", self.merge_selected), ("Split parts", self.split_selected),
                         ("Clear colours", self.clear_overlays)]:
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row2.addWidget(b)
        lay.addLayout(row2)
        self.info = QtWidgets.QTextBrowser()
        lay.addWidget(self.info, 1)
        self.log_box = QtWidgets.QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(500)
        lay.addWidget(QtWidgets.QLabel("Log"))
        lay.addWidget(self.log_box, 1)
        dock.setWidget(w)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    def _build_tools(self):
        dock = QtWidgets.QDockWidget("Tools", self)
        dock.setObjectName("tools")
        self.toolbox = QtWidgets.QToolBox()
        self.toolbox.setMinimumWidth(330)
        self.healer_page = self._tool_healer()
        self.toolbox.addItem(self.healer_page, "Mesh Healer")
        self.toolbox.addItem(self._tool_repair(), "Inspect && Repair (single tools)")
        self.toolbox.addItem(self._tool_repair_more(), "More Repair Tools")
        self.brush_page = self._tool_brush()
        self.toolbox.addItem(self.brush_page, "Select && Sculpt (brush)")
        self.toolbox.addItem(self._tool_boolean(), "Booleans")
        self.cut_page = self._tool_cut()
        self.toolbox.addItem(self.cut_page, "Cut && Split")
        self.toolbox.addItem(self._tool_offset(), "Offset, Thicken && Hollow")
        self.toolbox.addItem(self._tool_density(), "Simplify, Remesh && Smooth")
        self.toolbox.addItem(self._tool_transform(), "Move, Rotate && Scale")
        self.toolbox.addItem(self._tool_measure(), "Measure && Compare")
        self.toolbox.addItem(self._tool_create(), "Create Shapes && Text")
        self.toolbox.addItem(self._tool_edit_more(), "Extrude, Section && Export Points")
        self.toolbox.addItem(self._tool_lattice(), "Lattice && Deform")
        self.toolbox.addItem(self._tool_arrange(), "Segment, Place, Arrange && Nest")
        self.toolbox.addItem(self._tool_colors(), "Colours")
        self.toolbox.addItem(self._tool_points(), "Point Clouds")
        self.toolbox.addItem(self._tool_relief(), "Height Maps && Lithophanes")
        self.toolbox.addItem(self._tool_cnc(), "CNC Toolpaths (G-code)")
        self.add_extra_pages()
        self.toolbox.currentChanged.connect(self._page_changed)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.toolbox)
        dock.setWidget(scroll)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def _form(self):
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        f.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        return w, f

    def _btn(self, form, text, fn, tip=""):
        b = QtWidgets.QPushButton(text)
        b.clicked.connect(fn)
        if tip:
            b.setToolTip(tip)
        form.addRow(b)
        return b

    # ---- tool pages
    def _tool_repair(self):
        w, f = self._form()
        f.addRow(note("Select objects in the list (Ctrl/Shift for several). Tools act on every selected object."))
        self._btn(f, "Analyse (full report)", self.analyse_selected)
        self._btn(f, "Show self-intersections (red)", lambda: self.set_overlay("selfint"))
        self._btn(f, "Show holes (red outlines)", lambda: self.set_overlay("holes"))
        f.addRow(QtWidgets.QLabel("<b>Fix</b>"))
        self._btn(f, "Auto repair (recommended)", lambda: self.run_each("Auto repair", ops.auto_repair, pass_log=True),
                  "Degenerate triangles, holes, self-intersections and tiny loose bits, in that order.")
        self._btn(f, "Fill holes", lambda: self.run_each("Fill holes", ops.fill_holes))
        self.si_method = combo(["local (keep detail)", "voxel (always works)"])
        f.addRow("Self-intersection fix", self.si_method)
        self._btn(f, "Fix self-intersections", lambda: self.run_each(
            "Fix self-intersections", lambda m: ops.fix_self_intersections(
                m, self.quality(), "local" if self.si_method.currentIndex() == 0 else "voxel")))
        self._btn(f, "Fix degenerate / sliver triangles", lambda: self.run_each("Fix degeneracies", ops.fix_degeneracies))
        self.small_pct = dspin(1.0, 0.001, 50, 0.5, 3, " %")
        f.addRow("Loose part size below", self.small_pct)
        self._btn(f, "Remove small loose parts", lambda: self.run_each(
            "Remove small parts", lambda m: ops.remove_small_parts(m, self.small_pct.value() / 100)))
        self._btn(f, "Flip normals (inside-out)", lambda: self.run_each("Flip normals", ops.flip_normals))
        self.quality_box = combo(QUALITIES, self.settings.value("quality", "fine"))
        self.quality_box.currentTextChanged.connect(lambda t: self.settings.setValue("quality", t))
        f.addRow("Voxel quality", self.quality_box)
        self._btn(f, "Make watertight (rebuild surface)", lambda: self.run_each(
            "Make watertight", lambda m: ops.make_watertight(m, self.quality())),
            "Rebuilds the whole surface through voxels. Always closed and printable; detail smaller than the voxel is lost.")
        f.addRow(note("Voxel quality applies to every voxel tool (watertight, offset, thicken, hollow). "
                      "'ultra' is slow and memory hungry on big models."))
        return w

    def _page_changed(self, i):
        page = self.toolbox.widget(i)
        if page is self.cut_page:
            self._update_plane_preview()
        else:
            self._hide_plane_preview()
        if page is not self.brush_page:
            self.brush_off()
        if page is self.healer_page:
            self.heal_sync_object(force=True)
        else:
            self.heal_leave()

    # ================================================================ Mesh Healer
    CHIP_OK, CHIP_BAD, CHIP_OFF = "#2e9e3a", "#d64545", "#4a4d55"

    def _chip(self):
        b = QtWidgets.QPushButton("–")
        b.setFixedWidth(64)
        b.setToolTip("Click to highlight these in the view")
        self._chip_style(b, None)
        return b

    def _chip_style(self, b, ok):
        col = self.CHIP_OFF if ok is None else (self.CHIP_OK if ok else self.CHIP_BAD)
        b.setStyleSheet(f"QPushButton {{ background:{col}; color:white; border-radius:4px; padding:3px; "
                        f"font-family: Consolas, monospace; }}")

    def _tool_healer(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QFormLayout()
        self.h_obj = QtWidgets.QComboBox()
        self.h_obj.activated.connect(lambda *_: self.heal_inspect())
        top.addRow("Object", self.h_obj)
        row = QtWidgets.QHBoxLayout()
        self.h_res = dspin(0.5, 0.001, 100, 0.05, 3)
        row.addWidget(self.h_res, 1)
        b = QtWidgets.QPushButton("Auto")
        b.setToolTip("Suggest a resolution from the model size")
        b.clicked.connect(self.heal_auto_settings)
        row.addWidget(b)
        top.addRow("Repair resolution", row)
        lay.addLayout(top)
        self.h_dev = QtWidgets.QCheckBox("Show deviation map after repair")
        lay.addWidget(self.h_dev)

        modes = QtWidgets.QHBoxLayout()
        self.h_local = QtWidgets.QPushButton("Local Repair")
        self.h_autob = QtWidgets.QPushButton("Auto Repair")
        self.h_mode = QtWidgets.QButtonGroup(self)
        for i, b in enumerate((self.h_local, self.h_autob)):
            b.setCheckable(True)
            b.setMinimumHeight(40)
            self.h_mode.addButton(b, i)
            modes.addWidget(b)
        self.h_local.setChecked(True)
        self.h_local.setToolTip("Fix only the problem types ticked below; the rest of the surface is untouched.")
        self.h_autob.setToolTip("Rebuild the whole surface at the repair resolution: always closed and printable, "
                                "detail smaller than the resolution is smoothed.")
        self.h_mode.idClicked.connect(self._heal_mode_changed)
        lay.addLayout(modes)

        head = QtWidgets.QHBoxLayout()
        head.addWidget(QtWidgets.QLabel("<b>Inspect and Repair</b>"), 1)
        self.h_adv = QtWidgets.QCheckBox("Advanced mode")
        head.addWidget(self.h_adv)
        lay.addLayout(head)

        grid = QtWidgets.QGridLayout()
        self.h_checks, self.h_chips = {}, {}
        rows = [("parts", "Disconnected parts", ("Large", "Small")), ("holes", "Holes", ("Large", "Small")),
                ("selfint", "Self-intersections", ("",)), ("flipped", "Flipped normals", ("",)),
                ("degenerate", "Zero-area triangles", ("",)), ("tunnels", "Small tunnels", ("",))]
        for r, (key, label, chips) in enumerate(rows):
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(key in ("parts", "holes", "selfint"))
            self.h_checks[key] = cb
            grid.addWidget(cb, r, 0)
            self.h_chips[key] = []
            for j, cl in enumerate(chips):
                if cl:
                    grid.addWidget(QtWidgets.QLabel(cl), r, 1 + 2 * j, alignment=Qt.AlignRight)
                chip = self._chip()
                chip.clicked.connect(lambda _=False, k=key, j=j: self.heal_highlight(k, j))
                self.h_chips[key].append(chip)
                grid.addWidget(chip, r, 2 + 2 * j if cl else 4)
        lay.addLayout(grid)

        self.h_advbox = QtWidgets.QGroupBox("Advanced settings")
        af = QtWidgets.QFormLayout(self.h_advbox)
        self.h_small_part = dspin(5, 0.001, 1e4, 0.5, 3)
        af.addRow("Small part if smaller than", self.h_small_part)
        self.h_small_hole = dspin(10, 0.001, 1e5, 1, 3)
        af.addRow("Small hole if perimeter under", self.h_small_hole)
        self.h_tunnel = dspin(10, 0.001, 1e5, 1, 3)
        af.addRow("Small tunnel if loop under", self.h_tunnel)
        self.h_aspect = dspin(10000, 10, 1e9, 1000, 0, "")
        af.addRow("Zero-area if aspect ratio over", self.h_aspect)
        self.h_advbox.setVisible(False)
        self.h_adv.toggled.connect(self.h_advbox.setVisible)
        lay.addWidget(self.h_advbox)

        btns = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Inspect again")
        b.clicked.connect(lambda: self.heal_inspect())
        btns.addWidget(b)
        self.h_repair = QtWidgets.QPushButton("Repair Selected")
        self.h_repair.setMinimumHeight(34)
        self.h_repair.setStyleSheet("QPushButton { background:#2f6fd0; color:white; border-radius:4px; }"
                                    "QPushButton:disabled { background:#3a3d43; color:#888; }")
        self.h_repair.clicked.connect(self.heal_repair)
        btns.addWidget(self.h_repair, 2)
        lay.addLayout(btns)

        lay.addWidget(QtWidgets.QLabel("<b>Selection</b>"))
        sel = QtWidgets.QHBoxLayout()
        self.h_keep_sel = QtWidgets.QCheckBox("Save selection on exit")
        self.h_keep_sel.setToolTip("Keep the highlighted faces as a brush selection when you leave the Healer")
        sel.addWidget(self.h_keep_sel, 1)
        b = QtWidgets.QPushButton("Delete Selection")
        b.setToolTip("Delete the highlighted faces (then use Holes → Repair to close the gap)")
        b.clicked.connect(self.heal_delete_selection)
        sel.addWidget(b)
        lay.addLayout(sel)

        lay.addWidget(QtWidgets.QLabel("<b>Printability checks</b>"))
        pg = QtWidgets.QGridLayout()
        self.h_thin = QtWidgets.QCheckBox("Thin walls")
        self.h_under = QtWidgets.QCheckBox("Undercuts / overhangs")
        for r, (key, cb) in enumerate((("thin", self.h_thin), ("undercuts", self.h_under))):
            self.h_checks[key] = cb
            cb.toggled.connect(lambda on, k=key: self.heal_inspect(only=(k,)) if on else self._heal_clear_chip(k))
            pg.addWidget(cb, r, 0)
            chip = self._chip()
            chip.clicked.connect(lambda _=False, k=key: self.heal_highlight(k, 0))
            self.h_chips[key] = [chip]
            pg.addWidget(chip, r, 2)
        self.h_minwall = dspin(0.8, 0.01, 100, 0.1, 2)
        pg.addWidget(self.h_minwall, 0, 1)
        self.h_udir = combo(["+Z (print up)", "-Z", "+X", "-X", "+Y", "-Y"])
        pg.addWidget(self.h_udir, 1, 1)
        lay.addLayout(pg)
        b = QtWidgets.QPushButton("Fill undercuts with vertical walls")
        b.clicked.connect(lambda: self.heal_repair(only={"undercuts"}))
        lay.addWidget(b)

        self.h_restart = QtWidgets.QCheckBox("Restart on mesh selection change")
        self.h_restart.setChecked(True)
        lay.addWidget(self.h_restart)
        lay.addWidget(note("The Healer re-inspects automatically when you pick a different object in the list."))
        lay.addStretch(1)
        self.heal_uid = None
        self.heal_result = None
        self.heal_hl = False
        return w

    def _heal_mode_changed(self, i):
        auto = i == 1
        for k in ("parts", "holes", "selfint", "flipped", "degenerate", "tunnels"):
            self.h_checks[k].setEnabled(not auto)
        self.h_repair.setText("Auto Repair (rebuild at resolution)" if auto else "Repair Selected")

    def _heal_clear_chip(self, k):
        for c in self.h_chips[k]:
            c.setText("–")
            self._chip_style(c, None)

    def heal_settings(self):
        dirs = {"+Z": (0, 0, 1), "-Z": (0, 0, -1), "+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0)}
        return {"resolution": self.h_res.value(), "small_part": self.h_small_part.value(),
                "small_hole": self.h_small_hole.value(), "tunnel_len": self.h_tunnel.value(),
                "min_wall": self.h_minwall.value(), "aspect": self.h_aspect.value(),
                "undercut_dir": dirs[self.h_udir.currentText().split()[0]]}

    def heal_auto_settings(self):
        o = self._obj(self.h_obj.currentData())
        if o is None:
            return
        d = healer.defaults(o.mesh)
        self.h_res.setValue(d["resolution"])
        self.h_small_part.setValue(d["small_part"])
        self.h_small_hole.setValue(d["small_hole"])
        self.h_tunnel.setValue(d["tunnel_len"])

    def heal_sync_object(self, force=False):
        """Follow the list selection (when 'restart on selection change' is on)."""
        if self.toolbox.currentWidget() is not self.healer_page:
            return
        sel = self.selected()
        target = sel[0].uid if sel else (self.h_obj.currentData() if self.h_obj.count() else None)
        if target is None:
            return
        changed = target != self.heal_uid
        if changed and not force and not self.h_restart.isChecked():
            return
        i = self.h_obj.findData(target)
        if i >= 0:
            self.h_obj.setCurrentIndex(i)
        if changed or force or self.heal_result is None:
            if changed:
                self.heal_leave()
                self.heal_uid = target
                self.heal_auto_settings()
            self.heal_inspect()

    def heal_inspect(self, only=None):
        o = self._obj(self.h_obj.currentData())
        if o is None:
            return
        if self.heal_uid != o.uid:
            self.heal_leave()
            self.heal_uid = o.uid
            self.heal_auto_settings()
        which = list(only) if only else [k for k in ("parts", "holes", "selfint", "flipped", "degenerate", "tunnels")]
        if not only:
            which += [k for k in ("thin", "undercuts") if self.h_checks[k].isChecked()]
        s = self.heal_settings()
        orig = o.mesh
        mesh = ops.copy(orig)  # the job works on its own copy (MeshLib caches are not thread-safe)

        def done(r):
            if self._obj(o.uid) is None:
                return
            if o.mesh is orig:
                o.mesh = ops.packed(orig)  # same face order the masks refer to
            if only and self.heal_result is not None and self.heal_result.get("nf") == r["nf"]:
                self.heal_result.update(r)
            else:
                self.heal_result = r
            self._heal_show()

        self.run_job("Inspect", lambda log: healer.inspect(mesh, s, which, log), done)

    def _heal_show(self):
        r = self.heal_result or {}
        for k, chips in self.h_chips.items():
            if k not in r:
                self._heal_clear_chip(k)
                continue
            val = r[k]
            if isinstance(val, tuple):
                large, small = val
                chips[0].setText(str(large))
                self._chip_style(chips[0], True if k == "parts" else large == 0)
                chips[1].setText(str(small))
                self._chip_style(chips[1], small == 0)
            else:
                chips[0].setText(f"{val:,}")
                self._chip_style(chips[0], val == 0)
        o = self._obj(self.heal_uid)
        if o is not None:
            problems = sum((v[1] if k == "parts" else sum(v)) if isinstance(v, tuple) else
                           (v if isinstance(v, int) and k != "nf" else 0) for k, v in r.items()
                           if not k.endswith("_mask") and k not in ("nf", "thin", "undercuts"))
            self.info.setHtml(f"<b>{o.name}</b><br>{r.get('nf', 0):,} triangles<br>" +
                              ("<span style='color:#3c3'>✔ No repair needed</span>" if problems == 0 else
                               f"<span style='color:#e55'>✘ {problems:,} problem item(s) found</span>"))

    def heal_highlight(self, key, j):
        o = self._obj(self.heal_uid)
        r = self.heal_result
        if o is None or r is None or key not in r:
            return
        o.scalars = None
        if key == "holes":
            o.overlay = "holes"
            o.face_sel = None
            self.heal_hl = False
        else:
            mask = r.get(f"{key}_mask")
            if mask is None:
                return
            if key == "parts" and j == 0:
                mask = ~mask  # large parts = everything that is not small
            o.overlay = ""
            o.face_sel = mask.copy() if len(mask) == o.mesh.topology.numValidFaces() else None
            self.heal_hl = o.face_sel is not None
        self._draw(o)
        self.plotter.render()

    def heal_leave(self):
        """Leaving the Healer (or switching object): drop highlights unless 'save selection' is on."""
        o = self._obj(self.heal_uid) if getattr(self, "heal_uid", None) else None
        if o is None:
            return
        changed = False
        if self.heal_hl and not self.h_keep_sel.isChecked():
            o.face_sel = None
            changed = True
        if o.overlay == "holes":
            o.overlay = ""
            changed = True
        self.heal_hl = False
        if changed:
            self._draw(o)
            self.plotter.render()

    def heal_delete_selection(self):
        o = self._obj(self.heal_uid)
        if o is None or o.face_sel is None or not o.face_sel.any():
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Click one of the red counts to highlight faces first.")
            return
        self.push_undo()
        n = int(o.face_sel.sum())
        o.mesh = healer.delete_selection(o.mesh, o.face_sel)
        o.face_sel = None
        self.heal_hl = False
        self.log(f"Healer: deleted {n:,} highlighted triangles from {o.name}")
        self.refresh_all()
        self.heal_inspect()

    def heal_repair(self, only=None):
        o = self._obj(self.h_obj.currentData())
        if o is None:
            return
        s = self.heal_settings()
        auto = self.h_mode.checkedId() == 1 and not only
        checks = set(only) if only else {k for k in ("parts", "holes", "selfint", "flipped", "degenerate", "tunnels")
                                         if self.h_checks[k].isChecked()}
        if not auto and not checks:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Tick at least one problem type to repair.")
            return
        original = ops.copy(o.mesh)
        want_dev = self.h_dev.isChecked()

        def job(log):
            m = healer.auto(original, s, log) if auto else healer.repair(original, checks, s, log)
            dev = ops.deviation(original, m) if want_dev else None
            return m, dev

        def done(res):
            m, dev = res
            self.push_undo()
            before = o.mesh.topology.numValidFaces()
            o.colors = tools3.carry_colors(o.mesh, o.colors, m)
            o.mesh, o.face_sel, o.overlay = m, None, ""
            o.scalars, o.scalar_label = (dev, "Deviation (mm)") if dev is not None else (None, "")
            self.heal_hl = False
            self.log(f"Healer ({'auto' if auto else 'local'}): {o.name} {before:,} → {m.topology.numValidFaces():,} triangles")
            if dev is not None:
                self.log(f"Deviation from original: max {np.nanmax(np.abs(dev)):.3f} mm, "
                         f"average {np.nanmean(np.abs(dev)):.4f} mm")
            self.refresh_all()
            QtCore.QTimer.singleShot(0, self.heal_inspect)

        self.run_job("Auto Repair" if auto else "Repair", job, done)

    def _tool_brush(self):
        w, f = self._form()
        f.addRow(note("Pick a brush, then left-drag on a model. Alt+left-drag, middle or right drag and the "
                      "wheel still move the camera. Esc turns the brush off."))
        self.brush_btns = QtWidgets.QButtonGroup(self)
        self.brush_btns.setExclusive(False)
        grid = QtWidgets.QGridLayout()
        for i, mode in enumerate(("Off",) + BRUSH_MODES):
            b = QtWidgets.QPushButton(mode)
            b.setCheckable(True)
            b.setChecked(mode == "Off")
            self.brush_btns.addButton(b, i)
            grid.addWidget(b, i // 3, i % 3)
        self.brush_btns.idClicked.connect(self._brush_clicked)
        f.addRow(grid)
        self.br_radius = dspin(3.0, 0.05, 500, 0.5)
        self.br_radius.valueChanged.connect(lambda v: setattr(self.brush, "radius", v))
        f.addRow("Brush radius", self.br_radius)
        self.br_strength = dspin(0.5, 0.01, 1.0, 0.05, 2, "")
        self.br_strength.valueChanged.connect(lambda v: setattr(self.brush, "strength", v))
        f.addRow("Sculpt strength", self.br_strength)
        self.br_through = QtWidgets.QCheckBox("Select through to hidden/back faces")
        self.br_through.toggled.connect(lambda v: setattr(self.brush, "through", v))
        f.addRow(self.br_through)
        f.addRow(QtWidgets.QLabel("<b>Change the selection</b>"))
        grid2 = QtWidgets.QGridLayout()
        cmds = [("All", lambda c, m: np.ones(c.nf, bool)), ("None", lambda c, m: np.zeros(c.nf, bool)),
                ("Invert", lambda c, m: ~m), ("Grow", lambda c, m: c.grow(m)), ("Shrink", lambda c, m: c.shrink(m)),
                ("Whole parts", lambda c, m: c.whole_parts(m))]
        for i, (t, fn) in enumerate(cmds):
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(lambda _=False, fn=fn, t=t: self.change_selection(t, fn))
            grid2.addWidget(b, i // 3, i % 3)
        f.addRow(grid2)
        self.flood_angle = dspin(30, 1, 180, 5, 0, " °")
        f.addRow("Sharp edge angle", self.flood_angle)
        self._btn(f, "Grow up to sharp edges", lambda: self.change_selection(
            "Grow to sharp edges", lambda c, m: c.flood_smooth(m, self.flood_angle.value())))
        self.over_angle = dspin(45, 1, 89, 5, 0, " °")
        f.addRow("Overhang angle", self.over_angle)
        self._btn(f, "Select overhangs (need support)", lambda: self.change_selection(
            "Overhangs", lambda c, m: c.overhangs(self.over_angle.value())))
        self._btn(f, "Select self-intersections", lambda: self.change_selection(
            "Self-intersections", self._sel_selfint))
        f.addRow(QtWidgets.QLabel("<b>Act on the selected area</b>"))
        grid3 = QtWidgets.QGridLayout()
        acts = [("Delete", lambda m, s: ops.delete_region(m, s)),
                ("Delete + fill", lambda m, s: ops.delete_region(m, s, fill=True)),
                ("Flatten", lambda m, s: ops.flatten_region(m, s))]
        for i, (t, fn) in enumerate(acts):
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(lambda _=False, fn=fn, t=t: self.run_region(t, fn, keep_sel=t == "Flatten"))
            grid3.addWidget(b, 0, i)
        b = QtWidgets.QPushButton("Separate")
        b.setToolTip("Cut the selected area out into a new object")
        b.clicked.connect(lambda: self.region_to_new(move=True))
        grid3.addWidget(b, 1, 0)
        b = QtWidgets.QPushButton("Copy out")
        b.setToolTip("Copy the selected area into a new object")
        b.clicked.connect(lambda: self.region_to_new(move=False))
        grid3.addWidget(b, 1, 1)
        f.addRow(grid3)
        self.rg_push = dspin(0.5, -100, 100, 0.1)
        f.addRow("Push / pull by", self.rg_push)
        self._btn(f, "Push / pull area along its normal", lambda: self.run_region(
            "Push/pull", lambda m, s: ops.push_region(m, s, self.rg_push.value()), keep_sel=True))
        self._btn(f, "Smooth area (uses Simplify page passes/strength)", lambda: self.run_region(
            "Smooth area", lambda m, s: ops.smooth_region(m, s, self.sm_iter.value(), self.sm_force.value()),
            keep_sel=True))
        self._btn(f, "Simplify area (uses Simplify page %)", lambda: self.run_region(
            "Simplify area", lambda m, s: ops.decimate_region(m, s, self.dec_pct.value())))
        self._btn(f, "Subdivide area (uses Simplify page edge length)", lambda: self.run_region(
            "Subdivide area", lambda m, s: ops.subdivide_region(m, s, self.sub_len.value())))
        self._btn(f, "Remesh area (uses Simplify page edge length)", lambda: self.run_region(
            "Remesh area", lambda m, s: ops.remesh_region(m, s, self.rem_len.value())))
        return w

    def _brush_clicked(self, i):
        for b in self.brush_btns.buttons():
            b.setChecked(self.brush_btns.id(b) == i)
        mode = None if i == 0 else BRUSH_MODES[i - 1]
        self.brush.set_mode(mode)
        self.status.showMessage(f"Brush: {mode}" if mode else "Brush off")

    def brush_off(self):
        if getattr(self, "brush", None) is not None and self.brush.active:
            self._brush_clicked(0)


    def _sel_selfint(self, c, m):
        out = np.zeros(c.nf, bool)
        o = self._sel_target
        idx = ops.self_intersecting_faces(o.mesh)
        out[idx[idx < c.nf]] = True
        return out

    def _region_objs(self, need_faces=True):
        """Objects to act on: list-selected ones, or every object that has painted faces."""
        def painted(lst):
            return [o for o in lst if o.face_sel is not None and o.face_sel.any()]
        if not need_faces:
            return self.selected() or [o for o in self.objs if o.face_sel is not None]
        return painted(self.selected()) or painted(self.objs)

    def change_selection(self, title, fn):
        objs = self.selected() or [o for o in self.objs if o.face_sel is not None]
        if not objs:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Select an object in the list first.")
            return
        self.push_undo()
        for o in objs:
            c = self.brush.cache(o)
            cur = o.face_sel if o.face_sel is not None and len(o.face_sel) == c.nf else np.zeros(c.nf, bool)
            self._sel_target = o
            o.face_sel = np.asarray(fn(c, cur), dtype=bool)
            o.scalars = None
            o.overlay = ""
            self._draw(o)
            self.selection_painted(o, quiet=True)
        self.plotter.render()
        self.log(f"Selection: {title}")

    def selection_painted(self, o, quiet=False):
        if o.face_sel is None:
            return
        n = int(o.face_sel.sum())
        area = ops.selection_area(o.mesh, o.face_sel)
        self.info.setHtml(f"<b>{o.name}</b><br>{n:,} of {len(o.face_sel):,} triangles selected<br>"
                          f"Selected area: {area:,.2f} mm²")

    def run_region(self, title, fn, keep_sel=False):
        objs = self._region_objs()
        if not objs:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Paint some faces with the Select brush first.")
            return
        jobs = [(o.uid, ops.copy(o.mesh), o.face_sel.copy()) for o in objs]

        def done(res):
            self.push_undo()
            for uid, m, sel in res:
                o = self._obj(uid)
                if o is None:
                    continue
                before = o.mesh.topology.numValidFaces()
                o.colors = tools3.carry_colors(o.mesh, o.colors, m)
                o.mesh = m
                same = m.topology.numValidFaces() == len(sel)
                o.face_sel = sel if keep_sel and same else None
                self.log(f"{title}: {o.name}  {before:,} → {m.topology.numValidFaces():,} triangles")
            self.refresh_all()

        self.run_job(title, lambda log: [(u, fn(ops.packed(m), s), s) for u, m, s in jobs], done)

    def region_to_new(self, move):
        objs = self._region_objs()
        if not objs:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Paint some faces with the Select brush first.")
            return
        self.push_undo()
        new = set()
        for o in objs:
            m = ops.packed(o.mesh)
            if move:
                rest, part = ops.separate_region(m, o.face_sel)
                o.mesh, o.face_sel = rest, None
            else:
                part = ops.copy_region(m, o.face_sel)
            new.add(self.add_obj(o.name + (" piece" if move else " copy of area"), part).uid)
        self.refresh_all(select=new)

    def _tool_repair_more(self):
        w, f = self._form()
        self.rw_gap = dspin(1.0, 0.01, 100, 0.1)
        f.addRow("Wrap gap", self.rw_gap)
        self._btn(f, "Rewrap (shrink-wrap a closed skin)", lambda: self.run_each(
            "Rewrap", lambda m: tools.rewrap(m, self.rw_gap.value(), self.quality())),
            "Wraps a single closed skin around everything, bridging gaps up to the wrap gap.")
        self._btn(f, "Fill holes – flat (fewest triangles)", lambda: self.run_each("Fill holes flat", tools.fill_holes_flat))
        self._btn(f, "Fill holes – smooth (follows curvature)", lambda: self.run_each("Fill holes smooth", tools.fill_holes_smooth))
        self._btn(f, "Stitch two holes (join with a tube)", lambda: self.run_each("Stitch two holes", tools.stitch_two_holes))
        self.rn_str = dspin(0.5, 0.0, 1.0, 0.1, 2, "")
        f.addRow("Noise reduction strength", self.rn_str)
        self._btn(f, "Reduce noise (keeps sharp edges)", lambda: self.run_each(
            "Reduce noise", lambda m: tools.reduce_noise(m, self.rn_str.value())))
        self._btn(f, "Orient mesh normals (fix inside-out parts)", lambda: self.run_each("Orient normals", tools.orient_normals))
        self.ft_len = dspin(10, 0.01, 1e5, 1)
        f.addRow("Tunnel loop shorter than", self.ft_len)
        self._btn(f, "Fix tunnels / handles", lambda: self.run_each(
            "Fix tunnels", lambda m: tools.fix_tunnels(m, self.ft_len.value())))
        self._btn(f, "Make Delone (better-shaped triangles)", lambda: self.run_each("Make Delone", tools.make_delone))
        self.uc_dist = dspin(0.01, 0.0001, 10, 0.01, 4)
        f.addRow("Weld distance", self.uc_dist)
        self.uc_bd = QtWidgets.QCheckBox("Only along open edges")
        self.uc_bd.setChecked(True)
        f.addRow(self.uc_bd)
        self._btn(f, "Unite close vertices (weld cracks)", lambda: self.run_each(
            "Unite close vertices", lambda m: tools.unite_close_vertices(m, self.uc_dist.value(), self.uc_bd.isChecked())[0]))
        self._btn(f, "Smooth boundary (jagged open edges)", lambda: self.run_each("Smooth boundary", tools.smooth_boundary))
        self._btn(f, "Optimize (weld, clean, compact)", lambda: self.run_each("Optimize", tools.optimize))
        return w

    def _tool_edit_more(self):
        w, f = self._form()
        f.addRow(QtWidgets.QLabel("<b>Extrude</b>"))
        self.ex_dist = dspin(2.0, -500, 500, 0.5)
        f.addRow("Extrude distance", self.ex_dist)
        self._btn(f, "Extrude brush-selected faces", lambda: self.run_region(
            "Extrude", lambda m, s: tools.extrude_region(m, s, self.ex_dist.value())),
            "Paint faces with the Select brush first; walls are built around them.")
        self.eb_z = dspin(0, -1e5, 1e5, 1)
        self.eb_auto = QtWidgets.QCheckBox("Base just below the lowest point")
        self.eb_auto.setChecked(True)
        f.addRow(self.eb_auto)
        f.addRow("Base height (Z)", self.eb_z)
        self._btn(f, "Extrude base (open shell → solid)", lambda: self.run_each(
            "Extrude base", lambda m: tools.extrude_base(m, None if self.eb_auto.isChecked() else self.eb_z.value())),
            "For reliefs, terrain and open scans: the open edges are extended straight down to a flat base.")
        f.addRow(QtWidgets.QLabel("<b>Section</b>"))
        self.sec_axis = combo(["Z", "X", "Y"])
        f.addRow("Across axis", self.sec_axis)
        self.sec_pos = dspin(10, -1e5, 1e5, 0.5)
        f.addRow("At", self.sec_pos)
        b = QtWidgets.QPushButton("Middle of selected")
        b.clicked.connect(lambda: self.sec_pos.setValue(self._mid(self.sec_axis.currentText())))
        f.addRow(b)
        self._btn(f, "Show section (outline, length, area)", self.do_section)
        f.addRow(QtWidgets.QLabel("<b>Mesh to points</b>"))
        self._btn(f, "Export selected as point cloud…", self.export_points)
        return w

    def _tool_lattice(self):
        w, f = self._form()
        f.addRow(QtWidgets.QLabel("<b>Lattice structures</b>"))
        self.lt_kind = combo(list(tools2.LATTICES))
        f.addRow("Pattern", self.lt_kind)
        self.lt_cell = dspin(10, 1, 500, 1)
        f.addRow("Cell size", self.lt_cell)
        self.lt_thick = dspin(1.2, 0.2, 50, 0.1)
        f.addRow("Strut / sheet thickness", self.lt_thick)
        self.lt_wall = dspin(1.6, 0.2, 50, 0.1)
        f.addRow("Outer wall", self.lt_wall)
        self._btn(f, "Hollow with lattice inside", lambda: self.run_each(
            "Lattice infill", lambda m, log: tools2.lattice_infill(
                m, self.lt_kind.currentText(), self.lt_cell.value(), self.lt_thick.value(), self.lt_wall.value(),
                self.quality(), log), pass_log=True),
            "Keeps an outer wall and fills the inside with the lattice: lighter, still strong.")
        self._btn(f, "Turn whole object into lattice", lambda: self.run_each(
            "Lattice", lambda m: tools2.lattice_solid(m, self.lt_kind.currentText(), self.lt_cell.value(),
                                                      self.lt_thick.value(), self.quality())))
        f.addRow(QtWidgets.QLabel("<b>Deform (lattice modifier)</b>"))
        self.df_axis = combo(["Z", "X", "Y"])
        f.addRow("Along axis", self.df_axis)
        self.df_angle = dspin(45, -720, 720, 5, 1, " °")
        f.addRow("Angle", self.df_angle)
        self._btn(f, "Bend", lambda: self.run_each(
            "Bend", lambda m: tools2.bend(m, self.df_axis.currentText(), self.df_angle.value())))
        self._btn(f, "Twist", lambda: self.run_each(
            "Twist", lambda m: tools2.twist(m, self.df_axis.currentText(), self.df_angle.value())))
        self.df_taper = dspin(50, 1, 1000, 5, 0, " %")
        f.addRow("Taper: far end size", self.df_taper)
        self._btn(f, "Taper", lambda: self.run_each(
            "Taper", lambda m: tools2.taper(m, self.df_axis.currentText(), self.df_taper.value())))
        self.df_bulge = dspin(20, -95, 500, 5, 0, " %")
        f.addRow("Bulge / pinch middle", self.df_bulge)
        self._btn(f, "Bulge / pinch (cage deform)", self.do_bulge,
                  "Free-form cage deformation: pushes the middle of the object out (+) or in (−).")
        return w

    def do_bulge(self):
        axis, pct = self.df_axis.currentText(), self.df_bulge.value() / 100.0

        def fn(m):
            bb = m.computeBoundingBox().size()
            size = np.array([bb.x, bb.y, bb.z])
            k = "XYZ".index(axis)
            g = np.zeros((3, 3, 3, 3))
            for i in range(3):
                for j in range(3):
                    for l in range(3):
                        idx = (i, j, l)
                        if idx[k] != 1:
                            continue  # only the middle layer of the cage moves
                        for c in range(3):
                            if c != k:
                                g[i, j, l, c] = (idx[c] - 1) * size[c] * pct
            return tools2.lattice_deform(m, g)

        self.run_each("Bulge", fn)

    def _tool_arrange(self):
        w, f = self._form()
        self.sg_angle = dspin(40, 5, 170, 5, 0, " °")
        f.addRow("Sharp edge angle", self.sg_angle)
        self._btn(f, "Segment mesh (split at sharp edges)", self.do_segment)
        self._btn(f, "Place first selected onto second (drop down)", self.do_place,
                  "Select the object to move, then Ctrl+click the object it should rest on.")
        self.ar_gap = dspin(5, 0, 100, 1)
        f.addRow("Gap between objects", self.ar_gap)
        self._btn(f, "Arrange all on the bed (by boxes)", self.do_arrange)
        self.nest_rot = combo(["0° / 90° / 180° / 270°", "every 45°", "every 30°", "no rotation"])
        f.addRow("Nesting rotations", self.nest_rot)
        self.nest_step = dspin(1.0, 0.25, 5, 0.25, 2)
        f.addRow("Nesting precision", self.nest_step)
        self._btn(f, "Nest all on the bed (true shape)", self.do_nest,
                  "Packs objects by their real outline (L-shapes, rings…), trying rotations, so more fit on the bed.")
        self._btn(f, "Surface distance (click two points on a model)", self.do_geodesic,
                  "Shortest distance along the surface, like a tape measure laid on the model.")
        return w

    # ================================================================ clipboard
    def clip_copy(self, cut=False):
        """Copy (or cut) the selected objects. If an object has brush-painted faces, only that
        area is copied (and cut out of the object)."""
        sel = self._sel_all()
        if not sel:
            self.status.showMessage("Nothing selected to copy")
            return
        others = [o for o in sel if o.lines is not None or o.vol is not None]
        sel = [o for o in sel if o not in others]
        self.clip_others = [o.clone_state() for o in others]
        if cut and others:
            ids = {o.uid for o in others}
            self.objs = [o for o in self.objs if o.uid not in ids]
        clip, whole = [], set()
        if cut:
            self.push_undo()
        for o in sel:
            area = o.mesh is not None and o.face_sel is not None and o.face_sel.any()
            if area:
                m = ops.packed(o.mesh)
                part = ops.copy_region(m, o.face_sel)
                cols = None if o.colors is None else tools3.carry_colors(m, o.colors, part)
                clip.append((o.name + " piece", part, cols, o.color, None))
                if cut:  # the object keeps everything except the painted area
                    rest = ops.delete_region(m, o.face_sel)
                    o.colors = None if o.colors is None else tools3.carry_colors(m, o.colors, rest)
                    o.mesh, o.face_sel = rest, None
            else:
                clip.append((o.name, None if o.mesh is None else ops.copy(o.mesh), o.colors, o.color, o.cloud))
                whole.add(o.uid)
        if cut:
            self.objs = [o for o in self.objs if o.uid not in whole]
            self.refresh_all(select=set())
        self.clipboard = clip
        self.paste_count = 0
        what = "area" if any(c[0].endswith(" piece") for c in clip) else "object"
        self.log(f"{'Cut' if cut else 'Copied'} {len(clip)} {what}(s) – Ctrl+V to paste")

    def clip_paste(self):
        others = getattr(self, "clip_others", [])
        if not self.clipboard and not others:
            self.status.showMessage("Clipboard is empty")
            return
        self.paste_count += 1
        off = 10.0 * self.paste_count
        self.push_undo()
        new = set()
        for src in others:
            o = src.clone_state()
            o.uid = Obj._next()
            o.name = src.name + " copy"
            if o.lines is not None:
                o.lines = tools4.Lines([p + [off, off, 0] for p in src.lines.polys], src.lines.closed)
            elif o.vol is not None:
                o.vol = tools4.Volume(src.vol.data, src.vol.spacing, src.vol.origin + [off, off, 0], src.vol.name)
            self.objs.append(o)
            new.add(o.uid)
        for name, m, cols, color, cloud in self.clipboard:
            if cloud is not None:
                o = self.add_obj(name + " copy", None, color)
                o.cloud = tools3.Cloud(cloud.points + np.array([off, off, 0], np.float32), cloud.normals, cloud.colors)
            else:
                o = self.add_obj(name + " copy", ops.translate(m, off, off, 0), color)
                o.colors = None if cols is None else cols.copy()
            new.add(o.uid)
        self.refresh_all(select=new)
        self.log(f"Pasted {len(new)} object(s) (offset {off:.0f} mm) – drag them with Ctrl+T")

    # ================================================================ drag handles
    def start_handles(self, mode):
        sel = self.selected()
        if not sel:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Select the object(s) to move first.")
            return
        self.brush_off()
        self._remove_handle_widgets()
        self.handle_mode = mode
        self.handle_uids = [o.uid for o in sel]
        bbs = [o.mesh.computeBoundingBox() for o in sel]
        lo = np.min([[b.min.x, b.min.y, b.min.z] for b in bbs], axis=0)
        hi = np.max([[b.max.x, b.max.y, b.max.z] for b in bbs], axis=0)
        self.handle_bounds = (lo, hi)
        if mode == "move":
            actor = self.actors.get(sel[0].uid, [None])[0]
            if actor is None:
                return
            self.handle_widget = self.plotter.add_affine_transform_widget(
                actor, origin=tuple((lo + hi) / 2), release_callback=self._handle_release,
                interact_callback=self._handle_interact)
            self.status.showMessage("Handles: drag an arrow to move, a ring to rotate (Esc to stop)")
        else:
            self.plotter.add_box_widget(self._box_changed, bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]),
                                        factor=1.0, rotation_enabled=False, color="#ffd75e",
                                        interaction_event="end")
            self.status.showMessage("Handles: drag the box faces to resize, the box to move (Esc to stop)")
        self.plotter.render()

    def _handle_objs(self):
        return [o for o in (self._obj(u) for u in self.handle_uids) if o is not None and o.mesh is not None]

    def _handle_interact(self, matrix):
        # live preview for the other selected objects (the first one moves with the widget itself)
        objs = self._handle_objs()
        for o in objs[1:]:
            for a in self.actors.get(o.uid, [])[:1]:
                a.user_matrix = matrix

    def _apply_matrix(self, objs, M):
        M = np.asarray(M, dtype=np.float64)
        if np.allclose(M, np.eye(4), atol=1e-9):
            return False
        self.push_undo()
        for o in objs:
            v, f = ops.to_numpy(o.mesh)
            v = v.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
            if np.linalg.det(M[:3, :3]) < 0:
                f = f[:, ::-1]
            o.mesh = ops.from_numpy(v, f)  # same vertex order: colours and painted faces stay valid
            o.scalars = None
        return True

    def _handle_release(self, matrix):
        objs = self._handle_objs()
        M = np.array(matrix, dtype=np.float64).reshape(4, 4)
        if self._apply_matrix(objs, M):
            ang = np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1)))
            if ang > 0.01:
                self.log(f"Rotated {len(objs)} object(s) by {ang:.1f}°")
            else:
                t = M[:3, 3]
                self.log(f"Moved {len(objs)} object(s) by {t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f} mm")
        QtCore.QTimer.singleShot(0, self._restart_handles)

    def _box_changed(self, box):
        objs = self._handle_objs()
        lo0, hi0 = self.handle_bounds
        b = box.bounds
        lo1, hi1 = np.array([b[0], b[2], b[4]]), np.array([b[1], b[3], b[5]])
        s0 = np.where(hi0 - lo0 > 1e-9, hi0 - lo0, 1)
        s = (hi1 - lo1) / s0
        if self.hd_prop.isChecked():
            k = int(np.argmax(np.abs(s - 1)))  # the side that was dragged decides the factor
            s = np.full(3, s[k])
            new = (hi0 - lo0) * s
            c0 = (lo0 + hi0) / 2
            lo_k = lo1[k]
            lo1 = c0 - new / 2              # undragged sides grow evenly around the centre…
            lo1[2] = lo0[2]                 # …but the bottom stays where it was (on the bed)
            lo1[k] = lo_k                   # the dragged side follows the box exactly
        M = np.eye(4)
        M[:3, :3] = np.diag(s)
        M[:3, 3] = lo1 - lo0 * s
        if self._apply_matrix(objs, M):
            self.log(f"Scaled {len(objs)} object(s) to {s[0] * 100:.1f} / {s[1] * 100:.1f} / {s[2] * 100:.1f} %")
        QtCore.QTimer.singleShot(0, self._restart_handles)

    def _restart_handles(self):
        mode = self.handle_mode
        if not mode:
            return
        uids = list(self.handle_uids)
        for o in self._handle_objs():
            self._draw(o)
        # keep the same objects selected so the handles come back on them
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setSelected(it.data(Qt.UserRole) in uids)
        self.list.blockSignals(False)
        self._update_totals()
        self.start_handles(mode)

    def _remove_handle_widgets(self):
        if self.handle_widget is not None:
            try:
                self.handle_widget.remove()
            except Exception:
                pass
            self.handle_widget = None
        try:
            self.plotter.clear_box_widgets()
        except Exception:
            pass

    def stop_handles(self):
        if not self.handle_mode:
            return
        self._remove_handle_widgets()
        for o in self._handle_objs():
            self._draw(o)  # drop any half-finished preview
        self.handle_mode = None
        self.handle_uids = []
        self.plotter.render()
        self.status.showMessage("Handles off")

    def do_nest(self):
        objs = [o for o in self.meshes() if o.visible]
        if not objs:
            return
        rot = {0: (0, 90, 180, 270), 1: tuple(range(0, 360, 45)), 2: tuple(range(0, 360, 30)), 3: (0,)}[
            self.nest_rot.currentIndex()]
        meshes = [ops.copy(o.mesh) for o in objs]
        bed, gap, step = self.bed_size, self.ar_gap.value(), self.nest_step.value()

        def done(res):
            out, placed = res
            self.push_undo()
            for o, m in zip(objs, out):
                if m is not o.mesh:
                    o.colors = tools3.carry_colors(o.mesh, o.colors, m) if o.colors is not None else None
                    o.mesh, o.face_sel, o.scalars = m, None, None
            self.refresh_all(fit=True)
            miss = [o.name for o, p in zip(objs, placed) if not p]
            self.log(f"Nested {sum(placed)} of {len(objs)} object(s) on the {bed:.0f} mm bed"
                     + (f"; did not fit: {', '.join(miss)}" if miss else ""))

        self.run_job("Nest", lambda log: tools3.nest_on_bed(meshes, bed, bed, gap, step, rot, log), done)

    # ---------------------------------------------------------- colours page
    def _tool_colors(self):
        w, f = self._form()
        f.addRow(note("Colours are kept per vertex. They load from PLY, OBJ, GLB/glTF, 3MF, FBX and other "
                      "formats (textures are turned into vertex colours) and save to 3MF, PLY, OBJ and GLB."))
        self.col_btn = QtWidgets.QPushButton("Paint colour…")
        self._set_paint_color((220, 40, 40))
        self.col_btn.clicked.connect(self._choose_paint_color)
        f.addRow(self.col_btn)
        self._btn(f, "Paint with the brush (Select && Sculpt page → Paint)", self._paint_brush_on)
        self._btn(f, "Colour the brush-selected faces", self.color_selected_faces)
        self._btn(f, "Colour the whole object", self.color_whole)
        self.col_src = QtWidgets.QComboBox()
        f.addRow("Colour source object", self.col_src)
        self._btn(f, "Project colours from source onto selected", self.project_colors)
        self._btn(f, "Delete colours", self.delete_colors)
        return w

    def _set_paint_color(self, rgb):
        self.paint_rgb = tuple(int(x) for x in rgb)
        self.col_btn.setStyleSheet(f"QPushButton {{ background: rgb{self.paint_rgb}; color: "
                                   f"{'black' if sum(self.paint_rgb) > 380 else 'white'}; }}")
        if getattr(self, "brush", None) is not None:
            self.brush.paint_rgb = self.paint_rgb

    def _choose_paint_color(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*self.paint_rgb), self)
        if c.isValid():
            self._set_paint_color((c.red(), c.green(), c.blue()))

    def _paint_brush_on(self):
        self.toolbox.setCurrentWidget(self.brush_page)
        self._brush_clicked(1 + list(BRUSH_MODES).index("Paint"))

    def color_selected_faces(self):
        objs = self._region_objs()
        if not objs:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Paint some faces with the Select brush first.")
            return
        self.push_undo()
        for o in objs:
            o.mesh = ops.packed(o.mesh)
            o.colors = tools3.paint_faces(o.mesh, o.colors, o.face_sel, self.paint_rgb)
            o.face_sel = None
        self.refresh_all()

    def color_whole(self):
        sel = self.need_selection()
        if not sel:
            return
        self.push_undo()
        for o in sel:
            o.colors = np.tile(np.array(self.paint_rgb, np.uint8), (o.mesh.topology.numValidVerts(), 1))
            o.mesh = ops.packed(o.mesh)
            o.scalars = o.face_sel = None
        self.refresh_all()

    def project_colors(self):
        src = self._obj(self.col_src.currentData())
        sel = [o for o in (self.need_selection() or []) if src is None or o.uid != src.uid]
        if src is None or src.colors is None or not sel:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Pick a coloured source object and select other object(s).")
            return
        sm, sc = ops.copy(src.mesh), src.colors.copy()
        jobs = [(o.uid, ops.copy(o.mesh)) for o in sel]

        def done(res):
            self.push_undo()
            for uid, c in res:
                o = self._obj(uid)
                if o:
                    o.colors, o.scalars, o.face_sel = c, None, None
            self.refresh_all()

        self.run_job("Project colours", lambda log: [(u, tools3.project_colors(sm, sc, m)) for u, m in jobs], done)

    def delete_colors(self):
        sel = self.need_selection()
        if not sel:
            return
        self.push_undo()
        for o in sel:
            o.colors = None
        self.refresh_all()

    # ---------------------------------------------------------- point clouds page
    def _tool_points(self):
        w, f = self._form()
        f.addRow(note("Point clouds opened here stay as points (scans, LiDAR). Opening them with File → Open "
                      "instead turns them straight into a surface."))
        self._btn(f, "Open point cloud (keep as points)…", self.open_cloud)
        self.pc_spacing = dspin(1.0, 0.01, 100, 0.1, 3)
        f.addRow("Point spacing", self.pc_spacing)
        self._btn(f, "Thin out (keep one point per spacing)", lambda: self.run_cloud(
            "Thin out", lambda c: tools3.cloud_downsample(c, self.pc_spacing.value())))
        self.pc_sigma = dspin(2.0, 0.5, 10, 0.5, 1, " σ")
        f.addRow("Outlier strictness", self.pc_sigma)
        self._btn(f, "Remove outliers (stray points)", lambda: self.run_cloud(
            "Remove outliers", lambda c: tools3.cloud_remove_outliers(c, 16, self.pc_sigma.value())[0]))
        self._btn(f, "Estimate normals", lambda: self.run_cloud("Normals", tools3.cloud_normals))
        self._btn(f, "Build surface (points → mesh)", self.cloud_to_mesh)
        self._btn(f, "Selected mesh → point cloud", self.mesh_to_cloud)
        self._btn(f, "Export point cloud…", self.export_cloud)
        return w

    def open_cloud(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Open point cloud", self.last_dir, "Point clouds (*.ply *.xyz *.pts *.asc *.csv *.e57 *.las *.laz);;All files (*.*)")
        if not files:
            return

        def job(log):
            return [(os.path.splitext(os.path.basename(p))[0], tools3.load_cloud(p)) for p in files]

        def done(res):
            self.push_undo()
            new = set()
            for n, c in res:
                o = self.add_obj(n, None)
                o.cloud = c
                new.add(o.uid)
                self.log(f"Point cloud {n}: {c.n:,} points, spacing about {tools3.cloud_spacing(c):.3f} mm")
            self.refresh_all(select=new, fit=True)

        self.run_job("Open point cloud", job, done)

    def run_cloud(self, title, fn):
        sel = self.selected_clouds()
        if not sel:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Select a point cloud in the list first.")
            return
        jobs = [(o.uid, o.cloud) for o in sel]

        def done(res):
            self.push_undo()
            for uid, c in res:
                o = self._obj(uid)
                if o:
                    self.log(f"{title}: {o.name} {o.cloud.n:,} → {c.n:,} points")
                    o.cloud = c
            self.refresh_all()

        self.run_job(title, lambda log: [(u, fn(c)) for u, c in jobs], done)

    def cloud_to_mesh(self):
        sel = self.selected_clouds()
        if not sel:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Select a point cloud in the list first.")
            return
        jobs = [(o.name, o.cloud) for o in sel]

        def done(res):
            self.push_undo()
            new = {self.add_obj(n + " surface", m).uid for n, m in res}
            self.refresh_all(select=new)

        self.run_job("Build surface", lambda log: [(n, tools3.cloud_to_mesh(c)) for n, c in jobs], done)

    def mesh_to_cloud(self):
        sel = self.need_selection()
        if not sel:
            return
        sp = self.pc_spacing.value()
        jobs = [(o.name, ops.copy(o.mesh)) for o in sel]

        def done(res):
            self.push_undo()
            new = set()
            for n, c in res:
                o = self.add_obj(n + " points", None)
                o.cloud = c
                new.add(o.uid)
            self.refresh_all(select=new)

        self.run_job("Mesh to points", lambda log: [(n, tools3.mesh_to_cloud(m, sp)) for n, m in jobs], done)

    def export_cloud(self):
        sel = self.selected_clouds()
        if not sel:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Select a point cloud in the list first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save point cloud", os.path.join(self.last_dir, sel[0].name + ".ply"),
                                                        "PLY (*.ply);;XYZ text (*.xyz);;CSV (*.csv);;PTS (*.pts)")
        if path:
            c = sel[0].cloud
            self.run_job("Export points", lambda log: tools3.save_cloud(c, path), lambda _: self.log(f"Saved {c.n:,} points to {path}"))

    # ---------------------------------------------------------- height maps / lithophanes page
    def _tool_relief(self):
        w, f = self._form()
        self.rl_w = dspin(100, 5, 1000, 5)
        f.addRow("Width", self.rl_w)
        self.rl_min = dspin(0.6, 0.1, 50, 0.1)
        f.addRow("Thinnest", self.rl_min)
        self.rl_max = dspin(3.0, 0.2, 100, 0.2)
        f.addRow("Thickest", self.rl_max)
        self.rl_border = dspin(2.0, 0, 50, 0.5)
        f.addRow("Frame border", self.rl_border)
        self.rl_res = dspin(5, 1, 20, 1, 0, " px/mm")
        f.addRow("Detail", self.rl_res)
        self._btn(f, "Lithophane from image…", lambda: self.image_relief(True),
                  "Dark areas are thick: print it upright and hold it in front of a light.")
        self._btn(f, "Relief / embossed plaque from image…", lambda: self.image_relief(False),
                  "Bright areas are high.")
        f.addRow(QtWidgets.QLabel("<b>Height map (distance map)</b>"))
        self._btn(f, "Save top-down height map of selected (16-bit PNG)…", self.save_height_map)
        return w

    def image_relief(self, litho):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose image", self.last_dir,
                                                        "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if not path:
            return
        args = (path, self.rl_w.value(), self.rl_min.value(), self.rl_max.value(), litho, self.rl_res.value(),
                700, self.rl_border.value())

        def done(m):
            self.push_undo()
            new = self.add_obj(("Lithophane " if litho else "Relief ") + os.path.splitext(os.path.basename(path))[0], m)
            self.refresh_all(select={new.uid}, fit=True)

        self.run_job("Lithophane" if litho else "Relief", lambda log: tools3.image_to_relief(*args), done)

    def save_height_map(self):
        sel = self.need_selection()
        if not sel:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save height map", os.path.join(self.last_dir, sel[0].name + " height.png"),
                                                        "PNG (*.png)")
        if not path:
            return
        m = ops.copy(sel[0].mesh)
        self.run_job("Height map", lambda log: tools3.mesh_height_map(m, path, 4.0),
                     lambda r: self.log(f"Height map {r[0]}×{r[1]} px saved (black = {r[2]:.2f} mm, white = {r[3]:.2f} mm): {path}"))

    # ---------------------------------------------------------- CNC page
    def _tool_cnc(self):
        w, f = self._form()
        f.addRow(note("Milling paths over the top of the selected model (3-axis, from above). "
                      "Check the G-code in your CNC software before cutting."))
        self.tp_kind = combo(list(tools3.TOOLPATHS))
        f.addRow("Strategy", self.tp_kind)
        self.tp_tool = combo(["Ball end mill", "Flat end mill"])
        f.addRow("Tool", self.tp_tool)
        self.tp_r = dspin(3.0, 0.1, 50, 0.5)
        f.addRow("Tool radius", self.tp_r)
        self.tp_step = dspin(1.0, 0.05, 50, 0.1)
        f.addRow("Step over / down", self.tp_step)
        self.tp_feed = dspin(800, 10, 20000, 50, 0, " mm/min")
        f.addRow("Cutting feed", self.tp_feed)
        self.tp_plunge = dspin(200, 10, 10000, 50, 0, " mm/min")
        f.addRow("Plunge feed", self.tp_plunge)
        self._btn(f, "Calculate toolpath", self.do_toolpath)
        self._btn(f, "Save G-code…", self.save_gcode)
        self.tp_cmds = None
        return w

    def do_toolpath(self):
        sel = self.need_selection()
        if not sel:
            return
        m = ops.copy(sel[0].mesh)
        args = (self.tp_kind.currentText(), self.tp_r.value(), self.tp_tool.currentIndex() == 0, self.tp_step.value(),
                None, self.tp_feed.value(), self.tp_plunge.value())

        def done(res):
            cmds, pts = res
            self.tp_cmds, self.tp_name = cmds, sel[0].name
            self.clear_extras()
            show = pts[:: max(1, len(pts) // 60000)]
            if len(show) > 1:
                self._extra(self.plotter.add_lines(np.repeat(show, 2, axis=0)[1:-1], color="#5fd0ff", width=1))
            self.plotter.render()
            self.log(f"Toolpath: {len(cmds):,} moves, Z {pts[:, 2].min():.2f} to {pts[:, 2].max():.2f} mm. Save G-code to export.")

        self.run_job("Toolpath", lambda log: tools3.toolpath(m, *args), done)

    def save_gcode(self):
        if not self.tp_cmds:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Calculate a toolpath first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save G-code", os.path.join(self.last_dir, self.tp_name + ".nc"),
                                                        "G-code (*.nc *.gcode *.ngc *.tap)")
        if path:
            with open(path, "w") as fh:
                fh.write(self.cnc_wrap(tools3.gcode_text(self.tp_cmds, self.tp_name)))
            self.log(f"G-code saved: {path}")

    def do_segment(self):
        sel = self.need_selection()
        if not sel:
            return
        ang = self.sg_angle.value()
        jobs = [(o.uid, o.name, ops.copy(o.mesh)) for o in sel]

        def done(res):
            self.push_undo()
            new = set()
            for uid, name, parts in res:
                if len(parts) < 2:
                    self.log(f"{name}: no sharp edges to split at")
                    continue
                self.objs = [o for o in self.objs if o.uid != uid]
                for i, p in enumerate(parts):
                    new.add(self.add_obj(f"{name} segment {i + 1}", p).uid)
                self.log(f"{name}: {len(parts)} segments")
            self.refresh_all(select=new)

        self.run_job("Segment", lambda log: [(u, n, tools2.segment_by_edges(m, ang)) for u, n, m in jobs], done)

    def do_place(self):
        sel = self.need_selection(2)
        if not sel:
            return
        mover, target = sel[0], sel[1]
        mm, tm = ops.copy(mover.mesh), ops.copy(target.mesh)

        def done(m):
            self.push_undo()
            mover.mesh, mover.face_sel, mover.scalars = m, None, None
            self.refresh_all()
            self.log(f"Placed {mover.name} on {target.name}")

        self.run_job("Place", lambda log: tools2.place_on(mm, tm), done)

    def do_arrange(self):
        if not self.objs:
            return
        objs = [o for o in self.meshes() if o.visible]
        meshes = [ops.copy(o.mesh) for o in objs]
        bed, gap = self.bed_size, self.ar_gap.value()

        def done(res):
            out, fits, (w, h) = res
            self.push_undo()
            for o, m in zip(objs, out):
                o.mesh, o.face_sel, o.scalars = m, None, None
            self.refresh_all(fit=True)
            self.log(f"Arranged {len(objs)} object(s): layout {w:.0f} × {h:.0f} mm" +
                     ("" if fits else f" – does NOT fit the {bed:.0f} mm bed"))

        self.run_job("Arrange", lambda log: tools2.arrange_on_bed(meshes, bed, gap), done)

    def do_geodesic(self):
        self.geo_pts = []
        self.brush.point_callback = self._geo_click
        self.log("Surface distance: click two points on the same model")

    def _geo_click(self, o, p):
        self.geo_pts.append((o, p))
        self._extra(self.plotter.add_mesh(pv.Sphere(radius=float(o.mesh.computeBoundingBox().diagonal()) * 0.004,
                                                    center=p), color="yellow", pickable=False))
        self.plotter.render()
        if len(self.geo_pts) < 2:
            return
        self.brush.point_callback = None
        (o1, p1), (o2, p2) = self.geo_pts
        if o1 is not o2:
            self.log("Surface distance: both points must be on the same model")
            return
        m = ops.copy(o1.mesh)

        def done(res):
            pts, length = res
            self._extra(self.plotter.add_lines(np.repeat(pts, 2, axis=0)[1:-1], color="yellow", width=4))
            self.plotter.render()
            self.log(f"Surface distance on {o1.name}: {length:.3f} mm (straight line {np.linalg.norm(p2 - p1):.3f} mm)")

        self.run_job("Surface distance", lambda log: tools2.geodesic(m, p1, p2), done)

    def _mid(self, axis):
        sel = self.selected() or self.meshes()
        if not sel:
            return 0.0
        c = sel[0].mesh.computeBoundingBox().center()
        return {"X": c.x, "Y": c.y, "Z": c.z}[axis]

    def _extra(self, actor):
        self.extra_actors.append(actor)

    def clear_extras(self):
        for a in getattr(self, "extra_actors", []):
            self.plotter.remove_actor(a, render=False)
        self.extra_actors = []
        self.plotter.render()

    def do_section(self):
        sel = self.need_selection()
        if not sel:
            return
        axis, pos = self.sec_axis.currentText(), self.sec_pos.value()
        jobs = [(o.name, ops.copy(o.mesh)) for o in sel]

        def done(res):
            for name, (lines, length, area) in res:
                for pts in lines:
                    self._extra(self.plotter.add_lines(np.repeat(pts, 2, axis=0)[1:-1], color="yellow", width=4))
                self.log(f"Section {name} at {axis}={pos:.2f}: {len(lines)} loop(s), outline {length:.2f} mm, "
                         f"area {area:.2f} mm²")
            self.plotter.render()

        self.run_job("Section", lambda log: [(n, tools.section(m, axis, pos)) for n, m in jobs], done)

    def export_points(self):
        sel = self.need_selection()
        if not sel:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save point cloud", os.path.join(self.last_dir, sel[0].name + ".xyz"),
                                                        "XYZ text (*.xyz);;PLY (*.ply)")
        if not path:
            return
        m = ops.merge([o.mesh for o in sel]) if len(sel) > 1 else ops.copy(sel[0].mesh)
        self.run_job("Mesh to points", lambda log: tools.save_points(m, path), lambda n: self.log(f"Saved {n:,} points to {path}"))

    def add_text(self):
        text = self.txt.text().strip()
        if not text:
            return
        h, d, font = self.txt_h.value(), self.txt_d.value(), self.txt_font.currentText()
        if self.txt_mode.currentIndex() == 0:
            def done(m):
                self.push_undo()
                new = self.add_obj(f"Text {text}", m)
                self.refresh_all(select={new.uid})
            self.run_job("Create text", lambda log: tools.text_mesh(text, h, d, font), done)
        else:
            engrave = self.txt_mode.currentIndex() == 2
            self.run_each("Engrave text" if engrave else "Emboss text",
                          lambda m: tools.text_on_top(m, text, h, d, engrave, font))

    # ---------------------------------------------------------- inspect extras
    def toggle_angle(self):
        import vtk
        if getattr(self, "angle_widget", None) is not None:
            self.angle_widget.Off()
            self.angle_widget = None
            self.log("Angle measuring off")
            return
        rep = vtk.vtkAngleRepresentation3D()
        w = vtk.vtkAngleWidget()
        w.SetInteractor(self.plotter.iren.interactor)
        w.SetRepresentation(rep)
        w.AddObserver("EndInteractionEvent",
                      lambda *_: self.log(f"Angle: {np.degrees(rep.GetAngle()):.2f}°") if rep.GetAngle() else None)
        w.On()
        self.angle_widget = w
        self.log("Angle measuring on: click three points (end, corner, end). Click the button again to stop.")

    def toggle_bbox(self):
        self.show_bbox = not getattr(self, "show_bbox", False)
        self.clear_extras()
        if self.show_bbox:
            for o in (self.selected() or self.meshes()):
                bb = o.mesh.computeBoundingBox()
                box = pv.Box(bounds=(bb.min.x, bb.max.x, bb.min.y, bb.max.y, bb.min.z, bb.max.z))
                self._extra(self.plotter.add_mesh(box, style="wireframe", color="#ffd75e", line_width=2, pickable=False))
                s = bb.size()
                self._extra(self.plotter.add_point_labels([[bb.max.x, bb.max.y, bb.max.z]],
                                                          [f"{s.x:.2f} × {s.y:.2f} × {s.z:.2f} mm"], font_size=14,
                                                          text_color="white", shape_color="#333333", always_visible=True))
        self.plotter.render()

    def toggle_normals(self):
        self.show_normals = not getattr(self, "show_normals", False)
        self.clear_extras()
        if self.show_normals:
            for o in (self.selected() or self.meshes()):
                pd = to_polydata(o.mesh).compute_normals(cell_normals=True, point_normals=False)
                c = pd.cell_centers()
                c["Normals"] = pd.cell_data["Normals"]
                step = max(1, c.n_points // 3000)
                c = c.extract_points(np.arange(0, c.n_points, step))
                size = float(o.mesh.computeBoundingBox().diagonal()) * 0.03
                self._extra(self.plotter.add_mesh(c.glyph(orient="Normals", scale=False, factor=size,
                                                          geom=pv.Arrow()), color="#ff5a5a", pickable=False))
        self.plotter.render()

    def do_fit(self):
        objs = self._region_objs()
        if not objs:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Paint part of the surface with the Select brush first.")
            return
        kind = self.fit_kind.currentText()
        o = objs[0]
        try:
            r = tools.fit_feature(kind, o.mesh, o.face_sel)
        except Exception as e:
            self._error("Fit " + kind, str(e))
            return
        txt = ", ".join(f"{k} {np.round(v, 3).tolist() if isinstance(v, np.ndarray) else round(v, 4)}" for k, v in r.items())
        self.log(f"{kind} fit on {o.name}: {txt}")
        if kind == "Sphere":
            self._extra(self.plotter.add_mesh(pv.Sphere(radius=r["radius"], center=r["centre"]), color="#ffd75e",
                                              style="wireframe", opacity=0.5, pickable=False))
        elif kind == "Cylinder":
            self._extra(self.plotter.add_mesh(pv.Cylinder(center=r["axis_point"], direction=r["axis"], radius=r["radius"],
                                                          height=r["length"]), color="#ffd75e", style="wireframe",
                                              opacity=0.5, pickable=False))
        elif kind == "Circle":
            self._extra(self.plotter.add_mesh(pv.Circle(radius=r["radius"]).translate(r["centre"], inplace=False),
                                              color="#ffd75e", pickable=False))
        else:
            size = float(o.mesh.computeBoundingBox().diagonal()) * 0.4
            self._extra(self.plotter.add_mesh(pv.Plane(center=r["centre"], direction=r["normal"], i_size=size, j_size=size),
                                              color="#ffd75e", opacity=0.4, pickable=False))
        self.plotter.render()

    def quality_report(self):
        sel = self.need_selection()
        if not sel:
            return
        o = sel[0]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save quality report",
                                                        os.path.join(self.last_dir, o.name + " report.html"), "HTML (*.html)")
        if not path:
            return
        hr = self.heal_result if self.heal_uid == o.uid else None
        dev = o.scalars if o.scalar_label.startswith("Deviation") else None
        qm = ops.copy(o.mesh)

        def job(log):
            html = tools.quality_report(o.name, qm, hr, dev)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
            return path

        self.run_job("Quality report", job, lambda p: (self.log(f"Report saved: {p}"),
                                                       QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(p))))

    def _tool_boolean(self):
        w, f = self._form()
        self.bool_a = QtWidgets.QComboBox()
        self.bool_b = QtWidgets.QComboBox()
        f.addRow("Object A", self.bool_a)
        f.addRow("Object B", self.bool_b)
        self.bool_op = combo(list(ops.BOOL_OPS))
        f.addRow("Operation", self.bool_op)
        self.bool_keep = QtWidgets.QCheckBox("Keep the originals (hidden)")
        f.addRow(self.bool_keep)
        self._btn(f, "Apply boolean", self.do_boolean)
        f.addRow(QtWidgets.QLabel("<b>Many objects</b>"))
        self._btn(f, "Unite all selected into one solid", self.unite_selected)
        f.addRow(note("Booleans need closed meshes. If one fails, run Auto repair or Make watertight on both first."))
        return w

    def _tool_cut(self):
        w, f = self._form()
        self.cut_axis = combo(["Z", "X", "Y"])
        f.addRow("Cut across axis", self.cut_axis)
        self.cut_pos = dspin(10, -1e5, 1e5, 0.5)
        f.addRow("At position", self.cut_pos)
        b = QtWidgets.QPushButton("Middle of selected")
        b.clicked.connect(self._cut_middle)
        f.addRow(b)
        self.cut_keep = combo(["Keep both (two objects)", "Keep below / left", "Keep above / right"])
        f.addRow("Result", self.cut_keep)
        self.cut_cap = QtWidgets.QCheckBox("Close the cut faces (solid)")
        self.cut_cap.setChecked(True)
        f.addRow(self.cut_cap)
        self._btn(f, "Cut", self.do_cut)
        f.addRow(QtWidgets.QLabel("<b>Cut into two hollow shells</b>"))
        self.hh_wall = dspin(2.0, 0.1, 100, 0.1)
        f.addRow("Wall thickness (inward)", self.hh_wall)
        self._btn(f, "Cut into two shells, open at the cut", self.do_hollow_halves,
                  "Keeps the outside exactly, makes the wall this thick inward, and cuts at the plane above. "
                  "The cut side stays open (only the thin rim of the wall is closed).")
        for wdg in (self.cut_axis, self.cut_pos):
            (wdg.currentTextChanged if isinstance(wdg, QtWidgets.QComboBox) else wdg.valueChanged).connect(
                lambda *_: self._update_plane_preview())
        f.addRow(QtWidgets.QLabel("<b>Split</b>"))
        self._btn(f, "Split into separate loose parts", self.split_selected)
        f.addRow(note("The translucent plane in the view shows where the cut will go."))
        return w

    def _tool_offset(self):
        w, f = self._form()
        self.off_dist = dspin(1.0, -100, 100, 0.1)
        f.addRow("Offset distance", self.off_dist)
        self._btn(f, "Offset surface (+ grow / - shrink)", lambda: self.run_each(
            "Offset", lambda m: ops.offset(m, self.off_dist.value(), self.quality())))
        self.thick = dspin(1.2, 0.01, 100, 0.1)
        f.addRow("Wall thickness", self.thick)
        self._btn(f, "Thicken (surface/sheet → solid)", lambda: self.run_each(
            "Thicken", lambda m: ops.thicken(m, self.thick.value(), self.quality())))
        self._btn(f, "Hollow (keep outer wall)", lambda: self.run_each(
            "Hollow", lambda m: ops.hollow(m, self.thick.value(), self.quality())))
        self._btn(f, "Set wall thickness (keep outside, single wall)", lambda: self.run_each(
            "Set wall thickness", lambda m, log: tools2.set_wall_thickness(m, self.thick.value(), self.quality(), log),
            pass_log=True),
            "For models that are already shells (helmets, masks, busts): keeps the outside exactly and makes "
            "one wall this thick, measured inward. Also works on solid models.")
        f.addRow(QtWidgets.QLabel("<b>Clean-up by double offset</b>"))
        self.gap = dspin(0.5, 0.01, 50, 0.1)
        f.addRow("Size", self.gap)
        self._btn(f, "Close small gaps and cracks", lambda: self.run_each(
            "Close gaps", lambda m: ops.close_gaps(m, self.gap.value(), self.quality())))
        self._btn(f, "Round off sharp edges / remove spikes", lambda: self.run_each(
            "Round off", lambda m: ops.round_off(m, self.gap.value(), self.quality())))
        self._btn(f, "Convex hull (shrink-wrap)", lambda: self.run_each("Convex hull", ops.convex_hull))
        return w

    def _tool_density(self):
        w, f = self._form()
        self.dec_pct = dspin(50, 0.1, 99.9, 5, 1, " % of triangles")
        f.addRow("Keep", self.dec_pct)
        self.dec_err = dspin(0.0, 0, 100, 0.01, 3)
        f.addRow("Max surface change (0 = any)", self.dec_err)
        self._btn(f, "Simplify (decimate)", lambda: self.run_each(
            "Simplify", lambda m: ops.decimate(m, self.dec_pct.value(), self.dec_err.value())))
        self.sub_len = dspin(1.0, 0.01, 1000, 0.1)
        f.addRow("Max edge length", self.sub_len)
        self.sub_smooth = QtWidgets.QCheckBox("Smooth new points")
        self.sub_smooth.setChecked(True)
        f.addRow(self.sub_smooth)
        self._btn(f, "Subdivide (add detail)", lambda: self.run_each(
            "Subdivide", lambda m: ops.subdivide(m, self.sub_len.value(), self.sub_smooth.isChecked())))
        self.rem_len = dspin(1.0, 0.01, 1000, 0.1)
        f.addRow("Target edge length", self.rem_len)
        self._btn(f, "Remesh (even triangles)", lambda: self.run_each(
            "Remesh", lambda m: ops.remesh(m, self.rem_len.value())))
        b = QtWidgets.QPushButton("Use average edge length")
        b.clicked.connect(self._avg_edge)
        f.addRow(b)
        self.sm_iter = QtWidgets.QSpinBox()
        self.sm_iter.setRange(1, 500)
        self.sm_iter.setValue(5)
        f.addRow("Smoothing passes", self.sm_iter)
        self.sm_force = dspin(0.5, 0.01, 1.0, 0.05, 2, "")
        f.addRow("Strength", self.sm_force)
        self.sm_vol = QtWidgets.QCheckBox("Keep volume")
        self.sm_vol.setChecked(True)
        f.addRow(self.sm_vol)
        self._btn(f, "Smooth", lambda: self.run_each(
            "Smooth", lambda m: ops.smooth(m, self.sm_iter.value(), self.sm_force.value(), self.sm_vol.isChecked())))
        return w

    def _tool_transform(self):
        w, f = self._form()
        f.addRow(QtWidgets.QLabel("<b>Drag in the view</b>"))
        self._btn(f, "Move / rotate with handles (Ctrl+T)", lambda: self.start_handles("move"),
                  "Drag an arrow to move along it, a ring to rotate around it. Applies when you let go.")
        self._btn(f, "Scale with handles (Ctrl+Shift+T)", lambda: self.start_handles("scale"),
                  "Drag the box's faces to resize; drag the box itself to move.")
        self.hd_prop = QtWidgets.QCheckBox("Keep proportions when scaling")
        self.hd_prop.setChecked(True)
        f.addRow(self.hd_prop)
        self._btn(f, "Stop handles (Esc)", self.stop_handles)
        f.addRow(QtWidgets.QLabel("<b>Exact values</b>"))
        self.mv = [dspin(0, -1e5, 1e5, 1) for _ in range(3)]
        for a, s in zip("XYZ", self.mv):
            f.addRow(f"Move {a}", s)
        self._btn(f, "Move by", lambda: self.run_each("Move", lambda m: ops.translate(m, *[s.value() for s in self.mv])))
        self.rot_axis = combo(["X", "Y", "Z"])
        f.addRow("Rotate about", self.rot_axis)
        self.rot_deg = dspin(90, -360, 360, 15, 1, " °")
        f.addRow("Angle", self.rot_deg)
        self._btn(f, "Rotate", lambda: self.run_each(
            "Rotate", lambda m: ops.rotate(m, self.rot_axis.currentText(), self.rot_deg.value())))
        self.sc = [dspin(100, -100000, 100000, 10, 2, " %") for _ in range(3)]
        self.sc_uniform = QtWidgets.QCheckBox("Uniform")
        self.sc_uniform.setChecked(True)
        f.addRow(self.sc_uniform)
        for a, s in zip("XYZ", self.sc):
            f.addRow(f"Scale {a}", s)
        self.sc[0].valueChanged.connect(lambda v: [s.setValue(v) for s in self.sc[1:]] if self.sc_uniform.isChecked() else None)
        self._btn(f, "Scale", self.do_scale)
        self.unit = combo(list(ops.UNIT_SCALE))
        f.addRow("Units", self.unit)
        self._btn(f, "Convert units", lambda: self.run_each(
            "Units", lambda m: ops.scale(m, *[ops.UNIT_SCALE[self.unit.currentText()]] * 3, about="min")))
        self.size_axis = combo(["X", "Y", "Z"])
        self.size_val = dspin(50, 0.001, 1e5, 1)
        f.addRow("Make size along", self.size_axis)
        f.addRow("equal to", self.size_val)
        self._btn(f, "Resize uniformly to that size", self.do_resize)
        self.mir_axis = combo(["X", "Y", "Z"])
        f.addRow("Mirror across", self.mir_axis)
        self._btn(f, "Mirror", lambda: self.run_each("Mirror", lambda m: ops.mirror(m, self.mir_axis.currentText())))
        f.addRow(QtWidgets.QLabel("<b>Place for printing</b>"))
        self._btn(f, "Drop to bed (Z = 0)", lambda: self.run_each("Drop to bed", ops.drop_to_floor))
        self._btn(f, "Centre on bed", lambda: self.run_each(
            "Centre", lambda m: ops.drop_to_floor(ops.center_xy(m, 0, 0))))
        self._btn(f, "Lay flat on largest face", lambda: self.run_each("Lay flat", ops.lay_flat_largest))
        return w

    def _tool_measure(self):
        w, f = self._form()
        self._btn(f, "Measure distance (click two points)", self.toggle_measure)
        self._btn(f, "Measure angle (click three points)", self.toggle_angle)
        self._btn(f, "Distance between 2 selected objects", self.distance_between)
        self._btn(f, "Show / hide bounding box with sizes", self.toggle_bbox)
        self._btn(f, "Show / hide normals (arrows)", self.toggle_normals)
        self.fit_kind = combo(["Plane", "Sphere", "Cylinder", "Circle"])
        f.addRow("Fit to brush selection", self.fit_kind)
        self._btn(f, "Fit feature (size, centre, axis)", self.do_fit,
                  "Paint part of the surface with the Select brush, then fit a plane, sphere, cylinder or circle to it.")
        self._btn(f, "Quality control report (HTML)…", self.quality_report)
        f.addRow(QtWidgets.QLabel("<b>Colour maps</b>"))
        self.dev_ref = QtWidgets.QComboBox()
        f.addRow("Reference object", self.dev_ref)
        self._btn(f, "Deviation of selected from reference", self.do_deviation,
                  "Colours each selected object by how far it is from the reference (mm). Uses the GPU if available.")
        self._btn(f, "Wall thickness map", lambda: self.scalar_map("Thickness (mm)", ops.thickness_map))
        self._btn(f, "Curvature map", lambda: self.scalar_map("Curvature", ops.curvature))
        f.addRow(note("Thin walls show red-to-blue in the thickness map; anything under your nozzle width (e.g. 0.4 mm) may not print."))
        return w

    def _tool_create(self):
        w, f = self._form()
        self.prim = combo(["Cube", "Sphere", "Cylinder", "Cone", "Torus"])
        f.addRow("Shape", self.prim)
        self.prim_size = dspin(20, 0.1, 1e4, 1)
        f.addRow("Size", self.prim_size)
        self._btn(f, "Add shape", self.add_primitive)
        f.addRow(note("Shapes are handy as cutters for booleans (e.g. subtract a cylinder to drill a hole)."))
        f.addRow(QtWidgets.QLabel("<b>Text</b>"))
        self.txt = QtWidgets.QLineEdit("MeshGuy")
        f.addRow("Text", self.txt)
        self.txt_font = combo(list(tools.FONTS))
        f.addRow("Font", self.txt_font)
        self.txt_h = dspin(10, 0.5, 1000, 1)
        f.addRow("Letter height", self.txt_h)
        self.txt_d = dspin(2, 0.1, 100, 0.2)
        f.addRow("Depth", self.txt_d)
        self.txt_mode = combo(["New text object", "Emboss on top of selected", "Engrave into top of selected"])
        f.addRow("Make", self.txt_mode)
        self._btn(f, "Create text", self.add_text)
        return w

    def _build_menus(self):
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        self._act(fm, "&Open / Import…", self.open_dialog, "Ctrl+O")
        self._act(fm, "&Save all as…", lambda: self.save_dialog(False), "Ctrl+S")
        self._act(fm, "Save &selected as…", lambda: self.save_dialog(True), "Ctrl+Shift+S")
        self._act(fm, "Export each selected to its own file…", self.export_each)
        self._act(fm, "Import CT / MRI scan (DICOM folder)…", self.import_dicom)
        self._act(fm, "Open point cloud (keep as points)…", self.open_cloud)
        fm.addSeparator()
        self.yup = QtGui.QAction("Convert Y-up formats (FBX, glTF, DAE…) to Z-up on import", self, checkable=True)
        self.yup.setChecked(self.settings.value("yup", "true") == "true")
        self.yup.toggled.connect(lambda v: self.settings.setValue("yup", "true" if v else "false"))
        fm.addAction(self.yup)
        fm.addSeparator()
        self._act(fm, "E&xit", self.close, "Ctrl+Q")
        em = mb.addMenu("&Edit")
        self._act(em, "&Undo", self.undo, "Ctrl+Z")
        self._act(em, "&Redo", self.redo, "Ctrl+Y")
        em.addSeparator()
        self._act(em, "Select &all", self.list.selectAll, "Ctrl+A")
        self._act(em, "&Delete selected", self.delete_selected, "Del")
        self._act(em, "D&uplicate", self.duplicate, "Ctrl+D")
        em.addSeparator()
        self._act(em, "&Copy (object, or painted area)", lambda: self.clip_copy(cut=False), QtGui.QKeySequence.Copy)
        self._act(em, "Cu&t (object, or painted area)", lambda: self.clip_copy(cut=True), QtGui.QKeySequence.Cut)
        self._act(em, "&Paste", self.clip_paste, QtGui.QKeySequence.Paste)
        em.addSeparator()
        self._act(em, "Move / rotate with handles", lambda: self.start_handles("move"), "Ctrl+T")
        self._act(em, "Scale with handles", lambda: self.start_handles("scale"), "Ctrl+Shift+T")
        self._act(em, "Stop handles", self.stop_handles)
        vm = mb.addMenu("&View")
        self._act(vm, "Fit all", self.fit_view, "F")
        for name, fn in [("Iso", "view_isometric"), ("Top", "view_xy"), ("Front", "view_xz"), ("Right", "view_yz")]:
            self._act(vm, name, lambda fn=fn: (getattr(self.plotter, fn)(), self.plotter.render()))
        e = QtGui.QAction("Show triangle edges", self, checkable=True)
        e.setShortcut("E")
        e.toggled.connect(self._toggle_edges)
        vm.addAction(e)
        b = QtGui.QAction("Show print bed", self, checkable=True)
        b.setChecked(self.show_bed)
        b.toggled.connect(self._toggle_bed)
        vm.addAction(b)
        self._act(vm, "Bed size…", self._set_bed_size)
        self.gpu_act = QtGui.QAction("Use GPU (NVIDIA CUDA) when possible", self, checkable=True)
        self.gpu_act.setEnabled(ops.CUDA_OK)
        self.gpu_act.setChecked(ops.USE_GPU)
        self.gpu_act.toggled.connect(self._toggle_gpu)
        vm.addSeparator()
        vm.addAction(self.gpu_act)
        self.add_extra_menus(vm)
        hm = mb.addMenu("&Help")
        self._act(hm, "About MeshGuy", self.about)
        self.add_improve_menus(fm, vm)

    def _act(self, menu, text, fn, shortcut=None):
        a = QtGui.QAction(text, self)
        if shortcut:
            a.setShortcut(shortcut)
        a.triggered.connect(fn)
        menu.addAction(a)
        return a

    # ---------------------------------------------------------- helpers
    def quality(self):
        return self.quality_box.currentText()

    def log(self, text):
        self.log_box.appendPlainText(time.strftime("%H:%M:%S  ") + text)

    def selected(self) -> list[Obj]:
        """Selected MESH objects (point clouds have their own tools: selected_clouds)."""
        ids = {it.data(Qt.UserRole) for it in self.list.selectedItems()}
        return [o for o in self.objs if o.uid in ids and o.mesh is not None]

    def selected_clouds(self) -> list[Obj]:
        ids = {it.data(Qt.UserRole) for it in self.list.selectedItems()}
        return [o for o in self.objs if o.uid in ids and o.cloud is not None]

    def meshes(self):
        return [o for o in self.objs if o.mesh is not None]

    def need_selection(self, n=1):
        sel = self.selected()
        if len(sel) < n:
            QtWidgets.QMessageBox.information(self, "MeshGuy",
                                              "Select an object first." if n == 1 else f"Select at least {n} objects.")
            return None
        return sel

    def push_undo(self):
        self.dirty = True
        self.undo_stack.append([o.clone_state() for o in self.objs])
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self):
        if not self.undo_stack:
            return
        self.redo_stack.append([o.clone_state() for o in self.objs])
        self._restore(self.undo_stack.pop())
        self.log("Undo")

    def redo(self):
        if not self.redo_stack:
            return
        self.undo_stack.append([o.clone_state() for o in self.objs])
        self._restore(self.redo_stack.pop())
        self.log("Redo")

    def _restore(self, state):
        sel = {it.data(Qt.UserRole) for it in self.list.selectedItems()}
        self.objs = [o.clone_state() for o in state]
        self.refresh_all(select=sel)

    def add_obj(self, name, mesh, color=None, select=True):
        o = Obj(name, mesh, color or PALETTE[len(self.objs) % len(PALETTE)])
        self.objs.append(o)
        return o

    # ---------------------------------------------------------- drawing
    def refresh_all(self, select=None, fit=False):
        for uid in list(self.actors):
            for a in self.actors.pop(uid):
                self.plotter.remove_actor(a, render=False)
        for o in self.objs:
            self._draw(o)
        self._rebuild_list(select)
        if fit:
            self.fit_view()
        self.sync_viewports()
        self.plotter.render()
        self._update_totals()
        if getattr(self, "handle_mode", None):
            QtCore.QTimer.singleShot(0, self._restart_handles)  # actors were rebuilt: re-attach handles

    def _draw(self, o: Obj):
        for a in self.actors.pop(o.uid, []):
            self.plotter.remove_actor(a, render=False)
        if not o.visible:
            return
        extra = self.draw_extra(o)
        if extra is not None:
            self.actors[o.uid] = extra
            return
        if o.cloud is not None:  # point cloud object
            pc = pv.PolyData(o.cloud.points)
            if o.cloud.colors is not None:
                pc.point_data["RGB"] = o.cloud.colors
                a = self.plotter.add_points(pc, scalars="RGB", rgb=True, point_size=3, name=f"obj{o.uid}")
            else:
                a = self.plotter.add_points(pc, color=o.color, point_size=3, name=f"obj{o.uid}")
            a._mg_uid = o.uid
            self.actors[o.uid] = [a]
            return
        pd = self.display_polydata(o)
        acts = []
        kw = dict(smooth_shading=False, show_edges=self.show_edges, edge_color="#202020", pickable=True,
                  specular=0.3, name=f"obj{o.uid}")
        if o.face_sel is None and o.scalars is None and o.colors is not None and len(o.colors) == pd.n_points:
            pd.point_data["RGB"] = o.colors
            acts.append(self.plotter.add_mesh(pd, scalars="RGB", rgb=True, **kw))
        elif o.face_sel is not None and len(o.face_sel) == pd.n_cells:
            pd.cell_data["sel"] = o.face_sel.astype(np.uint8)
            acts.append(self.plotter.add_mesh(pd, scalars="sel", cmap=[o.color, SEL_COLOR], clim=[0, 1],
                                              show_scalar_bar=False, preference="cell", **kw))
        elif o.scalars is not None and len(o.scalars) == pd.n_points:
            pd.point_data[o.scalar_label] = o.scalars
            fin = o.scalars[np.isfinite(o.scalars)]
            lim = (float(fin.min()), float(fin.max())) if fin.size else (0, 1)
            if "Deviation" in o.scalar_label:
                m = max(abs(lim[0]), abs(lim[1])) or 1
                lim = (-m, m)
            acts.append(self.plotter.add_mesh(pd, scalars=o.scalar_label, cmap="jet_r" if "Thick" in o.scalar_label else "coolwarm",
                                              clim=lim, nan_color="#808080", scalar_bar_args={"title": o.scalar_label,
                                                                                               "vertical": True}, **kw))
        else:
            acts.append(self.plotter.add_mesh(pd, color=o.color, **kw))
        acts[0]._mg_uid = o.uid
        if o.overlay == "selfint":
            idx = ops.self_intersecting_faces(o.mesh)
            if idx.size:
                acts.append(self.plotter.add_mesh(pd.extract_cells(idx), color="red", pickable=False,
                                                  name=f"si{o.uid}"))
        elif o.overlay == "holes":
            segs = ops.hole_edges_xyz(o.mesh)
            if len(segs):
                pts = segs.reshape(-1, 3)
                lines = np.hstack([[2, 2 * i, 2 * i + 1] for i in range(len(segs))])
                acts.append(self.plotter.add_mesh(pv.PolyData(pts, lines=lines), color="red", line_width=4,
                                                  pickable=False, name=f"ho{o.uid}"))
        self.actors[o.uid] = acts

    def _rebuild_list(self, select=None):
        if select is None:
            select = {it.data(Qt.UserRole) for it in self.list.selectedItems()}
        self.list.blockSignals(True)
        self.list.clear()
        for o in self.objs:
            it = QtWidgets.QListWidgetItem(o.name)
            it.setData(Qt.UserRole, o.uid)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            it.setCheckState(Qt.Checked if o.visible else Qt.Unchecked)
            pm = QtGui.QPixmap(14, 14)
            pm.fill(QtGui.QColor(o.color))
            it.setIcon(QtGui.QIcon(pm))
            self.list.addItem(it)
            if o.uid in select:
                it.setSelected(True)
        self.list.blockSignals(False)
        for cb in (self.bool_a, self.bool_b, self.dev_ref, self.h_obj, self.col_src):
            cur = cb.currentData()
            cb.clear()
            for o in self.meshes():
                cb.addItem(o.name, o.uid)
            i = cb.findData(cur)
            if i >= 0:
                cb.setCurrentIndex(i)
        if hasattr(self, "al_ref"):
            self._refresh_align_combo()
        if self.bool_b.count() > 1 and self.bool_b.currentIndex() == self.bool_a.currentIndex():
            self.bool_b.setCurrentIndex(1)
        self._selection_changed()

    def _item_changed(self, it):
        uid = it.data(Qt.UserRole)
        for o in self.objs:
            if o.uid == uid:
                vis = it.checkState() == Qt.Checked
                if o.name != it.text():
                    o.name = it.text()
                    self._rebuild_list()
                if vis != o.visible:
                    o.visible = vis
                    self._draw(o)
                    self.plotter.render()

    def _selection_changed(self):
        sel = self.selected()
        for o in self.objs:
            for a in self.actors.get(o.uid, [])[:1]:
                try:
                    a.prop.line_width = 1
                    a.prop.show_edges = self.show_edges or (o in sel and len(self.objs) > 1 and False)
                    a.prop.ambient = 0.25 if o in sel else 0.0
                except Exception:
                    pass
        self.plotter.render()
        self._show_quick_info(sel)
        if getattr(self, "handle_mode", None):
            uids = {o.uid for o in sel}
            if not uids:
                QtCore.QTimer.singleShot(0, self.stop_handles)
            elif uids != set(self.handle_uids):
                mode = self.handle_mode
                QtCore.QTimer.singleShot(0, lambda: self.start_handles(mode))  # handles follow the selection
        if getattr(self, "healer_page", None) is not None and self.worker is None:
            QtCore.QTimer.singleShot(0, lambda: self.heal_sync_object())

    def _show_quick_info(self, sel):
        others = [o for o in self._sel_all() if o.lines is not None or o.vol is not None]
        if others and not sel:
            o = others[0]
            if o.lines is not None:
                self.info.setHtml(f"<b>{o.name}</b> (lines)<br>" + "<br>".join(f"{k}: {v}" for k, v in o.lines.info().items())
                                  + "<br><br><i>Lines page has the tools for it.</i>")
            else:
                self.info.setHtml(f"<b>{o.name}</b> (voxels)<br>" + "<br>".join(f"{k}: {v}" for k, v in o.vol.stats().items())
                                  + "<br><br><i>CT &amp; Voxels page has the tools for it.</i>")
            return
        clouds = self.selected_clouds()
        if clouds and not sel:
            o = clouds[0]
            lo, hi = o.cloud.bbox()
            s = hi - lo
            self.info.setHtml(f"<b>{o.name}</b> (point cloud)<br>{o.cloud.n:,} points<br>"
                              f"Size: {s[0]:.2f} × {s[1]:.2f} × {s[2]:.2f} mm<br>"
                              f"Normals: {'yes' if o.cloud.normals is not None else 'no'}"
                              "<br><br><i>Point Clouds page has the tools for it.</i>")
            return
        if not sel:
            self.info.setHtml(f"<i>{len(self.objs)} object(s). Click one in the list or the view.</i>")
            return
        rows = []
        for o in sel[:6]:
            m = o.mesh
            bb = m.computeBoundingBox().size()
            rows.append(f"<b>{o.name}</b><br>{m.topology.numValidFaces():,} triangles<br>"
                        f"Size: {bb.x:.2f} × {bb.y:.2f} × {bb.z:.2f} mm")
        if len(sel) > 6:
            rows.append(f"… and {len(sel) - 6} more")
        self.info.setHtml("<br><br>".join(rows) + "<br><br><i>Inspect &amp; Repair → Analyse for a full report.</i>")

    def _update_totals(self):
        tris = sum(o.mesh.topology.numValidFaces() for o in self.objs if o.mesh is not None)
        pts = sum(o.cloud.n for o in self.objs if o.cloud is not None)
        self.status.showMessage(f"{len(self.objs)} object(s), {tris:,} triangles" + (f", {pts:,} points" if pts else ""))

    def object_clicked(self, o):
        if o is None:
            if not (QtWidgets.QApplication.keyboardModifiers() & Qt.ControlModifier):
                self.list.clearSelection()
            return
        uid = o.uid
        mods = QtWidgets.QApplication.keyboardModifiers()
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(Qt.UserRole) == uid:
                if mods & Qt.ControlModifier:
                    it.setSelected(not it.isSelected())
                else:
                    self.list.clearSelection()
                    it.setSelected(True)
                self.list.scrollToItem(it)

    def fit_view(self):
        self.plotter.reset_camera()
        self.plotter.render()

    def _toggle_edges(self, v):
        self.show_edges = v
        self.refresh_all()

    def _toggle_bed(self, v):
        self.show_bed = v
        self.settings.setValue("show_bed", "true" if v else "false")
        self._draw_bed()
        self.plotter.render()

    def _set_bed_size(self):
        v, ok = QtWidgets.QInputDialog.getDouble(self, "Bed size", "Square bed size (mm):", self.bed_size, 50, 2000, 0)
        if ok:
            self.bed_size = v
            self.settings.setValue("bed_size", v)
            self._draw_bed()
            self.plotter.render()

    def _toggle_gpu(self, v):
        ops.USE_GPU = bool(v) and ops.CUDA_OK
        self.gpu_label.setText(ops.gpu_status())

    # ---------------------------------------------------------- running operations
    def busy(self, on, text=""):
        # The panels stay usable: anything clicked while a job runs is queued and runs next.
        if on:
            self._busy_cursor = text != "Inspect"
            if self._busy_cursor:
                QtWidgets.QApplication.setOverrideCursor(Qt.BusyCursor)
            self.status.showMessage(text + " …")
        elif getattr(self, "_busy_cursor", False):
            QtWidgets.QApplication.restoreOverrideCursor()
            self._busy_cursor = False

    def run_job(self, title, fn, on_done):
        """Run fn(log) in a background thread, then on_done(result) in the UI thread.
        If another job is running, this one waits its turn."""
        if self.worker is not None:
            if not hasattr(self, "job_queue"):
                self.job_queue = []
            # a repeated inspection only needs to run once
            if title == "Inspect":
                self.job_queue = [j for j in self.job_queue if j[0] != "Inspect"]
            self.job_queue.append((title, fn, on_done))
            self.status.showMessage(f"{title} queued …")
            return
        self.busy(True, title)
        t0 = time.time()
        w = Worker(fn)
        w.log.connect(lambda s: self.log(f"{title}: {s}"))

        def ok(res):
            self.worker = None
            self.busy(False)
            try:
                on_done(res)
                self.log(f"{title} done in {time.time() - t0:.1f}s")
            except Exception as e:
                self._error(title, f"{e}\n\n{traceback.format_exc(limit=4)}")
            self._update_totals()
            self._next_job()

        def bad(msg):
            self.worker = None
            self.busy(False)
            self._error(title, msg)
            self._next_job()

        w.done.connect(ok)
        w.failed.connect(bad)
        # keep the thread object alive until its thread has really ended (Qt aborts otherwise)
        if not hasattr(self, "_threads"):
            self._threads = set()
        self._threads.add(w)
        w.finished.connect(lambda w=w: self._threads.discard(w))
        self.worker = w
        w.start()

    def _next_job(self):
        q = getattr(self, "job_queue", [])
        if q and self.worker is None:
            self.run_job(*q.pop(0))

    def _error(self, title, msg):
        self.log(f"{title} FAILED: {msg.splitlines()[0]}")
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "MeshGuy", f"{title} failed:\n\n{msg.split(chr(10)+chr(10))[0]}")
        box.setDetailedText(msg)
        box.exec()

    def run_each(self, title, fn, pass_log=False):
        sel = self.need_selection()
        if not sel:
            return
        meshes = [(o.uid, ops.copy(o.mesh)) for o in sel]

        def job(log):
            out = []
            for uid, m in meshes:
                out.append((uid, fn(m, log) if pass_log else fn(m)))
            return out

        def done(res):
            self.push_undo()
            for uid, m in res:
                for o in self.objs:
                    if o.uid == uid:
                        before = o.mesh.topology.numValidFaces()
                        o.colors = tools3.carry_colors(o.mesh, o.colors, m)
                        o.mesh = m
                        o.scalars = None
                        o.overlay = ""
                        o.face_sel = None
                        self.log(f"{title}: {o.name}  {before:,} → {m.topology.numValidFaces():,} triangles")
            self.refresh_all()

        self.run_job(title, job, done)

    # ---------------------------------------------------------- file
    def open_dialog(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Open 3D files", self.last_dir, fileio.open_filter())
        if files:
            self.open_files(files)

    def open_files(self, files):
        files = [f for f in files if os.path.isfile(f)]
        gcode = [f for f in files if f.lower().endswith((".gcode", ".gco", ".gcode.3mf"))]
        for g in gcode:  # sliced files: rebuild the printed objects
            self.gcode_to_objects(g)
        files = [f for f in files if f not in gcode]
        if not files:
            return
        self.last_dir = os.path.dirname(files[0])
        self.settings.setValue("last_dir", self.last_dir)
        for p in files:
            self.add_recent(p)
        yup = self.yup.isChecked()

        def job(log):
            out = []
            for f in files:
                try:
                    items = fileio.load(f, yup)
                    ext = os.path.splitext(f)[1].lower()
                    flip = yup and ext in fileio.Y_UP
                    ncol = 0
                    for n, m in items:
                        c = None
                        if ext in (".ply", ".obj", ".glb", ".gltf", ".3mf", ".off", ".dae", ".fbx", ".wrl",
                                   ".x3d", ".blend", ".3ds", ".usd", ".usdz", ".ase", ".lwo"):
                            try:
                                c = tools3.colors_from_file(f, m, flip)
                            except Exception:
                                c = None
                        ncol += c is not None
                        out.append((n, m, c))
                    log(f"loaded {os.path.basename(f)}: {len(items)} object(s)" + (", with colours" if ncol else ""))
                except Exception as e:
                    log(f"could not load {os.path.basename(f)}: {e}")
            return out

        def done(items):
            if not items:
                QtWidgets.QMessageBox.warning(self, "MeshGuy", "Nothing could be loaded. See the log for details.")
                return
            self.push_undo()
            new = set()
            for n, m, c in items:
                o = self.add_obj(n, m)
                o.colors = c
                new.add(o.uid)
            items = [(n, m) for n, m, _ in items]
            self.refresh_all(select=new, fit=True)
            big = [n for n, m in items if m.computeBoundingBox().diagonal() < 2]
            if big:
                self.log("Some objects are under 2 mm across; the file may be in metres or cm. "
                         "Use Move, Rotate & Scale → Convert units.")

        self.run_job("Open", job, done)

    def save_dialog(self, selected_only):
        objs = self.selected() if selected_only else self.meshes()
        if not objs:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Nothing to save.")
            return
        default = os.path.join(self.last_dir, (objs[0].name if len(objs) == 1 else "meshguy") + ".3mf")
        path, filt = QtWidgets.QFileDialog.getSaveFileName(self, "Save as", default, fileio.save_filter())
        if not path:
            return
        if not os.path.splitext(path)[1]:
            for n, e in fileio.SAVE_FORMATS:
                if n in filt:
                    path += e
        items = [(o.name, ops.copy(o.mesh)) for o in objs]
        cols = [o.colors for o in objs]
        self.last_dir = os.path.dirname(path)
        self.settings.setValue("last_dir", self.last_dir)
        ext = os.path.splitext(path)[1].lower()
        if len(items) > 1 and ext not in (".3mf", ".glb"):
            self.log(f"{ext} holds one mesh: the {len(items)} objects are combined into one.")
        colored = any(c is not None for c in cols) and ext in (".ply", ".obj", ".glb", ".3mf")
        if any(c is not None for c in cols) and not colored:
            self.log(f"{ext} cannot store colours: saved without them (use 3MF, PLY, OBJ or GLB to keep colours).")

        def job(log):
            if colored:
                tools3.save_colored(path, [(n, m, c) for (n, m), c in zip(items, cols)])
            else:
                fileio.save(path, items)

        self.run_job("Save", job, lambda _: self.log(f"Saved {path}" + (" with colours" if colored else "")))

    def export_each(self):
        sel = self.need_selection()
        if not sel:
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Export to folder", self.last_dir)
        if not folder:
            return
        ext, ok = QtWidgets.QInputDialog.getItem(self, "Format", "File format:", [e for _, e in fileio.SAVE_FORMATS], 0, False)
        if not ok:
            return
        items = [(o.name, ops.copy(o.mesh)) for o in sel]

        def job(log):
            for n, m in items:
                safe = "".join(c if c not in '<>:"/\\|?*' else "_" for c in n)
                fileio.save(os.path.join(folder, safe + ext), [(n, m)])
                log(f"saved {safe}{ext}")

        self.run_job("Export", job, lambda _: None)

    def import_dicom(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder of DICOM slices", self.last_dir)
        if not folder:
            return
        iso, ok = QtWidgets.QInputDialog.getText(
            self, "Surface level", "Density for the surface (blank = automatic; bone in CT is about 300-400):")
        if not ok:
            return
        try:
            level = float(iso) if iso.strip() else None
        except ValueError:
            level = None

        def done(res):
            m, (lo, hi) = res
            self.push_undo()
            new = self.add_obj(os.path.basename(folder) or "scan", m)
            self.refresh_all(select={new.uid}, fit=True)
            self.log(f"Scan density range {lo:.0f} to {hi:.0f}. Re-import with another level to change the surface.")

        self.run_job("DICOM import", lambda log: ops.dicom_to_mesh(folder, level), done)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open_files([u.toLocalFile() for u in e.mimeData().urls()])

    # ---------------------------------------------------------- object commands
    def pick_color(self):
        sel = self._sel_all()
        if not sel:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Select an object first.")
            return
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(sel[0].color), self)
        if c.isValid():
            self.push_undo()
            for o in sel:
                o.color = c.name()
            self.refresh_all()

    def duplicate(self):
        sel = self.need_selection()
        if not sel:
            return
        self.push_undo()
        new = {self.add_obj(o.name + " copy", ops.translate(o.mesh, 5, 5, 0)).uid for o in sel}
        self.refresh_all(select=new)

    def delete_selected(self):
        sel = self._sel_all()
        if not sel:
            return
        self.push_undo()
        ids = {o.uid for o in sel}
        self.objs = [o for o in self.objs if o.uid not in ids]
        self.refresh_all(select=set())

    def merge_selected(self):
        sel = self.need_selection(2)
        if not sel:
            return
        self.push_undo()
        m = ops.merge([o.mesh for o in sel])
        ids = {o.uid for o in sel}
        self.objs = [o for o in self.objs if o.uid not in ids]
        new = self.add_obj(sel[0].name + " merged", m, sel[0].color)
        self.refresh_all(select={new.uid})

    def split_selected(self):
        sel = self.need_selection()
        if not sel:
            return
        jobs = [(o.uid, o.name, ops.copy(o.mesh)) for o in sel]

        def done(res):
            self.push_undo()
            new = set()
            for uid, name, parts in res:
                if len(parts) < 2:
                    self.log(f"{name} is already one piece")
                    continue
                self.objs = [o for o in self.objs if o.uid != uid]
                for i, p in enumerate(parts):
                    new.add(self.add_obj(f"{name} part {i + 1}", p).uid)
                self.log(f"{name}: split into {len(parts)} parts")
            self.refresh_all(select=new)

        self.run_job("Split", lambda log: [(u, n, ops.split_parts(m)) for u, n, m in jobs], done)

    def clear_overlays(self):
        self.clear_extras()
        self.show_bbox = self.show_normals = False
        for o in self.objs:
            o.scalars = None
            o.overlay = ""
        if self.measure_widget is not None:
            self.toggle_measure()
        self.refresh_all()

    def set_overlay(self, kind):
        sel = self.need_selection()
        if not sel:
            return
        for o in sel:
            o.overlay = kind
            o.scalars = None
        self.refresh_all()
        if kind == "holes":
            self.log("Holes: " + ", ".join(f"{o.name}: {len(ops.holes(o.mesh))}" for o in sel))
        else:
            self.log("Self-intersecting triangles: " + ", ".join(
                f"{o.name}: {len(ops.self_intersecting_faces(o.mesh))}" for o in sel))

    def analyse_selected(self):
        sel = self.need_selection()
        if not sel:
            return
        jobs = [(o.name, ops.copy(o.mesh)) for o in sel]

        def done(res):
            html = []
            for name, a in res:
                ok = a["closed"] and not a.get("self_intersections") and a["parts"] >= 1
                verdict = ("<span style='color:#3c3'>✔ Looks printable</span>" if ok else
                           "<span style='color:#e55'>✘ Needs repair</span>")
                vol = f"{a['volume']:,.2f} mm³ ({a['volume'] / 1000:,.2f} cm³)" if a["volume"] is not None else "– (not closed)"
                html.append(
                    f"<b>{name}</b> {verdict}<table>"
                    f"<tr><td>Triangles</td><td>{a['triangles']:,}</td></tr>"
                    f"<tr><td>Vertices</td><td>{a['vertices']:,}</td></tr>"
                    f"<tr><td>Size</td><td>{a['size'][0]:.2f} × {a['size'][1]:.2f} × {a['size'][2]:.2f} mm</td></tr>"
                    f"<tr><td>Lowest Z</td><td>{a['min'][2]:.3f} mm</td></tr>"
                    f"<tr><td>Surface area</td><td>{a['area']:,.2f} mm²</td></tr>"
                    f"<tr><td>Volume</td><td>{vol}</td></tr>"
                    f"<tr><td>Holes</td><td>{a['holes']}</td></tr>"
                    f"<tr><td>Self-intersections</td><td>{a.get('self_intersections')}</td></tr>"
                    f"<tr><td>Loose parts</td><td>{a['parts']}</td></tr></table>")
            self.info.setHtml("<br>".join(html))

        self.run_job("Analyse", lambda log: [(n, ops.analyze(m)) for n, m in jobs], done)

    # ---------------------------------------------------------- tool commands
    def _obj(self, uid):
        for o in self.objs:
            if o.uid == uid:
                return o
        return None

    def do_boolean(self):
        a, b = self._obj(self.bool_a.currentData()), self._obj(self.bool_b.currentData())
        if not a or not b or a is b:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Choose two different objects as A and B.")
            return
        opname = self.bool_op.currentText()
        keep = self.bool_keep.isChecked()

        def done(m):
            self.push_undo()
            if keep:
                a.visible = b.visible = False
            else:
                self.objs = [o for o in self.objs if o.uid not in (a.uid, b.uid)]
            new = self.add_obj(f"{a.name} {opname.split()[0].lower()} {b.name}", m, a.color)
            self.refresh_all(select={new.uid})

        ma, mb = ops.copy(a.mesh), ops.copy(b.mesh)
        self.run_job(opname, lambda log: ops.boolean(ma, mb, opname), done)

    def unite_selected(self):
        sel = self.need_selection(2)
        if not sel:
            return
        meshes = [ops.copy(o.mesh) for o in sel]

        def done(m):
            self.push_undo()
            ids = {o.uid for o in sel}
            self.objs = [o for o in self.objs if o.uid not in ids]
            new = self.add_obj(sel[0].name + " united", m, sel[0].color)
            self.refresh_all(select={new.uid})

        self.run_job("Unite", lambda log: ops.unite_many(meshes), done)

    def _cut_middle(self):
        sel = self.need_selection()
        if not sel:
            return
        c = sel[0].mesh.computeBoundingBox().center()
        self.cut_pos.setValue({"X": c.x, "Y": c.y, "Z": c.z}[self.cut_axis.currentText()])

    def _hide_plane_preview(self):
        if self.plane_preview is not None:
            self.plotter.remove_actor(self.plane_preview)
            self.plane_preview = None
            self.plotter.render()

    def _update_plane_preview(self):
        self._hide_plane_preview()
        if not self.objs:
            return
        sel = self.selected() or self.meshes()
        bb = [o.mesh.computeBoundingBox() for o in sel]
        lo = np.min([[b.min.x, b.min.y, b.min.z] for b in bb], axis=0)
        hi = np.max([[b.max.x, b.max.y, b.max.z] for b in bb], axis=0)
        ctr = (lo + hi) / 2
        k = "XYZ".index(self.cut_axis.currentText())
        ctr[k] = self.cut_pos.value()
        n = [0, 0, 0]
        n[k] = 1
        size = float(np.max(hi - lo)) * 1.3 + 1
        self.plane_preview = self.plotter.add_mesh(pv.Plane(center=ctr, direction=n, i_size=size, j_size=size),
                                                   color="yellow", opacity=0.25, pickable=False)
        self.plotter.render()

    def do_cut(self):
        sel = self.need_selection()
        if not sel:
            return
        axis, pos, cap, keep = (self.cut_axis.currentText(), self.cut_pos.value(), self.cut_cap.isChecked(),
                                self.cut_keep.currentIndex())
        jobs = [(o.uid, o.name, o.color, ops.copy(o.mesh)) for o in sel]

        def done(res):
            self.push_undo()
            new = set()
            for uid, name, color, (lo, hi) in res:
                self.objs = [o for o in self.objs if o.uid != uid]
                if keep in (0, 1) and lo.topology.numValidFaces():
                    new.add(self.add_obj(f"{name} below", lo, color).uid)
                if keep in (0, 2) and hi.topology.numValidFaces():
                    new.add(self.add_obj(f"{name} above", hi).uid)
            self._hide_plane_preview()
            self.refresh_all(select=new)

        self.run_job("Cut", lambda log: [(u, n, c, ops.plane_cut(m, axis, pos, cap)) for u, n, c, m in jobs], done)

    def do_hollow_halves(self):
        sel = self.need_selection()
        if not sel:
            return
        axis, pos, wall, q = self.cut_axis.currentText(), self.cut_pos.value(), self.hh_wall.value(), self.quality()
        jobs = [(o.uid, o.name, o.color, ops.copy(o.mesh)) for o in sel]

        def done(res):
            self.push_undo()
            new = set()
            for uid, name, color, (a, b) in res:
                self.objs = [o for o in self.objs if o.uid != uid]
                new.add(self.add_obj(f"{name} shell A", a, color).uid)
                new.add(self.add_obj(f"{name} shell B", b).uid)
            self._hide_plane_preview()
            self.refresh_all(select=new)

        self.run_job("Hollow halves", lambda log: [(u, n, c, ops.hollow_halves(m, axis, pos, wall, q))
                                                   for u, n, c, m in jobs], done)

    def _avg_edge(self):
        sel = self.need_selection()
        if sel:
            self.rem_len.setValue(float(sel[0].mesh.averageEdgeLength()))

    def do_scale(self):
        s = [x.value() / 100 for x in self.sc]
        if 0 in s:
            return
        self.run_each("Scale", lambda m: ops.scale(m, *s))

    def do_resize(self):
        k = "XYZ".index(self.size_axis.currentText())
        target = self.size_val.value()

        def fn(m):
            sz = m.computeBoundingBox().size()
            cur = [sz.x, sz.y, sz.z][k]
            f = target / cur if cur > 0 else 1
            return ops.scale(m, f, f, f)

        self.run_each("Resize", fn)

    def toggle_measure(self):
        if self.measure_widget is not None:
            self.plotter.clear_measure_widgets()
            self.measure_widget = None
            self.log("Measuring off")
            return
        self.measure_widget = self.plotter.add_measurement_widget(
            callback=lambda a, b, d: self.log(f"Distance: {d:.3f} mm  ({np.round(a, 3)} → {np.round(b, 3)})"))
        self.log("Measuring on: click two points in the view (click the button again to stop)")

    def distance_between(self):
        sel = self.need_selection(2)
        if not sel:
            return
        a, b = sel[0], sel[1]
        ma, mb = ops.copy(a.mesh), ops.copy(b.mesh)
        self.run_job("Distance", lambda log: ops.min_distance(ma, mb),
                     lambda d: self.log(f"Closest distance {a.name} ↔ {b.name}: {d:.3f} mm "
                                        + ("(they overlap)" if d < 0 else "")))

    def do_deviation(self):
        ref = self._obj(self.dev_ref.currentData())
        sel = [o for o in (self.need_selection() or []) if ref and o.uid != ref.uid]
        if not ref or not sel:
            QtWidgets.QMessageBox.information(self, "MeshGuy", "Choose a reference object and select other object(s).")
            return
        jobs = [(o.uid, ops.copy(o.mesh)) for o in sel]
        refm = ops.copy(ref.mesh)

        def done(res):
            for uid, d in res:
                o = self._obj(uid)
                if o:
                    o.scalars, o.scalar_label, o.overlay = d, "Deviation (mm)", ""
                    self.log(f"Deviation {o.name} vs {ref.name}: max out {np.nanmax(d):.3f} mm, "
                             f"max in {np.nanmin(d):.3f} mm, average {np.nanmean(np.abs(d)):.3f} mm")
            self.refresh_all()

        self.run_job("Deviation", lambda log: [(u, ops.deviation(refm, m)) for u, m in jobs], done)

    def scalar_map(self, label, fn):
        sel = self.need_selection()
        if not sel:
            return
        jobs = [(o.uid, ops.copy(o.mesh)) for o in sel]

        def done(res):
            for uid, d in res:
                o = self._obj(uid)
                if o:
                    o.scalars, o.scalar_label, o.overlay = d, label, ""
                    fin = d[np.isfinite(d)]
                    if fin.size:
                        self.log(f"{label} {o.name}: min {fin.min():.3f}, max {fin.max():.3f}")
            self.refresh_all()

        self.run_job(label, lambda log: [(u, fn(m)) for u, m in jobs], done)

    def add_primitive(self):
        kind, size = self.prim.currentText(), self.prim_size.value()
        m = ops.primitive(kind, size)
        self.push_undo()
        new = self.add_obj(kind, m)
        self.refresh_all(select={new.uid}, fit=len(self.objs) == 1)

    def about(self):
        QtWidgets.QMessageBox.about(
            self, "About MeshGuy",
            "<b>MeshGuy</b> – portable mesh repair and editing.<br><br>"
            "Geometry engine: MeshLib (free for non-commercial use).<br>"
            "Viewer: VTK / PyVista, UI: Qt (PySide6).<br>"
            "Formats: Assimp, trimesh.<br><br>" + ops.gpu_status())

    def closeEvent(self, e):
        self.clean_exit()
        self.settings.setValue("geometry", self.saveGeometry())
        try:
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(e)


def style(app):
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    for role, col in [(QtGui.QPalette.Window, "#2b2d31"), (QtGui.QPalette.WindowText, "#e6e6e6"),
                      (QtGui.QPalette.Base, "#1e1f22"), (QtGui.QPalette.AlternateBase, "#2b2d31"),
                      (QtGui.QPalette.Text, "#e6e6e6"), (QtGui.QPalette.Button, "#3a3d43"),
                      (QtGui.QPalette.ButtonText, "#e6e6e6"), (QtGui.QPalette.Highlight, "#4f9be8"),
                      (QtGui.QPalette.HighlightedText, "#ffffff"), (QtGui.QPalette.ToolTipBase, "#1e1f22"),
                      (QtGui.QPalette.ToolTipText, "#e6e6e6"), (QtGui.QPalette.Mid, "#9a9a9a")]:
        pal.setColor(role, QtGui.QColor(col))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor("#777"))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor("#777"))
    app.setPalette(pal)


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    QtWidgets.QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication(argv)
    app.setApplicationName("MeshGuy")
    style(app)
    win = MainWindow(files=[a for a in argv[1:] if os.path.isfile(a)])
    win.show()
    return app.exec()
