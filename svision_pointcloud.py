"""
svision_pointcloud.py
Point cloud display and processing for SVision.

Requirements (optional — feature degrades gracefully if not installed):
    pip install open3d          # preferred 3D viewer
    pip install matplotlib      # fallback 3D scatter viewer

Usage:
    pcd = PointCloudBuilder(fx, fy, cx, cy)
    pcd.update(bgr_frame, depth_mm)     # call on every frame
    cloud_xyz = pcd.get_xyz()           # Nx3 float32

The PointCloudWidget (QWidget) shows a live pseudo-colour depth image
and optionally opens an Open3D or Matplotlib 3D viewer window.
"""

import numpy as np
import cv2
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout,
                              QPushButton, QLabel, QCheckBox, QSlider,
                              QGroupBox, QSizePolicy, QSplitter,
                              QTableWidget, QTableWidgetItem, QHeaderView,
                              QLineEdit, QGridLayout, QMessageBox)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap

from svision_camera import CameraThread

try:
    import open3d as o3d
    OPEN3D_OK = True
except ImportError:
    OPEN3D_OK = False

try:
    import matplotlib
    matplotlib.use('Agg')          # headless backend — avoid conflicts with Qt
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
    MATPLOTLIB_OK = True
except ImportError:
    MATPLOTLIB_OK = False

from svision_3d import Scene3DBuilder


# ── point cloud builder ───────────────────────────────────────────────────────

class PointCloudBuilder:
    """
    Converts (BGR image + depth map in mm) → XYZ point cloud.

    Parameters fx, fy, cx, cy are camera intrinsics in pixels.
    If not supplied, rough defaults are used (quality will be lower).
    """

    def __init__(self, fx: float = 1000.0, fy: float = 1000.0,
                 cx: float = 640.0, cy: float = 480.0):
        self.fx, self.fy = fx, fy
        self.cx, self.cy = cx, cy
        self._xyz   = None   # Nx3 float32
        self._rgb   = None   # Nx3 uint8  BGR

    def set_intrinsics(self, fx, fy, cx, cy):
        self.fx, self.fy = float(fx), float(fy)
        self.cx, self.cy = float(cx), float(cy)

    def update(self, bgr: np.ndarray, depth_mm: np.ndarray):
        """
        Build point cloud from color + depth frame.
        depth_mm  : float32 H×W array, 0 = invalid.
        """
        if depth_mm is None or depth_mm.ndim != 2:
            return
        h, w = depth_mm.shape
        if bgr.shape[:2] != (h, w):
            bgr = cv2.resize(bgr, (w, h))

        # valid mask — ignore zero/negative depth
        valid = depth_mm > 0
        rows, cols = np.where(valid)
        z = depth_mm[rows, cols]            # mm
        x = (cols - self.cx) * z / self.fx
        y = (rows - self.cy) * z / self.fy
        self._xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        self._rgb = bgr[rows, cols][:, ::-1]  # BGR → RGB

    def get_xyz(self) -> np.ndarray:
        """Return Nx3 float32 XYZ array (mm), or empty array if no data."""
        return self._xyz if self._xyz is not None else np.zeros((0, 3), np.float32)

    def get_rgb(self) -> np.ndarray:
        """Return Nx3 uint8 RGB colours matching get_xyz()."""
        return self._rgb if self._rgb is not None else np.zeros((0, 3), np.uint8)

    def depth_to_colormap(self, depth_mm: np.ndarray,
                          max_mm: float = 2000.0) -> np.ndarray:
        """Convert depth map to a TURBO colour image for display (H×W×3 BGR)."""
        if depth_mm is None:
            return None
        norm = np.clip(depth_mm / max_mm, 0, 1)
        gray = (norm * 255).astype(np.uint8)
        return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


# ── Open3D viewer (non-blocking, runs in its own process space) ───────────────

class Open3DViewer:
    """
    Wraps an open3d.visualization.Visualizer window.

    show_scene(geoms)  — display a list of Open3D geometry objects.
                          Rebuilds the scene when the geometry count changes.
    show(xyz, rgb)     — legacy single-cloud display (still usable).
    """

    def __init__(self, title: str = 'SVision — 3D Detection'):
        self._vis         = None
        self._title       = title
        self._open        = False
        self._geom_count  = 0
        self._pcd         = None   # kept for legacy show() path

    # ── scene-based API (multi-geometry) ─────────────────────────────

    def show_scene(self, geometries: list):
        """Display a complete scene (background + per-object clusters + OBBs + axes)."""
        if not OPEN3D_OK or not geometries:
            return
        self._ensure_window()
        if len(geometries) != self._geom_count:
            # Geometry count changed → rebuild
            self._vis.clear_geometries()
            for g in geometries:
                self._vis.add_geometry(g)
            self._geom_count = len(geometries)
            self._vis.reset_view_point(True)
        else:
            for g in geometries:
                try:
                    self._vis.update_geometry(g)
                except Exception:
                    pass
        self._vis.poll_events()
        self._vis.update_renderer()

    # ── legacy single-cloud API ───────────────────────────────────────

    def show(self, xyz: np.ndarray, rgb: np.ndarray = None):
        """Legacy: show a single point cloud (depth-coloured)."""
        if not OPEN3D_OK or xyz is None or len(xyz) == 0:
            return
        self._ensure_window()
        if self._pcd is None:
            self._pcd = o3d.geometry.PointCloud()
            self._vis.add_geometry(self._pcd)
            self._geom_count = 1

        self._pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
        if rgb is not None and len(rgb) == len(xyz):
            self._pcd.colors = o3d.utility.Vector3dVector(
                rgb.astype(np.float64) / 255.0)
        else:
            z = xyz[:, 2]
            z_norm = (z - z.min()) / (z.ptp() + 1e-6)
            colours = plt.cm.turbo(z_norm)[:, :3] if MATPLOTLIB_OK else \
                      np.column_stack([z_norm, 1 - z_norm, np.zeros_like(z_norm)])
            self._pcd.colors = o3d.utility.Vector3dVector(colours)

        self._vis.update_geometry(self._pcd)
        self._vis.poll_events()
        self._vis.update_renderer()

    # ── helpers ───────────────────────────────────────────────────────

    def _ensure_window(self):
        if not self._open:
            self._vis = o3d.visualization.Visualizer()
            self._vis.create_window(window_name=self._title,
                                    width=1000, height=750)
            opt = self._vis.get_render_option()
            opt.background_color = np.array([0.04, 0.04, 0.08])
            opt.point_size = 2.0
            self._open       = True
            self._geom_count = 0
            self._pcd        = None

    def close(self):
        if self._vis and self._open:
            try:
                self._vis.destroy_window()
            except Exception:
                pass
        self._open        = False
        self._vis         = None
        self._geom_count  = 0
        self._pcd         = None


# ── simple image display widget (no dependency on svision_main) ──────────────

class _DepthImageWidget(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet('background:#0d1117;border:1px solid #30363d;color:#8b949e')
        self._arr = None

    def update_frame(self, bgr: np.ndarray):
        self._arr = bgr
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.width(), self.height(), Qt.KeepAspectRatio, Qt.FastTransformation)
        self.setPixmap(pix)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._arr is not None:
            self.update_frame(self._arr)


# ── Point Cloud Tab widget ────────────────────────────────────────────────────

class PointCloudTab(QWidget):
    """
    3D View tab:
      Left  — live annotated detection feed (works with any camera)
      Right — depth colourmap / point cloud (depth cameras only)
      Bottom — per-object 6DOF table + PLC send status
    """

    # Emitted on every detection so main window can route to Robot/PLC tab
    detection_ready = pyqtSignal(object, object, object)   # ann, mask, poses

    def __init__(self, parent=None):
        super().__init__(parent)
        self._builder      = PointCloudBuilder()
        self._scene_bld    = Scene3DBuilder()
        self._viewer       = Open3DViewer('SVision — 3D Detection Scene')
        self._depth        = None
        self._bgr          = None
        self._poses        = []
        self._ann_bgr      = None   # latest annotated detection frame
        self._plc_ok       = False  # updated from main window
        self._cam_3d       = None   # dedicated 3D camera thread (managed here)
        self._build()

        self._refresh = QTimer(self)
        self._refresh.timeout.connect(self._update_display)
        self._refresh.start(100)

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(4)

        # ── 3D Camera connection group ────────────────────────────────
        cam_grp = QGroupBox('3D Camera Connection  (GigE depth / stereo camera)')
        cam_grp.setStyleSheet(
            'QGroupBox{border:1px solid #2d6a4f;border-radius:4px;'
            'margin-top:8px;color:#52b788;font-weight:700}'
            'QGroupBox::title{subcontrol-origin:margin;left:8px;padding:0 4px}')
        cgl = QHBoxLayout(cam_grp)
        cgl.setSpacing(8)

        cgl.addWidget(QLabel('IP Address:'))
        self.edt_ip = QLineEdit()
        self.edt_ip.setPlaceholderText('e.g. 192.168.1.100')
        self.edt_ip.setFixedWidth(150)
        self.edt_ip.setToolTip('IP address of the 3D/depth camera on the network')
        cgl.addWidget(self.edt_ip)

        self.btn_cam3d_connect = QPushButton('Connect')
        self.btn_cam3d_connect.setObjectName('g')
        self.btn_cam3d_connect.setFixedWidth(80)
        self.btn_cam3d_disconnect = QPushButton('Disconnect')
        self.btn_cam3d_disconnect.setObjectName('r')
        self.btn_cam3d_disconnect.setFixedWidth(90)
        self.btn_cam3d_disconnect.setEnabled(False)
        cgl.addWidget(self.btn_cam3d_connect)
        cgl.addWidget(self.btn_cam3d_disconnect)

        cgl.addSpacing(12)

        # Camera info labels (populated on connect)
        info_grid = QGridLayout(); info_grid.setSpacing(3)
        self._3d_info = {}
        for row, (key, lbl) in enumerate([
            ('model',  'Model:'),
            ('serial', 'Serial:'),
            ('mac',    'MAC:'),
        ]):
            info_grid.addWidget(QLabel(lbl), row, 0)
            val = QLabel('--')
            val.setStyleSheet('color:#cdd6f4;font-weight:700')
            val.setMinimumWidth(180)
            info_grid.addWidget(val, row, 1)
            self._3d_info[key] = val
        cgl.addLayout(info_grid)

        cgl.addSpacing(12)
        self._lbl_3d_status = QLabel('● Disconnected')
        self._lbl_3d_status.setStyleSheet(
            'color:#585b70;font-size:11px;font-weight:700')
        cgl.addWidget(self._lbl_3d_status)

        cgl.addStretch()
        root.addWidget(cam_grp)

        # ── 3D View controls bar ──────────────────────────────────────
        cg = QGroupBox('3D View Controls')
        cl = QHBoxLayout(cg)
        cl.setSpacing(8)

        self.btn_open3d = QPushButton('🔷  Open 3D Viewer')
        self.btn_open3d.setObjectName('b')
        self.btn_open3d.setEnabled(OPEN3D_OK or MATPLOTLIB_OK)
        cl.addWidget(self.btn_open3d)

        self.chk_live = QCheckBox('Live update 3D viewer')
        cl.addWidget(self.chk_live)

        cl.addWidget(QLabel('Max depth (mm):'))
        self.sld_max = QSlider(Qt.Horizontal)
        self.sld_max.setRange(100, 5000); self.sld_max.setValue(2000)
        self.sld_max.setFixedWidth(100)
        self.lbl_max = QLabel('2000'); self.lbl_max.setObjectName('v')
        cl.addWidget(self.sld_max); cl.addWidget(self.lbl_max)

        cl.addSpacing(20)
        cl.addWidget(QLabel('PLC:'))
        self._lbl_plc = QLabel('● Not connected')
        self._lbl_plc.setStyleSheet('color:#585b70;font-size:11px;font-weight:700')
        cl.addWidget(self._lbl_plc)
        self._lbl_last_sent = QLabel('')
        self._lbl_last_sent.setStyleSheet('color:#8b949e;font-size:10px')
        cl.addWidget(self._lbl_last_sent)

        cl.addStretch()
        root.addWidget(cg)

        # ── main display splitter ─────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)

        # Left: live annotated detection view
        left = QWidget()
        lv   = QVBoxLayout(left); lv.setContentsMargins(0, 0, 2, 0)

        hdr_l = QLabel('  Live Detection')
        hdr_l.setStyleSheet(
            'background:#161b22;color:#58a6ff;font-size:11px;'
            'font-weight:700;padding:3px 6px;border-radius:3px')
        lv.addWidget(hdr_l)

        self.img_live = _DepthImageWidget()
        self.img_live.setText('No Signal\n(start camera)')
        self.img_live.setStyleSheet(
            'background:#0d1117;border:1px solid #30363d;color:#8b949e')
        lv.addWidget(self.img_live, 1)

        # Pose readout panel under the live view
        pose_bar = QWidget()
        pose_bar.setStyleSheet('background:#161b22;border-top:1px solid #30363d')
        pb = QHBoxLayout(pose_bar); pb.setContentsMargins(6, 4, 6, 4); pb.setSpacing(12)
        self._pose_lbls = {}
        for ax in ['X', 'Y', 'Z', 'W', 'P', 'R']:
            col = QVBoxLayout(); col.setSpacing(0)
            lax = QLabel(ax); lax.setStyleSheet('color:#8b949e;font-size:9px')
            lax.setAlignment(Qt.AlignCenter)
            lval = QLabel('--')
            lval.setAlignment(Qt.AlignCenter)
            lval.setStyleSheet('color:#e6edf3;font-size:12px;font-weight:700')
            col.addWidget(lax); col.addWidget(lval)
            pb.addLayout(col)
            self._pose_lbls[ax] = lval
        pb.addStretch()
        lv.addWidget(pose_bar)
        splitter.addWidget(left)

        # Right: depth colourmap / 3D
        right = QWidget()
        rv    = QVBoxLayout(right); rv.setContentsMargins(2, 0, 0, 0)

        hdr_r = QLabel('  Depth / Point Cloud')
        hdr_r.setStyleSheet(
            'background:#161b22;color:#8b949e;font-size:11px;'
            'font-weight:700;padding:3px 6px;border-radius:3px')
        rv.addWidget(hdr_r)

        self.img_depth = _DepthImageWidget()
        self.img_depth.setText('No depth data\n(connect stereo / depth camera)')
        rv.addWidget(self.img_depth, 1)

        self.lbl_stats = QLabel('Cloud: 0 pts   Min: --   Max: --   Mean: --')
        self.lbl_stats.setStyleSheet('color:#656d76;font-size:10px')
        rv.addWidget(self.lbl_stats)
        splitter.addWidget(right)

        splitter.setSizes([700, 500])
        root.addWidget(splitter, 1)

        # ── per-object detection table ────────────────────────────────
        self.tbl_3d = QTableWidget(0, 8)
        self.tbl_3d.setHorizontalHeaderLabels(
            ['#', 'X(mm)', 'Y(mm)', 'Z(mm)', 'W°', 'P°', 'R°', 'Pts/Method'])
        self.tbl_3d.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        self.tbl_3d.horizontalHeader().setStretchLastSection(True)
        self.tbl_3d.setFixedHeight(115)
        self.tbl_3d.setEditTriggers(QTableWidget.NoEditTriggers)
        root.addWidget(self.tbl_3d)

        # lib notice
        libs = []
        if not OPEN3D_OK:
            libs.append('open3d')
        if not MATPLOTLIB_OK:
            libs.append('matplotlib')
        if libs:
            note = QLabel('3D Viewer optional deps missing: pip install ' +
                          ' '.join(libs))
            note.setStyleSheet('color:#bb8009;font-size:10px')
            root.addWidget(note)

        # wiring
        self.btn_open3d.clicked.connect(self._open_viewer)
        self.sld_max.valueChanged.connect(lambda v: self.lbl_max.setText(str(v)))
        self.btn_cam3d_connect.clicked.connect(self._connect_3d_cam)
        self.btn_cam3d_disconnect.clicked.connect(self._disconnect_3d_cam)

    # ── public API ────────────────────────────────────────────────────

    def update_frame(self, bgr: np.ndarray, depth_mm):
        """Feed raw camera frame + depth map (called on every camera frame)."""
        self._bgr   = bgr
        self._depth = depth_mm
        if depth_mm is not None:
            self._builder.update(bgr, depth_mm)

    def update_annotated(self, ann_bgr, poses: list):
        """
        Feed the annotated detection frame + pose list from DetectorThread.
        Drives the live detection view on the left side.
        """
        self._ann_bgr = ann_bgr
        if ann_bgr is not None:
            self.img_live.update_frame(ann_bgr)
        self._poses = poses or []
        self._refresh_pose_table()
        self._refresh_pose_labels()

    def update_detections(self, poses: list):
        """Legacy entry-point — just update pose list (no annotated frame)."""
        self._poses = poses or []
        self._refresh_pose_table()
        self._refresh_pose_labels()

    def set_plc_status(self, connected: bool, last_sent: str = ''):
        """Called by main window to mirror PLC connection state here."""
        if connected:
            self._lbl_plc.setText('● Connected')
            self._lbl_plc.setStyleSheet(
                'color:#50fa7b;font-size:11px;font-weight:700')
        else:
            self._lbl_plc.setText('● Not connected')
            self._lbl_plc.setStyleSheet(
                'color:#585b70;font-size:11px;font-weight:700')
        if last_sent:
            self._lbl_last_sent.setText(last_sent)

    def set_intrinsics(self, fx, fy, cx, cy):
        self._builder.set_intrinsics(fx, fy, cx, cy)

    # ── internal display update (10 fps timer) ────────────────────────

    def _update_display(self):
        if self._depth is None:
            return
        max_mm = self.sld_max.value()

        # Depth colourmap
        cmap = self._builder.depth_to_colormap(self._depth, max_mm)
        if cmap is not None:
            self.img_depth.update_frame(cmap)

        # Cloud stats
        xyz = self._builder.get_xyz()
        if len(xyz):
            z = xyz[:, 2]
            self.lbl_stats.setText(
                f'Cloud: {len(xyz):,} pts   '
                f'Min: {z.min():.0f} mm   '
                f'Max: {z.max():.0f} mm   '
                f'Mean: {z.mean():.0f} mm')

        if self.chk_live.isChecked():
            self._push_to_viewer()

    def _refresh_pose_table(self):
        """Rebuild the per-object 6DOF table from latest pose list."""
        self.tbl_3d.setRowCount(len(self._poses))
        for row, p in enumerate(self._poses):
            has_3d = getattr(p, 'z_mm', 0) > 0
            pts_n  = len(p.pts_3d) if getattr(p, 'pts_3d', None) is not None else 0
            method = getattr(p, 'pose3d_method', None) or '2D'
            vals = [
                str(getattr(p, 'obj_id', row + 1)),
                f'{p.x_mm:+.1f}',
                f'{p.y_mm:+.1f}',
                f'{p.z_mm:.1f}'     if has_3d else '--',
                f'{p.roll_deg:+.1f}'  if has_3d else '--',   # W
                f'{p.pitch_deg:+.1f}' if has_3d else '--',   # P
                f'{p.yaw_deg:+.1f}',                          # R
                f'{pts_n}/{method}',
            ]
            for col, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                # highlight row if 3D pose available
                if has_3d:
                    item.setForeground(
                        __import__('PyQt5.QtGui', fromlist=['QColor'])
                        .QColor('#a6e3a1'))
                self.tbl_3d.setItem(row, col, item)

    def _refresh_pose_labels(self):
        """Update the large pose readout under the live view."""
        if not self._poses:
            for lbl in self._pose_lbls.values():
                lbl.setText('--')
            return
        p      = self._poses[0]
        has_3d = getattr(p, 'z_mm', 0) > 0
        self._pose_lbls['X'].setText(f'{p.x_mm:+.1f}')
        self._pose_lbls['Y'].setText(f'{p.y_mm:+.1f}')
        self._pose_lbls['Z'].setText(f'{p.z_mm:+.1f}' if has_3d else '--')
        self._pose_lbls['W'].setText(f'{p.roll_deg:+.1f}°' if has_3d else '--')
        self._pose_lbls['P'].setText(f'{p.pitch_deg:+.1f}°' if has_3d else '--')
        self._pose_lbls['R'].setText(f'{p.yaw_deg:+.1f}°')

    # ── 3D viewer push ────────────────────────────────────────────────

    def _open_viewer(self):
        self._push_to_viewer(force=True)

    # ── 3D camera connection (dedicated depth camera, separate from main cam) ──

    def _connect_3d_cam(self):
        """Connect to a 3D/depth camera by IP using pypylon GigE enumeration."""
        ip = self.edt_ip.text().strip()
        if not ip:
            QMessageBox.warning(self, '3D Camera', 'Enter the camera IP address first.')
            return
        if self._cam_3d is not None and self._cam_3d.running:
            QMessageBox.information(self, '3D Camera', 'Already connected.')
            return

        # Enumerate pypylon GigE devices and find one matching the IP
        serial = ''
        model  = '--'
        mac    = '--'
        found  = False
        try:
            from pypylon import pylon  # type: ignore
            factory = pylon.TlFactory.GetInstance()
            devs = factory.EnumerateDevices()
            for d in devs:
                di_ip = (d.GetIpAddress() if hasattr(d, 'GetIpAddress') else '').strip()
                if di_ip == ip:
                    found    = True
                    model    = d.GetModelName()    if d.IsModelNameAvailable()    else '--'
                    serial   = d.GetSerialNumber() if d.IsSerialNumberAvailable() else ''
                    mac      = (d.GetMacAddress()  if hasattr(d, 'GetMacAddress') else '') or '--'
                    _ = (d.GetDeviceVersion() if hasattr(d, 'GetDeviceVersion') else '') or '--'
                    break
        except Exception as e:
            QMessageBox.critical(self, '3D Camera', f'pypylon enumeration failed:\n{e}')
            return

        if not found:
            QMessageBox.warning(self, '3D Camera',
                                f'No camera found at {ip}.\n'
                                'Check network connection and IP address.')
            return

        # Show info immediately
        self._3d_info['model'].setText(model)
        self._3d_info['serial'].setText(serial or '--')
        self._3d_info['mac'].setText(mac)

        # Start dedicated camera thread
        try:
            self._cam_3d = CameraThread('pypylon', device_serial=serial or None)
            self._cam_3d.frame_ready.connect(self._on_3d_frame)
            self._cam_3d.status_changed.connect(self._on_3d_status)
            self._cam_3d.start()
        except Exception as e:
            QMessageBox.critical(self, '3D Camera', f'Could not start camera thread:\n{e}')
            self._cam_3d = None
            return

        self.btn_cam3d_connect.setEnabled(False)
        self.btn_cam3d_disconnect.setEnabled(True)
        self.edt_ip.setEnabled(False)

    def _disconnect_3d_cam(self):
        if self._cam_3d is not None:
            self._cam_3d.stop()
            self._cam_3d = None
        for v in self._3d_info.values():
            v.setText('--')
        self._lbl_3d_status.setText('● Disconnected')
        self._lbl_3d_status.setStyleSheet('color:#585b70;font-size:11px;font-weight:700')
        self.btn_cam3d_connect.setEnabled(True)
        self.btn_cam3d_disconnect.setEnabled(False)
        self.edt_ip.setEnabled(True)
        self._depth = None

    def _on_3d_frame(self, bgr, depth_mm):
        """Receive frames from the dedicated 3D camera thread."""
        self.update_frame(bgr, depth_mm)

    def _on_3d_status(self, status: str):
        ok = 'Connected' in status and 'Error' not in status
        self._lbl_3d_status.setText(f'● {status}')
        self._lbl_3d_status.setStyleSheet(
            f'color:{"#50fa7b" if ok else "#ff5555"};'
            'font-size:11px;font-weight:700')

    def _push_to_viewer(self, force=False):
        xyz = self._builder.get_xyz()
        if len(xyz) == 0 and not force:
            return

        rgb = self._builder.get_rgb()

        if OPEN3D_OK:
            # Build scene: dimmed background + per-object coloured clusters + axes
            pose_results = [
                {'x_mm': p.x_mm, 'y_mm': p.y_mm, 'z_mm': p.z_mm,
                 'pts': p.pts_3d, 'obb': None,
                 'roll_deg': p.roll_deg, 'pitch_deg': p.pitch_deg,
                 'yaw_deg': p.yaw_deg}
                for p in self._poses
                if p.pts_3d is not None and p.z_mm > 0
            ]
            geoms = self._scene_bld.build(
                xyz if len(xyz) > 0 else None, rgb, pose_results)
            if geoms:
                self._viewer.show_scene(geoms)
            elif len(xyz) > 0:
                self._viewer.show(xyz, rgb)   # fallback: plain cloud
        elif MATPLOTLIB_OK and len(xyz) > 0:
            self._show_matplotlib(xyz)

    def _show_matplotlib(self, xyz):
        fig = plt.figure(figsize=(8, 6))
        ax  = fig.add_subplot(111, projection='3d')
        n   = min(len(xyz), 5000)
        idx = np.random.choice(len(xyz), n, replace=False)
        ax.scatter(xyz[idx, 0], xyz[idx, 1], xyz[idx, 2],
                   c=xyz[idx, 2], cmap='turbo', s=0.5)
        ax.set_xlabel('X mm'); ax.set_ylabel('Y mm'); ax.set_zlabel('Z mm')
        ax.set_title('Point Cloud  (Matplotlib fallback)')
        plt.tight_layout()
        plt.show(block=False)

    def cleanup(self):
        self._viewer.close()
