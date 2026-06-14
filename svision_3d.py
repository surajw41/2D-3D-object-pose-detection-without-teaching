"""
svision_3d.py
3D object pose estimation and scene building.

ObjectPoseEstimator3D
    Contour mask + depth map  →  6DOF pose (X, Y, Z, Roll, Pitch, Yaw).
    Primary path : Open3D Oriented Bounding Box (statistical outlier removal
                   + OBB fit + rotation matrix → XYZ Euler angles).
    Fallback      : numpy SVD plane normal → Roll/Pitch; PCA of XY → Yaw.

Scene3DBuilder
    Builds an Open3D visualisation scene:
      • Dimmed background point cloud (full scene)
      • Bright coloured cluster per detected object
      • OBB wireframe per object
      • XYZ coordinate-frame axes (30 mm) at each object centroid

Requirements (both optional — gracefully absent without them):
    pip install open3d
"""

import numpy as np
import cv2

try:
    import open3d as o3d
    OPEN3D_OK = True
except ImportError:
    OPEN3D_OK = False


# ─────────────────────────────────────────────────────────────────────────────
# Pose estimator
# ─────────────────────────────────────────────────────────────────────────────

class ObjectPoseEstimator3D:
    """
    Estimates 6DOF object pose from a 2D contour mask + depth map.

    Steps
    -----
    1. Rasterise the contour → binary mask (with small erosion for noise removal).
    2. Apply mask to depth map → extract valid (row, col, z) pixels.
    3. Back-project to 3D camera frame:
           X = (col − cx) · z / fx
           Y = (row − cy) · z / fy
    4a. Open3D path: remove statistical outliers, fit OBB, decompose R → Euler.
    4b. NumPy fallback: SVD for surface normal (Roll/Pitch), PCA of XY for Yaw.
    """

    MIN_POINTS = 30   # minimum valid depth pixels to attempt estimation

    def __init__(self, fx: float = 1000.0, fy: float = 1000.0,
                 cx: float = 640.0,  cy: float = 480.0):
        self.fx, self.fy = fx, fy
        self.cx, self.cy = cx, cy

    def set_intrinsics(self, fx, fy, cx, cy):
        self.fx, self.fy = float(fx), float(fy)
        self.cx, self.cy = float(cx), float(cy)

    # ── public API ────────────────────────────────────────────────────

    def estimate(self, contour: np.ndarray, depth_mm: np.ndarray,
                 ih: int, iw: int):
        """
        Estimate 6DOF pose for one detected object.

        Returns dict or None (too few valid depth pixels):
            x_mm, y_mm, z_mm  — centroid in camera frame (mm)
            roll_deg           — rotation about camera X axis
            pitch_deg          — rotation about camera Y axis
            yaw_deg            — rotation about camera Z axis (in-plane)
            pts                — Nx3 float64 point cloud of the object
            obb                — open3d OBB geometry, or None
            n_pts              — number of valid 3D points
            method             — 'OBB' | 'SVD'
        """
        # 1. Rasterise and erode mask
        mask = np.zeros((ih, iw), dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.erode(mask, k, iterations=1)

        valid = (depth_mm > 0) & (mask > 0)
        rows, cols = np.where(valid)
        if len(rows) < self.MIN_POINTS:
            return None

        # 2. Back-project to 3D (mm)
        z = depth_mm[rows, cols].astype(np.float64)
        x = (cols - self.cx) * z / self.fx
        y = (rows - self.cy) * z / self.fy
        pts = np.stack([x, y, z], axis=1)

        # 3. Estimate pose
        if OPEN3D_OK:
            try:
                return self._estimate_obb(pts)
            except Exception:
                pass
        return self._estimate_svd(pts)

    # ── Open3D OBB path ───────────────────────────────────────────────

    def _estimate_obb(self, pts: np.ndarray) -> dict:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)

        # Statistical outlier removal (keep inliers only)
        try:
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20,
                                                     std_ratio=2.0)
            pts = np.asarray(pcd.points)
        except Exception:
            pass

        obb = pcd.get_oriented_bounding_box()
        c   = np.array(obb.center)
        R   = np.array(obb.R)

        # XYZ Euler angles (Tait-Bryan / R_x * R_y * R_z convention)
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        if sy > 1e-6:
            roll  = np.arctan2( R[2, 1], R[2, 2])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw   = np.arctan2( R[1, 0], R[0, 0])
        else:   # gimbal-lock singularity
            roll  = np.arctan2(-R[1, 2], R[1, 1])
            pitch = np.arctan2(-R[2, 0], sy)
            yaw   = 0.0

        return {
            'x_mm':      float(c[0]),
            'y_mm':      float(c[1]),
            'z_mm':      float(c[2]),
            'roll_deg':  float(np.degrees(roll)),
            'pitch_deg': float(np.degrees(pitch)),
            'yaw_deg':   float(np.degrees(yaw)),
            'pts':       pts,
            'obb':       obb,
            'n_pts':     len(pts),
            'method':    'OBB',
        }

    # ── NumPy SVD fallback ────────────────────────────────────────────

    def _estimate_svd(self, pts: np.ndarray) -> dict:
        center = pts.mean(axis=0)
        pts_c  = pts - center

        # SVD → surface normal (direction of least variance = smallest Vt row)
        roll_deg = pitch_deg = 0.0
        try:
            _, _, Vt = np.linalg.svd(pts_c, full_matrices=False)
            n = Vt[2]
            if n[2] < 0:
                n = -n
            roll_deg  = float(np.degrees(np.arctan2(n[1], n[2])))
            pitch_deg = float(np.degrees(np.arctan2(
                -n[0], np.sqrt(n[1] ** 2 + n[2] ** 2))))
        except Exception:
            pass

        # PCA of XY → dominant in-plane axis → Yaw
        yaw_deg = 0.0
        try:
            cov = np.cov(pts_c[:, :2].T)
            evals, evecs = np.linalg.eigh(cov)
            major = evecs[:, np.argmax(evals)]
            yaw_deg = float(np.degrees(np.arctan2(major[1], major[0])))
        except Exception:
            pass

        return {
            'x_mm':      float(center[0]),
            'y_mm':      float(center[1]),
            'z_mm':      float(center[2]),
            'roll_deg':  roll_deg,
            'pitch_deg': pitch_deg,
            'yaw_deg':   yaw_deg,
            'pts':       pts,
            'obb':       None,
            'n_pts':     len(pts),
            'method':    'SVD',
        }

    # ── 2D overlay ────────────────────────────────────────────────────

    def draw_axes(self, bgr: np.ndarray, pose: dict,
                  axis_length_mm: float = 40.0) -> np.ndarray:
        """
        Draw XYZ coordinate-frame arrows onto bgr at the object centroid.
        X = red, Y = green, Z = blue.
        Also annotates Z / Roll / Pitch / Yaw values near the centroid.
        """
        x0, y0, z0 = pose['x_mm'], pose['y_mm'], pose['z_mm']
        if z0 <= 0:
            return bgr

        h, w = bgr.shape[:2]

        def proj(x, y, z):
            u = int(x * self.fx / z + self.cx)
            v = int(y * self.fy / z + self.cy)
            return (max(0, min(w - 1, u)), max(0, min(h - 1, v)))

        p0 = proj(x0, y0, z0)
        L  = axis_length_mm

        cv2.arrowedLine(bgr, p0, proj(x0 + L, y0, z0),
                        (0,   0, 255), 2, tipLength=0.25)   # X  red
        cv2.arrowedLine(bgr, p0, proj(x0, y0 + L, z0),
                        (0, 255,   0), 2, tipLength=0.25)   # Y  green
        cv2.arrowedLine(bgr, p0, proj(x0, y0, z0 + L),
                        (255,  0,  0), 2, tipLength=0.25)   # Z  blue

        cv2.putText(
            bgr,
            f'Z:{z0:.0f} R:{pose["roll_deg"]:+.1f}'
            f' P:{pose["pitch_deg"]:+.1f} Y:{pose["yaw_deg"]:+.1f}',
            (p0[0] + 6, p0[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
        return bgr


# ─────────────────────────────────────────────────────────────────────────────
# 3D scene builder  (Open3D)
# ─────────────────────────────────────────────────────────────────────────────

_OBJ_COLORS_3D = [
    [1.0, 0.40, 0.0],   # orange
    [0.0, 0.80, 1.0],   # cyan
    [1.0, 0.80, 0.0],   # yellow
    [0.8, 0.0,  1.0],   # purple
    [0.0, 1.0,  0.4],   # spring-green
]


class Scene3DBuilder:
    """
    Assembles Open3D geometries for one detection frame.

    Call build() to get a list of geometries ready to hand to Visualizer.
    The list is rebuilt each frame (stateless — no caching).
    """

    def build(self, bg_xyz: np.ndarray, bg_rgb: np.ndarray,
              pose_results: list) -> list:
        """
        Parameters
        ----------
        bg_xyz       : Nx3 float32 — full scene point cloud in mm
        bg_rgb       : Nx3 uint8   — RGB colours for full cloud (may be None)
        pose_results : list of dicts from ObjectPoseEstimator3D.estimate()
                       (None entries are skipped)

        Returns
        -------
        list of Open3D geometry objects (or [] if open3d not installed)
        """
        if not OPEN3D_OK:
            return []

        geoms = []

        # ── Background cloud (dimmed) ──────────────────────────────────
        if bg_xyz is not None and len(bg_xyz) > 0:
            bg = o3d.geometry.PointCloud()
            bg.points = o3d.utility.Vector3dVector(bg_xyz.astype(np.float64))
            if bg_rgb is not None and len(bg_rgb) == len(bg_xyz):
                # Dim to 40 % so detected objects stand out
                bg.colors = o3d.utility.Vector3dVector(
                    bg_rgb.astype(np.float64) / 255.0 * 0.4)
            geoms.append(bg)

        # ── Per-object overlays ────────────────────────────────────────
        for i, pr in enumerate(pose_results or []):
            if pr is None or 'pts' not in pr or len(pr['pts']) == 0:
                continue
            c = _OBJ_COLORS_3D[i % len(_OBJ_COLORS_3D)]

            # Bright coloured cluster
            obj = o3d.geometry.PointCloud()
            obj.points = o3d.utility.Vector3dVector(pr['pts'].astype(np.float64))
            obj.paint_uniform_color(c)
            geoms.append(obj)

            # OBB wireframe
            if pr.get('obb') is not None:
                obb = pr['obb']
                obb.color = c
                geoms.append(obb)

            # XYZ coordinate frame (30 mm per axis)
            frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
                size=30.0,
                origin=[pr['x_mm'], pr['y_mm'], pr['z_mm']])
            geoms.append(frame)

        return geoms
