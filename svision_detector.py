"""
svision_detector.py
Multi-object detection with 2-D pose estimation (no CNN required).

Detects ALL objects that enter the camera FOV, any size, any shape.
Uses classical CV: threshold -> morphology -> contours -> minAreaRect.

Pose convention
---------------
  X_mm   horizontal offset from image centre  (+ = right)
  Y_mm   vertical   offset from image centre  (+ = down)
  R_deg  long-axis orientation                [0, 90 deg)
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

from svision_3d import ObjectPoseEstimator3D
from svision_gpu import GpuBackend, get_gpu_info


# Distinct BGR colours for up to 12 simultaneous objects
_OBJ_COLORS = [
    (0,   230,  80),   # 0 green
    (255, 120,   0),   # 1 blue
    (0,   160, 255),   # 2 orange
    (255,   0, 255),   # 3 magenta
    (0,   255, 255),   # 4 yellow
    (180, 255,   0),   # 5 lime
    (0,   100, 255),   # 6 amber
    (255,  80, 180),   # 7 pink
    (128, 255, 128),   # 8 light-green
    (255, 200,   0),   # 9 cyan-yellow
    (200,   0, 200),   # 10 purple
    (0,   200, 200),   # 11 teal
]


@dataclass
class ObjectPose:
    found:      bool
    obj_id:     int   = 0      # index in detected list (0 = largest)
    # 2-D world position (from pixel scale calibration)
    x_mm:       float = 0.0
    y_mm:       float = 0.0
    r_deg:      float = 0.0    # in-plane angle (legacy / compat)
    # 6-DOF pose (populated when depth frame is available)
    z_mm:       float = 0.0    # depth from camera to object surface
    roll_deg:   float = 0.0    # surface tilt around camera X (left/right)
    pitch_deg:  float = 0.0    # surface tilt around camera Y (front/back)
    yaw_deg:    float = 0.0    # in-plane rotation in robot frame (= r_deg)
    # object size
    width_mm:   float = 0.0
    height_mm:  float = 0.0
    # pixel-space data
    cx_px:      float = 0.0
    cy_px:      float = 0.0
    width_px:   float = 0.0
    height_px:  float = 0.0
    area_px:    float = 0.0
    depth_mm:   float = 0.0    # alias for z_mm (backward compat)
    contour:    Optional[np.ndarray] = field(default=None, repr=False)
    box_pts:    Optional[np.ndarray] = field(default=None, repr=False)
    rect:       Optional[tuple]      = field(default=None, repr=False)
    # 3D point cloud of this object's surface (set when depth is available)
    pts_3d:     Optional[np.ndarray] = field(default=None, repr=False)
    pose3d_method: str = ''   # 'OBB' | 'SVD' | '' — how 6DOF was computed


class ObjectDetector:
    """
    Detects ALL valid objects in a frame and returns their 2-D poses.

    Parameters
    ----------
    mm_per_pixel     : float — spatial scale from calibration.json
    min_area_px      : int   — minimum contour area (px²) to accept
    min_solidity     : float — 0..1, rejects non-compact blobs
    max_frame_ratio  : float — rejects blobs > this fraction of frame area
    border_margin    : int   — px from edge; blobs touching border rejected
    max_objects      : int   — cap on number of objects returned (0 = unlimited)
    """

    def __init__(self, mm_per_pixel: float = 0.1, min_area_px: int = 500,
                 max_objects: int = 0, use_gpu: bool = False):
        self._mm_per_pixel   = mm_per_pixel
        self.mm_per_pixel_x  = mm_per_pixel   # horizontal scale (mm/px)
        self.mm_per_pixel_y  = mm_per_pixel   # vertical scale   (mm/px)
        self.min_area_px     = min_area_px
        self.max_area_px     = 0              # 0 = no upper limit
        self.max_objects     = max_objects    # 0 = no cap
        self.min_solidity    = 0.30           # 0–1, rejects non-solid blobs
        self.max_frame_ratio = 0.65           # rejects blobs > this × frame area
        self.border_margin   = 8              # px from edge to reject border blobs
        self.min_aspect      = 0.0            # min W/H ratio  (0 = disabled)
        self.max_aspect      = 0.0            # max W/H ratio  (0 = disabled)

        # preprocessing tuning
        self._clahe_clip     = 4.0
        self._clahe          = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        self.blur_k          = 7              # Gaussian blur kernel (odd, 1–21)
        self.morph_k         = 9              # morphology kernel size (odd, 3–25)
        self.morph_close     = 2              # close iterations
        self.morph_open      = 1              # open iterations
        self.invert_thresh   = False          # force BINARY_INV instead of auto

        # GPU / CPU backend (accelerates CLAHE, blur, threshold, morphology)
        self._gpu = GpuBackend(get_gpu_info(), use_gpu=use_gpu)

        # Camera intrinsics for 3-D plane fitting
        self.cam_fx: float = 0.0
        self.cam_fy: float = 0.0
        self.cam_cx: float = 0.0
        self.cam_cy: float = 0.0

        self._pose3d = ObjectPoseEstimator3D()

        self.origin_x_frac:   float = 0.5
        self.origin_y_frac:   float = 0.5
        self.frame_angle_deg: float = 0.0
        self.flip_x: bool = False
        self.flip_y: bool = False

        # ROI: if set, only contours whose centroid falls inside are kept.
        # Format: (x1, y1, x2, y2) in pixel coordinates, or None.
        self.roi_rect = None

    @property
    def clahe_clip(self) -> float:
        return self._clahe_clip

    @clahe_clip.setter
    def clahe_clip(self, v: float):
        self._clahe_clip = float(v)
        self._clahe = cv2.createCLAHE(clipLimit=self._clahe_clip,
                                       tileGridSize=(8, 8))

    @property
    def mm_per_pixel(self) -> float:
        return self._mm_per_pixel

    @mm_per_pixel.setter
    def mm_per_pixel(self, v: float):
        self._mm_per_pixel = float(v)
        self.mm_per_pixel_x = float(v)
        self.mm_per_pixel_y = float(v)

    def set_use_gpu(self, use_gpu: bool):
        """Switch GPU/CPU backend at runtime (safe to call between frames)."""
        self._gpu = GpuBackend(get_gpu_info(), use_gpu=use_gpu)

    @property
    def active_backend(self) -> str:
        return self._gpu.active_backend

    # ── public API ────────────────────────────────────────────────────

    @staticmethod
    def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim == 3 and frame.shape[2] == 1:
            return cv2.cvtColor(frame.squeeze(), cv2.COLOR_GRAY2BGR)
        if frame.ndim == 3 and frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame

    def process(self, frame: np.ndarray, depth_frame: Optional[np.ndarray] = None):
        """
        Detect ALL objects in frame.
        Returns (annotated_bgr, List[ObjectPose]).
        Empty list means nothing found.
        If depth_frame is provided, pose.depth_mm is populated from the depth
        value at the object centroid pixel.
        """
        bgr  = self._ensure_bgr(frame)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        ih, iw   = gray.shape
        enhanced = self._preprocess(gray)
        mask     = self._smart_mask(enhanced, ih, iw)

        candidates, largest_area = self._find_all_objects(mask, ih, iw)
        annotated = bgr.copy()

        if not candidates:
            self._draw_axes(annotated, ih, iw)
            self._draw_ng(annotated, largest_area)
            return annotated, []

        # update 3D estimator intrinsics from current cam_fx/fy/cx/cy
        _fx = self.cam_fx if self.cam_fx > 0 else max(
            1.0, (1.0 / self.mm_per_pixel) if self.mm_per_pixel > 0 else 1000.0)
        _fy = self.cam_fy if self.cam_fy > 0 else _fx
        _cx = self.cam_cx if self.cam_cx > 0 else iw * 0.5
        _cy = self.cam_cy if self.cam_cy > 0 else ih * 0.5
        self._pose3d.set_intrinsics(_fx, _fy, _cx, _cy)

        poses = []
        for idx, (area, cnt) in enumerate(candidates):
            rect = cv2.minAreaRect(cnt)
            pose = self._compute_pose(rect, ih, iw, cnt, area, idx)

            if depth_frame is not None:
                # Try full 3D pose estimation (OBB or SVD)
                r3d = self._pose3d.estimate(cnt, depth_frame, ih, iw)
                if r3d is not None:
                    pose.z_mm          = r3d['z_mm']
                    pose.depth_mm      = r3d['z_mm']
                    pose.roll_deg      = r3d['roll_deg']
                    pose.pitch_deg     = r3d['pitch_deg']
                    pose.yaw_deg       = r3d['yaw_deg']
                    pose.pts_3d        = r3d['pts']
                    pose.pose3d_method = r3d['method']
                else:
                    # fallback: legacy SVD plane fit
                    z_mm, roll_deg, pitch_deg = self._fit_plane_pose(
                        cnt, depth_frame, ih, iw)
                    pose.z_mm      = z_mm
                    pose.depth_mm  = z_mm
                    pose.roll_deg  = roll_deg
                    pose.pitch_deg = pitch_deg
                    pose.yaw_deg   = pose.r_deg

            poses.append(pose)

        self._draw_all(annotated, poses, ih, iw)
        return annotated, poses

    def process_single(self, frame: np.ndarray):
        """
        Backward-compatible single-object wrapper.
        Returns (annotated_bgr, ObjectPose).
        """
        ann, poses = self.process(frame)
        return ann, (poses[0] if poses else ObjectPose(found=False))

    def draw_only(self, frame: np.ndarray, poses) -> np.ndarray:
        out = frame.copy()
        ih, iw = out.shape[:2]
        if isinstance(poses, list):
            if poses:
                self._draw_all(out, poses, ih, iw)
            else:
                self._draw_ng(out, 0)
        else:
            if poses.found:
                self._draw_all(out, [poses], ih, iw)
            else:
                self._draw_ng(out, poses.area_px)
        return out

    # ── processing pipeline ───────────────────────────────────────────

    def _preprocess(self, gray: np.ndarray) -> np.ndarray:
        filt = cv2.bilateralFilter(gray, 11, 80, 80)
        return self._gpu.clahe(filt)

    def _clean(self, mask: np.ndarray, k) -> np.ndarray:
        c = self._gpu.morphology(mask, cv2.MORPH_CLOSE, k,
                                 iterations=max(1, self.morph_close))
        o = self._gpu.morphology(c,    cv2.MORPH_OPEN,  k,
                                 iterations=max(0, self.morph_open))
        return o

    def _smart_mask(self, enhanced: np.ndarray, ih: int, iw: int) -> np.ndarray:
        """
        Otsu BINARY vs BINARY_INV — pick direction with highest (area×solidity).
        When invert_thresh=True the INV direction is forced.
        """
        bk   = max(1, self.blur_k | 1)          # ensure odd
        blur = self._gpu.gaussian_blur(enhanced, (bk, bk), 0)
        mk   = max(3, self.morph_k | 1)
        k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))

        # Threshold: GPU path uses cv2.cuda.threshold
        m0 = self._gpu.threshold(
            blur, 0, 255, cv2.THRESH_BINARY     + cv2.THRESH_OTSU)
        m1 = self._gpu.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        m0 = self._clean(m0, k)
        m1 = self._clean(m1, k)

        if self.invert_thresh:
            return self._clean(m1, k)

        s0 = self._score_mask(m0, ih, iw)
        s1 = self._score_mask(m1, ih, iw)
        return m0 if s0 >= s1 else m1

    def _score_mask(self, mask: np.ndarray, ih: int, iw: int) -> float:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = ih * iw
        m = self.border_margin
        best = 0.0
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.min_area_px or area > frame_area * self.max_frame_ratio:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if x <= m or y <= m or x + w >= iw - m or y + h >= ih - m:
                continue
            hull_a = cv2.contourArea(cv2.convexHull(c))
            solidity = area / hull_a if hull_a > 0 else 0
            if solidity < self.min_solidity:
                continue
            best = max(best, area * solidity)
        return best

    def _find_all_objects(self, mask: np.ndarray, ih: int, iw: int):
        """
        Return (candidates, largest_area) where candidates is a list of
        (area, contour) sorted by area DESCENDING (largest = index 0).
        Every contour passes size, border, and solidity filters.
        """
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return [], 0.0

        frame_area = ih * iw
        m = self.border_margin
        candidates = []
        largest_area = 0.0

        for c in cnts:
            area = cv2.contourArea(c)
            largest_area = max(largest_area, area)

            if area < self.min_area_px:
                continue
            if self.max_area_px > 0 and area > self.max_area_px:
                continue
            if area > frame_area * self.max_frame_ratio:
                continue

            x, y, w, h = cv2.boundingRect(c)
            if x <= m or y <= m or x + w >= iw - m or y + h >= ih - m:
                continue

            hull_a = cv2.contourArea(cv2.convexHull(c))
            solidity = area / hull_a if hull_a > 0 else 0
            if solidity < self.min_solidity:
                continue

            if self.min_aspect > 0 or self.max_aspect > 0:
                _, (rw, rh), _ = cv2.minAreaRect(c)
                if rw > 0 and rh > 0:
                    asp = max(rw, rh) / min(rw, rh)
                    if self.min_aspect > 0 and asp < self.min_aspect:
                        continue
                    if self.max_aspect > 0 and asp > self.max_aspect:
                        continue

            # ROI filter: reject contours whose centroid is outside the ROI
            if self.roi_rect is not None:
                M = cv2.moments(c)
                if M['m00'] > 0:
                    cx_f = M['m10'] / M['m00']
                    cy_f = M['m01'] / M['m00']
                else:
                    cx_f, cy_f = x + w * 0.5, y + h * 0.5
                rx1, ry1, rx2, ry2 = self.roi_rect
                if not (rx1 <= cx_f <= rx2 and ry1 <= cy_f <= ry2):
                    continue

            candidates.append((area, c))

        # sort largest first
        candidates.sort(key=lambda t: t[0], reverse=True)

        # cap if requested
        if self.max_objects > 0:
            candidates = candidates[:self.max_objects]

        return candidates, largest_area

    def pixel_to_world(self, px: float, py: float,
                       ih: int, iw: int):
        """
        Convert a pixel position to world (robot) mm coordinates.

        Pipeline:
          1. Subtract user-defined origin (default = image centre)
          2. Scale by mm_per_pixel → camera-frame mm
          3. Rotate by frame_angle_deg (CCW positive)
          4. Optionally flip X and/or Y axes

        Returns (x_mm, y_mm) in the robot/world frame.
        """
        ox = max(0.0, min(1.0, self.origin_x_frac)) * iw
        oy = max(0.0, min(1.0, self.origin_y_frac)) * ih
        dx_cam = (px - ox) * self.mm_per_pixel_x
        dy_cam = (py - oy) * self.mm_per_pixel_y

        if self.frame_angle_deg:
            rad = np.radians(self.frame_angle_deg)
            c, s = np.cos(rad), np.sin(rad)
            x_mm =  c * dx_cam - s * dy_cam
            y_mm =  s * dx_cam + c * dy_cam
        else:
            x_mm, y_mm = dx_cam, dy_cam

        if self.flip_x:
            x_mm = -x_mm
        if self.flip_y:
            y_mm = -y_mm
        return x_mm, y_mm

    def _fit_plane_pose(self, contour, depth_frame: np.ndarray,
                        ih: int, iw: int):
        """
        Fit a plane to the 3-D point cloud of the object region.
        Returns (z_mm, roll_deg, pitch_deg).

        z_mm      — median depth of the object surface (mm)
        roll_deg  — surface tilt around camera X axis
        pitch_deg — surface tilt around camera Y axis
        """
        mask = np.zeros((ih, iw), dtype=np.uint8)
        cv2.drawContours(mask, [contour], 0, 255, -1)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.erode(mask, k, iterations=1)

        rows, cols = np.where((mask > 0) & (depth_frame > 0))
        if len(rows) < 5:
            return 0.0, 0.0, 0.0

        z = depth_frame[rows, cols].astype(np.float64)
        z_mm = float(np.median(z))
        if z_mm <= 0 or len(rows) < 15:
            return z_mm, 0.0, 0.0

        # Intrinsics: use calibrated values or estimate from mm_per_pixel
        fx = self.cam_fx if self.cam_fx > 0 else max(
            1.0, (1.0 / self.mm_per_pixel) if self.mm_per_pixel > 0 else 1000.0)
        fy = self.cam_fy if self.cam_fy > 0 else fx
        cx = self.cam_cx if self.cam_cx > 0 else iw * 0.5
        cy = self.cam_cy if self.cam_cy > 0 else ih * 0.5

        # Subsample to max 500 points for speed
        if len(rows) > 500:
            sel = np.random.choice(len(rows), 500, replace=False)
            rows, cols, z = rows[sel], cols[sel], z[sel]

        # Back-project pixels → 3-D mm
        X = (cols - cx) * z / fx
        Y = (rows - cy) * z / fy
        pts = np.stack([X, Y, z], axis=1)   # N×3

        # SVD plane fit (normal = direction of least variance)
        centroid = pts.mean(axis=0)
        try:
            _, _, Vt = np.linalg.svd(pts - centroid, full_matrices=False)
            normal = Vt[-1]
            if normal[2] < 0:
                normal = -normal   # ensure pointing toward camera
            roll_deg  = float(np.degrees(np.arctan2(normal[1], normal[2])))
            pitch_deg = float(np.degrees(np.arctan2(
                -normal[0], np.sqrt(normal[1]**2 + normal[2]**2))))
        except Exception:
            roll_deg, pitch_deg = 0.0, 0.0

        return z_mm, roll_deg, pitch_deg

    def _compute_pose(self, rect, ih, iw, contour, area, idx=0) -> ObjectPose:
        center, (bw, bh), angle = rect
        if bw > bh:
            bw, bh  = bh, bw
            angle  += 90.0
        angle = angle % 90.0

        cx_px, cy_px = center
        x_mm, y_mm = self.pixel_to_world(cx_px, cy_px, ih, iw)
        box = cv2.boxPoints(rect).astype(np.int32)

        # Adjust reported angle by frame rotation so R is in robot frame
        r_deg = (angle - self.frame_angle_deg) % 180.0

        return ObjectPose(
            found     = True,
            obj_id    = idx,
            x_mm      = x_mm,
            y_mm      = y_mm,
            r_deg     = r_deg,
            yaw_deg   = r_deg,   # always set; overwritten with r_deg in robot frame when depth present
            width_mm  = bw * self.mm_per_pixel_x,
            height_mm = bh * self.mm_per_pixel_y,
            cx_px     = cx_px,
            cy_px     = cy_px,
            width_px  = bw,
            height_px = bh,
            area_px   = area,
            contour   = contour,
            box_pts   = box,
            rect      = rect,
        )

    # ── drawing ───────────────────────────────────────────────────────

    def _draw_axes(self, img: np.ndarray, ih: int, iw: int):
        """Draw world coordinate axes at origin + corner compass showing X/Y increase direction."""
        ox = int(self.origin_x_frac * iw)
        oy = int(self.origin_y_frac * ih)
        L  = max(90, min(iw, ih) // 4)   # arrow length ~25% of shorter dimension

        rad = np.radians(self.frame_angle_deg)
        c, s = np.cos(rad), np.sin(rad)

        xd = ( c,  s)   # X-axis unit vector in image pixels (after rotation)
        yd = (-s,  c)   # Y-axis unit vector in image pixels (after rotation)

        sx = -1 if self.flip_x else 1
        sy = -1 if self.flip_y else 1

        # ── Axes at origin ────────────────────────────────────────────
        ex = int(ox + sx * xd[0] * L), int(oy + sx * xd[1] * L)
        ey = int(ox + sy * yd[0] * L), int(oy + sy * yd[1] * L)

        cv2.arrowedLine(img, (ox, oy), ex, (0, 60, 255), 3, tipLength=0.20)
        cv2.arrowedLine(img, (ox, oy), ey, (0, 200, 60), 3, tipLength=0.20)

        for pt, txt, col in [(ex, 'X+', (0, 100, 255)), (ey, 'Y+', (0, 230, 60))]:
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.70, 2)
            tx = max(2, min(iw - tw - 4, pt[0] + 4))
            ty = max(th + 2, min(ih - 4, pt[1] + 4))
            cv2.rectangle(img, (tx-2, ty-th-2), (tx+tw+2, ty+2), (20, 20, 20), -1)
            cv2.putText(img, txt, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.70, col, 2, cv2.LINE_AA)

        cv2.circle(img, (ox, oy), 5, (255, 255, 255), -1)
        cv2.circle(img, (ox, oy), 6, (0, 0, 0), 1)
        cv2.putText(img, 'O(0,0)', (ox + 8, oy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        # ── Corner compass — always visible; shows increase direction ─
        # Placed bottom-left so it doesn't overlap the NG / detected banners
        CL  = 55          # compass arrow length (px)
        CPX = 70          # compass panel centre X
        CPY = ih - 70     # compass panel centre Y
        PAD = 66

        panel_tl = (CPX - PAD, CPY - PAD)
        panel_br = (CPX + PAD, CPY + PAD)
        overlay  = img.copy()
        cv2.rectangle(overlay, panel_tl, panel_br, (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
        cv2.rectangle(img, panel_tl, panel_br, (80, 80, 80), 1)

        # compass arrows use the same direction vectors as the origin axes
        cx_e = int(CPX + sx * xd[0] * CL), int(CPY + sx * xd[1] * CL)
        cy_e = int(CPX + sy * yd[0] * CL), int(CPY + sy * yd[1] * CL)

        cv2.arrowedLine(img, (CPX, CPY), cx_e, (0, 80, 255), 3, tipLength=0.28)
        cv2.arrowedLine(img, (CPX, CPY), cy_e, (0, 220, 60), 3, tipLength=0.28)
        cv2.circle(img, (CPX, CPY), 4, (200, 200, 200), -1)

        for pt, lbl, col in [(cx_e, 'X+', (80, 140, 255)), (cy_e, 'Y+', (80, 230, 100))]:
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            # nudge label to stay inside panel
            lx = max(panel_tl[0]+2, min(panel_br[0]-tw-2, pt[0]+3))
            ly = max(panel_tl[1]+th+2, min(panel_br[1]-2,  pt[1]+4))
            cv2.putText(img, lbl, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)

    def _draw_all(self, img: np.ndarray, poses: List[ObjectPose],
                  ih: int, iw: int):
        # World coordinate axes
        self._draw_axes(img, ih, iw)

        for p in poses:
            col = _OBJ_COLORS[p.obj_id % len(_OBJ_COLORS)]
            self._draw_one(img, p, col)

        # summary banner bottom-right
        n   = len(poses)
        txt = f'  {n} object{"s" if n != 1 else ""} detected'
        h, w = img.shape[:2]
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)
        bx1, by1 = w - tw - 16, h - th - 18
        bx2, by2 = w - 6,        h - 6
        roi = img[by1:by2, bx1:bx2]
        cv2.addWeighted(np.zeros_like(roi), 0.55, roi, 0.45, 0, roi)
        img[by1:by2, bx1:bx2] = roi
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (0, 200, 80), 1)
        cv2.putText(img, txt, (bx1+6, by2-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 230, 80), 1, cv2.LINE_AA)

    def _draw_one(self, img: np.ndarray, p: ObjectPose, col):
        cx  = int(p.cx_px)
        cy  = int(p.cy_px)
        ang = p.r_deg
        hp  = p.height_px
        wp  = p.width_px
        idx = p.obj_id

        # transparent fill
        overlay = img.copy()
        cv2.drawContours(overlay, [p.contour], 0, col, -1)
        cv2.addWeighted(overlay, 0.18, img, 0.82, 0, img)

        # rotated bounding box
        cv2.drawContours(img, [p.box_pts], 0, col, 2)

        # long-axis arrow
        rad    = np.radians(ang)
        hl     = int(hp * 0.55)
        dx, dy = int(np.cos(rad)*hl), int(np.sin(rad)*hl)
        cv2.arrowedLine(img, (cx-dx, cy-dy), (cx+dx, cy+dy),
                        col, 2, tipLength=0.20)

        # short-axis tick
        rad2     = rad + np.pi/2
        hl2      = int(wp * 0.40)
        d2x, d2y = int(np.cos(rad2)*hl2), int(np.sin(rad2)*hl2)
        cv2.line(img, (cx-d2x, cy-d2y), (cx+d2x, cy+d2y),
                 (80, 180, 255), 1)

        # centre marker
        cv2.drawMarker(img, (cx, cy), col, cv2.MARKER_CROSS, 24, 2)
        cv2.circle(img, (cx, cy), 4, col, -1)

        # index label near centre
        lbl = f'#{idx}'
        (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        lx, ly = cx + 8, cy - 8
        cv2.rectangle(img, (lx-2, ly-lh-2), (lx+lw+2, ly+2), (20, 20, 20), -1)
        cv2.putText(img, lbl, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)

        # 3D coordinate-frame axes overlay — shown when depth is available
        has_depth = p.z_mm > 0
        if has_depth and p.pts_3d is not None:
            pose_dict = {
                'x_mm': p.x_mm, 'y_mm': p.y_mm, 'z_mm': p.z_mm,
                'roll_deg': p.roll_deg, 'pitch_deg': p.pitch_deg,
                'yaw_deg': p.yaw_deg,
            }
            self._pose3d.draw_axes(img, pose_dict, axis_length_mm=40.0)

        # per-object info box (only for first 4 to avoid clutter)
        if idx < 4:
            font = cv2.FONT_HERSHEY_SIMPLEX
            if has_depth:
                method = p.pose3d_method or '3D'
                lines = [
                    (f'#{idx} X={p.x_mm:+.1f} Y={p.y_mm:+.1f} Z={p.z_mm:.1f} mm [{method}]',
                     col),
                    (f'   Roll={p.roll_deg:+.1f} Pitch={p.pitch_deg:+.1f}'
                     f' Yaw={p.yaw_deg:.1f} deg',
                     (180, 220, 255)),
                    (f'   W={p.width_mm:.1f} H={p.height_mm:.1f} mm',
                     (200, 200, 200)),
                ]
            else:
                lines = [
                    (f'#{idx} X={p.x_mm:+.1f} Y={p.y_mm:+.1f} mm', col),
                    (f'   Yaw={p.r_deg:.1f}°  W={p.width_mm:.1f} H={p.height_mm:.1f}mm',
                     (200, 200, 200)),
                ]
            lh_px, pad = 20, 5
            pw = 380
            ph = len(lines)*lh_px + pad*2
            top = 8 + idx*(ph + 6)
            roi = img[top:top+ph, 8:8+pw]
            if roi.shape[0] == ph and roi.shape[1] == pw:
                cv2.addWeighted(np.zeros_like(roi), 0.55, roi, 0.45, 0, roi)
                img[top:top+ph, 8:8+pw] = roi
                cv2.rectangle(img, (8, top), (8+pw, top+ph), col, 1)
                for j, (t, c) in enumerate(lines):
                    cv2.putText(img, t, (12, top+pad+(j+1)*lh_px),
                                font, 0.50, c, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_ng(img: np.ndarray, area_px: float):
        reason = 'No objects' if area_px == 0 else f'Too small ({int(area_px)} px²)'
        cv2.rectangle(img, (6, 6), (340, 52), (30, 0, 0), -1)
        cv2.rectangle(img, (6, 6), (340, 52), (0, 0, 200), 1)
        cv2.putText(img, f'NG  {reason}',
                    (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                    (60, 60, 255), 2, cv2.LINE_AA)
