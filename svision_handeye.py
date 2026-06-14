"""
svision_handeye.py
Hand-eye calibration engine — supports Checkerboard OR ChArUco board.

Board types
-----------
'checkerboard' : classic black/white grid (inner corners cols x rows)
'charuco'      : ChArUco board (more robust, works partially occluded)

Modes
-----
Eye-in-hand : camera on gripper, board fixed.  Solves T_cam->gripper.
Eye-to-hand : camera fixed, board on gripper.  Solves T_cam->base.
"""

import cv2
import numpy as np
import json
from dataclasses import dataclass
from typing import List, Optional

METHODS = {
    'Tsai'      : cv2.CALIB_HAND_EYE_TSAI,
    'Park'      : cv2.CALIB_HAND_EYE_PARK,
    'Horaud'    : cv2.CALIB_HAND_EYE_HORAUD,
    'Andreff'   : cv2.CALIB_HAND_EYE_ANDREFF,
    'Daniilidis': cv2.CALIB_HAND_EYE_DANIILIDIS,
}

BOARD_TYPES = ['Checkerboard', 'ChArUco', '3D Block (Frustum)']


@dataclass
class Sample:
    R_g2b: np.ndarray
    t_g2b: np.ndarray
    R_t2c: np.ndarray
    t_t2c: np.ndarray
    label: str = ''


class HandEyeCalibrator:
    def __init__(self, eye_in_hand: bool = True, board_type: str = 'Checkerboard'):
        self.eye_in_hand = eye_in_hand
        self.board_type  = board_type   # 'Checkerboard', 'ChArUco', or '3D Block (Frustum)'
        self.samples: List[Sample] = []
        self.T_result: Optional[np.ndarray] = None
        self.error_mm: float = float('nan')

        # shared board parameters
        self.board_cols = 7       # inner corners (checkerboard) or squares (charuco)
        self.board_rows = 5
        self.square_mm  = 25.0
        self.marker_mm  = 18.0   # ChArUco only

        # frustum block parameters (all in mm)
        self.frustum_w_top = 60.0    # top face width
        self.frustum_d_top = 60.0    # top face depth
        self.frustum_w_bot = 120.0   # bottom face width
        self.frustum_d_bot = 120.0   # bottom face depth
        self.frustum_h     = 80.0    # height (bottom to top face)

        self.K: Optional[np.ndarray] = None
        self.D: Optional[np.ndarray] = None
        self._build_board()

    def configure_board(self, cols, rows, square_mm, marker_mm=None,
                        board_type=None):
        if board_type is not None:
            self.board_type = board_type
        self.board_cols, self.board_rows = cols, rows
        self.square_mm = square_mm
        if marker_mm is not None:
            self.marker_mm = marker_mm
        self._build_board()

    def configure_frustum(self, w_top, d_top, w_bot, d_bot, h,
                          board_type=None):
        """Update frustum block dimensions (all values in mm)."""
        if board_type is not None:
            self.board_type = board_type
        self.frustum_w_top = float(w_top)
        self.frustum_d_top = float(d_top)
        self.frustum_w_bot = float(w_bot)
        self.frustum_d_bot = float(d_bot)
        self.frustum_h     = float(h)
        self._build_board()

    def _build_board(self):
        if self.board_type == 'ChArUco':
            aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
            self.board = cv2.aruco.CharucoBoard(
                (self.board_cols, self.board_rows),
                self.square_mm / 1000.0,
                self.marker_mm / 1000.0,
                aruco,
            )
            params = cv2.aruco.DetectorParameters()
            self._aruco = cv2.aruco.ArucoDetector(aruco, params)
        elif self.board_type == '3D Block (Frustum)':
            # No pre-built object; detection uses contour geometry at runtime.
            self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        else:
            # Checkerboard: build 3-D object points for inner corners
            # inner pattern = (cols-1) x (rows-1) when user specifies square count
            # but we keep cols/rows as inner-corner count directly
            self._cb_objp = np.zeros(
                (self.board_cols * self.board_rows, 3), np.float32)
            self._cb_objp[:, :2] = (
                np.mgrid[0:self.board_cols, 0:self.board_rows]
                .T.reshape(-1, 2) * self.square_mm / 1000.0)
            self._cb_flags = (cv2.CALIB_CB_ADAPTIVE_THRESH |
                              cv2.CALIB_CB_NORMALIZE_IMAGE)
            self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def set_intrinsics(self, K, D):
        self.K = np.asarray(K, np.float64)
        self.D = np.asarray(D, np.float64)
        self._K_estimated = False

    # Flag to track whether K was user-supplied or auto-estimated
    _K_estimated: bool = False

    def _ensure_K(self, h, w):
        if self.K is None:
            f = max(h, w) * 1.2
            self.K = np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]], np.float64)
            self.D = np.zeros(5, np.float64)
            self._K_estimated = True

    # ── board detection ──────────────────────────────────────────────

    def detect_board(self, frame: np.ndarray):
        """Returns (annotated_bgr, rvec, tvec, success)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape
        self._ensure_K(h, w)
        if self.board_type == 'ChArUco':
            return self._detect_charuco(frame, gray)
        elif self.board_type == '3D Block (Frustum)':
            return self._detect_frustum(frame, gray)
        else:
            return self._detect_checkerboard(frame, gray)

    def _detect_checkerboard(self, frame, gray):
        out  = frame.copy()
        pat  = (self.board_cols, self.board_rows)
        ih, iw = gray.shape
        # Tighter criteria: 100 iterations, 0.00001 px convergence for sub-pixel accuracy
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 0.00001)

        found, corners = False, None

        # White border ensures boards printed to edge are detectable
        PAD = 40
        padded = cv2.copyMakeBorder(gray, PAD, PAD, PAD, PAD,
                                    cv2.BORDER_CONSTANT, value=255)
        ihp, iwp = padded.shape

        def _map(c, dw, dh):
            c[:, :, 0] = c[:, :, 0] * (iwp / dw) - PAD
            c[:, :, 1] = c[:, :, 1] * (ihp / dh) - PAD
            np.clip(c[:, :, 0], 0, iw - 1, out=c[:, :, 0])
            np.clip(c[:, :, 1], 0, ih - 1, out=c[:, :, 1])
            return c

        # ── Path 0: findChessboardCornersSB — saddle-point (OpenCV 4.3+) ──
        # Handles boards touching image edges; no white margin needed.
        if hasattr(cv2, 'findChessboardCornersSB'):
            SB_EX = getattr(cv2, 'CALIB_CB_EXHAUSTIVE', 16)
            SB_AC = getattr(cv2, 'CALIB_CB_ACCURACY',   32)
            for scale in (1.0, 0.75):
                dw = max(320, int(iwp * scale))
                dh = max(240, int(ihp * scale))
                gs = cv2.resize(padded, (dw, dh), interpolation=cv2.INTER_LINEAR)
                for g in (gs, self._clahe.apply(gs)):
                    for sb_f in (cv2.CALIB_CB_NORMALIZE_IMAGE | SB_EX | SB_AC,
                                 cv2.CALIB_CB_NORMALIZE_IMAGE | SB_EX,
                                 cv2.CALIB_CB_NORMALIZE_IMAGE):
                        try:
                            found, corners = cv2.findChessboardCornersSB(
                                g, pat, sb_f)
                            if found:
                                corners = _map(corners, dw, dh)
                                break
                        except Exception:
                            pass
                    if found:
                        break
                if found:
                    break

        # ── Path 1: findChessboardCorners (classic, all variants) ────────
        if not found:
            flag_sets = [
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FILTER_QUADS,
                cv2.CALIB_CB_NORMALIZE_IMAGE,
                cv2.CALIB_CB_FILTER_QUADS,
                0,
            ]
            for scale in (1.0, 0.75, 0.50, 1.25):
                dw = max(320, int(iwp * scale))
                dh = max(240, int(ihp * scale))
                gs = cv2.resize(padded, (dw, dh), interpolation=cv2.INTER_LINEAR)
                _, otsu = cv2.threshold(gs, 0, 255,
                                        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                variants = [gs, otsu, self._clahe.apply(gs),
                            cv2.equalizeHist(gs),
                            cv2.GaussianBlur(gs, (5, 5), 0)]
                for g in variants:
                    for flags in flag_sets:
                        found, corners = cv2.findChessboardCorners(g, pat, flags)
                        if found:
                            corners = _map(corners, dw, dh)
                            break
                    if found:
                        break
                if found:
                    break

        if not found:
            self._txt(out,
                      f'Checkerboard {pat[0]}x{pat[1]}: not found'
                      f'  — move board fully into frame',
                      (60, 60, 255))
            self._txt(out,
                      'All corners must be FULLY visible  |  ensure good lighting',
                      (100, 100, 255), y=56)
            return out, None, None, False

        # Subpixel refinement on original full-res gray — (7,7) window for accuracy
        corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criteria)

        cv2.drawChessboardCorners(out, pat, corners, found)

        # EPNP for initial estimate, then refine with ITERATIVE for best accuracy
        ok, rvec, tvec = cv2.solvePnP(
            self._cb_objp, corners, self.K, self.D,
            flags=cv2.SOLVEPNP_EPNP)
        if ok:
            ok, rvec, tvec = cv2.solvePnP(
                self._cb_objp, corners, self.K, self.D,
                rvec, tvec, useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(
                self._cb_objp, corners, self.K, self.D,
                flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            self._txt(out, 'PnP failed', (60, 60, 255))
            return out, None, None, False

        cv2.drawFrameAxes(out, self.K, self.D, rvec, tvec,
                          self.square_mm * 3 / 1000)
        t_mm = tvec.flatten() * 1000
        self._txt(out,
                  f'CB OK  X={t_mm[0]:.1f}  Y={t_mm[1]:.1f}  Z={t_mm[2]:.1f} mm',
                  (0, 220, 60))
        self._txt(out,
                  f'Pattern {pat[0]}x{pat[1]}  sq={self.square_mm:.1f}mm',
                  (0, 200, 255), y=56)
        if getattr(self, '_K_estimated', False):
            self._txt(out,
                      'Warning: using estimated intrinsics'
                      ' -- run Camera Calibration first',
                      (0, 220, 220), y=90)
        return out, rvec.copy(), tvec.copy(), True

    def _detect_charuco(self, frame, gray):
        out = frame.copy()
        corners, ids, _ = self._aruco.detectMarkers(gray)

        n = len(ids) if ids is not None else 0
        if n < 4:
            self._txt(out, f'ChArUco: {n} markers (need 4+)', (60, 60, 255))
            return out, None, None, False

        cv2.aruco.drawDetectedMarkers(out, corners, ids)
        nc, cc, ci = cv2.aruco.interpolateCornersCharuco(
            corners, ids, gray, self.board)

        if nc < 6:
            self._txt(out, f'ChArUco: {nc} corners (need 6+)', (255, 160, 0))
            return out, None, None, False

        ok, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
            cc, ci, self.board, self.K, self.D, None, None)
        if not ok:
            self._txt(out, 'Pose estimation failed', (60, 60, 255))
            return out, None, None, False

        cv2.drawFrameAxes(out, self.K, self.D, rvec, tvec,
                          self.square_mm * 3 / 1000)
        t_mm = tvec.flatten() * 1000
        self._txt(out,
                  f'ChArUco OK  X={t_mm[0]:.1f}  Y={t_mm[1]:.1f}  Z={t_mm[2]:.1f} mm',
                  (0, 220, 60))
        self._txt(out, f'Corners: {nc}', (0, 220, 60), y=56)
        return out, rvec.copy(), tvec.copy(), True

    # ── frustum block detection ──────────────────────────────────────

    def _frustum_objp(self) -> np.ndarray:
        """
        8 corner 3-D coordinates of the frustum (object space, metres).
        Origin = centre of bottom face.  Z axis points up through the block.

        Layout (viewed from above):
          Top face (Z = H):   TL  TR  BR  BL   (smaller rectangle)
          Bottom face (Z=0):  TL  TR  BR  BL   (larger rectangle)
        """
        wt = self.frustum_w_top / 2000.0   # half-width  top (m)
        dt = self.frustum_d_top / 2000.0   # half-depth  top (m)
        wb = self.frustum_w_bot / 2000.0   # half-width  bot (m)
        db = self.frustum_d_bot / 2000.0   # half-depth  bot (m)
        h  = self.frustum_h    / 1000.0    # height          (m)
        top = np.array([[-wt, -dt, h], [ wt, -dt, h],
                         [ wt,  dt, h], [-wt,  dt, h]], np.float32)
        bot = np.array([[-wb, -db, 0], [ wb, -db, 0],
                         [ wb,  db, 0], [-wb,  db, 0]], np.float32)
        return np.vstack([top, bot])   # shape (8, 3)

    @staticmethod
    def _sort_corners(pts: np.ndarray) -> np.ndarray:
        """Sort 4 corner points as TL, TR, BR, BL."""
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1).ravel()
        return np.array([pts[s.argmin()],   # TL — smallest x+y
                         pts[d.argmin()],   # TR — smallest y-x
                         pts[s.argmax()],   # BR — largest  x+y
                         pts[d.argmax()]])  # BL — largest  y-x

    def _detect_frustum(self, frame: np.ndarray, gray: np.ndarray):
        """
        Detect frustum block by finding two concentric quadrilaterals
        (top-face silhouette inside bottom-face silhouette) and solving PnP.
        Works best with a plain-coloured block on a contrasting background.
        """
        out = frame.copy()
        h_img, w_img = gray.shape

        # ── edge / threshold ──────────────────────────────────────────
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        enh   = self._clahe.apply(blur)
        edges = cv2.Canny(enh, 25, 90)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        # ── find quadrilateral contours ───────────────────────────────
        cnts, _ = cv2.findContours(edges, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
        min_area = (h_img * w_img) * 0.005   # at least 0.5% of frame
        quads = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            peri   = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.025 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quads.append((area, approx.reshape(4, 2).astype(np.float32)))

        if len(quads) < 2:
            self._txt(out,
                      f'Frustum: only {len(quads)} quad(s) found — need 2',
                      (60, 60, 255))
            self._txt(out,
                      'Tip: use a contrasting background, ensure both faces visible',
                      (100, 100, 255), y=56)
            return out, None, None, False

        # Sort by area descending; take two largest non-overlapping quads
        quads.sort(key=lambda x: x[0], reverse=True)

        # Pick bottom (largest area) and top (next quad with centroid inside bottom)
        bot_area, bot_pts = quads[0]
        top_entry = None
        bot_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        cv2.fillConvexPoly(bot_mask, bot_pts.astype(np.int32), 255)

        for area, pts in quads[1:]:
            cx, cy = pts.mean(axis=0)
            if bot_mask[int(cy), int(cx)] == 255:   # centroid inside bottom
                top_entry = (area, pts)
                break

        if top_entry is None:
            # Fallback: just take the two largest quads regardless
            top_entry = quads[1]

        top_pts = top_entry[1]

        # Sort both sets to TL, TR, BR, BL
        bot_sorted = self._sort_corners(bot_pts)
        top_sorted = self._sort_corners(top_pts)

        # Image points: top 4 first, then bottom 4 (matches _frustum_objp order)
        img_pts = np.vstack([top_sorted, bot_sorted]).astype(np.float32)
        obj_pts = self._frustum_objp()

        # ── PnP ──────────────────────────────────────────────────────
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, self.K, self.D,
            flags=cv2.SOLVEPNP_ITERATIVE)

        if not ok:
            self._txt(out, 'Frustum: PnP solve failed', (60, 60, 255))
            return out, None, None, False

        # Refine with LM iteration
        rvec, tvec = cv2.solvePnPRefineLM(
            obj_pts, img_pts, self.K, self.D, rvec, tvec)

        # ── draw result ───────────────────────────────────────────────
        # Top corners — yellow circles
        for pt in top_sorted.astype(int):
            cv2.circle(out, tuple(pt), 7, (0, 255, 255), -1)
        # Bottom corners — orange circles
        for pt in bot_sorted.astype(int):
            cv2.circle(out, tuple(pt), 7, (0, 165, 255), -1)
        # Edge lines between corresponding corners
        for i in range(4):
            cv2.line(out,
                     tuple(top_sorted[i].astype(int)),
                     tuple(bot_sorted[i].astype(int)),
                     (180, 180, 0), 1)
        # Top quad outline
        cv2.polylines(out, [top_sorted.astype(np.int32)], True, (0, 255, 255), 2)
        # Bottom quad outline
        cv2.polylines(out, [bot_sorted.astype(np.int32)], True, (0, 165, 255), 2)

        # XYZ axes at block origin (centre of bottom face)
        axis_len = self.frustum_h / 1000.0 * 0.6
        cv2.drawFrameAxes(out, self.K, self.D, rvec, tvec, axis_len)

        t_mm = tvec.flatten() * 1000
        self._txt(out,
                  f'Frustum OK  X={t_mm[0]:.1f}  Y={t_mm[1]:.1f}  Z={t_mm[2]:.1f} mm',
                  (0, 220, 60))
        self._txt(out,
                  f'Top {self.frustum_w_top:.0f}×{self.frustum_d_top:.0f}mm  '
                  f'Bot {self.frustum_w_bot:.0f}×{self.frustum_d_bot:.0f}mm  '
                  f'H={self.frustum_h:.0f}mm',
                  (0, 200, 255), y=56)
        if getattr(self, '_K_estimated', False):
            self._txt(out,
                      'Warning: using estimated intrinsics'
                      ' — run Camera Calibration first',
                      (0, 220, 220), y=90)
        return out, rvec.copy(), tvec.copy(), True

    @staticmethod
    def _txt(img, text, color, y=30):
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.72, color, 2, cv2.LINE_AA)

    # ── samples ──────────────────────────────────────────────────────

    def add_sample(self, rvec, tvec, robot_T4, label='') -> int:
        # Validate robot_T4
        robot_T4 = np.asarray(robot_T4, dtype=np.float64)
        if robot_T4.shape != (4, 4):
            raise ValueError(
                f'robot_T4 must be a 4x4 matrix, got shape {robot_T4.shape}')
        if not np.all(np.isfinite(robot_T4)):
            raise ValueError(
                'robot_T4 contains non-finite values (NaN or Inf)')
        det = np.linalg.det(robot_T4[:3, :3])
        if not np.isclose(det, 1.0, atol=1e-4):
            raise ValueError(
                f'robot_T4[:3,:3] is not a valid rotation matrix '
                f'(det={det:.6f}, expected 1.0)')

        R, _ = cv2.Rodrigues(rvec)
        self.samples.append(Sample(
            R_g2b=robot_T4[:3, :3].copy(),
            t_g2b=robot_T4[:3, 3:4].copy(),
            R_t2c=R,
            t_t2c=tvec.reshape(3, 1),
            label=label or f'Sample {len(self.samples)+1}',
        ))
        self.T_result = None
        return len(self.samples)

    def remove_last(self):
        if self.samples:
            self.samples.pop()
            self.T_result = None

    def clear(self):
        self.samples.clear()
        self.T_result = None
        self.error_mm = float('nan')

    # ── calibration ──────────────────────────────────────────────────

    def calibrate(self, method='Tsai'):
        if len(self.samples) < 3:
            raise ValueError(f'Need >=3 samples (have {len(self.samples)})')
        m = METHODS.get(method, cv2.CALIB_HAND_EYE_TSAI)
        Rx, tx = cv2.calibrateHandEye(
            [s.R_g2b for s in self.samples], [s.t_g2b for s in self.samples],
            [s.R_t2c for s in self.samples], [s.t_t2c for s in self.samples],
            method=m)
        T_result = np.eye(4)
        T_result[:3, :3] = Rx
        T_result[:3, 3]  = tx.flatten()

        # Validate calibration result
        det = np.linalg.det(T_result[:3, :3])
        t_mag_mm = np.linalg.norm(T_result[:3, 3]) * 1000.0
        if (not np.all(np.isfinite(T_result))
                or not np.isclose(det, 1.0, atol=1e-3)
                or t_mag_mm >= 5000.0):
            raise ValueError(
                'Calibration result is invalid — check robot poses and camera poses')

        self.T_result = T_result
        self.error_mm = self._error(Rx, tx)
        return self.T_result.copy(), self.error_mm

    def _error(self, Rx, tx) -> float:
        X = np.eye(4); X[:3, :3] = Rx; X[:3, 3:4] = tx
        errs = []
        S = self.samples
        for i in range(len(S)):
            for j in range(i+1, len(S)):
                A = self._rel(S[i], S[j], 'g')
                B = self._rel(S[i], S[j], 'c')
                errs.append(np.linalg.norm((A@X - X@B)[:3, 3]) * 1000)
        return float(np.mean(errs)) if errs else 0.0

    @staticmethod
    def _rel(s1, s2, w):
        T1, T2 = np.eye(4), np.eye(4)
        if w == 'g':
            T1[:3, :3], T1[:3, 3:4] = s1.R_g2b, s1.t_g2b
            T2[:3, :3], T2[:3, 3:4] = s2.R_g2b, s2.t_g2b
        else:
            T1[:3, :3], T1[:3, 3:4] = s1.R_t2c, s1.t_t2c
            T2[:3, :3], T2[:3, 3:4] = s2.R_t2c, s2.t_t2c
        return np.linalg.inv(T2) @ T1

    # ── persistence ──────────────────────────────────────────────────

    def save(self, path='handeye_calibration.json'):
        if self.T_result is None:
            raise ValueError('Run calibrate() first')
        data = {
            'eye_in_hand'    : self.eye_in_hand,
            'T_cam2gripper'  : self.T_result.tolist(),
            'reprojection_mm': self.error_mm,
            'camera_matrix'  : self.K.tolist() if self.K is not None else None,
            'dist_coeffs'    : self.D.tolist() if self.D is not None else None,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def load(self, path='handeye_calibration.json'):
        with open(path) as f:
            data = json.load(f)
        self.T_result = np.array(data['T_cam2gripper'])
        self.error_mm = data.get('reprojection_mm', float('nan'))
        if data.get('camera_matrix'):
            self.K = np.array(data['camera_matrix'])
        if data.get('dist_coeffs'):
            self.D = np.array(data['dist_coeffs'])
        return self.T_result.copy()

    def generate_board_image(self, dpi=150):
        px = int(dpi / 25.4)
        if self.board_type == 'ChArUco':
            w = int(self.board_cols * self.square_mm * px)
            h = int(self.board_rows * self.square_mm * px)
            return self.board.generateImage((w, h))
        elif self.board_type == '3D Block (Frustum)':
            return self._generate_frustum_diagram(px)
        else:
            # draw checkerboard pattern (cols+1 x rows+1 squares total)
            sq = max(20, int(self.square_mm * px))
            cw = (self.board_cols + 1) * sq
            ch = (self.board_rows + 1) * sq
            img = np.ones((ch, cw), np.uint8) * 255
            for r in range(self.board_rows + 1):
                for c in range(self.board_cols + 1):
                    if (r + c) % 2 == 0:
                        img[r*sq:(r+1)*sq, c*sq:(c+1)*sq] = 0
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def _generate_frustum_diagram(self, px_per_mm: int) -> np.ndarray:
        """Draw a dimensioned top-view + side-view diagram of the frustum block."""
        W, H = 700, 500
        img = np.full((H, W, 3), 40, np.uint8)   # dark background

        font  = cv2.FONT_HERSHEY_SIMPLEX
        WHITE = (220, 220, 220)
        CYAN  = (0, 255, 255)
        ORG   = (0, 165, 255)
        GREEN = (100, 220, 100)
        GRAY  = (120, 120, 120)

        # ── side view (trapezoid) ─────────────────────────────────────
        # Scale so the diagram fits in the left half (~330 px wide)
        scale  = min(200.0 / self.frustum_w_bot,
                     160.0 / self.frustum_h)
        cx, cy = 170, 260   # centre of bottom edge

        bw = int(self.frustum_w_bot * scale / 2)
        tw = int(self.frustum_w_top * scale / 2)
        hh = int(self.frustum_h    * scale)

        # trapezoid corners
        bl = (cx - bw, cy)
        br = (cx + bw, cy)
        tl = (cx - tw, cy - hh)
        tr = (cx + tw, cy - hh)

        trap = np.array([bl, br, tr, tl], np.int32)
        cv2.fillConvexPoly(img, trap, (60, 80, 60))
        cv2.polylines(img, [trap], True, GREEN, 2)

        # top face line with label
        cv2.line(img, tl, tr, CYAN, 3)
        cv2.putText(img,
                    f'Top: {self.frustum_w_top:.0f}mm',
                    (tl[0], tl[1] - 10), font, 0.45, CYAN, 1, cv2.LINE_AA)

        # bottom face line with label
        cv2.line(img, bl, br, ORG, 3)
        cv2.putText(img,
                    f'Bot: {self.frustum_w_bot:.0f}mm',
                    (bl[0], bl[1] + 18), font, 0.45, ORG, 1, cv2.LINE_AA)

        # height arrow
        mid_x = cx + bw + 20
        cv2.arrowedLine(img, (mid_x, cy), (mid_x, cy - hh),
                        WHITE, 1, tipLength=0.15)
        cv2.arrowedLine(img, (mid_x, cy - hh), (mid_x, cy),
                        WHITE, 1, tipLength=0.15)
        cv2.putText(img, f'H: {self.frustum_h:.0f}mm',
                    (mid_x + 5, cy - hh // 2), font, 0.40, WHITE, 1, cv2.LINE_AA)

        cv2.putText(img, 'Side view', (cx - 40, cy + 40),
                    font, 0.50, GRAY, 1, cv2.LINE_AA)

        # ── top view (two concentric rectangles) ──────────────────────
        ox, oy = 480, 260
        scale2 = min(150.0 / self.frustum_w_bot,
                     150.0 / self.frustum_d_bot)
        bw2 = int(self.frustum_w_bot * scale2 / 2)
        bd2 = int(self.frustum_d_bot * scale2 / 2)
        tw2 = int(self.frustum_w_top * scale2 / 2)
        td2 = int(self.frustum_d_top * scale2 / 2)

        # bottom rect (orange)
        cv2.rectangle(img, (ox - bw2, oy - bd2), (ox + bw2, oy + bd2), ORG, 2)
        # top rect (cyan)
        cv2.rectangle(img, (ox - tw2, oy - td2), (ox + tw2, oy + td2), CYAN, 2)
        # diagonals showing taper
        for xs, ys, xb, yb in [(-tw2, -td2, -bw2, -bd2),
                                ( tw2, -td2,  bw2, -bd2),
                                ( tw2,  td2,  bw2,  bd2),
                                (-tw2,  td2, -bw2,  bd2)]:
            cv2.line(img, (ox + xs, oy + ys), (ox + xb, oy + yb), GRAY, 1)

        cv2.putText(img, f'Depth: {self.frustum_d_bot:.0f}mm',
                    (ox - bw2, oy + bd2 + 18), font, 0.40, ORG, 1, cv2.LINE_AA)
        cv2.putText(img, 'Top view', (ox - 35, oy - bd2 - 12),
                    font, 0.50, GRAY, 1, cv2.LINE_AA)

        # ── title + instructions ──────────────────────────────────────
        cv2.putText(img, '3D Frustum Block — Hand-Eye Calibration',
                    (20, 30), font, 0.60, WHITE, 1, cv2.LINE_AA)
        lines = [
            '1. Measure your block with calipers & enter exact dimensions.',
            '2. Place block FIXED in robot workspace — do not move it.',
            '3. Move robot to 6-10 different positions viewing the block.',
            '4. At each position: wait for "Frustum OK" → Add Sample.',
            '5. Click Calibrate when done.',
        ]
        for i, ln in enumerate(lines):
            cv2.putText(img, ln, (20, 360 + i * 24),
                        font, 0.38, (170, 200, 170), 1, cv2.LINE_AA)

        return img
