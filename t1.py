"""
SVision — Any-Object Pose Detection  (v5)
==========================================
Detects ANY object (any colour, any size) in the camera FOV.

Auto-Exposure  — software AE loop keeps brightness in target range so
                 detection works even with changing lighting.

Detection method — Edge-Fill  (no background capture needed)
  1. Canny edges (auto threshold)
  2. Seal gaps → dilate + morphological close
  3. Remove border-connected regions via connected-component analysis
     (background is always connected to the image border → eliminated)
  4. Remaining enclosed blobs = objects

Enhanced mode — Background Subtraction  (press B after clearing scene)
  Detects ONLY the pixels that CHANGED vs the captured background.
  Most accurate; works even when object and background are same colour.

Keys
----
  B   Capture background  (remove object first, press B, then place object)
  R   Reset background
  S   Save snapshot
  ESC Exit

Pose output (origin = image centre)
-------------------------------------
  X_mm  +right  /  -left
  Y_mm  +down   /  -up
  R_deg long-axis orientation  [0°, 90°)
"""

import cv2
import json
import numpy as np
import os
import sys
import threading
import time
import neoapi  # type: ignore
from datetime import datetime


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

EXPOSURE_US    = 18000      # starting exposure (µs)
GAIN_DB        = 0
CALIB_PATH     = 'calibration.json'

# ── Checkerboard for origin calibration ────────────────────────────────────
# Camera FOV at 525mm ≈ 80mm × 60mm  (8×6 blocks of 10mm visible)
# Board: 4×3 inner corners (5×4 squares × 10mm) = 50mm × 40mm
# → 62% × 67% of FOV — clear margins, corners always visible.
# Print print_this_board.png at EXACTLY 100% scale (no fit-to-page).
ORIGIN_BOARD_COLS  = 4      # inner corners, horizontal
ORIGIN_BOARD_ROWS  = 3      # inner corners, vertical
ORIGIN_SQUARE_X_MM = 10.0   # mm per square
ORIGIN_SQUARE_Y_MM = 10.0   # mm per square
ORIGIN_CALIB_FILE  = 'camera_origin.json'
INTRINSICS_FILE    = 'camera_intrinsics.json'

MIN_AREA_PX    = 500        # blobs smaller than this are noise
MIN_SOLIDITY   = 0.18       # compactness; 0 = disable  (circle ≈ 0.85)
BG_DIFF_THRESH = 12         # pixel-change floor for BG subtraction

# ── Speed settings ─────────────────────────────────────────────────────────
PROC_SCALE            = 0.75  # object detection scale
BOARD_DETECT_SCALE    = 0.60  # board search scale — 60% gives enough pixels for small squares
BOARD_DETECT_INTERVAL = 6     # run board detection every N frames

# Auto-exposure (software)
AE_ENABLE      = True       # set False to use fixed EXPOSURE_US
AE_TARGET      = 120        # target mean frame brightness [0-255]
AE_TOL         = 12         # dead-band around target (no change inside)
AE_MIN_US      = 200        # minimum exposure (µs)
AE_MAX_US      = 80_000     # maximum exposure (µs)
AE_INTERVAL    = 5          # update every N frames

# ── Hercules TCP settings ──────────────────────────────────────────────────
# In Hercules: go to TCP Server tab → enter Port below → click Listen
# SVision connects as TCP client and pushes pose strings to Hercules.
#
#   Same PC   → use IP  127.0.0.1  (localhost)
#   Remote PC → use that PC's IP  (e.g. 10.15.68.206)
#
# HERCULES_IP      = '127.0.0.1'     # same PC → always use 127.0.0.1 (localhost)
#                                    # different PC → change to that PC's IP
# HERCULES_PORT    = 5001           # ← must match port in Hercules TCP Server tab
# TCP_SEND_ENABLED = True           # set False to disable TCP output
# TCP_SEND_RATE_HZ = 10             # max pose messages per second sent to Hercules


# ─────────────────────────────────────────────────────────────────────────────
# Hercules TCP sender
# ─────────────────────────────────────────────────────────────────────────────

class TCPSender:
    """
    Non-blocking TCP client that streams pose strings to Hercules terminal.

    Hercules setup
    --------------
    1. Open Hercules → click "TCP Server" tab
    2. Enter Port: 5001  (must match HERCULES_PORT above)
    3. Click "Listen"
    4. Run SVision — pose data appears in Hercules receive panel

    Message format (one line per detection)
    ----------------------------------------
    X=+026.123 mm  Y=+021.844 mm  R=047.490 deg  W=052.420 mm  H=072.370 mm
    """

    # def __init__(self, host: str, port: int):
    #     self.host     = host
    #     self.port     = port
    #     self._sock    = None
    #     self._lock    = threading.Lock()
    #     self._last_t  = 0.0
    #     self._min_dt  = 1.0 / max(1, TCP_SEND_RATE_HZ)
    #     self._connect()

    # def _connect(self):
    #     try:
    #         s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    #         s.settimeout(3.0)
    #         s.connect((self.host, self.port))
    #         s.settimeout(None)
    #         self._sock = s
    #         # Send immediate hello so Hercules shows data right away
    #         hello = (f'[SVision] Connected to Hercules  IP:{self.host}  Port:{self.port}\r\n'
    #                  f'[SVision] Waiting for camera and object detection...\r\n')
    #         self._sock.sendall(hello.encode())
    #         print(f'[TCP] Connected to Hercules at {self.host}:{self.port}')
    #     except Exception as e:
    #         print(f'[TCP] Cannot connect to Hercules ({self.host}:{self.port}): {e}')
    #         print( '[TCP] Check: Hercules TCP Server tab → port matches → Listen clicked')
    #         self._sock = None

    # def send_text(self, text: str):
    #     """Send any plain text line immediately (no rate limit)."""
    #     self._raw_send((text.rstrip('\r\n') + '\r\n').encode())

    # def send_pose(self, pose: dict) -> bool:
    #     """Send one pose line.  Rate-limited.  Auto-reconnects on failure."""
    #     now = time.time()
    #     if now - self._last_t < self._min_dt:
    #         return True              # too soon, skip
    #     self._last_t = now

    #     msg = (f"X={pose['x_mm']:+08.3f} mm  "
    #            f"Y={pose['y_mm']:+08.3f} mm  "
    #            f"R={pose['r_deg']:07.3f} deg  "
    #            f"W={pose['width_mm']:07.3f} mm  "
    #            f"H={pose['height_mm']:07.3f} mm\r\n")

    #     with self._lock:
    #         if self._sock is None:
    #             self._connect()
    #         if self._sock is None:
    #             return False
    #         try:
    #             self._sock.sendall(msg.encode())
    #             return True
    #         except Exception as e:
    #             print(f'[TCP] Send error: {e}  — retrying next frame')
    #             try: self._sock.close()
    #             except Exception: pass
    #             self._sock = None
    #             return False

    # def send_ng(self):
    #     """Send a short NG line when no object is detected."""
    #     now = time.time()
    #     if now - self._last_t < self._min_dt:
    #         return
    #     self._last_t = now
    #     self._raw_send(b'NG  No object detected\r\n')

    # def _raw_send(self, data: bytes):
    #     with self._lock:
    #         if self._sock:
    #             try:
    #                 self._sock.sendall(data)
    #             except Exception:
    #                 self._sock = None

    # def close(self):
    #     with self._lock:
    #         if self._sock:
    #             try: self._sock.close()
    #             except Exception: pass
    #             self._sock = None


# ─────────────────────────────────────────────────────────────────────────────
# Origin Calibrator — maps image pixels to robot-frame mm coordinates
# ─────────────────────────────────────────────────────────────────────────────

class OriginCalibrator:
    """
    Two-step pixel → robot-mm mapping.

    Step 1 (done once, separate script):
        calibrate_camera.py  →  camera_intrinsics.json
        Fixes lens distortion.

    Step 2 (done in t1.py, press O):
        Place checkerboard at the ROBOT REFERENCE POINT (origin).
        Press O → the first inner corner becomes (X=0, Y=0).
        Saves camera_origin.json.

    After both steps, compute_pose() returns X,Y in mm relative to the
    robot origin you defined — directly usable for robot pick-and-place.
    """

    def __init__(self, cols=4, rows=3, sq_x_mm=10.0, sq_y_mm=10.0):
        self.cols   = cols
        self.rows   = rows
        self.sq_x   = sq_x_mm    # mm per square, horizontal
        self.sq_y   = sq_y_mm    # mm per square, vertical
        self.H      = None        # homography: pixel → world mm
        self.K      = None        # camera matrix
        self.D      = None        # distortion coefficients
        self.calibrated = False
        self._crit  = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        # FAST_CHECK removed — it fails early on noisy / low-contrast frames
        self._flags = (cv2.CALIB_CB_ADAPTIVE_THRESH |
                       cv2.CALIB_CB_NORMALIZE_IMAGE)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.origin_method = None   # 'board' or 'manual'
        self.origin_px     = None   # (x, y) pixel — manual click only

        # Try to load saved files automatically on startup
        self._load_intrinsics_if_available()
        self._load_origin_if_available()

    # ── Intrinsics ────────────────────────────────────────────────────────

    def _load_intrinsics_if_available(self):
        if os.path.isfile(INTRINSICS_FILE):
            try:
                with open(INTRINSICS_FILE) as f:
                    d = json.load(f)
                self.K = np.array(d['camera_matrix'], np.float64)
                self.D = np.array(d['dist_coeffs'],   np.float64)
                print(f'[OriginCal] Loaded intrinsics  RMS={d.get("rms_px", "?"):.3f} px')
            except Exception as e:
                print(f'[OriginCal] Intrinsics load failed: {e}')

    # ── Board detection ───────────────────────────────────────────────────

    def detect_board(self, gray: np.ndarray):
        """
        Returns (found, corners, annotated_bgr).
        Tries three preprocessing strategies — picks the first that works.
        cornerSubPix always runs on the ORIGINAL undistorted image for accuracy.
        """
        if self.K is not None and self.D is not None:
            gray = cv2.undistort(gray, self.K, self.D)

        orig = gray.copy()   # keep original — used for accurate subpixel refinement

        # Three strategies (no blur — blur shifts corner positions)
        candidates = [
            self._clahe.apply(gray),          # CLAHE contrast boost
            cv2.equalizeHist(gray),            # histogram equalisation
            gray,                              # raw (fallback)
        ]

        found, corners = False, None
        for g in candidates:
            f, c = cv2.findChessboardCorners(g, (self.cols, self.rows), self._flags)
            if f:
                found, corners = True, c
                break

        bgr = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)

        if found:
            # Refine on ORIGINAL image — never on blurred/processed copy
            corners = cv2.cornerSubPix(orig, corners, (11, 11), (-1, -1), self._crit)
            cv2.drawChessboardCorners(bgr, (self.cols, self.rows), corners, True)

            ox, oy = corners[0].flatten().astype(int)
            cv2.circle(bgr, (ox, oy), 12, (0, 0, 255), -1)
            cv2.putText(bgr, 'ORIGIN (0,0)', (ox + 14, oy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        sq_info = f'{self.sq_x:.0f}x{self.sq_y:.0f}mm'
        status  = (f'BOARD DETECTED ({self.cols}x{self.rows} corners, {sq_info}/sq)  Press O'
                   if found else
                   f'Board NOT FOUND  (searching {self.cols}x{self.rows} inner corners)')
        col = (0, 220, 60) if found else (30, 30, 220)
        cv2.putText(bgr, status, (10, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, col, 2, cv2.LINE_AA)
        return found, corners, bgr

    # ── Origin calibration ────────────────────────────────────────────────

    def set_origin_from_pixel(self, ox_px: float, oy_px: float,
                               mm_per_pixel: float) -> bool:
        """
        Manual-click origin.  Maps the clicked pixel → (X=0, Y=0) mm.
        Uses mm_per_pixel for scale — no checkerboard needed.
        """
        s = float(mm_per_pixel)
        self.H = np.array([
            [ s, 0.0, -ox_px * s],
            [0.0,  s, -oy_px * s],
            [0.0, 0.0,       1.0],
        ], np.float64)
        self.calibrated    = True
        self.origin_method = 'manual'
        self.origin_px     = (float(ox_px), float(oy_px))
        print(f'[OriginCal] Manual origin  pixel=({ox_px:.0f},{oy_px:.0f})  '
              f'scale={mm_per_pixel:.4f} mm/px')
        return True

    def set_origin_from_board(self, gray: np.ndarray, corners: np.ndarray) -> bool:
        """
        Compute homography: image pixels → mm with board corner[0] as origin.
        Handles rectangular squares (sq_x_mm != sq_y_mm) correctly.
        """
        # World coords use separate X and Y step — handles rectangular squares
        world = np.zeros((self.cols * self.rows, 2), np.float32)
        for r in range(self.rows):
            for c in range(self.cols):
                world[r * self.cols + c] = [c * self.sq_x, r * self.sq_y]

        img_pts = corners.reshape(-1, 2).astype(np.float32)

        H, _ = cv2.findHomography(img_pts, world, cv2.RANSAC, 3.0)
        if H is None:
            return False

        self.H             = H
        self.calibrated    = True
        self.origin_method = 'board'
        self.origin_px     = None
        print('[OriginCal] Origin set! Corner [0] = (X=0, Y=0) mm')

        # Compute local scale at image centre for diagnostics
        ih, iw = gray.shape
        cx, cy = iw / 2, ih / 2
        p0 = self.pixel_to_world(cx, cy)
        p1 = self.pixel_to_world(cx + 10, cy)
        if p0 and p1:
            dx = ((p1[0] - p0[0])**2 + (p1[1] - p0[1])**2) ** 0.5 / 10
            print(f'[OriginCal] Scale at centre ≈ {dx:.4f} mm/px')
        return True

    # ── Coordinate transform ──────────────────────────────────────────────

    def pixel_to_world(self, px: float, py: float):
        """Return (X_mm, Y_mm) in robot frame, or None if not calibrated."""
        if self.H is None:
            return None
        pt = cv2.perspectiveTransform(
            np.array([[[px, py]]], np.float32), self.H
        )
        return float(pt[0, 0, 0]), float(pt[0, 0, 1])

    def undistort_point(self, px: float, py: float):
        """Undistort a single pixel if intrinsics are available."""
        if self.K is None or self.D is None:
            return px, py
        pts = np.array([[[px, py]]], np.float32)
        ud  = cv2.undistortPoints(pts, self.K, self.D, P=self.K)
        return float(ud[0, 0, 0]), float(ud[0, 0, 1])

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path=ORIGIN_CALIB_FILE):
        if not self.calibrated:
            return
        data = {
            'H'             : self.H.tolist(),
            'cols'          : self.cols,
            'rows'          : self.rows,
            'square_x_mm'   : self.sq_x,
            'square_y_mm'   : self.sq_y,
            'origin_method' : self.origin_method or 'board',
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f'[OriginCal] Saved → {path}')

    def _load_origin_if_available(self):
        if os.path.isfile(ORIGIN_CALIB_FILE):
            try:
                with open(ORIGIN_CALIB_FILE) as f:
                    d = json.load(f)
                self.H    = np.array(d['H'], np.float64)
                self.cols = d['cols']
                self.rows = d['rows']
                # support old files that had a single 'square_mm'
                self.sq_x          = d.get('square_x_mm', d.get('square_mm', 25.0))
                self.sq_y          = d.get('square_y_mm', d.get('square_mm', 25.0))
                self.origin_method = d.get('origin_method', 'board')
                self.calibrated    = True
                print(f'[OriginCal] Loaded origin calibration from {ORIGIN_CALIB_FILE}  '
                      f'[{self.origin_method}]')
            except Exception as e:
                print(f'[OriginCal] Origin load failed: {e}')


# ─────────────────────────────────────────────────────────────────────────────
# Calibration
# ─────────────────────────────────────────────────────────────────────────────

def generate_printable_board(cols=ORIGIN_BOARD_COLS, rows=ORIGIN_BOARD_ROWS,
                             sq_x_mm=ORIGIN_SQUARE_X_MM, sq_y_mm=ORIGIN_SQUARE_Y_MM,
                             out='print_this_board.png'):
    """
    Save a printable checkerboard PNG with rectangular squares (sq_x != sq_y OK).
    Print at EXACTLY 100% / actual size — do NOT use 'fit to page'.
    """
    DPI       = 300
    px_per_mm = DPI / 25.4
    sq_px_x   = max(1, int(sq_x_mm * px_per_mm))
    sq_px_y   = max(1, int(sq_y_mm * px_per_mm))
    margin_px = max(1, int(15 * px_per_mm))   # 15 mm white border

    cols_sq = cols + 1
    rows_sq = rows + 1
    w = cols_sq * sq_px_x + 2 * margin_px
    h = rows_sq * sq_px_y + 2 * margin_px

    board = np.ones((h, w), np.uint8) * 255
    for r in range(rows_sq):
        for c in range(cols_sq):
            if (r + c) % 2 == 0:
                y0 = margin_px + r * sq_px_y
                x0 = margin_px + c * sq_px_x
                board[y0:y0 + sq_px_y, x0:x0 + sq_px_x] = 0

    cv2.imwrite(out, board)
    bw = cols_sq * sq_x_mm
    bh = rows_sq * sq_y_mm
    print(f'[Board] Saved  {out}')
    print(f'[Board] Size   {bw:.0f} mm wide × {bh:.0f} mm tall  '
          f'({cols}×{rows} inner corners, {sq_x_mm:.0f}×{sq_y_mm:.0f} mm/sq)')
    print('[Board] Print at 100% scale — no "fit to page"!')
    return out


def load_calibration(path=CALIB_PATH):
    if os.path.isfile(path):
        try:
            with open(path) as f:
                data = json.load(f)
            mm = float(data.get('mm_per_pixel', 0.0))
            if mm > 0:
                print(f'[Cal] mm_per_pixel = {mm:.6f}')
                return mm
        except Exception as e:
            print(f'[Cal] {e}')
    print('[Cal] Using default 0.1 mm/px')
    return 0.1


# ─────────────────────────────────────────────────────────────────────────────
# Camera / image normalisation
# ─────────────────────────────────────────────────────────────────────────────

def to_bgr(arr: np.ndarray) -> np.ndarray:
    """Convert any pixel format / bit-depth to 3-channel uint8 BGR."""
    # Normalize 10/12/16-bit → 8-bit (industrial cameras commonly output >8-bit)
    if arr.dtype != np.uint8:
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr.squeeze(), cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr


def ae_step(gray: np.ndarray, camera, cur_exp: int) -> int:
    """
    Single auto-exposure iteration.
    Returns the (possibly updated) exposure value in µs.
    """
    mean = float(np.mean(gray))
    if mean < AE_TARGET - AE_TOL:
        ratio = AE_TARGET / max(mean, 1.0)
        new_exp = int(min(AE_MAX_US, cur_exp * min(ratio, 1.5)))
    elif mean > AE_TARGET + AE_TOL:
        ratio = AE_TARGET / mean
        new_exp = int(max(AE_MIN_US, cur_exp * max(ratio, 0.70)))
    else:
        return cur_exp

    if new_exp != cur_exp:
        try:
            camera.f.ExposureTime.Set(new_exp)
        except Exception:
            pass
    return new_exp


# ─────────────────────────────────────────────────────────────────────────────
# Camera capture thread  — grabs frames continuously in the background
# so the processing loop always gets the LATEST frame without blocking.
# ─────────────────────────────────────────────────────────────────────────────

class CameraCapture(threading.Thread):
    """Background thread: grab → store latest frame, never block caller."""

    def __init__(self, camera):
        super().__init__(daemon=True)
        self._cam   = camera
        self._frame = None          # latest raw array
        self._lock  = threading.Lock()
        self._stop  = threading.Event()
        self.fps    = 0.0
        self._cnt   = 0
        self._t0    = time.time()

    def run(self):
        while not self._stop.is_set():
            raw = self._cam.GetImage()
            if not raw.IsEmpty():
                arr = raw.GetNPArray()
                with self._lock:
                    self._frame = arr
                self._cnt += 1
                now = time.time()
                if now - self._t0 >= 1.0:
                    self.fps  = self._cnt / (now - self._t0)
                    self._cnt = 0
                    self._t0  = now

    def get_latest(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self):
        self._stop.set()


# ─────────────────────────────────────────────────────────────────────────────
# Pre-processing  (optimised for speed)
# ─────────────────────────────────────────────────────────────────────────────

_clahe        = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
_clahe_disp   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_k_med        = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_k_big        = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


_DISP_MAX_W = 1280   # process display at most this wide — keeps CLAHE fast

def enhance_display(bgr: np.ndarray) -> np.ndarray:
    """
    CLAHE on L channel (LAB) + mild denoise, processed at ≤ _DISP_MAX_W px wide.
    Full-resolution copy returned so overlay annotations remain at correct scale.
    """
    ih, iw = bgr.shape[:2]
    # Downscale for CLAHE processing if image is large
    if iw > _DISP_MAX_W:
        scale = _DISP_MAX_W / iw
        sw    = _DISP_MAX_W
        sh    = max(1, int(ih * scale))
        small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)
    else:
        small = bgr
        sw, sh = iw, ih

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _clahe_disp.apply(l)
    enhanced_small = cv2.GaussianBlur(
        cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR),
        (3, 3), 0.8)

    # Scale back to original size if we downscaled
    if iw > _DISP_MAX_W:
        return cv2.resize(enhanced_small, (iw, ih), interpolation=cv2.INTER_LINEAR)
    return enhanced_small


def preprocess(gray: np.ndarray) -> np.ndarray:
    filt = cv2.GaussianBlur(gray, (5, 5), 0)
    return _clahe.apply(filt)


def morph_clean(mask: np.ndarray) -> np.ndarray:
    # Reduced iterations: 2 close + 1 open  (was 3 close + 1 open with large kernel)
    c = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _k_big, iterations=2)
    o = cv2.morphologyEx(c,    cv2.MORPH_OPEN,  _k_big, iterations=1)
    return o


# ─────────────────────────────────────────────────────────────────────────────
# Mask generators
# ─────────────────────────────────────────────────────────────────────────────

def _remove_border_blobs(mask: np.ndarray) -> np.ndarray:
    """
    Remove all white connected-components that touch the image border.
    Background is always connected to the border → eliminated.
    Enclosed objects that do NOT touch any edge → kept.
    """
    h, w     = mask.shape
    num, lbl = cv2.connectedComponents(mask, connectivity=8)

    # Collect every label that touches any border pixel
    border_set = set()
    border_set.update(lbl[0,   :].tolist())   # top row
    border_set.update(lbl[h-1, :].tolist())   # bottom row
    border_set.update(lbl[:,   0].tolist())   # left col
    border_set.update(lbl[:, w-1].tolist())   # right col
    border_set.discard(0)                      # 0 = background label

    # Keep only non-border components
    keep = np.zeros_like(mask)
    for lbl_id in range(1, num):
        if lbl_id not in border_set:
            keep[lbl == lbl_id] = 255
    return keep


def _blob_score(mask: np.ndarray, ih: int, iw: int) -> float:
    """Score a mask: larger, solid, non-full-frame blob = higher score."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < MIN_AREA_PX:
            continue
        if _is_full_frame_check(c, ih, iw):   # skip only if covers ALL 4 edges
            continue
        ha  = cv2.contourArea(cv2.convexHull(c))
        sol = area / ha if ha > 0 else 0
        if sol >= MIN_SOLIDITY:
            best = max(best, area * sol)
    return best


def _is_full_frame_check(cnt, ih: int, iw: int, margin: int = 6) -> bool:
    """True ONLY if bbox covers all four sides (= image-border artefact)."""
    x, y, w, h = cv2.boundingRect(cnt)
    return (x <= margin and y <= margin
            and x + w >= iw - margin
            and y + h >= ih - margin)


def has_object(gray: np.ndarray, min_std: float = 18.0) -> bool:
    """
    Quick check: if image contrast (std-dev) is too low, no distinct object
    is present — just uniform background or no object in FOV.
    Avoids false positives on empty scenes.
    """
    return float(np.std(gray)) >= min_std


def auto_mask(enhanced: np.ndarray, ih: int, iw: int) -> np.ndarray:
    """
    Primary detector — any colour, any size.
    Tries Otsu BINARY and BINARY_INV, picks the one with the better blob.
    Fast: only 2 threshold operations + 2 morph cleanups.
    """
    blur = cv2.GaussianBlur(enhanced, (7, 7), 0)
    k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def clean(m):
        c = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
        return cv2.morphologyEx(c, cv2.MORPH_OPEN, k, iterations=1)

    _, m0 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY     + cv2.THRESH_OTSU)
    _, m1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m0, m1 = clean(m0), clean(m1)

    s0 = _blob_score(m0, ih, iw)
    s1 = _blob_score(m1, ih, iw)
    return m0 if s0 >= s1 else m1


def edge_fill_mask(enhanced: np.ndarray) -> np.ndarray:
    """
    Secondary / fallback detector.
    Finds ENCLOSED regions by sealing Canny edges then stripping border blobs.
    Fails when the object itself touches the image border — in that case
    auto_mask is used instead (see main loop).
    """
    blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
    v    = max(1, int(np.median(blur)))
    edges = cv2.Canny(blur, max(10, v // 2), min(245, v + v // 2))

    dilated = cv2.dilate(edges, _k_med, iterations=4)
    dilated = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, _k_med, iterations=3)

    fg = _remove_border_blobs(cv2.bitwise_not(dilated))
    return morph_clean(fg)


def bg_sub_mask(gray: np.ndarray, bg_gray: np.ndarray) -> np.ndarray:
    """
    Background subtraction — detects every pixel that changed.
    Colour-agnostic; works for any object colour.
    """
    diff = cv2.absdiff(gray, bg_gray)
    blur = cv2.GaussianBlur(diff, (5, 5), 0)
    # Dual threshold: Otsu + fixed floor
    _, fg1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, fg2 = cv2.threshold(blur, BG_DIFF_THRESH, 255, cv2.THRESH_BINARY)
    fg = cv2.bitwise_and(fg1, fg2)
    return morph_clean(fg)


# ─────────────────────────────────────────────────────────────────────────────
# Contour selection
# ─────────────────────────────────────────────────────────────────────────────

def _is_full_frame(cnt, ih: int, iw: int, margin: int = 8) -> bool:
    """True only if bounding rect covers nearly the ENTIRE image."""
    x, y, w, h = cv2.boundingRect(cnt)
    return (x <= margin and y <= margin
            and x + w >= iw - margin
            and y + h >= ih - margin)


def find_object(mask: np.ndarray, ih: int, iw: int):
    """
    Find best object contour from binary mask.
    Returns (contour, minAreaRect, area_px) or (None, None, largest_area).

    Filters applied
    ---------------
    • area >= MIN_AREA_PX
    • NOT a full-frame blob (= image boundary artefact)
    • solidity >= MIN_SOLIDITY
    Best candidate = highest (area × solidity) score.
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None, 0.0

    candidates = []
    largest    = 0.0

    for c in cnts:
        area    = cv2.contourArea(c)
        largest = max(largest, area)

        if area < MIN_AREA_PX:
            continue
        if _is_full_frame(c, ih, iw):
            continue

        ha       = cv2.contourArea(cv2.convexHull(c))
        solidity = area / ha if ha > 0 else 0

        if solidity < MIN_SOLIDITY:
            continue

        candidates.append((area * solidity, area, c))

    if not candidates:
        return None, None, largest

    _, area, best = max(candidates)
    return best, cv2.minAreaRect(best), area


# ─────────────────────────────────────────────────────────────────────────────
# Pose computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_pose(rect, ih: int, iw: int, mm_per_pixel: float,
                 origin_cal=None) -> dict:
    """
    Compute object pose.

    If origin_cal is calibrated (checkerboard origin set):
        X, Y = mm from the robot reference origin  ← use this for robot
    Else:
        X, Y = mm from image centre  (simple fallback)
    """
    center, (bw, bh), angle = rect
    if bw > bh:
        bw, bh  = bh, bw
        angle  += 90.0
    angle = angle % 90.0           # long-axis [0°, 90°)

    cx_px, cy_px = center

    if origin_cal and origin_cal.calibrated:
        # Undistort the pixel first if intrinsics are available
        cx_u, cy_u = origin_cal.undistort_point(cx_px, cy_px)
        result = origin_cal.pixel_to_world(cx_u, cy_u)
        if result:
            x_mm, y_mm = result
        else:
            x_mm = (cx_px - iw / 2.0) * mm_per_pixel
            y_mm = (cy_px - ih / 2.0) * mm_per_pixel
        coord_ref = 'ORIGIN'
    else:
        x_mm = (cx_px - iw / 2.0) * mm_per_pixel
        y_mm = (cy_px - ih / 2.0) * mm_per_pixel
        coord_ref = 'IMG-CTR'

    return {
        'cx_px'    : cx_px,
        'cy_px'    : cy_px,
        'x_mm'     : x_mm,
        'y_mm'     : y_mm,
        'r_deg'    : angle,
        'width_mm' : bw * mm_per_pixel,
        'height_mm': bh * mm_per_pixel,
        'width_px' : bw,
        'height_px': bh,
        'coord_ref': coord_ref,   # 'ORIGIN' or 'IMG-CTR'
    }


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_pose(img: np.ndarray, contour, rect, pose: dict):
    cx  = int(pose['cx_px']);  cy = int(pose['cy_px'])
    ang = pose['r_deg']
    hp  = pose['height_px'];   wp = pose['width_px']

    # Rotated bounding box — outline only (no fill so image stays visible)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.drawContours(img, [box], 0, (0, 240, 80), 3)
    # Thin contour outline
    cv2.drawContours(img, [contour], 0, (0, 200, 80), 1)

    # Long-axis arrow
    rad    = np.radians(ang)
    hl     = int(hp * 0.55)
    dx, dy = int(np.cos(rad) * hl), int(np.sin(rad) * hl)
    cv2.arrowedLine(img, (cx - dx, cy - dy), (cx + dx, cy + dy),
                    (255, 210, 0), 2, tipLength=0.18)

    # Short-axis tick
    r2       = rad + np.pi / 2
    hl2      = int(wp * 0.40)
    d2x, d2y = int(np.cos(r2) * hl2), int(np.sin(r2) * hl2)
    cv2.line(img, (cx - d2x, cy - d2y), (cx + d2x, cy + d2y),
             (80, 180, 255), 1)

    # Centre marker + image-centre reference
    cv2.drawMarker(img, (cx, cy), (0, 240, 80), cv2.MARKER_CROSS, 32, 2)
    cv2.circle(img, (cx, cy), 6, (0, 240, 80), -1)
    iH, iW = img.shape[:2]
    cv2.line(img, (iW//2 - 20, iH//2), (iW//2 + 20, iH//2), (55, 55, 55), 1)
    cv2.line(img, (iW//2, iH//2 - 20), (iW//2, iH//2 + 20), (55, 55, 55), 1)

    # Pose text panel
    font  = cv2.FONT_HERSHEY_SIMPLEX
    lines = [
        (f"  X  = {pose['x_mm']:+9.3f} mm",    (0,   240,  80)),
        (f"  Y  = {pose['y_mm']:+9.3f} mm",    (0,   240,  80)),
        (f"  R  = {pose['r_deg']:9.3f} deg",    (255, 210,   0)),
        (f"  W  = {pose['width_mm']:9.3f} mm",  (100, 180, 255)),
        (f"  H  = {pose['height_mm']:9.3f} mm", (100, 180, 255)),
    ]
    lh, pad, pw = 28, 10, 290
    ph  = len(lines) * lh + pad * 2 + 4
    roi = img[6: 6 + ph + 38, 6: 6 + pw]
    cv2.addWeighted(np.zeros_like(roi), 0.65, roi, 0.35, 0, roi)
    img[6: 6 + ph + 38, 6: 6 + pw] = roi
    cv2.rectangle(img, (6, 6), (6 + pw, 6 + ph + 38), (0, 200, 60), 1)
    for i, (t, c) in enumerate(lines):
        cv2.putText(img, t, (10, 6 + pad + (i + 1) * lh),
                    font, 0.65, c, 1, cv2.LINE_AA)
    cv2.putText(img, '  OBJECT DETECTED   OK',
                (10, 6 + ph + 26), font, 0.62, (0, 255, 80), 1, cv2.LINE_AA)


def draw_ng(img: np.ndarray, reason: str):
    cv2.rectangle(img, (6, 6), (420, 52), (20, 0, 0), -1)
    cv2.rectangle(img, (6, 6), (420, 52), (0, 0, 180), 1)
    cv2.putText(img, f'NG  {reason}',
                (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                (60, 60, 255), 2, cv2.LINE_AA)


def _draw_origin_badge(img: np.ndarray, origin_cal) -> None:
    """Bottom badge: origin status + hint keys."""
    iH, iW = img.shape[:2]
    if origin_cal.calibrated:
        method = origin_cal.origin_method or 'board'
        mtag   = 'MANUAL-CLICK' if method == 'manual' else 'BOARD-CAL'
        text   = f'ORIGIN: SET [{mtag}]   X,Y from robot ref   |   O=board   M=click'
        color  = (0, 230, 80)
        bg     = (0, 40, 10)
    else:
        text   = 'ORIGIN: NOT SET  —  O = checkerboard board   |   M = manual click on screen'
        color  = (0, 180, 255)
        bg     = (10, 20, 40)
    y0 = iH - 40
    cv2.rectangle(img, (4, y0), (iW - 4, iH - 4), bg, -1)
    cv2.rectangle(img, (4, y0), (iW - 4, iH - 4), color, 1)
    cv2.putText(img, text, (10, iH - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)


def _draw_mouse_overlay(img: np.ndarray, ms: dict,
                        click_mode: bool, origin_cal) -> None:
    """Crosshair at cursor + coordinate tooltip + click-mode instruction."""
    mx, my = ms.get('x', 0), ms.get('y', 0)
    ih, iw = img.shape[:2]
    if not (0 <= mx < iw and 0 <= my < ih):
        return

    if click_mode:
        # Full-frame crosshair
        cv2.line(img, (0, my), (iw, my), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(img, (mx, 0), (mx, ih), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(img, (mx, my), 12, (0, 255, 255), 2)
        # Centre instruction banner
        by = ih // 2 - 28
        cv2.rectangle(img, (0, by), (iw, by + 56), (0, 0, 80), -1)
        cv2.putText(img,
                    'MANUAL ORIGIN MODE  —  Left-click anywhere to set (X=0, Y=0)  |  M to cancel',
                    (20, by + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 255, 255), 2, cv2.LINE_AA)
    else:
        # Small cross marker so user sees the cursor in the camera window
        cv2.drawMarker(img, (mx, my), (0, 220, 220),
                       cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

    # Live coordinate tooltip (only when calibrated)
    if origin_cal.calibrated:
        pt = origin_cal.pixel_to_world(float(mx), float(my))
        if pt:
            wx, wy = pt
            label = f'X={wx:+.1f}  Y={wy:+.1f} mm'
            tx = min(mx + 16, iw - 185)
            ty = max(my - 10, 16)
            (lw, lh), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(img, (tx - 3, ty - lh - 3),
                          (tx + lw + 3, ty + 5), (0, 0, 0), -1)
            cv2.putText(img, label, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (0, 220, 220), 1, cv2.LINE_AA)


def draw_hud(img: np.ndarray, mode: str, exp_us: int, brightness: float, bg_ok: bool):
    """Top-right status badge with mode, exposure, brightness."""
    iW = img.shape[1]
    col = (0, 210, 100) if bg_ok else (0, 180, 255)
    hud_lines = [
        (f'Mode: {mode}',          col),
        (f'Exp:  {exp_us} us',     (180, 180, 180)),
        (f'Brt:  {brightness:.0f}', (180, 180, 180)),
    ]
    x0 = iW - 265
    for i, (txt, c) in enumerate(hud_lines):
        cv2.rectangle(img, (x0 - 2, 4 + i * 26), (iW - 4, 28 + i * 26), (0, 0, 0), -1)
        cv2.putText(img, txt, (x0, 22 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, c, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    mm_per_pixel  = load_calibration()
    result        = 0
    bg_gray       = None
    cur_exp       = EXPOSURE_US
    frame_idx     = 0
    board_found   = False   # cached result — updated every BOARD_DETECT_INTERVAL frames
    board_corners = None    # corners in full-res pixel coordinates
    cap          = None

    # Generate printable board image on every startup
    generate_printable_board()

    # Origin calibrator — loads saved calibration automatically on startup
    origin_cal = OriginCalibrator(ORIGIN_BOARD_COLS, ORIGIN_BOARD_ROWS,
                                  ORIGIN_SQUARE_X_MM, ORIGIN_SQUARE_Y_MM)

    # Hercules TCP — DISABLED (sender = None skips all TCP calls safely)
    sender = None
    # To re-enable: uncomment the settings block at the top and replace the line above with:
    # sender = TCPSender(HERCULES_IP, HERCULES_PORT) if TCP_SEND_ENABLED else None

    try:
        camera = neoapi.Cam()
        camera.Connect()
        camera.f.ExposureTime.Set(cur_exp)
        camera.f.Gain.Set(GAIN_DB)

        print('[Camera] Connected.')
        print('[Auto-Exposure] Enabled  (target brightness', AE_TARGET, ')')
        print('[Keys]  B=background  O=board-origin  M=manual-click-origin  '
              'R=reset-bg  S=save  ESC=exit')

        # Start background capture thread — grabs frames without blocking
        cap = CameraCapture(camera)
        cap.start()
        print(f'[Speed] Processing scale: {PROC_SCALE}  ({PROC_SCALE*100:.0f}% of full res)')

        cv2.namedWindow('SVision  Pose', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('SVision  Pose', 1200, 900)

        # Mouse state — shared between callback and main loop
        mouse_state = {'x': 0, 'y': 0, 'click': None}
        click_mode  = False

        def on_mouse(event, x, y, flags, param):
            param['x'] = x
            param['y'] = y
            if event == cv2.EVENT_LBUTTONDOWN:
                param['click'] = (x, y)

        cv2.setMouseCallback('SVision  Pose', on_mouse, mouse_state)

        for _ in range(200_000):
            # ── get latest frame (non-blocking) ───────────────────────
            arr = cap.get_latest()
            if arr is None:
                cv2.waitKey(1)
                continue

            bgr = to_bgr(arr)
            ih, iw = bgr.shape[:2]

            # ── downscale for fast processing ─────────────────────────
            if PROC_SCALE < 0.99:
                pw = max(64, int(iw * PROC_SCALE))
                ph = max(48, int(ih * PROC_SCALE))
                small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_LINEAR)
            else:
                small, pw, ph = bgr, iw, ih

            gray_s     = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            enhanced_s = preprocess(gray_s)
            brightness = float(np.mean(gray_s))

            # CLAHE on L channel + mild denoise — better display, no effect on detection
            annotated = enhance_display(bgr)

            # ── auto exposure ──────────────────────────────────────────
            if AE_ENABLE and frame_idx % AE_INTERVAL == 0:
                cur_exp = ae_step(gray_s, camera, cur_exp)

            # ── Board detection (throttled — every N frames, downscaled) ──
            if frame_idx % BOARD_DETECT_INTERVAL == 0:
                bd_w = max(320, int(iw * BOARD_DETECT_SCALE))
                bd_h = max(240, int(ih * BOARD_DETECT_SCALE))
                gray_bd = cv2.cvtColor(
                    cv2.resize(bgr, (bd_w, bd_h), interpolation=cv2.INTER_LINEAR),
                    cv2.COLOR_BGR2GRAY)
                _found, _corners, _ = origin_cal.detect_board(gray_bd)
                if _found and _corners is not None:
                    board_found = True
                    sc = _corners.copy()
                    sc[:, :, 0] *= iw / bd_w   # scale X back to full-res
                    sc[:, :, 1] *= ih / bd_h   # scale Y back to full-res
                    board_corners = sc
                else:
                    board_found   = False
                    board_corners = None

            if board_found and board_corners is not None:
                # Draw all corners on the live view
                cv2.drawChessboardCorners(
                    annotated,
                    (origin_cal.cols, origin_cal.rows),
                    board_corners, True
                )
                # Draw the ORIGIN corner (red = corner[0] = X=0,Y=0)
                ox, oy = board_corners[0].flatten().astype(int)
                cv2.circle(annotated, (ox, oy), 16, (0, 0, 255), -1)
                # Draw X direction arrow (green, along first row)
                x1_pt = board_corners[1].flatten().astype(int)
                cv2.arrowedLine(annotated, (ox, oy), tuple(x1_pt),
                                (0, 255, 0), 3, tipLength=0.4)
                # Draw Y direction arrow (blue, along first column)
                y1_pt = board_corners[origin_cal.cols].flatten().astype(int)
                cv2.arrowedLine(annotated, (ox, oy), tuple(y1_pt),
                                (255, 100, 0), 3, tipLength=0.4)
                # Labels
                cv2.putText(annotated, 'X+', tuple(x1_pt + np.array([8, -8])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(annotated, 'Y+', tuple(y1_pt + np.array([8, 8])),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 0), 2)
                cv2.putText(annotated, 'ORIGIN(0,0)', (ox + 18, oy + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                # Board status banner
                cv2.rectangle(annotated, (0, 0), (iw, 52), (0, 40, 0), -1)
                cv2.putText(annotated,
                            f'BOARD DETECTED  {origin_cal.cols}x{origin_cal.rows}  '
                            f'Press O to SET as robot origin',
                            (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.80,
                            (0, 255, 80), 2, cv2.LINE_AA)
            else:
                # Board not found — show what we are searching for
                cv2.rectangle(annotated, (0, 0), (iw, 52), (30, 0, 0), -1)
                cv2.putText(annotated,
                            f'BOARD NOT FOUND  (searching {origin_cal.cols}x{origin_cal.rows} '
                            f'corners, {origin_cal.sq_x:.0f}x{origin_cal.sq_y:.0f}mm/sq)',
                            (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                            (60, 60, 255), 2, cv2.LINE_AA)

            # ── O key pressed: lock result and confirm ─────────────────
            key = cv2.waitKey(1) & 0xFF

            # ── Manual origin: process pending mouse click ─────────────
            if mouse_state['click'] is not None:
                if click_mode:
                    cx_cl, cy_cl = mouse_state['click']
                    ok = origin_cal.set_origin_from_pixel(cx_cl, cy_cl, mm_per_pixel)
                    if ok:
                        click_mode = False
                        origin_cal.save()
                        flash = annotated.copy()
                        cv2.rectangle(flash, (0, ih//2-60), (iw, ih//2+60),
                                      (0, 60, 0), -1)
                        cv2.putText(flash, 'MANUAL ORIGIN SET!',
                                    (iw//2 - 220, ih//2 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                                    (0, 255, 80), 3, cv2.LINE_AA)
                        cv2.putText(flash,
                                    f'Clicked pixel = (X=0,Y=0)   '
                                    f'Scale: {mm_per_pixel:.4f} mm/px',
                                    (iw//2 - 340, ih//2 + 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                                    (180, 255, 180), 2, cv2.LINE_AA)
                        cv2.imshow('SVision  Pose', flash)
                        cv2.waitKey(2000)
                        print('[Origin] Manual origin SET and saved.')
                mouse_state['click'] = None
                frame_idx += 1
                continue

            if key in (ord('o'), ord('O')):
                # Re-detect at full resolution for calibration accuracy
                gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                o_found, o_corners, _ = origin_cal.detect_board(gray_full)
                if o_found and o_corners is not None:
                    board_found   = True
                    board_corners = o_corners
                if board_found and board_corners is not None:
                    ok = origin_cal.set_origin_from_board(gray_full, o_corners if o_found else board_corners)
                    if ok:
                        origin_cal.save()
                        # Show success overlay for 2.5 seconds
                        success = annotated.copy()
                        cv2.rectangle(success, (0, ih//2 - 60), (iw, ih//2 + 60),
                                      (0, 60, 0), -1)
                        cv2.putText(success, 'ORIGIN CALIBRATED!',
                                    (iw//2 - 240, ih//2 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                                    (0, 255, 80), 3, cv2.LINE_AA)
                        cv2.putText(success,
                                    'Red dot = (X=0, Y=0)   Green arrow = X+   Blue arrow = Y+',
                                    (iw//2 - 400, ih//2 + 38),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                                    (180, 255, 180), 2, cv2.LINE_AA)
                        cv2.imshow('SVision  Pose', success)
                        cv2.waitKey(2500)
                        print('[Origin] ✓ Robot origin SET and saved to camera_origin.json')
                        print('[Origin]   Red dot  = X=0, Y=0')
                        print('[Origin]   Green arrow → X+ direction')
                        print('[Origin]   Blue arrow  → Y+ direction')
                    else:
                        print('[Origin] Homography failed — try again')
                else:
                    # Failure overlay for 2 seconds
                    fail = annotated.copy()
                    cv2.rectangle(fail, (0, ih//2 - 50), (iw, ih//2 + 50),
                                  (0, 0, 60), -1)
                    cv2.putText(fail,
                                f'BOARD NOT FOUND — check {origin_cal.cols}x{origin_cal.rows} corners',
                                (20, ih//2 + 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.90,
                                (60, 60, 255), 2, cv2.LINE_AA)
                    cv2.imshow('SVision  Pose', fail)
                    cv2.waitKey(2000)
                    print(f'[Origin] Board not found. Check: ORIGIN_BOARD_COLS={origin_cal.cols} '
                          f'ORIGIN_BOARD_ROWS={origin_cal.rows} match your physical board.')
                frame_idx += 1
                continue

            # ── skip detection if no distinct object ───────────────────
            if not has_object(gray_s):
                draw_ng(annotated, 'No object in FOV (low contrast)')
                _draw_origin_badge(annotated, origin_cal)
                draw_hud(annotated, 'Waiting', cur_exp, brightness, bg_gray is not None)
                _draw_mouse_overlay(annotated, mouse_state, click_mode, origin_cal)
                cv2.imshow('SVision  Pose', annotated)
                frame_idx += 1
                continue

            # ── choose detection mask ──────────────────────────────────
            if bg_gray is not None:
                mask_s = bg_sub_mask(gray_s, bg_gray)
                mode   = 'BG-Sub'
            else:
                mask_s = auto_mask(enhanced_s, ph, pw)
                mode   = 'Auto-Otsu'
                if cv2.countNonZero(mask_s) < MIN_AREA_PX:
                    mask_s = edge_fill_mask(enhanced_s)
                    mode   = 'Edge-Fill'

            # ── find object ────────────────────────────────────────────
            contour_s, rect_s, area_px = find_object(mask_s, ph, pw)

            if contour_s is not None and rect_s is not None:
                inv       = 1.0 / PROC_SCALE
                rect_f    = ((rect_s[0][0] * inv, rect_s[0][1] * inv),
                             (rect_s[1][0] * inv, rect_s[1][1] * inv),
                             rect_s[2])
                contour_f = (contour_s * inv).astype(np.int32)

                # ← origin_cal passed here for accurate robot-frame X, Y
                pose = compute_pose(rect_f, ih, iw, mm_per_pixel, origin_cal)
                draw_pose(annotated, contour_f, rect_f, pose)
                ref = pose['coord_ref']
                print(f"[Pose/{ref}] X={pose['x_mm']:+8.3f}mm  "
                      f"Y={pose['y_mm']:+8.3f}mm  "
                      f"R={pose['r_deg']:6.2f}deg  "
                      f"W={pose['width_mm']:.2f}mm  "
                      f"H={pose['height_mm']:.2f}mm  "
                      f"FPS:{cap.fps:.1f}")
                if sender:
                    sender.send_pose(pose)
            else:
                reason = ('No object' if area_px < MIN_AREA_PX
                          else f'Filtered ({int(area_px)} px)')
                draw_ng(annotated, reason)
                if sender:
                    sender.send_ng()

            _draw_origin_badge(annotated, origin_cal)
            draw_hud(annotated, mode, cur_exp, brightness, bg_gray is not None)
            _draw_mouse_overlay(annotated, mouse_state, click_mode, origin_cal)
            cv2.imshow('SVision  Pose', annotated)

            if key == 27:
                break
            elif key in (ord('m'), ord('M')):
                click_mode = not click_mode
                if click_mode:
                    print('[Origin] Manual click mode ON — left-click on screen to set origin')
                else:
                    print('[Origin] Manual click mode cancelled')
            elif key in (ord('b'), ord('B')):
                bg_gray = gray_s.copy()
                print('[BG] Background captured.')
            elif key in (ord('r'), ord('R')):
                bg_gray = None
                print('[BG] Background cleared.')
            elif key in (ord('s'), ord('S')):
                ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
                path = f'snap_{ts}.png'
                cv2.imwrite(path, annotated)
                print(f'[Save] {path}')

            frame_idx += 1

        if cap:
            cap.stop()
        cv2.destroyAllWindows()

    except (neoapi.NeoException, Exception) as exc:
        print(f'[Error] {exc}')
        if sender:
            sender.send_text(f'[SVision ERROR] {exc}')
            time.sleep(1.0)      # give Hercules time to display the error
        result = 1
    finally:
        if cap:
            cap.stop()
        if sender:
            sender.send_text('[SVision] Disconnected.')
            time.sleep(0.5)      # flush before close
            sender.close()

    sys.exit(result)


if __name__ == '__main__':
    main()
