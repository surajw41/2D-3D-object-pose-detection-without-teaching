"""
Camera Intrinsic Calibration  (Step 1 of 2)
=============================================
FULLY AUTOMATIC — just move the board around the FOV.

HOW TO COUNT board corners
--------------------------
  A board with 8 columns × 8 rows of SQUARES has
  7 × 7  INNER CORNERS  (= squares − 1 on each side)
  Set BOARD_COLS = 7, BOARD_ROWS = 7

Auto workflow
-------------
1. Run:  python calibrate_camera.py
2. Hold the checkerboard in view — green bar fills → auto-captured.
3. Move board to a NEW position / angle.  Repeat until MIN_CAPS done.
4. Calibration is computed and saved automatically.

Manual overrides
----------------
  SPACE  — force-capture current frame (if board visible)
  ENTER  — compute & save now (once MIN_CAPS reached)
  A      — auto-detect board size from current frame
  ESC    — quit
"""

import cv2
import json
import numpy as np
import threading
import time
import neoapi  # type: ignore


# ── Board  (inner corners = squares − 1 on each side) ─────────────────────────
BOARD_COLS      = 7        # inner corners, horizontal
BOARD_ROWS      = 7        # inner corners, vertical
SQUARE_MM       = 10.0    # mm per square  — measure your printed board!
MIN_CAPS        = 15      # captures needed
CALIB_OUT       = 'camera_intrinsics.json'

# ── Camera model ───────────────────────────────────────────────────────────────
# Set HIGH_DISTORTION = True for fisheye / GoPro / wide-angle lenses.
# Equivalent to MATLAB: detectCheckerboardPoints(..., HighDistortion=true)
# Uses cv2.fisheye.calibrate instead of cv2.calibrateCamera.
HIGH_DISTORTION = False

# ── Camera ─────────────────────────────────────────────────────────────────────
EXPOSURE_US = 18000
AE_TARGET   = 120
AE_TOL      = 12
AE_MIN_US   = 200
AE_MAX_US   = 80_000
AE_INTERVAL = 5

# ── Auto-capture ───────────────────────────────────────────────────────────────
AUTO_STEADY_FRAMES   = 20
AUTO_COOLDOWN_FRAMES = 50
AUTO_MIN_MOVE_PX     = 60

# ── Speed ──────────────────────────────────────────────────────────────────────
DETECT_SCALE = 0.50   # detection at 50 % scale  → much faster
DISP_SCALE   = 0.65   # display at 65 % scale
DETECT_INTERVAL = 2   # submit to detector every N frames (1 = every frame)
# ──────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# Background camera capture
# ─────────────────────────────────────────────────────────────────────────────

class CameraCapture(threading.Thread):
    def __init__(self, camera):
        super().__init__(daemon=True)
        self._cam   = camera
        self._frame = None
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
                if arr.dtype != np.uint8:
                    arr = cv2.normalize(arr, None, 0, 255,
                    cv2.NORM_MINMAX, cv2.CV_8U)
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
# Background board detector — ALL findChessboardCorners runs here, NEVER on
# the main/display thread.  Result is cached; main loop reads it non-blocking.
# ─────────────────────────────────────────────────────────────────────────────

class BoardDetector(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        # board settings — updated by set_board()
        self.cols  = BOARD_COLS
        self.rows  = BOARD_ROWS
        self._flags = (cv2.CALIB_CB_ADAPTIVE_THRESH |
                       cv2.CALIB_CB_NORMALIZE_IMAGE)
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self._job    = None
        self._result = (False, None)   # (found, full-res corners)
        self._lock   = threading.Lock()
        self._event  = threading.Event()
        self._stop   = threading.Event()

    def set_board(self, cols, rows):
        """Thread-safe: update pattern size."""
        with self._lock:
            self.cols, self.rows = cols, rows

    def submit(self, gray, iw, ih):
        with self._lock:
            self._job = (gray.copy(), iw, ih)
        self._event.set()

    def get_result(self):
        with self._lock:
            return self._result

    def run(self):
        while not self._stop.is_set():
            fired = self._event.wait(timeout=0.05)
            if not fired:
                continue
            self._event.clear()
            with self._lock:
                job  = self._job
                cols = self.cols
                rows = self.rows
            if job is None:
                continue

            gray, iw, ih = job
            # scale down → faster detection
            dw = max(320, int(iw * DETECT_SCALE))
            dh = max(240, int(ih * DETECT_SCALE))
            g_s  = cv2.resize(gray, (dw, dh), interpolation=cv2.INTER_LINEAR)
            pat  = (cols, rows)

            found, corners = False, None
            for g in [self._clahe.apply(g_s), cv2.equalizeHist(g_s), g_s]:
                found, corners = cv2.findChessboardCorners(
                 g, pat, self._flags)
                if found:
                    break

            if found and corners is not None:
                # scale corners back to full-res coordinates
                sc = corners.copy()
                sc[:, :, 0] *= iw / dw
                sc[:, :, 1] *= ih / dh
                with self._lock:
                    self._result = (True, sc)
            else:
                with self._lock:
                    self._result = (False, None)

    def stop(self):
        self._stop.set()
        self._event.set()


# ─────────────────────────────────────────────────────────────────────────────
# Auto-detect board size (runs on demand, blocking — only on button press)
# ─────────────────────────────────────────────────────────────────────────────

COMMON_SIZES = [
    (7, 7), (8, 8), (9, 9), (6, 6), (9, 6), (8, 6), (7, 6),
    (10, 7), (11, 8), (12, 9), (13, 10), (6, 4), (7, 5),
    (5, 4), (4, 3), (9, 7), (8, 5), (10, 8), (6, 5), (5, 5),
]

def auto_detect_board(gray):
    """Try common sizes; return (cols, rows) or None if not found."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh   = clahe.apply(gray)
    for cols, rows in COMMON_SIZES:
        for g in [enh, gray]:
            found, _ = cv2.findChessboardCorners(g, (cols, rows), flags)
            if found:
                return cols, rows
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _to_bgr(arr):
    if arr.dtype != np.uint8:
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr.squeeze(), cv2.COLOR_GRAY2BGR)
    return arr


def _enhance(bgr, clahe_disp):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe_disp.apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.GaussianBlur(out, (3, 3), 0.8)


def _corners_moved(c1, c2):
    if c1 is None or c2 is None or c1.shape != c2.shape:
        return float('inf')
    return float(np.mean(np.linalg.norm(
        c1.reshape(-1, 2) - c2.reshape(-1, 2), axis=1)))


def _ae_step(mean_br, camera, cur_exp):
    if mean_br < AE_TARGET - AE_TOL:
        new_exp = int(min(AE_MAX_US,
                          cur_exp * min(AE_TARGET / max(mean_br, 1), 1.5)))
    elif mean_br > AE_TARGET + AE_TOL:
        new_exp = int(max(AE_MIN_US,
                          cur_exp * max(AE_TARGET / mean_br, 0.70)))
    else:
        return cur_exp
    if new_exp != cur_exp:
        try:
            camera.f.ExposureTime.Set(new_exp)
        except Exception:
            pass
    return new_exp


def _build_objp(cols, rows, sq_mm):
    """3-D object points for a flat checkerboard."""
    op = np.zeros((cols * rows, 3), np.float32)
    op[:, :2] = (np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq_mm)
    return op


def _compute_and_save(all_obj, all_img, img_size, n_caps, cols, rows, sq_mm,
                      done_event: threading.Event):
    """Runs in a background thread — never blocks the display loop."""
    print(f'\n[Calib] Computing from {n_caps} captures …')
    try:
        if HIGH_DISTORTION:
            print('[Calib] Using fisheye model (HighDistortion=True)')
            K = np.zeros((3, 3), np.float64)
            D = np.zeros((4, 1), np.float64)
            fish_obj = [o.reshape(1, -1, 3) for o in all_obj]
            fish_img = [i_.reshape(1, -1, 2) for i_ in all_img]
            rms, K, D, _, _ = cv2.fisheye.calibrate(
                fish_obj, fish_img, img_size, K, D,
                flags=(cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC |
                       cv2.fisheye.CALIB_FIX_SKEW),
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                          200, 1e-7))
        else:
            rms, K, D, _, _ = cv2.calibrateCamera(
                all_obj, all_img, img_size, None, None)
    except Exception as e:
        print(f'[Calib] ERROR: {e}')
        done_event.set()
        return

    quality = ('EXCELLENT' if rms < 0.5 else
               'GOOD'      if rms < 1.0 else
               'FAIR'      if rms < 1.5 else 'POOR')
    print(f'[Calib] RMS = {rms:.4f} px  [{quality}]')

    fx  = K[0, 0]
    iw  = img_size[0]
    fov_w_mm = (iw / fx) * sq_mm * cols
    mmpx = fov_w_mm / iw
    print(f'[Calib] mm_per_pixel ≈ {mmpx:.6f}')

    data = {
        'camera_matrix': K.tolist(), 'dist_coeffs': D.tolist(),
        'rms_px': rms, 'image_size': list(img_size),
        'mm_per_pixel': mmpx, 'board_cols': cols, 'board_rows': rows,
        'square_mm': sq_mm, 'n_captures': n_caps,
    }
    with open(CALIB_OUT, 'w') as f:
        json.dump(data, f, indent=2)
    with open('calibration.json', 'w') as f:
        json.dump({'mm_per_pixel': mmpx,
                   'camera_matrix': K.tolist(),
                   'dist_coeffs': D.tolist()}, f, indent=2)

    print(f'[Calib] Saved → {CALIB_OUT}  +  calibration.json')
    print(f'[Calib] Done!  RMS={rms:.4f} [{quality}]  mm/px={mmpx:.6f}')
    done_event.set()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    cols    = BOARD_COLS
    rows    = BOARD_ROWS
    sq_mm   = SQUARE_MM

    print(f'[Calib] Board {cols}×{rows} inner corners  ({cols+1}×{rows+1} squares)')
    print(f'[Calib] Square size = {sq_mm} mm')
    print(f'[Calib] Need {MIN_CAPS} captures — computed automatically.')
    print('[Keys]  SPACE=force capture  ENTER=compute now  A=auto-detect size  ESC=quit')

    obj_3d   = _build_objp(cols, rows, sq_mm)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    clahe_disp = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    all_obj  = []
    all_img  = []
    n_caps   = 0
    img_size = None
    cur_exp  = EXPOSURE_US

    # ── Connect camera ─────────────────────────────────────────────────────
    camera = neoapi.Cam()
    camera.Connect()
    camera.f.ExposureTime.Set(cur_exp)
    camera.f.Gain.Set(0)

    # ── Start background threads ───────────────────────────────────────────
    cap      = CameraCapture(camera)
    detector = BoardDetector()
    cap.start()
    detector.start()

    cv2.namedWindow('Camera Calibration', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Camera Calibration', 1000, 750)

    # ── Auto-capture state ─────────────────────────────────────────────────
    state          = 'SEARCH'
    steady_count   = 0
    cooldown_count = 0
    last_corners   = None

    frame_idx    = 0
    flash_msg    = ''
    flash_col    = (255, 255, 255)
    flash_until  = 0
    computing    = False          # True while background calibration runs
    compute_done = threading.Event()

    while True:
        arr = cap.get_latest()
        if arr is None:
            cv2.waitKey(1)
            continue

        bgr      = _to_bgr(arr)
        ih, iw   = bgr.shape[:2]
        gray     = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        img_size = (iw, ih)

        # ── Auto-exposure ──────────────────────────────────────────────────
        if frame_idx % AE_INTERVAL == 0:
            cur_exp = _ae_step(float(np.mean(gray)), camera, cur_exp)

        # ── Submit to background detector (throttled) ──────────────────────
        if frame_idx % DETECT_INTERVAL == 0:
            detector.submit(gray, iw, ih)

        board_found, board_corners = detector.get_result()

        # ── Auto-capture state machine ─────────────────────────────────────
        captured_this_frame = False

        if state == 'SEARCH':
            if board_found and board_corners is not None:
                if _corners_moved(board_corners, last_corners) >= AUTO_MIN_MOVE_PX:
                    state        = 'STEADY'
                    steady_count = 0

        elif state == 'STEADY':
            if not board_found:
                state        = 'SEARCH'
                steady_count = 0
            else:
                steady_count += 1
                if steady_count >= AUTO_STEADY_FRAMES:
                    # ── CAPTURE — use background corners directly (no extra
                    #    findChessboardCorners on main thread = no hang) ──
                    if board_corners is not None:
                        refined = cv2.cornerSubPix(
                            gray, board_corners.copy(),
                            (11, 11), (-1, -1), criteria)
                        all_obj.append(obj_3d.copy())
                        all_img.append(refined)
                        last_corners = board_corners.copy()
                        n_caps      += 1
                        captured_this_frame = True
                        print(f'[Calib] Auto-capture {n_caps}/{MIN_CAPS}')
                    state          = 'COOLDOWN'
                    cooldown_count = 0

        elif state == 'COOLDOWN':
            cooldown_count += 1
            if cooldown_count >= AUTO_COOLDOWN_FRAMES:
                state = 'SEARCH'
                if n_caps >= MIN_CAPS and not computing:
                    computing = True
                    compute_done.clear()
                    threading.Thread(
                        target=_compute_and_save,
                        args=(list(all_obj), list(all_img), img_size,
                              n_caps, cols, rows, sq_mm, compute_done),
                        daemon=True).start()

        # ── Build display ──────────────────────────────────────────────────
        dw_d = max(640, int(iw * DISP_SCALE))
        dh_d = max(480, int(ih * DISP_SCALE))
        disp = _enhance(
            cv2.resize(bgr, (dw_d, dh_d), interpolation=cv2.INTER_LINEAR),
            clahe_disp)

        # draw cached corners on display
        if board_found and board_corners is not None:
            sc_d = board_corners.copy()
            sc_d[:, :, 0] *= dw_d / iw
            sc_d[:, :, 1] *= dh_d / ih
            cv2.drawChessboardCorners(disp, (cols, rows), sc_d, True)

        # steady countdown bar
        if state == 'STEADY':
            frac  = steady_count / AUTO_STEADY_FRAMES
            bar_y = dh_d - 30
            cv2.rectangle(disp, (0, bar_y), (dw_d, bar_y + 8), (0, 50, 0), -1)
            cv2.rectangle(disp, (0, bar_y),
                          (int(dw_d * frac), bar_y + 8), (0, 255, 80), -1)

        # capture progress bar
        cap_frac = min(1.0, n_caps / max(MIN_CAPS, 1))
        cv2.rectangle(disp, (0, dh_d - 18), (dw_d, dh_d), (30, 30, 30), -1)
        cv2.rectangle(disp, (0, dh_d - 18),
                      (int(dw_d * cap_frac), dh_d), (0, 160, 60), -1)
        cv2.putText(disp,
                    f'{n_caps}/{MIN_CAPS} captures  '
                    f'|  FPS:{cap.fps:.1f}  '
                    f'|  Board:{cols}x{rows}',
                    (8, dh_d - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (220, 220, 220), 1)

        # status message
        now = time.time()
        if now < flash_until:
            msg, col = flash_msg, flash_col
        elif captured_this_frame:
            msg, col = (f'CAPTURED {n_caps}/{MIN_CAPS}  — move to new position',
                        (0, 255, 80))
        elif state == 'COOLDOWN':
            msg, col = (f'Captured {n_caps}/{MIN_CAPS}  — move board now',
                        (0, 220, 180))
        elif state == 'STEADY':
            pct = int(100 * steady_count / AUTO_STEADY_FRAMES)
            msg, col = (f'HOLD STEADY  {pct}%  — capturing soon…',
                        (0, 220, 255))
        elif board_found:
            moved = _corners_moved(board_corners, last_corners)
            if moved < AUTO_MIN_MOVE_PX:
                msg, col = ('Board detected — move to a DIFFERENT position',
                            (0, 160, 255))
            else:
                msg, col = ('Board detected — hold steady to capture',
                            (0, 220, 60))
        else:
            msg, col = (f'Searching {cols}×{rows} board…  '
                        f'[Press A to auto-detect size]',
                        (60, 60, 220))

        # ── computing overlay — displayed while background thread runs ──
        if computing:
            msg = 'Computing calibration…  please wait'
            col = (0, 220, 255)

        cv2.rectangle(disp, (0, 0), (dw_d, 50), (0, 0, 0), -1)
        cv2.putText(disp, msg, (10, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.74, col, 2, cv2.LINE_AA)

        if computing:
            # spinning dots animation
            dots = '.' * (int(time.time() * 3) % 4)
            cv2.putText(disp, f'Saving results{dots}', (10, dh_d // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 255), 2)

        cv2.imshow('Camera Calibration', disp)
        key = cv2.waitKey(1) & 0xFF
        frame_idx += 1

        # exit once background computation finishes
        if computing and compute_done.is_set():
            break

        # ── Key handling ───────────────────────────────────────────────────
        if key == 27:    # ESC
            print('[Calib] Cancelled.')
            break

        elif key == ord('a') or key == ord('A'):   # A — auto-detect board size
            if gray is not None:
                print('[Calib] Auto-detecting board size…')
                result = auto_detect_board(gray)
                if result:
                    cols, rows = result
                    obj_3d     = _build_objp(cols, rows, sq_mm)
                    detector.set_board(cols, rows)
                    # reset captures (different board size → incompatible data)
                    all_obj.clear(); all_img.clear(); n_caps = 0
                    state = 'SEARCH'; last_corners = None
                    flash_msg   = (f'Auto-detected: {cols}×{rows} inner corners  '
                                   f'({cols+1}×{rows+1} squares)')
                    flash_col   = (0, 255, 80)
                    flash_until = time.time() + 3.0
                    print(f'[Calib] Found: {cols}×{rows} inner corners')
                else:
                    flash_msg   = 'Board not found — ensure it is fully visible'
                    flash_col   = (60, 60, 255)
                    flash_until = time.time() + 2.0
                    print('[Calib] Auto-detect failed')

        elif key == 32 and board_found and board_corners is not None:  # SPACE
            # Use cached background corners — no blocking findChessboardCorners
            refined = cv2.cornerSubPix(
                gray, board_corners.copy(), (11, 11), (-1, -1), criteria)
            all_obj.append(obj_3d.copy())
            all_img.append(refined)
            last_corners   = board_corners.copy()
            n_caps        += 1
            state          = 'COOLDOWN'
            cooldown_count = 0
            flash_msg      = f'Manual capture {n_caps}/{MIN_CAPS}'
            flash_col      = (0, 255, 80)
            flash_until    = time.time() + 1.5
            print(f'[Calib] Manual capture {n_caps}/{MIN_CAPS}')

        elif key == 13 and n_caps >= MIN_CAPS and not computing:   # ENTER
            computing = True
            compute_done.clear()
            threading.Thread(
                target=_compute_and_save,
                args=(list(all_obj), list(all_img), img_size,
                      n_caps, cols, rows, sq_mm, compute_done),
                daemon=True).start()

    cap.stop()
    detector.stop()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
