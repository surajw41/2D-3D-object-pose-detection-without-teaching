#!/usr/bin/env python3
"""
SVision 3D  —  Industrial Vision System
========================================
Any-object detection · Hand-Eye Calibration · Robot TCP/IP

Threading model
---------------
  CameraThread   — grabs frames, emits frame_ready (background QThread)
  DetectorThread — runs detector.process() off the UI thread (background QThread)
  CalibThread    — runs handeye.detect_board() off the UI thread (background QThread)
  Main thread    — UI updates ONLY, never runs CV code

Run:  python svision_main.py
Deps: pip install PyQt5 opencv-python opencv-contrib-python numpy
      + neoapi (Baumer) OR pypylon (Basler)
"""

import sys
import os
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from svision_plc_comm import TCPSocketComm
import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QGroupBox,
    QComboBox,
    QLineEdit,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QTextEdit,
    QFileDialog,
    QMessageBox,
    QSplitter,
    QStatusBar,
    QFrame,
    QSizePolicy,
    QProgressBar,
    QDialog,
    QDialogButtonBox,
    QScrollArea,
    QStackedWidget,
    QWizard,
    QWizardPage,
    QListWidget,
    QFormLayout,
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QRect, QPoint
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QIcon, QPainter, QPen, QBrush

from svision_camera import CameraThread, NEOAPI_OK, PYPYLON_OK
from svision_detector import ObjectDetector
from svision_handeye import HandEyeCalibrator, METHODS
from svision_robot import RobotInterface
from svision_pointcloud import PointCloudTab

# ─────────────────────────────────────────────────────────────────────────────
# Dark industrial theme
# ─────────────────────────────────────────────────────────────────────────────

# ── Pure Black theme ──────────────────────────────────────────────────────────
#   Background  #000000   pure black
#   Surface     #111111   near-black panel
#   Border      #2a2a2a   grey divider
#   Text        #ffffff   pure white
#   Accent      #38bdf8   cyan  (tabs, group titles)
#   OK          #4ade80   green (detected, connected)
#   Error       #f87171   red   (not-detected, stop)
#   Value       #fbbf24   amber (readouts)
STYLE = """
QMainWindow,QWidget{background:#f6f8fa;color:#1f2328;font-size:12px}
QTabWidget::pane{border:1px solid #d0d7de;border-radius:4px;background:#f6f8fa}
QTabBar{font-size:12px;font-weight:600}
QTabBar::tab{background:#eaeef2;color:#656d76;padding:7px 14px;
             border-radius:4px 4px 0 0;margin-right:3px;min-width:0px;
             border:1px solid #d0d7de;border-bottom:none}
QTabBar::tab:selected{background:#f6f8fa;color:#0969da;
                      border-top:2px solid #0969da;font-weight:700}
QTabBar::tab:hover{background:#f3f4f6;color:#1f2328}
QTabBar::scroller{width:22px}
QTabBar QToolButton{background:#eaeef2;border:1px solid #d0d7de;color:#0969da}
QGroupBox{border:1px solid #d0d7de;border-radius:6px;margin-top:12px;
          padding-top:10px;font-weight:bold;font-size:12px;color:#0969da;
          background:#ffffff}
QGroupBox::title{subcontrol-origin:margin;left:10px;color:#0969da}
QPushButton{background:#f6f8fa;color:#1f2328;border:1px solid #d0d7de;
            border-radius:6px;padding:6px 16px;font-size:12px;font-weight:600}
QPushButton:hover{background:#eaeef2;color:#0969da;border-color:#0969da}
QPushButton:pressed{background:#dde1e6;color:#1f2328}
QPushButton:disabled{background:#f6f8fa;color:#8c959f;border-color:#d0d7de}
QPushButton#g{background:#1a7f37;color:#ffffff;border-color:#1a7f37;font-weight:700}
QPushButton#g:hover{background:#2da44e;color:#ffffff;border-color:#2da44e}
QPushButton#g:pressed{background:#116329}
QPushButton#r{background:#cf222e;color:#ffffff;border-color:#cf222e;font-weight:700}
QPushButton#r:hover{background:#a40e26;color:#ffffff;border-color:#a40e26}
QPushButton#r:pressed{background:#82071e}
QPushButton#b{background:#0969da;color:#ffffff;border-color:#0969da;font-weight:700}
QPushButton#b:hover{background:#0860ca;color:#ffffff;border-color:#0860ca}
QPushButton#b:pressed{background:#0757ba}
QPushButton#y{background:#9a6700;color:#ffffff;border-color:#9a6700;font-weight:700}
QPushButton#y:hover{background:#7d5400;color:#ffffff;border-color:#7d5400}
QPushButton#y:pressed{background:#633e00}
QSlider::groove:horizontal{height:6px;background:#d0d7de;border-radius:3px}
QSlider::handle:horizontal{width:16px;height:16px;background:#0969da;
                            border-radius:8px;margin:-5px 0}
QSlider::sub-page:horizontal{background:#0969da;border-radius:3px}
QLabel{color:#1f2328;font-size:12px}
QLabel#v{color:#1a7f37;font-weight:700;font-size:12px}
QLabel#ok{color:#1a7f37;font-weight:700}
QLabel#ng{color:#cf222e;font-weight:700}
QLabel#pose{color:#1a7f37;font-family:Consolas;font-size:13px;font-weight:bold}
QLineEdit,QAbstractSpinBox,QComboBox{
  background:#ffffff;color:#1f2328;border:1px solid #d0d7de;
  border-radius:4px;padding:4px 7px;font-size:13px;
  font-family:'Segoe UI',Arial,sans-serif;
  selection-background-color:#ddeeff;selection-color:#1f2328}
QAbstractSpinBox{min-width:120px;max-width:220px;padding-right:22px}
QLineEdit:focus,QAbstractSpinBox:focus,QComboBox:focus{
  border:2px solid #0969da;padding:3px 6px;outline:none}
QAbstractSpinBox::up-button{
  subcontrol-origin:border;subcontrol-position:top right;
  width:20px;border-left:1px solid #d0d7de;border-top-right-radius:3px;
  background:#f6f8fa}
QAbstractSpinBox::up-button:hover{background:#eaeef2}
QAbstractSpinBox::up-button:pressed{background:#dde1e6}
QAbstractSpinBox::down-button{
  subcontrol-origin:border;subcontrol-position:bottom right;
  width:20px;border-left:1px solid #d0d7de;border-bottom-right-radius:3px;
  background:#f6f8fa}
QAbstractSpinBox::down-button:hover{background:#eaeef2}
QAbstractSpinBox::down-button:pressed{background:#dde1e6}
QAbstractSpinBox::up-arrow{width:8px;height:6px}
QAbstractSpinBox::down-arrow{width:8px;height:6px}
QComboBox{padding-right:26px}
QComboBox::drop-down{
  subcontrol-origin:border;subcontrol-position:top right;
  width:26px;border-left:1px solid #d0d7de;
  border-top-right-radius:4px;border-bottom-right-radius:4px;background:#f6f8fa}
QComboBox::drop-down:hover{background:#eaeef2}
QComboBox::down-arrow{width:10px;height:8px}
QComboBox QAbstractItemView{
  background:#ffffff;color:#1f2328;font-size:13px;
  font-family:'Segoe UI',Arial,sans-serif;
  selection-background-color:#ddeeff;selection-color:#0969da;
  border:1px solid #d0d7de;outline:none}
QTextEdit{background:#ffffff;border:1px solid #d0d7de;border-radius:4px;
          color:#1a7f37;font-family:Consolas;font-size:12px}
QTableWidget{background:#ffffff;border:1px solid #d0d7de;
             gridline-color:#eaeef2;color:#1f2328;font-size:12px}
QTableWidget::item:selected{background:#ddeeff;color:#0969da}
QHeaderView::section{background:#f6f8fa;color:#0969da;padding:5px 6px;
                     border:1px solid #d0d7de;font-weight:700;font-size:12px}
QScrollBar:vertical{background:#f6f8fa;width:10px;border-radius:5px}
QScrollBar::handle:vertical{background:#d0d7de;border-radius:5px;min-height:20px}
QScrollBar::handle:vertical:hover{background:#8c959f}
QScrollBar:horizontal{background:#f6f8fa;height:10px;border-radius:5px}
QScrollBar::handle:horizontal{background:#d0d7de;border-radius:5px}
QProgressBar{background:#eaeef2;border:1px solid #d0d7de;border-radius:4px;
             color:#1f2328;text-align:center;font-size:12px}
QProgressBar::chunk{background:#0969da;border-radius:3px}
QCheckBox{color:#1f2328;spacing:7px;font-size:12px}
QCheckBox::indicator{width:15px;height:15px;border:1px solid #d0d7de;
                     border-radius:3px;background:#ffffff}
QCheckBox::indicator:checked{background:#0969da;border-color:#0969da}
QStatusBar{background:#eaeef2;color:#656d76;border-top:1px solid #d0d7de}
QSplitter::handle{background:#d0d7de}
QScrollArea{border:none;background:transparent}
QScrollArea>QWidget>QWidget{background:transparent}
QToolTip{background:#ffffff;color:#1f2328;border:1px solid #0969da;
         padding:4px;border-radius:4px}
"""


# ─────────────────────────────────────────────────────────────────────────────
# Background worker threads  —  ALL heavy CV runs here, never on main thread
# ─────────────────────────────────────────────────────────────────────────────


class DetectorThread(QThread):
    """
    Runs ObjectDetector.process() in its own thread.
    Emits result_ready(annotated_bgr, mask_bgr|None, List[ObjectPose]).
    Only processes the latest submitted frame — never queues stale frames.
    """

    result_ready = pyqtSignal(object, object, object)  # ann, mask|None, poses(list)
    det_error = pyqtSignal(str)  # error message from DetectorThread

    def __init__(self, detector: ObjectDetector, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.show_mask = False
        self._frame = None
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._active = True
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._roi = None  # (x1, y1, x2, y2) in image pixels, or None

    def set_roi(self, x1: int, y1: int, x2: int, y2: int):
        with self._lock:
            self._roi = (x1, y1, x2, y2)

    def clear_roi(self):
        with self._lock:
            self._roi = None

    def submit(self, bgr: np.ndarray, _depth=None):
        with self._lock:
            self._frame = bgr
        self._event.set()

    def run(self):
        while self._active:
            fired = self._event.wait(timeout=0.1)
            if not fired:
                continue
            self._event.clear()
            with self._lock:
                frame = self._frame
                self._frame = None
            if frame is None:
                continue
            try:
                with self._lock:
                    roi = self._roi
                # pass ROI to detector for contour-level filtering (full frame used)
                self.detector.roi_rect = roi
                ann, poses = self.detector.process(frame)
                if roi is not None:
                    ih, iw = ann.shape[:2]
                    x1 = max(0, roi[0])
                    y1 = max(0, roi[1])
                    x2 = min(iw, roi[2])
                    y2 = min(ih, roi[3])
                    if x2 > x1 and y2 > y1:
                        ann = ann.copy()
                        # dim area outside ROI to guide the eye
                        ann[:y1, :] = (ann[:y1, :] * 0.35).astype(np.uint8)
                        ann[y2:, :] = (ann[y2:, :] * 0.35).astype(np.uint8)
                        ann[y1:y2, :x1] = (ann[y1:y2, :x1] * 0.35).astype(np.uint8)
                        ann[y1:y2, x2:] = (ann[y1:y2, x2:] * 0.35).astype(np.uint8)
                        cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 200, 255), 2)
                        cv2.putText(
                            ann,
                            "ROI",
                            (x1 + 4, y1 + 18),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 200, 255),
                            1,
                            cv2.LINE_AA,
                        )
                try:
                    ann = self._enhance(ann)
                except Exception:
                    pass  # display enhancement failure must not kill detection
                mask_bgr = None
                if self.show_mask:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    ih, iw = gray.shape
                    try:
                        enh = self.detector._preprocess(gray)
                        mask = self.detector._smart_mask(enh, ih, iw)
                        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                        mask_bgr = self._enhance(mask_bgr)
                    except Exception:
                        pass
                self.result_ready.emit(ann, mask_bgr, poses)
            except Exception as _det_exc:
                import traceback as _tb, sys as _sys

                _msg = _tb.format_exc()
                print(
                    "[DetectorThread] Exception:\n" + _msg, file=_sys.stderr, flush=True
                )
                self.det_error.emit(str(_det_exc))

    def _enhance(self, bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        return cv2.GaussianBlur(out, (3, 3), 0.8)

    def set_use_gpu(self, use_gpu: bool):
        """Switch GPU/CPU backend — safe to call at any time between frames."""
        self.detector.set_use_gpu(use_gpu)

    def stop(self):
        self._active = False
        self._event.set()
        self.wait(3000)


class CalibThread(QThread):
    """
    Runs HandEyeCalibrator.detect_board() in its own thread.
    Only active when the Calibration tab is visible (saves CPU otherwise).
    """

    result_ready = pyqtSignal(object, object, object, bool)  # ann, rvec, tvec, ok

    def __init__(self, cal: HandEyeCalibrator, parent=None):
        super().__init__(parent)
        self._cal = cal
        self.active = False  # enabled only when calibration tab is shown
        self._frame = None
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._active = True

    def submit(self, bgr: np.ndarray, _depth=None):
        if not self.active:
            return
        with self._lock:
            self._frame = bgr
        self._event.set()

    def run(self):
        while self._active:
            fired = self._event.wait(timeout=0.1)
            if not fired:
                continue
            self._event.clear()
            with self._lock:
                frame = self._frame
                self._frame = None
            if frame is None:
                continue
            try:
                ann, rvec, tvec, ok = self._cal.detect_board(frame)
                # ann is None when board not found — fall back to raw frame
                if ann is None:
                    ann = frame
            except Exception:
                ann, rvec, tvec, ok = frame, None, None, False
            self.result_ready.emit(ann, rvec, tvec, ok)
            # Throttle: checkerboard detection is expensive — cap at ~8 fps
            # so it never saturates the CPU and causes UI lag.
            self.msleep(120)

    def stop(self):
        self._active = False
        self._event.set()
        self.wait(3000)


class OfflineCalibThread(QThread):
    """
    Single-image OR multi-image pixel-scale calibration.

    Single image (recommended):
      Detects all inner corners → measures every adjacent-corner pixel distance
      → derives mm/pixel from known square_mm → reports RMS deviation in µm.
      Very accurate: sub-pixel corner detection gives ~1–5 µm repeatability.

    Multi-image (5+ images):
      Also runs cv2.calibrateCamera for full intrinsic (K, D) calibration.
    """

    progress = pyqtSignal(int, int)  # (done, total)
    image_done = pyqtSignal(int, bool, object)  # (idx, found, annotated_bgr|None)
    # result: (mm_per_pixel, rms_um, mean_px_dist, std_um, K|None, D|None)
    finished_ok = pyqtSignal(float, float, float, float, object, object)
    error_msg = pyqtSignal(str)
    auto_detect_done = pyqtSignal(object)  # (cols, rows) tuple or None

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_paths: list = []
        self.board_type: str = "Checkerboard"
        self.cols: int = 7
        self.rows: int = 7
        self.square_mm: float = 25.0
        self._mode: str = "calibrate"  # 'calibrate' | 'auto_detect'
        self._ad_gray = None
        self.harris_extra: dict = {}  # populated by Harris Grid mode
        self.thorough_mode: bool = False  # True → slower but higher accuracy
        self.high_distortion: bool = (
            False  # True → cv2.fisheye model (GoPro/wide-angle)
        )
        self.partial_detections: bool = False  # True → keep partial board detections

    # common inner-corner patterns to try during auto-detect
    # format: (cols, rows) = inner corners = squares - 1 per side
    _AUTO_SIZES = [
        (17, 12),
        (12, 17),  # 18×13 board (confirmed for NEW.png)
        (13, 10),
        (10, 13),  # 14×11 board
        (9, 6),
        (6, 9),
        (8, 5),
        (5, 8),
        (7, 6),
        (6, 7),
        (9, 7),
        (7, 9),
        (8, 6),
        (6, 8),
        (7, 7),
        (10, 7),
        (7, 10),
        (11, 8),
        (8, 11),
        (6, 5),
        (5, 6),
        (9, 5),
        (5, 9),
        (8, 7),
        (7, 8),
        (10, 6),
        (6, 10),
        (12, 9),
        (9, 12),
        (11, 7),
        (7, 11),
        (13, 9),
        (9, 13),
        (14, 10),
        (10, 14),
        (15, 10),
        (10, 15),
        (16, 11),
        (11, 16),
        (17, 11),
        (11, 17),
        (18, 12),
        (12, 18),
    ]

    _HAS_SB = hasattr(cv2, "findChessboardCornersSB")  # OpenCV 4.3+

    @staticmethod
    def _try_detect(gray, pat, clahe, thorough=False):
        """Try several preprocessing+scale combos. Returns (found, corners, scale, dw, dh).

        Priority order:
          1. findChessboardCornersSB  — saddle-point, most robust, handles edge-touching boards
          2. findChessboardCorners fast path  — half-res, 2 variants
          3. findChessboardCorners full path  — scales × variants × flags
          thorough=True adds more scales, more preprocessing, inverted variant, and sharpening.
        """
        ih, iw = gray.shape
        PAD = 80 if thorough else 60
        padded = cv2.copyMakeBorder(
            gray, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255
        )
        ihp, iwp = padded.shape

        BEST_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

        def _map_back(c, dw, dh):
            c[:, :, 0] = c[:, :, 0] * (iwp / dw) - PAD
            c[:, :, 1] = c[:, :, 1] * (ihp / dh) - PAD
            np.clip(c[:, :, 0], 0, iw - 1, out=c[:, :, 0])
            np.clip(c[:, :, 1], 0, ih - 1, out=c[:, :, 1])
            return c

        def _make_variants(gs):
            clahe_hi = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
            _, otsu = cv2.threshold(gs, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            base = [
                gs,
                otsu,
                clahe.apply(gs),
                cv2.equalizeHist(gs),
                cv2.bilateralFilter(gs, 5, 50, 50),
            ]
            if thorough:
                sharp_k = np.array(
                    [[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], np.float32
                )
                sharpened = np.clip(cv2.filter2D(gs, -1, sharp_k), 0, 255).astype(
                    np.uint8
                )
                gamma = np.power(gs / 255.0, 0.5) * 255
                gamma = gamma.astype(np.uint8)
                inverted = cv2.bitwise_not(gs)
                base += [sharpened, gamma, inverted, clahe_hi.apply(gs)]
            return base

        # ── Path 0: findChessboardCornersSB (saddle-point, OpenCV 4.3+) ──
        if OfflineCalibThread._HAS_SB:
            SB_EXHAUSTIVE = getattr(cv2, "CALIB_CB_EXHAUSTIVE", 16)
            SB_ACCURACY = getattr(cv2, "CALIB_CB_ACCURACY", 32)
            SB_NORMALIZE = cv2.CALIB_CB_NORMALIZE_IMAGE
            sb_flag_list = [
                SB_NORMALIZE | SB_EXHAUSTIVE | SB_ACCURACY,
                SB_NORMALIZE | SB_EXHAUSTIVE,
                SB_NORMALIZE,
                0,
            ]
            sb_scales = (1.0, 0.75, 0.5, 1.25, 1.5) if thorough else (1.0, 0.75, 0.5)
            for scale in sb_scales:
                dw = max(320, int(iwp * scale))
                dh = max(240, int(ihp * scale))
                gs = cv2.resize(padded, (dw, dh), interpolation=cv2.INTER_LINEAR)
                variants = _make_variants(gs) if thorough else (gs, clahe.apply(gs))
                for g in variants:
                    for sb_flags in sb_flag_list:
                        try:
                            found, corners = cv2.findChessboardCornersSB(
                                g, pat, sb_flags
                            )
                            if found:
                                return True, _map_back(corners, dw, dh), 1.0, iw, ih
                        except Exception:
                            pass

        # ── Path 1: findChessboardCorners fast path (half-res) ───────────
        dw2 = max(320, iwp // 2)
        dh2 = max(240, ihp // 2)
        g2 = cv2.resize(padded, (dw2, dh2), interpolation=cv2.INTER_AREA)
        for g in (g2, clahe.apply(g2)):
            found, corners = cv2.findChessboardCorners(g, pat, BEST_FLAGS)
            if found:
                return True, _map_back(corners, dw2, dh2), 1.0, iw, ih

        # ── Path 2: findChessboardCorners full path ───────────────────────
        flag_sets = [
            BEST_FLAGS,
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FILTER_QUADS,
            cv2.CALIB_CB_NORMALIZE_IMAGE,
            cv2.CALIB_CB_FILTER_QUADS,
            0,
        ]
        full_scales = (
            (1.0, 0.75, 0.50, 1.25, 1.5, 0.35) if thorough else (1.0, 0.75, 0.50, 1.25)
        )
        for scale in full_scales:
            dw = max(320, int(iwp * scale))
            dh = max(240, int(ihp * scale))
            gs = cv2.resize(padded, (dw, dh), interpolation=cv2.INTER_LINEAR)
            for g in _make_variants(gs):
                for flags in flag_sets:
                    found, corners = cv2.findChessboardCorners(g, pat, flags)
                    if found:
                        return True, _map_back(corners, dw, dh), 1.0, iw, ih
        return False, None, 1.0, iw, ih

    def auto_detect_size(self, gray):
        """Try to identify the checkerboard size.

        Phase 1 — Common sizes (fast).
        Phase 2 — Systematic scan cols 3..22 × rows 3..16  (covers any board).
        Uses large PAD so boards that fill the frame without white margin still work.
        """
        ih, iw = gray.shape
        # Extra-large padding: boards that fill the frame need more white border
        PAD = max(120, min(ih, iw) // 4)
        padded = cv2.copyMakeBorder(
            gray, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255
        )
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        HAS_SB = self._HAS_SB
        SB_EX = getattr(cv2, "CALIB_CB_EXHAUSTIVE", 16)
        SB_ACC = getattr(cv2, "CALIB_CB_ACCURACY", 32)
        SB_NRM = cv2.CALIB_CB_NORMALIZE_IMAGE
        CB_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

        # Quarter-res for speed; at least 320×240
        dw = max(320, padded.shape[1] // 4)
        dh = max(240, padded.shape[0] // 4)
        gs = cv2.resize(padded, (dw, dh), interpolation=cv2.INTER_AREA)
        gse = clahe.apply(gs)

        def _quick(pat):
            """Return True if pattern found at quarter-res."""
            if HAS_SB:
                for g in (gs, gse):
                    for fl in (SB_NRM | SB_EX | SB_ACC, SB_NRM | SB_EX, SB_EX, 0):
                        try:
                            found, _ = cv2.findChessboardCornersSB(g, pat, fl)
                            if found:
                                return True
                        except Exception:
                            pass
            for g in (gs, gse):
                found, _ = cv2.findChessboardCorners(g, pat, CB_FLAGS)
                if found:
                    return True
            return False

        # Phase 1 — predefined common sizes
        for cols, rows in self._AUTO_SIZES:
            if _quick((cols, rows)):
                return cols, rows

        # Phase 2 — systematic scan: every (cols, rows) from 3×3 to 22×16
        tried = set(self._AUTO_SIZES)
        # Prioritise larger boards (more distinctive, harder to false-positive)
        candidates = [
            (c, r)
            for c in range(22, 2, -1)
            for r in range(min(c, 16), 2, -1)
            if (c, r) not in tried
        ]
        for cols, rows in candidates:
            if _quick((cols, rows)):
                return cols, rows

        return None

    def start_auto_detect(self, gray: np.ndarray):
        """Non-blocking: run auto_detect_size in the background thread."""
        if self.isRunning():
            return
        self._ad_gray = gray.copy()
        self._mode = "auto_detect"
        self.start()

    @staticmethod
    def _corner_pixel_distances(corners, cols, rows):
        """
        Return all adjacent-corner distances (px) from a detected corner grid.
        Uses horizontal and vertical neighbours only (not diagonal).
        """
        pts = corners.reshape(rows, cols, 2)
        dists = []
        for r in range(rows):
            for c in range(cols - 1):
                dists.append(float(np.linalg.norm(pts[r, c + 1] - pts[r, c])))
        for r in range(rows - 1):
            for c in range(cols):
                dists.append(float(np.linalg.norm(pts[r + 1, c] - pts[r, c])))
        return np.array(dists, np.float64)

    # ── Harris / goodFeaturesToTrack calibration helpers ─────────────

    @staticmethod
    def _harris_detect_intersections(gray):
        """goodFeaturesToTrack + Harris to find grid intersections. Returns Nx2 or None."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        corners = cv2.goodFeaturesToTrack(
            enhanced,
            maxCorners=1000,
            qualityLevel=0.01,
            minDistance=8,
            useHarrisDetector=True,
            k=0.04,
        )
        if corners is None or len(corners) < 4:
            return None
        return corners.reshape(-1, 2)

    @staticmethod
    def _harris_grid_pitch(pts):
        """Median nearest-neighbour distance → grid pitch in pixels."""
        if len(pts) < 2:
            return 0.0
        diff = pts[:, None, :] - pts[None, :, :]
        dists = np.sqrt((diff**2).sum(axis=2))
        np.fill_diagonal(dists, np.inf)
        return float(np.median(dists.min(axis=1)))

    @staticmethod
    def _harris_filter_grid(pts, pitch_px, tol=0.35):
        """Keep only points that have ≥2 neighbours at grid-pitch distance."""
        if len(pts) < 3 or pitch_px <= 0:
            return pts
        r_min = pitch_px * (1 - tol)
        r_max = pitch_px * (1 + tol)
        diff = pts[:, None, :] - pts[None, :, :]
        dists = np.sqrt((diff**2).sum(axis=2))
        in_rng = (dists >= r_min) & (dists <= r_max)
        return pts[in_rng.sum(axis=1) >= 2]

    @staticmethod
    def _harris_detect_fiducial(gray, min_area=200):
        """Detect ⊥ fiducial marker. Returns (origin_xy, x_dir, y_dir) or (None, None, None)."""
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_score = None, 0
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            if hull_area == 0:
                continue
            sol = area / hull_area
            if 0.40 <= sol <= 0.75:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    score = area * (1.0 - abs(sol - 0.60))
                    if score > best_score:
                        best_score = score
                        best = (M["m10"] / M["m00"], M["m01"] / M["m00"], cnt)
        if best is None:
            return None, None, None
        cx, cy, cnt = best
        _, _, w, h = cv2.boundingRect(cnt)
        if w >= h:
            x_dir = np.array([1.0, 0.0])
            y_dir = np.array([0.0, 1.0])
        else:
            x_dir = np.array([0.0, 1.0])
            y_dir = np.array([1.0, 0.0])
        return np.array([cx, cy]), x_dir, y_dir

    @staticmethod
    def _process_one_image_harris(path, sq, cancel_event, crop_roi=None):
        """Harris Grid calibration on one image.
        Returns 9-tuple: (path, found, pts_Nx2, ann_bgr, px_dists, img_size,
                          origin|None, x_dir|None, y_dir|None)."""
        if cancel_event.is_set():
            return path, False, None, None, None, None, None, None, None
        bgr = imread_safe(path)
        if bgr is None:
            return path, False, None, None, None, None, None, None, None

        full_bgr = bgr.copy()
        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        ih, iw = gray_full.shape
        img_size = (iw, ih)
        ox, oy = 0, 0

        if crop_roi is not None:
            x1, y1, x2, y2 = crop_roi
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(iw, x2), min(ih, y2)
            if x2 > x1 + 20 and y2 > y1 + 20:
                gray = gray_full[y1:y2, x1:x2]
                ox, oy = x1, y1
                cv2.rectangle(full_bgr, (x1, y1), (x2, y2), (0, 200, 255), 2)
            else:
                gray = gray_full
        else:
            gray = gray_full

        ann = full_bgr.copy()
        pts = OfflineCalibThread._harris_detect_intersections(gray)
        if pts is None or len(pts) < 4:
            cv2.putText(
                ann,
                "Harris: no grid intersections found",
                (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 220),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                ann,
                "-> Ensure image has a checker/grid pattern",
                (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 80, 220),
                2,
                cv2.LINE_AA,
            )
            return path, False, None, ann, None, img_size, None, None, None

        pitch = OfflineCalibThread._harris_grid_pitch(pts)
        if pitch < 5:
            cv2.putText(
                ann,
                f"Harris: pitch too small ({pitch:.1f}px)",
                (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 220),
                2,
                cv2.LINE_AA,
            )
            return path, False, None, ann, None, img_size, None, None, None

        filtered = OfflineCalibThread._harris_filter_grid(pts, pitch)
        if len(filtered) < 4:
            cv2.putText(
                ann,
                f"Harris: {len(filtered)} grid pts — need 4+",
                (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 220),
                2,
                cv2.LINE_AA,
            )
            return path, False, None, ann, None, img_size, None, None, None

        # Sub-pixel refinement in full-image coordinates
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 60, 0.0001)
        pts_full = (filtered + np.array([ox, oy])).astype(np.float32)
        pts_sp = cv2.cornerSubPix(
            gray_full, pts_full.reshape(-1, 1, 2), (5, 5), (-1, -1), criteria
        )
        pts_sp = pts_sp.reshape(-1, 2)

        pitch_full = OfflineCalibThread._harris_grid_pitch(pts_sp)
        px_dists = np.full(len(pts_sp), pitch_full, dtype=np.float64)

        origin, x_dir, y_dir = OfflineCalibThread._harris_detect_fiducial(gray)
        if origin is not None:
            origin = origin + np.array([ox, oy])

        # Annotate result
        for p in pts_sp:
            cv2.circle(ann, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
        cv2.putText(
            ann,
            (
                f"Harris: {len(pts_sp)} pts  pitch={pitch_full:.1f}px  "
                f"scale={sq / pitch_full:.5f}mm/px"
                if pitch_full > 0
                else "pitch=0"
            ),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 200, 0),
            2,
            cv2.LINE_AA,
        )
        if origin is not None:
            cv2.circle(ann, (int(origin[0]), int(origin[1])), 10, (0, 0, 255), 3)
            cv2.putText(
                ann,
                "Origin",
                (int(origin[0]) + 12, int(origin[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        return path, True, pts_sp, ann, px_dists, img_size, origin, x_dir, y_dir

    @staticmethod
    def _process_one_image(
        path, pat, cols, rows, sq, cancel_event, crop_roi=None, thorough=False
    ):
        """Process a single image: load → (crop) → detect → subpix. Thread-safe.
        crop_roi: (x1,y1,x2,y2) in image pixels to restrict detection area, or None.
        thorough=True uses tighter subpixel criteria and a 2-pass refinement.
        Returns (path, found, corners, ann_bgr, px_dists, img_size, objp).
        """
        if cancel_event.is_set():
            return path, False, None, None, None, None, None

        bgr = imread_safe(path)
        if bgr is None:
            return path, False, None, None, None, None, None

        full_bgr = bgr.copy()
        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        ih, iw = gray_full.shape
        img_size = (iw, ih)

        # Apply crop ROI — detect only inside the drawn box
        ox, oy = 0, 0
        if crop_roi is not None:
            x1, y1, x2, y2 = crop_roi
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(iw, x2), min(ih, y2)
            if x2 > x1 + 20 and y2 > y1 + 20:
                gray = gray_full[y1:y2, x1:x2]
                ox, oy = x1, y1
                # Draw crop box on annotation
                cv2.rectangle(full_bgr, (x1, y1), (x2, y2), (0, 200, 255), 2)
            else:
                gray = gray_full
        else:
            gray = gray_full

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Thorough: tighter termination + wider initial search window for subpixel
        if thorough:
            crit_coarse = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                200,
                1e-5,
            )
            crit_fine = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 300, 1e-7)
            subpix_win = (15, 15)
        else:
            crit_coarse = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                100,
                1e-6,
            )
            crit_fine = crit_coarse
            subpix_win = (11, 11)

        found, corners, _, dw, dh = OfflineCalibThread._try_detect(
            gray, pat, clahe, thorough=thorough
        )
        ann = full_bgr.copy()

        if found:
            # Shift corners back to full-image coordinates if crop was applied
            corners[:, :, 0] += ox
            corners[:, :, 1] += oy
            # Pass 1: coarse subpixel on full-res gray
            corners = cv2.cornerSubPix(
                gray_full, corners, subpix_win, (-1, -1), crit_coarse
            )
            if thorough:
                # Pass 2: fine refinement with smaller window centered on pass-1 result
                corners = cv2.cornerSubPix(
                    gray_full, corners, (7, 7), (-1, -1), crit_fine
                )
            cv2.drawChessboardCorners(ann, pat, corners, True)
            objp = np.zeros((cols * rows, 3), np.float32)
            objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq
            px_dists = OfflineCalibThread._corner_pixel_distances(corners, cols, rows)
            return path, True, corners, ann, px_dists, img_size, objp
        else:
            MARGIN = 10
            edge_dark = (
                int(np.mean(gray[:MARGIN, :])) < 60
                or int(np.mean(gray[-MARGIN:, :])) < 60
                or int(np.mean(gray[:, :MARGIN])) < 60
                or int(np.mean(gray[:, -MARGIN:])) < 60
            )
            hint = (
                '→ Try: click "✂ Set Crop Region" and draw a box around the board'
                if crop_roi is None
                else "→ Adjust the crop region to include all board corners"
            )
            msg = (
                "Board cut off — use Crop Region to select board area"
                if edge_dark
                else f"Board ({pat[0]}x{pat[1]}) not found — check inner cols/rows"
            )
            cv2.putText(
                ann,
                msg,
                (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 220),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                ann,
                hint,
                (10, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 80, 220),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                ann,
                "Board must have white margin on all sides",
                (10, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 80, 220),
                2,
                cv2.LINE_AA,
            )
            return path, False, None, ann, None, img_size, None

    def _run_harris(self, cancel_event):
        """Harris Grid calibration: goodFeaturesToTrack + grid pitch → mm/pixel."""
        sq = self.square_mm
        n = len(self.image_paths)
        path_to_idx = {p: i for i, p in enumerate(self.image_paths)}
        crop_roi = getattr(self, "crop_roi", None)
        done_count = 0
        all_pitches = []
        origins, x_dirs, y_dirs = [], [], []

        workers = min(os.cpu_count() or 4, n, 8)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    self._process_one_image_harris, path, sq, cancel_event, crop_roi
                ): path
                for path in self.image_paths
            }
            for future in as_completed(futures):
                if self.isInterruptionRequested():
                    cancel_event.set()
                    return
                result = future.result()
                path = futures[future]
                i = path_to_idx[path]
                done_count += 1
                # result = (path, found, pts, ann, px_dists, img_size, origin, x_dir, y_dir)
                _, found, _pts, ann, px_dists, _sz, origin, x_dir, y_dir = result
                if found and px_dists is not None and len(px_dists) > 0:
                    all_pitches.append(float(np.mean(px_dists)))
                    if origin is not None:
                        origins.append(origin.tolist())
                        x_dirs.append(x_dir.tolist())
                        y_dirs.append(y_dir.tolist())
                self.image_done.emit(i, found, ann)
                self.progress.emit(done_count, n)

        if not all_pitches:
            self.error_msg.emit(
                "Harris Grid: no grid intersections found in any image.\n\n"
                "Ensure the image contains a grid/checker pattern.\n"
                "Try the Crop Region tool to focus on the board area."
            )
            return

        mean_pitch = float(np.mean(all_pitches))
        mm_per_px = sq / mean_pitch if mean_pitch > 0 else 0.0

        devs = np.array([(p - mean_pitch) * mm_per_px * 1000.0 for p in all_pitches])
        rms_um = float(np.sqrt(np.mean(devs**2))) if len(devs) > 1 else 0.0
        std_um = float(np.std(devs)) if len(devs) > 1 else 0.0

        self.harris_extra = {
            "pixels_per_mm": (1.0 / mm_per_px) if mm_per_px > 0 else 0.0,
            "square_size_mm": sq,
            "origin_abs_px": origins[0] if origins else None,
            "x_dir_image": x_dirs[0] if x_dirs else None,
            "y_dir_image": y_dirs[0] if y_dirs else None,
        }

        self.finished_ok.emit(mm_per_px, rms_um, mean_pitch, std_um, None, None)

    def run(self):
        try:
            self._run_body()
        except Exception as exc:
            import traceback

            tb = traceback.format_exc()
            if self._mode == "auto_detect":
                self._mode = "calibrate"
                self.auto_detect_done.emit(None)
            else:
                self.error_msg.emit(
                    f"Calibration crashed — please report this:\n\n"
                    f"{type(exc).__name__}: {exc}\n\n{tb}"
                )

    def _run_body(self):
        # ── auto-detect mode: find board size, emit result, return ────
        if self._mode == "auto_detect":
            result = self.auto_detect_size(self._ad_gray)
            self._mode = "calibrate"
            self.auto_detect_done.emit(result)
            return

        # ── Harris Grid mode ──────────────────────────────────────────
        if self.board_type == "Harris Grid":
            self.harris_extra = {}
            cancel_event = threading.Event()
            self._run_harris(cancel_event)
            return

        cols, rows, sq = self.cols, self.rows, self.square_mm
        pat = (cols, rows)
        n = len(self.image_paths)
        if n == 0:
            self.error_msg.emit("No images loaded.")
            return

        cancel_event = threading.Event()

        obj_pts, img_pts, all_px_dists = [], [], []
        img_size = None
        done_count = 0

        # ── Phase 1: detect corners in ALL images in parallel ─────────
        thorough = getattr(self, "thorough_mode", False)
        # In thorough mode run fewer workers so each image gets more CPU time
        workers = min(os.cpu_count() or 4, n, 4 if thorough else 8)
        path_to_idx = {p: i for i, p in enumerate(self.image_paths)}
        crop_roi = getattr(self, "crop_roi", None)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    self._process_one_image,
                    path,
                    pat,
                    cols,
                    rows,
                    sq,
                    cancel_event,
                    crop_roi,
                    thorough,
                ): path
                for path in self.image_paths
            }
            for future in as_completed(futures):
                if self.isInterruptionRequested():
                    cancel_event.set()
                    return
                try:
                    result = future.result()
                except Exception:
                    path = futures[future]
                    i = path_to_idx[path]
                    done_count += 1
                    self.image_done.emit(i, False, None)
                    self.progress.emit(done_count, n)
                    continue

                path = futures[future]
                i = path_to_idx[path]
                done_count += 1
                _, found, corners, ann, px_dists, sz, objp = result
                if sz:
                    img_size = sz
                if found and corners is not None:
                    obj_pts.append(objp)
                    img_pts.append(corners)
                    all_px_dists.append(px_dists)
                self.image_done.emit(i, found, ann)
                self.progress.emit(done_count, n)

        # ── Phase 2: compute mm/pixel from corner distances ───────────
        n_good = len(obj_pts)
        if n_good == 0:
            suggest = None
            try:
                bgr0 = imread_safe(self.image_paths[0])
                if bgr0 is not None:
                    g0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2GRAY)
                    suggest = self.auto_detect_size(g0)
            except Exception:
                pass

            if suggest and suggest != (cols, rows):
                self.error_msg.emit(
                    f"Board not detected with {cols}×{rows} inner corners.\n\n"
                    f"Auto-detect suggests {suggest[0]}×{suggest[1]} inner corners.\n\n"
                    f'→ Click "⚡ Auto-detect Size" to apply and retry.\n'
                    f'→ Or switch Type to "Harris Grid" for edge-touching boards.'
                )
            else:
                self.error_msg.emit(
                    f"Board ({cols}×{rows} inner corners) not detected in any image.\n\n"
                    f"Try:\n"
                    f'  • "⚡ Auto-detect Size" button to find the right pattern size\n'
                    f'  • Type → "Harris Grid" mode (works without white margin)\n'
                    f'  • "✂ Set Crop Region" to focus on the board area\n'
                    f"  • Ensure the board is sharp and well-lit"
                )
            return

        all_d = np.concatenate(all_px_dists)
        mean_px = float(np.mean(all_d))
        mm_per_px = sq / mean_px

        devs_um = (all_d - mean_px) * mm_per_px * 1000.0
        rms_um = float(np.sqrt(np.mean(devs_um**2)))
        std_um = float(np.std(devs_um))

        # ── Phase 3: full intrinsic calibration (only if 5+ images) ──
        K, D = None, None
        if n_good >= 5:
            _high_dist = getattr(self, "high_distortion", False)
            _thorough = getattr(self, "thorough_mode", False)
            _max_iter = 500 if _thorough else 200
            _eps = 1e-8 if _thorough else 1e-7
            _crit = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                _max_iter,
                _eps,
            )

            if _high_dist:
                # ── Fisheye model (GoPro / wide-angle / barrel distortion) ──
                # Equivalent to MATLAB detectCheckerboardPoints(..., HighDistortion=true)
                try:
                    K = np.zeros((3, 3), np.float64)
                    D = np.zeros((4, 1), np.float64)
                    # cv2.fisheye expects (N,1,pts,dim) shaped arrays
                    fish_obj = [o.reshape(1, -1, 3) for o in obj_pts]
                    fish_img = [i_.reshape(1, -1, 2) for i_ in img_pts]
                    fish_flags = (
                        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
                        | cv2.fisheye.CALIB_FIX_SKEW
                    )
                    ret, K, D, _, _ = cv2.fisheye.calibrate(
                        fish_obj,
                        fish_img,
                        img_size,
                        K,
                        D,
                        flags=fish_flags,
                        criteria=_crit,
                    )
                    # σ-clipping pass for fisheye
                    if _thorough:
                        per_errs = []
                        for o, i_ in zip(fish_obj, fish_img):
                            proj, _ = cv2.fisheye.projectPoints(
                                o, np.zeros((3, 1)), np.zeros((3, 1)), K, D
                            )
                            per_errs.append(
                                float(
                                    np.sqrt(
                                        np.mean(
                                            (i_.reshape(-1, 2) - proj.reshape(-1, 2))
                                            ** 2
                                        )
                                    )
                                )
                            )
                        arr = np.array(per_errs)
                        thr = arr.mean() + 2.0 * arr.std()
                        mask = [e <= thr for e in per_errs]
                        fo = [o for o, g in zip(fish_obj, mask) if g]
                        fi = [i for i, g in zip(fish_img, mask) if g]
                        if len(fo) >= 5:
                            ret, K, D, _, _ = cv2.fisheye.calibrate(
                                fo,
                                fi,
                                img_size,
                                K,
                                D,
                                flags=fish_flags
                                | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS,
                                criteria=_crit,
                            )
                    rms_um = ret * mm_per_px * 1000.0
                except Exception:
                    pass  # fisheye failed — still return mm/px result
            else:
                # ── Standard / rational model ─────────────────────────────
                try:
                    _flags = cv2.CALIB_RATIONAL_MODEL
                    _HAS_RO = hasattr(cv2, "calibrateCameraRO")

                    if _HAS_RO:
                        try:
                            ret, K, D, rvecs_cal, tvecs_cal, _ = cv2.calibrateCameraRO(
                                obj_pts,
                                img_pts,
                                img_size,
                                cols - 1,
                                None,
                                None,
                                flags=_flags,
                                criteria=_crit,
                            )
                        except Exception:
                            _HAS_RO = False
                    if not _HAS_RO:
                        ret, K, D, rvecs_cal, tvecs_cal = cv2.calibrateCamera(
                            obj_pts,
                            img_pts,
                            img_size,
                            None,
                            None,
                            flags=_flags,
                            criteria=_crit,
                        )

                    def _sigma_clip(o_list, i_list, K_, D_, rvecs_, tvecs_, sigma):
                        errs = []
                        for o, i_, rv, tv in zip(o_list, i_list, rvecs_, tvecs_):
                            proj, _ = cv2.projectPoints(o, rv, tv, K_, D_)
                            errs.append(float(np.sqrt(np.mean((i_ - proj) ** 2))))
                        arr = np.array(errs)
                        thr = arr.mean() + sigma * arr.std()
                        mask = [e <= thr for e in errs]
                        fo = [o for o, g in zip(o_list, mask) if g]
                        fi = [i for i, g in zip(i_list, mask) if g]
                        return (fo, fi) if len(fo) >= 5 else (o_list, i_list)

                    sigma1 = 2.0 if _thorough else 2.5
                    fobj, fimg = _sigma_clip(
                        obj_pts, img_pts, K, D, rvecs_cal, tvecs_cal, sigma1
                    )

                    if _HAS_RO:
                        try:
                            ret, K, D, rvecs2, tvecs2, _ = cv2.calibrateCameraRO(
                                fobj,
                                fimg,
                                img_size,
                                cols - 1,
                                K,
                                D,
                                flags=_flags | cv2.CALIB_USE_INTRINSIC_GUESS,
                                criteria=_crit,
                            )
                        except Exception:
                            ret, K, D, rvecs2, tvecs2 = cv2.calibrateCamera(
                                fobj,
                                fimg,
                                img_size,
                                K,
                                D,
                                flags=_flags | cv2.CALIB_USE_INTRINSIC_GUESS,
                                criteria=_crit,
                            )
                    else:
                        ret, K, D, rvecs2, tvecs2 = cv2.calibrateCamera(
                            fobj,
                            fimg,
                            img_size,
                            K,
                            D,
                            flags=_flags | cv2.CALIB_USE_INTRINSIC_GUESS,
                            criteria=_crit,
                        )

                    if _thorough:
                        fobj3, fimg3 = _sigma_clip(
                            fobj, fimg, K, D, rvecs2, tvecs2, 1.5
                        )
                        if _HAS_RO:
                            try:
                                ret, K, D, _, _, _ = cv2.calibrateCameraRO(
                                    fobj3,
                                    fimg3,
                                    img_size,
                                    cols - 1,
                                    K,
                                    D,
                                    flags=_flags | cv2.CALIB_USE_INTRINSIC_GUESS,
                                    criteria=_crit,
                                )
                            except Exception:
                                ret, K, D, _, _ = cv2.calibrateCamera(
                                    fobj3,
                                    fimg3,
                                    img_size,
                                    K,
                                    D,
                                    flags=_flags | cv2.CALIB_USE_INTRINSIC_GUESS,
                                    criteria=_crit,
                                )
                        else:
                            ret, K, D, _, _ = cv2.calibrateCamera(
                                fobj3,
                                fimg3,
                                img_size,
                                K,
                                D,
                                flags=_flags | cv2.CALIB_USE_INTRINSIC_GUESS,
                                criteria=_crit,
                            )

                    rms_um = ret * mm_per_px * 1000.0
                except Exception:
                    pass  # intrinsic calib failed — still return mm/px result

        self.finished_ok.emit(mm_per_px, rms_um, mean_px, std_um, K, D)


class _AutoDetectThread(QThread):
    """Background thread for non-blocking checkerboard size auto-detection."""

    done = pyqtSignal(object)  # (cols, rows) tuple or None

    _SIZES = [
        (17, 12),
        (12, 17),  # 18×13 board (confirmed for NEW.png)
        (7, 7),
        (8, 8),
        (9, 9),
        (6, 6),
        (9, 6),
        (8, 6),
        (7, 6),
        (10, 7),
        (11, 8),
        (12, 9),
        (13, 10),
        (6, 4),
        (7, 5),
        (5, 4),
        (4, 3),
        (9, 7),
        (8, 5),
        (10, 8),
        (6, 5),
        (5, 5),
        (14, 10),
        (10, 14),
        (15, 10),
        (10, 15),
        (16, 11),
        (11, 16),
    ]

    def __init__(self, gray: np.ndarray, parent=None):
        super().__init__(parent)
        self._gray = gray.copy()

    def run(self):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        # Add white border so boards without a white margin are detectable
        padded = cv2.copyMakeBorder(
            self._gray, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255
        )
        # Try half-resolution of the padded image — wrong sizes fail faster
        small = cv2.resize(padded, (padded.shape[1] // 2, padded.shape[0] // 2))
        for cols, rows in self._SIZES:
            pat = (cols, rows)
            found, _ = cv2.findChessboardCorners(small, pat, flags)
            if not found:
                _, otsu = cv2.threshold(
                    small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                found, _ = cv2.findChessboardCorners(otsu, pat, flags)
            if not found:
                enh = clahe.apply(small)
                found, _ = cv2.findChessboardCorners(enh, pat, flags)
            if found:
                self.done.emit((cols, rows))
                return
        self.done.emit(None)


# ─────────────────────────────────────────────────────────────────────────────
# UI helpers
# ─────────────────────────────────────────────────────────────────────────────


def _normalize_for_display(arr: np.ndarray) -> np.ndarray:
    """
    Convert ANY OpenCV frame to displayable BGR uint8.

    Handles:
      • 16-bit depth/IR (uint16)  → percentile stretch → 8-bit
      • 32/64-bit float            → min-max normalize  → 8-bit
      • 1-channel grayscale/IR     → plain gray→BGR     (no enhancement)
      • 3-channel BGR uint8        → pass-through
    """
    if arr is None:
        return None

    # ── dtype → uint8 ────────────────────────────────────────────────
    if arr.dtype == np.uint16:
        # Percentile stretch: ignore zero (invalid depth) pixels
        valid = arr[arr > 0]
        if valid.size > 0:
            lo = int(np.percentile(valid, 1))
            hi = int(np.percentile(valid, 99))
        else:
            lo, hi = 0, 65535
        hi = max(hi, lo + 1)
        arr = np.clip(arr, lo, hi)
        arr = ((arr.astype(np.float32) - lo) / (hi - lo) * 255).astype(np.uint8)
    elif arr.dtype in (np.float32, np.float64):
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)

    # ── channel count → 3-channel BGR ────────────────────────────────
    if arr.ndim == 2:  # grayscale / IR
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 1:  # (H,W,1)
        arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:  # BGRA
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)

    return arr


def bgr_to_pixmap(arr: np.ndarray, w: int, h: int) -> QPixmap:
    arr = _normalize_for_display(arr)
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    ih, iw = rgb.shape[:2]
    qimg = QImage(rgb.data, iw, ih, iw * 3, QImage.Format_RGB888)
    pix = QPixmap.fromImage(qimg)
    if w and h:
        pix = pix.scaled(w, h, Qt.KeepAspectRatio, Qt.FastTransformation)
    return pix


def imread_safe(path: str) -> np.ndarray:
    """cv2.imread fails on Windows paths with spaces/unicode — use imdecode instead."""
    try:
        arr = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return bgr  # None if decode failed
    except Exception:
        return None


def sep():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setStyleSheet("color:#45475a")
    return f


def led(color="gray") -> QLabel:
    lbl = QLabel("●")
    lbl.setFont(QFont("Arial", 14))
    c = {"green": "#1a7f37", "red": "#cf222e", "gray": "#8c959f"}.get(color, "#8c959f")
    lbl.setStyleSheet(f"color:{c}")
    return lbl


class ImageWidget(QLabel):
    _FRAME_INTERVAL = 0.033  # ~30 FPS cap for display
    _ZOOM_MIN = 1.0
    _ZOOM_MAX = 16.0
    roi_selected = pyqtSignal(int, int, int, int)  # x1, y1, x2, y2 in image pixels
    zoom_changed = pyqtSignal(float)  # new zoom factor

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background:#f0f2f4;border:1px solid #d0d7de")
        self.setMouseTracking(True)
        self._arr = None
        self._last_draw = 0.0
        self._zoom = 1.0  # 1.0 = fit-to-window; >1.0 = zoomed in
        self._pan_px = 0.0  # pan offset from image centre (image pixels)
        self._pan_py = 0.0
        self._pan_start = None  # QPoint when middle/right drag started
        self._roi_mode = False
        self._drag_start = None
        self._drag_curr = None
        self._perm_roi = None  # (x1,y1,x2,y2) committed ROI in image px
        self.setText("No Signal")

    # ── zoom public API ────────────────────────────────────────────────

    def zoom_in(self):
        self._apply_zoom(self._zoom * 1.5)

    def zoom_out(self):
        self._apply_zoom(self._zoom / 1.5)

    def zoom_fit(self):
        self._apply_zoom(1.0)

    def _apply_zoom(self, new_zoom):
        self._zoom = max(self._ZOOM_MIN, min(self._ZOOM_MAX, new_zoom))
        if self._zoom <= 1.0:
            self._pan_px = self._pan_py = 0.0
        self._render()
        self.zoom_changed.emit(self._zoom)

    # ── ROI public API ─────────────────────────────────────────────────

    def set_roi_mode(self, enabled: bool):
        self._roi_mode = enabled
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)
        if not enabled:
            self._drag_start = self._drag_curr = None
        self.update()

    def clear_roi(self):
        self._perm_roi = None
        self._drag_start = self._drag_curr = None
        self.update()

    # ── coordinate helpers ─────────────────────────────────────────────

    def _get_crop(self):
        """(x1,y1,x2,y2) image-pixel crop visible at current zoom/pan; None when fit."""
        if self._arr is None or self._zoom <= 1.0:
            return None
        ih, iw = self._arr.shape[:2]
        cw = iw / self._zoom
        ch = ih / self._zoom
        cx = max(cw * 0.5, min(iw - cw * 0.5, iw * 0.5 + self._pan_px))
        cy = max(ch * 0.5, min(ih - ch * 0.5, ih * 0.5 + self._pan_py))
        x1 = max(0, int(cx - cw * 0.5))
        y1 = max(0, int(cy - ch * 0.5))
        x2 = min(iw, x1 + int(cw))
        y2 = min(ih, y1 + int(ch))
        return x1, y1, x2, y2

    def _image_rect(self):
        """QRect of the displayed image (or crop) inside the widget."""
        if self._arr is None:
            return QRect(0, 0, self.width(), self.height())
        crop = self._get_crop()
        if crop:
            view_w = crop[2] - crop[0]
            view_h = crop[3] - crop[1]
        else:
            view_h, view_w = self._arr.shape[:2]
        ww, wh = self.width(), self.height()
        if ww == 0 or wh == 0:
            return QRect(0, 0, ww, wh)
        scale = min(ww / view_w, wh / view_h)
        dw = int(view_w * scale)
        dh = int(view_h * scale)
        return QRect((ww - dw) // 2, (wh - dh) // 2, dw, dh)

    def _widget_to_image(self, pt: QPoint):
        """Map widget QPoint → (ix, iy) image pixel (full image coords), clamped."""
        r = self._image_rect()
        if self._arr is None or r.width() == 0 or r.height() == 0:
            return None
        ih, iw = self._arr.shape[:2]
        crop = self._get_crop()
        if crop:
            x1, y1, x2, y2 = crop
            cw = x2 - x1
            ch = y2 - y1
            ix = x1 + (pt.x() - r.left()) * cw / r.width()
            iy = y1 + (pt.y() - r.top()) * ch / r.height()
        else:
            ix = (pt.x() - r.left()) * iw / r.width()
            iy = (pt.y() - r.top()) * ih / r.height()
        return (max(0, min(iw - 1, int(ix))), max(0, min(ih - 1, int(iy))))

    def _img_pt_to_widget(self, ix, iy, r):
        """Map image pixel → widget coords using the current image rect r."""
        if self._arr is None:
            return ix, iy
        crop = self._get_crop()
        if crop:
            x1, y1, x2, y2 = crop
            cw = x2 - x1
            ch = y2 - y1
            if cw == 0 or ch == 0:
                return ix, iy
            return (
                int(r.left() + (ix - x1) * r.width() / cw),
                int(r.top() + (iy - y1) * r.height() / ch),
            )
        ih, iw = self._arr.shape[:2]
        return (
            int(r.left() + ix * r.width() / iw),
            int(r.top() + iy * r.height() / ih),
        )

    # ── mouse events ───────────────────────────────────────────────────

    def mouseDoubleClickEvent(self, e):
        """Double-click resets zoom to fit-to-window."""
        if e.button() == Qt.LeftButton:
            self.zoom_fit()

    def wheelEvent(self, e):
        """Mouse wheel → zoom in/out centred on cursor position."""
        delta = e.angleDelta().y()
        factor = 1.25 if delta > 0 else (1 / 1.25)
        # zoom toward mouse position: adjust pan so the hovered image pixel stays fixed
        if self._arr is not None:
            pt = self._widget_to_image(e.pos())
            old_zoom = self._zoom
            new_zoom = max(self._ZOOM_MIN, min(self._ZOOM_MAX, old_zoom * factor))
            if old_zoom != new_zoom and pt is not None:
                ih, iw = self._arr.shape[:2]
                # pixel pt should stay under the cursor after zoom
                self._pan_px = (pt[0] - iw * 0.5) * (
                    1 - old_zoom / new_zoom
                ) + self._pan_px * (old_zoom / new_zoom)
                self._pan_py = (pt[1] - ih * 0.5) * (
                    1 - old_zoom / new_zoom
                ) + self._pan_py * (old_zoom / new_zoom)
            self._zoom = new_zoom
            if self._zoom <= 1.0:
                self._pan_px = self._pan_py = 0.0
        self._render()
        self.zoom_changed.emit(self._zoom)

    def mousePressEvent(self, e):
        # Middle-click or right-click starts pan (right-click only when zoomed)
        if e.button() == Qt.MiddleButton or (
            e.button() == Qt.RightButton and self._zoom > 1.0
        ):
            self._pan_start = e.pos()
            self.setCursor(Qt.ClosedHandCursor)
        elif self._roi_mode and e.button() == Qt.LeftButton:
            self._drag_start = e.pos()
            self._drag_curr = e.pos()
            self.update()
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._pan_start is not None:
            dx = e.pos().x() - self._pan_start.x()
            dy = e.pos().y() - self._pan_start.y()
            r = self._image_rect()
            crop = self._get_crop()
            if crop and r.width() > 0 and r.height() > 0:
                cw = crop[2] - crop[0]
                ch = crop[3] - crop[1]
                self._pan_px -= dx * cw / r.width()
                self._pan_py -= dy * ch / r.height()
                self._render()
            self._pan_start = e.pos()
        elif self._roi_mode and self._drag_start is not None:
            self._drag_curr = e.pos()
            self.update()
        else:
            super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._pan_start is not None and e.button() in (
            Qt.MiddleButton,
            Qt.RightButton,
        ):
            self._pan_start = None
            self.setCursor(Qt.CrossCursor if self._roi_mode else Qt.ArrowCursor)
        elif (
            self._roi_mode
            and self._drag_start is not None
            and e.button() == Qt.LeftButton
        ):
            self._drag_curr = e.pos()
            p1 = self._widget_to_image(self._drag_start)
            p2 = self._widget_to_image(self._drag_curr)
            if p1 and p2:
                x1 = min(p1[0], p2[0])
                y1 = min(p1[1], p2[1])
                x2 = max(p1[0], p2[0])
                y2 = max(p1[1], p2[1])
                if x2 - x1 > 10 and y2 - y1 > 10:
                    self._perm_roi = (x1, y1, x2, y2)
                    self.roi_selected.emit(x1, y1, x2, y2)
            self._drag_start = self._drag_curr = None
            self._roi_mode = False
            self.setCursor(Qt.ArrowCursor)
            self.update()
        else:
            super().mouseReleaseEvent(e)

    # ── painting ───────────────────────────────────────────────────────

    def paintEvent(self, e):
        super().paintEvent(e)
        r = self._image_rect()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)

        if self._perm_roi:
            x1, y1, x2, y2 = self._perm_roi
            wx1, wy1 = self._img_pt_to_widget(x1, y1, r)
            wx2, wy2 = self._img_pt_to_widget(x2, y2, r)
            painter.setPen(QPen(QColor(0, 200, 255), 2, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(wx1, wy1, wx2 - wx1, wy2 - wy1)

        if self._drag_start is not None and self._drag_curr is not None:
            rs = self._drag_start
            rc = self._drag_curr
            rx = min(rs.x(), rc.x())
            ry = min(rs.y(), rc.y())
            rw = abs(rc.x() - rs.x())
            rh = abs(rc.y() - rs.y())
            painter.setPen(QPen(QColor(255, 200, 0), 2, Qt.SolidLine))
            painter.setBrush(QBrush(QColor(255, 200, 0, 40)))
            painter.drawRect(rx, ry, rw, rh)

        # zoom level badge (bottom-right of image area)
        if self._zoom > 1.01:
            txt = f"{self._zoom:.1f}×"
            painter.setFont(QFont("Consolas", 9, QFont.Bold))
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(txt) + 8
            th = fm.height() + 4
            bx = r.right() - tw - 2
            by = r.bottom() - th - 2
            painter.setBrush(QBrush(QColor(30, 30, 30, 180)))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(bx, by, tw, th, 3, 3)
            painter.setPen(QColor(220, 220, 60))
            painter.drawText(bx + 4, by + th - 5, txt)

        painter.end()

    # ── frame display ──────────────────────────────────────────────────

    def _render(self):
        if self._arr is None:
            return
        crop = self._get_crop()
        if crop:
            x1, y1, x2, y2 = crop
            region = self._arr[y1:y2, x1:x2]
        else:
            region = self._arr
        self.setPixmap(bgr_to_pixmap(region, self.width(), self.height()))

    def update_frame(self, bgr: np.ndarray):
        self._arr = bgr
        import time

        now = time.monotonic()
        if now - self._last_draw < self._FRAME_INTERVAL:
            return
        self._last_draw = now
        self._render()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._arr is not None:
            self.setPixmap(bgr_to_pixmap(self._arr, self.width(), self.height()))


# ─────────────────────────────────────────────────────────────────────────────
# Live View Tab
# ─────────────────────────────────────────────────────────────────────────────


class LiveViewTab(QWidget):
    # Emitted whenever the user changes angle/flip in the Robot Direction group.
    # MainWindow forwards this to SettingsTab so both panels stay in sync.
    coord_frame_changed = pyqtSignal(float, bool, bool)  # angle_deg, flip_x, flip_y

    def __init__(self, cam: CameraThread, det_thread: DetectorThread, parent=None):
        super().__init__(parent)
        self._cam = cam
        self._det_thread = det_thread
        self._build()
        # push spinbox defaults into detector so they're in sync from the start
        self._det_thread.detector.min_area_px = self.spn_area.value()
        self._det_thread.detector.max_objects = self.spn_maxobj.value()

    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        _splitter = QSplitter(Qt.Horizontal)
        _splitter.setHandleWidth(5)
        _splitter.setChildrenCollapsible(False)
        _splitter.setStyleSheet(
            "QSplitter::handle{background:#d0d7de;border-radius:2px}"
        )

        # ── detection settings (left panel — scrollable) ──────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(160)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        vl = QVBoxLayout(inner)
        vl.setSpacing(4)
        scroll.setWidget(inner)

        def _spn(lo, hi, val, tip=""):
            s = QSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            if tip:
                s.setToolTip(tip)
            return s

        def _dspn(lo, hi, val, dec=2, step=0.1, tip=""):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            s.setDecimals(dec)
            s.setSingleStep(step)
            if tip:
                s.setToolTip(tip)
            return s

        def _grp(title):
            g = QGroupBox(title)
            g.setFlat(False)
            l = QVBoxLayout(g)
            l.setSpacing(3)
            l.setContentsMargins(6, 4, 6, 4)
            return g, l

        # ── Basic ─────────────────────────────────────────────────────
        g, gl = _grp("Basic")
        gl.addWidget(QLabel("Min area (px²):"))
        self.spn_area = _spn(100, 500_000, 500, "Reject blobs smaller than this")
        gl.addWidget(self.spn_area)
        gl.addWidget(QLabel("Max area (0 = no limit):"))
        self.spn_max_area = _spn(0, 5_000_000, 0, "0 = no upper area limit")
        gl.addWidget(self.spn_max_area)
        gl.addWidget(QLabel("Max objects (0 = all):"))
        self.spn_maxobj = _spn(0, 50, 1, "0 = return all valid objects")
        gl.addWidget(self.spn_maxobj)
        vl.addWidget(g)

        # ── Preprocessing ─────────────────────────────────────────────
        g, gl = _grp("Preprocessing")
        gl.addWidget(QLabel("CLAHE clip limit:"))
        self.spn_clahe = _dspn(
            0.5, 20.0, 4.0, 1, 0.5, "Higher = stronger local contrast (try 2–8)"
        )
        gl.addWidget(self.spn_clahe)
        gl.addWidget(QLabel("Blur kernel (odd px):"))
        self.spn_blur = _spn(1, 31, 7, "Gaussian blur size; larger = smoother")
        gl.addWidget(self.spn_blur)
        vl.addWidget(g)

        # ── Morphology ────────────────────────────────────────────────
        g, gl = _grp("Morphology")
        gl.addWidget(QLabel("Kernel size (odd px):"))
        self.spn_morph_k = _spn(3, 25, 9, "Structuring element size")
        gl.addWidget(self.spn_morph_k)
        gl.addWidget(QLabel("Close iterations:"))
        self.spn_close = _spn(0, 10, 2, "Fills small holes / bridges gaps")
        gl.addWidget(self.spn_close)
        gl.addWidget(QLabel("Open iterations:"))
        self.spn_open = _spn(0, 10, 1, "Removes small noise blobs")
        gl.addWidget(self.spn_open)
        vl.addWidget(g)

        # ── Display ───────────────────────────────────────────────────
        g, gl = _grp("Display")
        self.chk_mask = QCheckBox("Show binary mask")
        self.chk_invert = QCheckBox("Force invert threshold")
        self.chk_invert.setToolTip("Force BINARY_INV Otsu instead of auto-select")
        gl.addWidget(self.chk_mask)
        gl.addWidget(self.chk_invert)
        vl.addWidget(g)

        # ── Profile ───────────────────────────────────────────────────
        g, gl = _grp("Profile")
        self.btn_save_profile = QPushButton("💾  Save Profile")
        self.btn_load_profile = QPushButton("📂  Load Profile")
        self.btn_save_profile.setObjectName("b")
        gl.addWidget(self.btn_save_profile)
        gl.addWidget(self.btn_load_profile)
        vl.addWidget(g)

        # ── ROI ───────────────────────────────────────────────────────────
        g, gl = _grp("ROI  (Detection Region)")
        self.btn_draw_roi = QPushButton("✏  Draw ROI")
        self.btn_draw_roi.setObjectName("b")
        self.btn_draw_roi.setToolTip(
            "Click, then drag on the live image to define the\n"
            "detection region. Objects outside are ignored."
        )
        self.btn_clear_roi = QPushButton("✖  Clear ROI")
        self.btn_clear_roi.setToolTip("Remove ROI — detect in full frame")
        self.lbl_roi = QLabel("Full frame  (no ROI)")
        self.lbl_roi.setStyleSheet("color:#656d76;font-size:11px")
        self.lbl_roi.setWordWrap(True)
        gl.addWidget(self.btn_draw_roi)
        gl.addWidget(self.btn_clear_roi)
        gl.addWidget(self.lbl_roi)
        vl.addWidget(g)

        # ── Robot Direction (coordinate frame rotation) ───────────────
        g, gl = _grp("Robot Direction  (X/Y axes)")

        # QDial — visual compass knob (0–360 maps to -180°…+180°)
        from PyQt5.QtWidgets import QDial

        self.dial_angle = QDial()
        self.dial_angle.setRange(0, 3600)  # ×10 for 0.1° resolution
        self.dial_angle.setWrapping(True)
        self.dial_angle.setNotchesVisible(True)
        self.dial_angle.setFixedSize(90, 90)
        self.dial_angle.setToolTip("Rotate coordinate axes to match robot direction")
        self.dial_angle.setValue(0)

        # numeric spinbox alongside the dial
        self.spn_frame_angle = QDoubleSpinBox()
        self.spn_frame_angle.setRange(-180.0, 180.0)
        self.spn_frame_angle.setDecimals(1)
        self.spn_frame_angle.setSuffix("°")
        self.spn_frame_angle.setSingleStep(1.0)
        self.spn_frame_angle.setValue(self._det_thread.detector.frame_angle_deg)
        self.spn_frame_angle.setToolTip(
            "Angle from camera X to robot X  (CCW positive)"
        )

        _dial_row = QHBoxLayout()
        _dial_row.addStretch()
        _dial_row.addWidget(self.dial_angle)
        _dial_row.addStretch()
        gl.addLayout(_dial_row)
        _ang_row = QHBoxLayout()
        _ang_row.addWidget(QLabel("Angle:"))
        _ang_row.addWidget(self.spn_frame_angle)
        gl.addLayout(_ang_row)

        # quick-set preset buttons  0° / 90° / 180° / -90°
        _qrow = QHBoxLayout()
        _qrow.setSpacing(3)
        for _lbl, _val in [("0°", 0), ("90°", 90), ("180°", 180), ("-90°", -90)]:
            _qb = QPushButton(_lbl)
            _qb.setFixedHeight(24)
            _qb.setToolTip(f"Set rotation to {_lbl}")
            _qb.clicked.connect(
                lambda _checked, v=_val: self._set_frame_angle(float(v))
            )
            _qrow.addWidget(_qb)
        gl.addLayout(_qrow)

        # flip checkboxes
        self.chk_live_flipx = QCheckBox("Flip X")
        self.chk_live_flipy = QCheckBox("Flip Y")
        self.chk_live_flipx.setChecked(self._det_thread.detector.flip_x)
        self.chk_live_flipy.setChecked(self._det_thread.detector.flip_y)
        self.chk_live_flipx.setToolTip("Invert robot X direction")
        self.chk_live_flipy.setToolTip("Invert robot Y direction")
        _flip_row = QHBoxLayout()
        _flip_row.addWidget(self.chk_live_flipx)
        _flip_row.addWidget(self.chk_live_flipy)
        _flip_row.addStretch()
        gl.addLayout(_flip_row)
        vl.addWidget(g)

        # ── Zoom controls ─────────────────────────────────────────────
        g, gl = _grp("Zoom")
        _zrow = QHBoxLayout()
        self.btn_zoom_in = QPushButton("🔍+")
        self.btn_zoom_out = QPushButton("🔍-")
        self.btn_zoom_fit = QPushButton("⛶ Fit")
        for _b in (self.btn_zoom_in, self.btn_zoom_out, self.btn_zoom_fit):
            _b.setObjectName("b")
            _b.setFixedHeight(26)
            _zrow.addWidget(_b)
        gl.addLayout(_zrow)
        self.lbl_zoom = QLabel("Fit (1.0×)")
        self.lbl_zoom.setStyleSheet("color:#656d76;font-size:11px")
        self.lbl_zoom.setAlignment(Qt.AlignCenter)
        gl.addWidget(self.lbl_zoom)
        gl.addWidget(
            QLabel(
                "Mouse wheel: zoom  |  Right-drag: pan",
            )
        )
        vl.addWidget(g)

        # ── Snapshot + Camera status ───────────────────────────────────
        self.btn_snap = QPushButton("📷  Snapshot")
        self.btn_snap.setObjectName("b")
        self.btn_snap_raw = QPushButton("💾  Raw BMP")
        self.btn_snap_raw.setToolTip(
            "Save unprocessed camera frame as BMP\n(no bounding boxes or overlays)"
        )
        _snap_row = QHBoxLayout()
        _snap_row.addWidget(self.btn_snap)
        _snap_row.addWidget(self.btn_snap_raw)
        vl.addLayout(_snap_row)
        self._raw_frame = None
        vl.addWidget(sep())
        vl.addWidget(QLabel("Camera:"))
        self.lbl_fps = QLabel("FPS: --")
        self.lbl_fps.setObjectName("v")
        self.lbl_status = QLabel("● Disconnected")
        self.lbl_status.setObjectName("ng")
        vl.addWidget(self.lbl_fps)
        vl.addWidget(self.lbl_status)
        vl.addStretch()
        _splitter.addWidget(scroll)

        # ── image display ─────────────────────────────────────────────
        self.img_main = ImageWidget()
        _splitter.addWidget(self.img_main)

        # ── pose panel (right) ────────────────────────────────────────
        info = QGroupBox("Object Pose")
        info.setMinimumWidth(200)
        il = QVBoxLayout(info)

        self.lbl_detect = QLabel("NOT DETECTED")
        self.lbl_detect.setObjectName("ng")
        self.lbl_detect.setAlignment(Qt.AlignCenter)
        self.lbl_detect.setFont(QFont("Arial", 11, QFont.Bold))
        il.addWidget(self.lbl_detect)

        self.lbl_count = QLabel("Objects: 0")
        self.lbl_count.setObjectName("v")
        self.lbl_count.setAlignment(Qt.AlignCenter)
        il.addWidget(self.lbl_count)
        il.addWidget(sep())

        # all-objects table
        il.addWidget(QLabel("All detected objects:"))
        self.tbl_objs = QTableWidget(0, 9)
        self.tbl_objs.setHorizontalHeaderLabels(
            [
                "#",
                "X(mm)",
                "Y(mm)",
                "Z(mm)",
                "Roll°",
                "Pitch°",
                "Yaw°",
                "W(mm)",
                "H(mm)",
            ]
        )
        _hh = self.tbl_objs.horizontalHeader()
        _hh.setSectionResizeMode(0, QHeaderView.Fixed)
        self.tbl_objs.setColumnWidth(0, 26)
        _hh.setSectionResizeMode(1, QHeaderView.Stretch)
        _hh.setSectionResizeMode(2, QHeaderView.Stretch)
        _hh.setSectionResizeMode(3, QHeaderView.Stretch)
        _hh.setSectionResizeMode(4, QHeaderView.Stretch)
        _hh.setSectionResizeMode(5, QHeaderView.Stretch)
        _hh.setSectionResizeMode(6, QHeaderView.Stretch)
        _hh.setSectionResizeMode(7, QHeaderView.Stretch)
        _hh.setSectionResizeMode(8, QHeaderView.Stretch)
        self.tbl_objs.verticalHeader().setVisible(False)
        self.tbl_objs.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_objs.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_objs.setMinimumHeight(130)
        il.addWidget(self.tbl_objs)
        il.addWidget(sep())

        # primary object detail
        il.addWidget(QLabel("Primary object (#0 — largest):"))
        grid = QGridLayout()
        self._plbls = {}
        for i, (ax, unit, color) in enumerate(
            [
                ("X", "mm", "#1a7f37"),
                ("Y", "mm", "#1a7f37"),
                ("Z", "mm", "#0969da"),
                ("Roll", "deg", "#9a6700"),
                ("Pitch", "deg", "#9a6700"),
                ("Yaw", "deg", "#9a6700"),
                ("W", "mm", "#0969da"),
                ("H", "mm", "#0969da"),
            ]
        ):
            grid.addWidget(QLabel(f"{ax} ({unit}):"), i, 0)
            val = QLabel("---")
            val.setFont(QFont("Consolas", 10, QFont.Bold))
            val.setStyleSheet(f"color:{color}")
            val.setAlignment(Qt.AlignRight)
            grid.addWidget(val, i, 1)
            self._plbls[ax] = val
        il.addLayout(grid)
        il.addWidget(sep())

        il.addWidget(QLabel("Resolution:"))
        self.lbl_res = QLabel("---")
        il.addWidget(self.lbl_res)

        il.addWidget(QLabel("mm/px calibration:"))
        self.lbl_mmpx = QLabel(f"{self._det_thread.detector.mm_per_pixel:.6f}")
        self.lbl_mmpx.setObjectName("v")
        il.addWidget(self.lbl_mmpx)
        self.btn_edit_mmpx = QPushButton("Change in Settings tab")
        self.btn_edit_mmpx.setObjectName("b")
        il.addWidget(self.btn_edit_mmpx)
        il.addStretch()
        _splitter.addWidget(info)
        _splitter.setSizes([220, 800, 240])
        _splitter.setStretchFactor(1, 1)
        root.addWidget(_splitter)

        # ── signals ───────────────────────────────────────────────────
        det = self._det_thread.detector
        self.spn_area.valueChanged.connect(lambda v: setattr(det, "min_area_px", v))
        self.spn_max_area.valueChanged.connect(lambda v: setattr(det, "max_area_px", v))
        self.spn_maxobj.valueChanged.connect(lambda v: setattr(det, "max_objects", v))
        self.spn_clahe.valueChanged.connect(lambda v: setattr(det, "clahe_clip", v))
        self.spn_blur.valueChanged.connect(lambda v: setattr(det, "blur_k", v))
        self.spn_morph_k.valueChanged.connect(lambda v: setattr(det, "morph_k", v))
        self.spn_close.valueChanged.connect(lambda v: setattr(det, "morph_close", v))
        self.spn_open.valueChanged.connect(lambda v: setattr(det, "morph_open", v))
        self.chk_mask.stateChanged.connect(
            lambda s: setattr(self._det_thread, "show_mask", s == Qt.Checked)
        )
        self.chk_invert.stateChanged.connect(
            lambda s: setattr(det, "invert_thresh", s == Qt.Checked)
        )
        self.btn_snap.clicked.connect(self._snap)
        self.btn_snap_raw.clicked.connect(self._snap_raw)
        self.btn_save_profile.clicked.connect(self._save_profile)
        self.btn_load_profile.clicked.connect(self._load_profile)
        self.btn_draw_roi.clicked.connect(self._start_roi_draw)
        self.btn_clear_roi.clicked.connect(self._clear_roi)
        self.img_main.roi_selected.connect(self._on_roi_selected)
        self.btn_zoom_in.clicked.connect(self.img_main.zoom_in)
        self.btn_zoom_out.clicked.connect(self.img_main.zoom_out)
        self.btn_zoom_fit.clicked.connect(self.img_main.zoom_fit)
        self.img_main.zoom_changed.connect(self._on_zoom_changed)
        # Robot Direction — dial ↔ spinbox sync + live detector update
        self.dial_angle.valueChanged.connect(self._dial_moved)
        self.spn_frame_angle.valueChanged.connect(self._spn_angle_moved)
        self.chk_live_flipx.stateChanged.connect(lambda _: self._apply_coord_frame())
        self.chk_live_flipy.stateChanged.connect(lambda _: self._apply_coord_frame())

    # ── ROI handlers ─────────────────────────────────────────────────

    def _start_roi_draw(self):
        self.btn_draw_roi.setText("✏  Drawing…")
        self.img_main.set_roi_mode(True)

    def _clear_roi(self):
        self.img_main.clear_roi()
        self._det_thread.clear_roi()
        self.lbl_roi.setText("Full frame  (no ROI)")
        self.btn_draw_roi.setText("✏  Draw ROI")

    def _on_roi_selected(self, x1: int, y1: int, x2: int, y2: int):
        self._det_thread.set_roi(x1, y1, x2, y2)
        self.lbl_roi.setText(f"({x1},{y1}) → ({x2},{y2})\n{x2-x1} × {y2-y1} px")
        self.btn_draw_roi.setText("✏  Draw ROI")

    def _on_zoom_changed(self, zoom: float):
        if zoom <= 1.01:
            self.lbl_zoom.setText("Fit (1.0×)")
        else:
            self.lbl_zoom.setText(f"{zoom:.1f}×  (Fit = reset)")

    # ── Robot Direction handlers ──────────────────────────────────────

    def _dial_moved(self, raw: int):
        """QDial (0–3600) → degrees (-180…+180) → update spinbox without loop."""
        deg = (raw / 10.0) - 180.0  # map 0..3600 → -180..+180
        self.spn_frame_angle.blockSignals(True)
        self.spn_frame_angle.setValue(deg)
        self.spn_frame_angle.blockSignals(False)
        self._apply_coord_frame()

    def _spn_angle_moved(self, deg: float):
        """Spinbox (-180…+180) → update dial without loop."""
        raw = int((deg + 180.0) * 10.0)
        self.dial_angle.blockSignals(True)
        self.dial_angle.setValue(raw)
        self.dial_angle.blockSignals(False)
        self._apply_coord_frame()

    def _set_frame_angle(self, deg: float):
        """Quick-preset button: set angle without firing _apply twice."""
        self.spn_frame_angle.setValue(deg)  # triggers _spn_angle_moved → _apply

    def _apply_coord_frame(self):
        """Push current dial/flip state to detector and notify Settings tab."""
        det = self._det_thread.detector
        ang = self.spn_frame_angle.value()
        fx = self.chk_live_flipx.isChecked()
        fy = self.chk_live_flipy.isChecked()
        det.frame_angle_deg = ang
        det.flip_x = fx
        det.flip_y = fy
        self.coord_frame_changed.emit(ang, fx, fy)

    def sync_coord_frame_from_settings(self, angle: float, flip_x: bool, flip_y: bool):
        """Called by MainWindow when Settings tab applies a new coord frame."""
        self.spn_frame_angle.blockSignals(True)
        self.dial_angle.blockSignals(True)
        self.chk_live_flipx.blockSignals(True)
        self.chk_live_flipy.blockSignals(True)
        self.spn_frame_angle.setValue(angle)
        self.dial_angle.setValue(int((angle + 180.0) * 10.0))
        self.chk_live_flipx.setChecked(flip_x)
        self.chk_live_flipy.setChecked(flip_y)
        self.spn_frame_angle.blockSignals(False)
        self.dial_angle.blockSignals(False)
        self.chk_live_flipx.blockSignals(False)
        self.chk_live_flipy.blockSignals(False)

    # ── slots called from DetectorThread (already on main thread via queued signal) ──

    def on_result(self, annotated, mask_bgr, poses):
        """Receives pre-computed result from DetectorThread — UI updates only.
        poses is List[ObjectPose] (may be empty).
        """
        if mask_bgr is not None:
            self.img_main.update_frame(mask_bgr)
        else:
            self.img_main.update_frame(annotated)
            ih, iw = annotated.shape[:2]
            self.lbl_res.setText(f"{iw} × {ih}")
        self._update_pose_panel(poses if isinstance(poses, list) else [poses])

    def _update_pose_panel(self, poses: list):
        n = len(poses)
        # status line
        if n > 0:
            self.lbl_detect.setText("DETECTED  ✓")
            self.lbl_detect.setObjectName("ok")
        else:
            self.lbl_detect.setText("NOT DETECTED")
            self.lbl_detect.setObjectName("ng")
        self.lbl_detect.style().unpolish(self.lbl_detect)
        self.lbl_detect.style().polish(self.lbl_detect)
        self.lbl_count.setText(f"Objects: {n}")

        # rebuild multi-object table (9 columns)
        self.tbl_objs.setRowCount(n)
        for row, p in enumerate(poses):
            z_s = f"{p.z_mm:.1f}" if p.z_mm else "--"
            ro_s = f"{p.roll_deg:+.1f}" if p.z_mm else "--"
            pi_s = f"{p.pitch_deg:+.1f}" if p.z_mm else "--"
            vals = [
                f"{p.obj_id}",
                f"{p.x_mm:+.2f}",
                f"{p.y_mm:+.2f}",
                z_s,
                ro_s,
                pi_s,
                f"{p.yaw_deg:.1f}",
                f"{p.width_mm:.2f}",
                f"{p.height_mm:.2f}",
            ]
            for col, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.tbl_objs.setItem(row, col, item)

        # primary object = index 0 (largest)
        if n > 0:
            p = poses[0]
            self._plbls["X"].setText(f"{p.x_mm:+.3f}")
            self._plbls["Y"].setText(f"{p.y_mm:+.3f}")
            self._plbls["Z"].setText(f"{p.z_mm:.1f}" if p.z_mm else "--")
            self._plbls["Roll"].setText(f"{p.roll_deg:+.2f}" if p.z_mm else "--")
            self._plbls["Pitch"].setText(f"{p.pitch_deg:+.2f}" if p.z_mm else "--")
            self._plbls["Yaw"].setText(f"{p.yaw_deg:.3f}")
            self._plbls["W"].setText(f"{p.width_mm:.3f}")
            self._plbls["H"].setText(f"{p.height_mm:.3f}")
        else:
            for v in self._plbls.values():
                v.setText("---")

    def on_fps(self, fps: float):
        self.lbl_fps.setText(f"FPS: {fps:.1f}")

    def on_status(self, s: str):
        ok = "Connected" in s and "Error" not in s
        self.lbl_status.setText(f"● {s}")
        self.lbl_status.setObjectName("ok" if ok else "ng")
        self.lbl_status.style().unpolish(self.lbl_status)
        self.lbl_status.style().polish(self.lbl_status)

    def on_det_error(self, msg: str):
        """Show a detector runtime error in the camera status label."""
        short = msg[:80] + ("…" if len(msg) > 80 else "")
        self.lbl_status.setText(f"● Det error: {short}")
        self.lbl_status.setObjectName("ng")
        self.lbl_status.style().unpolish(self.lbl_status)
        self.lbl_status.style().polish(self.lbl_status)

    def on_raw_frame(self, bgr: np.ndarray, _=None):
        """Store the latest raw camera frame (called from CameraThread.frame_ready)."""
        self._raw_frame = bgr

    def _snap(self):
        if self.img_main._arr is None:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"snap_{ts}.png"
        cv2.imwrite(path, self.img_main._arr)
        QMessageBox.information(self, "Snapshot", f"Saved: {path}")

    def _snap_raw(self):
        if self._raw_frame is None:
            QMessageBox.warning(
                self, "Raw BMP", "No camera frame yet — start the camera first."
            )
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Raw Camera Frame", f"raw_{ts}.bmp", "BMP Image (*.bmp)"
        )
        if not path:
            return
        cv2.imwrite(path, self._raw_frame)
        QMessageBox.information(self, "Raw BMP", f"Saved: {path}")

    def _save_profile(self):
        det = self._det_thread.detector
        profile = {
            "min_area_px": det.min_area_px,
            "max_area_px": det.max_area_px,
            "max_objects": det.max_objects,
            "clahe_clip": det.clahe_clip,
            "blur_k": det.blur_k,
            "morph_k": det.morph_k,
            "morph_close": det.morph_close,
            "morph_open": det.morph_open,
            "invert_thresh": det.invert_thresh,
        }
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Detection Profile", "detection_profile.json", "JSON (*.json)"
        )
        if not path:
            return
        try:
            with open(path, "w") as f:
                json.dump(profile, f, indent=2)
            QMessageBox.information(self, "Profile Saved", f"Saved: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def _load_profile(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Detection Profile", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            with open(path) as f:
                p = json.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
            return
        if "min_area_px" in p:
            self.spn_area.setValue(int(p["min_area_px"]))
        if "max_area_px" in p:
            self.spn_max_area.setValue(int(p["max_area_px"]))
        if "max_objects" in p:
            self.spn_maxobj.setValue(int(p["max_objects"]))
        if "clahe_clip" in p:
            self.spn_clahe.setValue(float(p["clahe_clip"]))
        if "blur_k" in p:
            self.spn_blur.setValue(int(p["blur_k"]))
        if "morph_k" in p:
            self.spn_morph_k.setValue(int(p["morph_k"]))
        if "morph_close" in p:
            self.spn_close.setValue(int(p["morph_close"]))
        if "morph_open" in p:
            self.spn_open.setValue(int(p["morph_open"]))
        if "invert_thresh" in p:
            self.chk_invert.setChecked(bool(p["invert_thresh"]))
        QMessageBox.information(self, "Profile Loaded", f"Loaded: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Hand-Eye Calibration Tab
# ─────────────────────────────────────────────────────────────────────────────


class CalibrationTab(QWidget):
    """Hand-Eye Calibration — 3-step wizard interface."""

    def __init__(
        self,
        cal: HandEyeCalibrator,
        calib_thread: CalibThread,
        robot: RobotInterface,
        cam: CameraThread,
        parent=None,
    ):
        super().__init__(parent)
        self._cal = cal
        self._calib_thread = calib_thread
        self._rob = robot
        self._cam = cam
        self._rvec = None
        self._tvec = None
        self._build()

    # ── wizard chrome ─────────────────────────────────────────────────

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._make_step_bar())

        self._stack = QStackedWidget()
        root.addWidget(self._stack, 1)
        self._stack.addWidget(self._page_setup())
        self._stack.addWidget(self._page_samples())
        self._stack.addWidget(self._page_calibrate())

        self._goto(0)

    def _make_step_bar(self):
        bar = QWidget()
        bar.setFixedHeight(46)
        bar.setStyleSheet("background:#f6f8fa;border-bottom:2px solid #d0d7de")
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 0, 12, 0)
        h.setSpacing(0)
        self._step_labels = []
        titles = [
            "  Step 1: Board Setup  ",
            "  Step 2: Collect Samples  ",
            "  Step 3: Calibrate & Save  ",
        ]
        for i, t in enumerate(titles):
            lbl = QLabel(t)
            lbl.setAlignment(Qt.AlignCenter)
            self._step_labels.append(lbl)
            h.addWidget(lbl)
            if i < len(titles) - 1:
                arr = QLabel("  ›  ")
                arr.setStyleSheet("color:#8c959f;font-size:16px")
                h.addWidget(arr)
        h.addStretch()
        return bar

    def _update_step_bar(self, current):
        for i, lbl in enumerate(self._step_labels):
            if i == current:
                lbl.setStyleSheet(
                    "color:#0969da;font-weight:700;font-size:12px;"
                    "border-bottom:3px solid #0969da;padding-bottom:2px"
                )
            elif i < current:
                lbl.setStyleSheet("color:#1a7f37;font-weight:600;font-size:12px")
            else:
                lbl.setStyleSheet("color:#8c959f;font-size:12px")

    def _goto(self, idx):
        self._stack.setCurrentIndex(idx)
        self._update_step_bar(idx)

    @staticmethod
    def _nav_bar(back_text=None, next_text=None):
        """Return (widget, back_btn_or_None, next_btn_or_None)."""
        w = QWidget()
        w.setStyleSheet("background:#f6f8fa;border-top:1px solid #d0d7de")
        h = QHBoxLayout(w)
        h.setContentsMargins(12, 6, 12, 6)
        back_btn = next_btn = None
        if back_text:
            back_btn = QPushButton(f"← {back_text}")
            back_btn.setFixedWidth(180)
            h.addWidget(back_btn)
        h.addStretch()
        if next_text:
            next_btn = QPushButton(f"{next_text} →")
            next_btn.setObjectName("g")
            next_btn.setFixedWidth(200)
            h.addWidget(next_btn)
        return w, back_btn, next_btn

    # ── Page 1: Board Setup ───────────────────────────────────────────

    def _page_setup(self):
        page = QWidget()
        vl = QVBoxLayout(page)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)

        # instructions banner
        banner = QLabel(
            "  Configure your calibration board type and dimensions, "
            "then start the camera to verify detection."
        )
        banner.setStyleSheet(
            "background:#ddf4ff;color:#0550ae;padding:6px 12px;"
            "font-size:12px;border-bottom:1px solid #b6e3ff"
        )
        vl.addWidget(banner)

        content = QWidget()
        hl = QHBoxLayout(content)
        hl.setContentsMargins(12, 12, 12, 8)
        hl.setSpacing(12)

        # ── left: live preview ────────────────────────────────────────
        lv = QVBoxLayout()

        cam_bar = QHBoxLayout()
        self._cam_led = led("gray")
        cam_bar.addWidget(self._cam_led)
        self._lbl_cam_status = QLabel("Camera: Not started")
        self._lbl_cam_status.setObjectName("ng")
        cam_bar.addWidget(self._lbl_cam_status)
        cam_bar.addStretch()
        self._btn_cam_start = QPushButton("▶ Start Camera")
        self._btn_cam_start.setObjectName("g")
        self._btn_cam_stop = QPushButton("■ Stop")
        self._btn_cam_stop.setObjectName("r")
        self._btn_cam_stop.setEnabled(False)
        cam_bar.addWidget(self._btn_cam_start)
        cam_bar.addWidget(self._btn_cam_stop)
        lv.addLayout(cam_bar)

        self.img_board = ImageWidget()
        self.img_board.setMinimumSize(320, 220)
        lv.addWidget(self.img_board, 1)

        self.lbl_board = QLabel("Board: Not detected")
        self.lbl_board.setObjectName("ng")
        self.lbl_board.setAlignment(Qt.AlignCenter)
        self.lbl_board.setStyleSheet("font-size:12px;font-weight:600;padding:4px")
        lv.addWidget(self.lbl_board)
        hl.addLayout(lv, 3)

        # ── right: board settings ─────────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setSpacing(8)

        cfg = QGroupBox("Board Settings")
        cl = QGridLayout(cfg)
        cl.setSpacing(6)

        cl.addWidget(QLabel("Board type:"), 0, 0)
        self.cmb_board = QComboBox()
        self.cmb_board.addItems(["Checkerboard", "ChArUco", "3D Block (Frustum)"])
        cl.addWidget(self.cmb_board, 0, 1)

        cl.addWidget(QLabel("Mode:"), 1, 0)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["Eye-in-Hand", "Eye-to-Hand"])
        cl.addWidget(self.cmb_mode, 1, 1)

        cl.addWidget(QLabel("Method:"), 2, 0)
        self.cmb_meth = QComboBox()
        self.cmb_meth.addItems(list(METHODS.keys()))
        cl.addWidget(self.cmb_meth, 2, 1)

        self.lbl_hint = QLabel("Cols × Rows = inner corners (squares − 1)")
        self.lbl_hint.setStyleSheet("color:#57606a;font-size:11px")
        cl.addWidget(self.lbl_hint, 3, 0, 1, 2)

        cl.addWidget(QLabel("Cols:"), 4, 0)
        self.spn_cols = QSpinBox()
        self.spn_cols.setRange(2, 30)
        self.spn_cols.setValue(7)
        cl.addWidget(self.spn_cols, 4, 1)

        cl.addWidget(QLabel("Rows:"), 5, 0)
        self.spn_rows = QSpinBox()
        self.spn_rows.setRange(2, 30)
        self.spn_rows.setValue(5)
        cl.addWidget(self.spn_rows, 5, 1)

        cl.addWidget(QLabel("Square (mm):"), 6, 0)
        self.spn_sq = QDoubleSpinBox()
        self.spn_sq.setRange(1, 500)
        self.spn_sq.setValue(25.0)
        self.spn_sq.setDecimals(1)
        cl.addWidget(self.spn_sq, 6, 1)

        self.lbl_mk = QLabel("Marker (mm):")
        self.spn_mk = QDoubleSpinBox()
        self.spn_mk.setRange(1, 400)
        self.spn_mk.setValue(18.0)
        self.spn_mk.setDecimals(1)
        cl.addWidget(self.lbl_mk, 7, 0)
        cl.addWidget(self.spn_mk, 7, 1)

        # frustum sub-group
        self.grp_frustum = QGroupBox("Frustum Block Dimensions (mm)")
        self.grp_frustum.setStyleSheet(
            "QGroupBox{font-size:11px;color:#57606a;border:1px solid #d0d7de;"
            "border-radius:4px;margin-top:6px}"
            "QGroupBox::title{subcontrol-origin:margin;left:6px}"
        )
        fl = QGridLayout(self.grp_frustum)
        fl.setContentsMargins(6, 12, 6, 6)
        fl.setSpacing(4)

        def _dspn(lo, hi, val, tip=""):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            s.setDecimals(1)
            s.setSuffix(" mm")
            if tip:
                s.setToolTip(tip)
            return s

        fl.addWidget(QLabel("Top W:"), 0, 0)
        self.spn_ft_w = _dspn(1, 1000, 60.0, "Top face width")
        fl.addWidget(self.spn_ft_w, 0, 1)
        fl.addWidget(QLabel("Top D:"), 0, 2)
        self.spn_ft_d = _dspn(1, 1000, 60.0, "Top face depth")
        fl.addWidget(self.spn_ft_d, 0, 3)
        fl.addWidget(QLabel("Bot W:"), 1, 0)
        self.spn_fb_w = _dspn(1, 1000, 120.0, "Bottom face width")
        fl.addWidget(self.spn_fb_w, 1, 1)
        fl.addWidget(QLabel("Bot D:"), 1, 2)
        self.spn_fb_d = _dspn(1, 1000, 120.0, "Bottom face depth")
        fl.addWidget(self.spn_fb_d, 1, 3)
        fl.addWidget(QLabel("Height:"), 2, 0)
        self.spn_fh = _dspn(1, 2000, 80.0, "Height bottom→top")
        fl.addWidget(self.spn_fh, 2, 1, 1, 3)
        cl.addWidget(self.grp_frustum, 8, 0, 1, 2)

        self.btn_auto = QPushButton("🔍 Auto-detect Board Size")
        self.btn_auto.setObjectName("b")
        self.btn_auto.setToolTip(
            "Tries all common checkerboard sizes automatically.\n"
            "Start the camera and show the board first."
        )
        cl.addWidget(self.btn_auto, 9, 0, 1, 2)

        self.btn_cfg = QPushButton("✔ Apply Settings")
        self.btn_cfg.setObjectName("g")
        cl.addWidget(self.btn_cfg, 10, 0, 1, 2)

        self.lbl_autodet = QLabel("")
        self.lbl_autodet.setStyleSheet("color:#1a7f37;font-size:11px")
        self.lbl_autodet.setWordWrap(True)
        cl.addWidget(self.lbl_autodet, 11, 0, 1, 2)

        rv.addWidget(cfg)
        rv.addStretch()
        scroll.setWidget(right)
        hl.addWidget(scroll, 2)

        vl.addWidget(content, 1)

        nav, _, next_btn = self._nav_bar(None, "Next: Collect Samples")
        next_btn.clicked.connect(lambda: self._goto(1))
        vl.addWidget(nav)

        # wire signals
        self._btn_cam_start.clicked.connect(self._start_cam)
        self._btn_cam_stop.clicked.connect(self._cam.force_stop)
        self._cam.status_changed.connect(self._on_cam_status)
        self.cmb_board.currentTextChanged.connect(self._on_board_type)
        self.spn_cols.valueChanged.connect(self._apply_cfg)
        self.spn_rows.valueChanged.connect(self._apply_cfg)
        self.spn_sq.valueChanged.connect(self._apply_cfg)
        for spn in (
            self.spn_ft_w,
            self.spn_ft_d,
            self.spn_fb_w,
            self.spn_fb_d,
            self.spn_fh,
        ):
            spn.valueChanged.connect(self._apply_cfg)
        self.btn_auto.clicked.connect(self._auto_detect_size)
        self.btn_cfg.clicked.connect(self._apply_cfg)
        self._on_board_type(self.cmb_board.currentText())

        return page

    # ── Page 2: Collect Samples ───────────────────────────────────────

    def _page_samples(self):
        page = QWidget()
        vl = QVBoxLayout(page)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)

        banner = QLabel(
            "  Move the robot/board to a new position, wait for board "
            "detection (green), then click Add Sample. Collect ≥ 3 samples "
            "(6–10 recommended) with varied positions and orientations."
        )
        banner.setStyleSheet(
            "background:#ddf4ff;color:#0550ae;padding:6px 12px;"
            "font-size:12px;border-bottom:1px solid #b6e3ff"
        )
        banner.setWordWrap(True)
        vl.addWidget(banner)

        content = QWidget()
        hl = QHBoxLayout(content)
        hl.setContentsMargins(12, 12, 12, 8)
        hl.setSpacing(12)

        # ── left: live board view ─────────────────────────────────────
        lv = QVBoxLayout()
        lv.addWidget(QLabel("Live Board View:"))
        self._img_board2 = ImageWidget()
        self._img_board2.setMinimumSize(320, 260)
        lv.addWidget(self._img_board2, 1)

        status_row = QHBoxLayout()
        self._lbl_board2 = QLabel("Board: Not detected")
        self._lbl_board2.setObjectName("ng")
        self._lbl_board2.setStyleSheet("font-size:12px;font-weight:600")
        status_row.addWidget(self._lbl_board2)
        status_row.addStretch()
        lv.addLayout(status_row)
        hl.addLayout(lv, 3)

        # ── right: robot pose + add sample + table ────────────────────
        rv = QVBoxLayout()
        rv.setSpacing(8)

        # robot pose group
        rp = QGroupBox("Robot Pose  (auto-fills when robot connected)")
        rl = QGridLayout(rp)
        rl.setSpacing(4)
        self._pf = {}
        for i, a in enumerate(["X", "Y", "Z", "Rx", "Ry", "Rz"]):
            rl.addWidget(QLabel(f"{a}:"), i // 3, (i % 3) * 2)
            sp = QDoubleSpinBox()
            sp.setRange(-9999, 9999)
            sp.setValue(0)
            sp.setDecimals(2)
            rl.addWidget(sp, i // 3, (i % 3) * 2 + 1)
            self._pf[a] = sp
        rv.addWidget(rp)

        # add sample button (big and prominent)
        self.btn_add = QPushButton("➕  Add Sample")
        self.btn_add.setObjectName("g")
        self.btn_add.setEnabled(False)
        self.btn_add.setFixedHeight(44)
        self.btn_add.setStyleSheet(
            "QPushButton{font-size:14px;font-weight:700;border-radius:6px}"
            "QPushButton:disabled{opacity:0.4}"
        )
        rv.addWidget(self.btn_add)

        self._lbl_sample_count = QLabel("Samples: 0  (need ≥ 3)")
        self._lbl_sample_count.setAlignment(Qt.AlignCenter)
        self._lbl_sample_count.setStyleSheet("color:#57606a;font-size:11px")
        rv.addWidget(self._lbl_sample_count)

        # samples table
        sg = QGroupBox("Collected Samples")
        sl = QVBoxLayout(sg)
        self.tbl = QTableWidget(0, 3)
        self.tbl.setHorizontalHeaderLabels(["#", "Label", "Z board mm"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.setMinimumHeight(120)
        sl.addWidget(self.tbl)
        sb = QHBoxLayout()
        self.btn_rem = QPushButton("Remove Last")
        self.btn_clr = QPushButton("Clear All")
        self.btn_clr.setObjectName("r")
        sb.addWidget(self.btn_rem)
        sb.addWidget(self.btn_clr)
        sl.addLayout(sb)
        rv.addWidget(sg)
        rv.addStretch()
        hl.addLayout(rv, 2)

        vl.addWidget(content, 1)

        nav, back_btn, next_btn = self._nav_bar("Back: Board Setup", "Next: Calibrate")
        back_btn.clicked.connect(lambda: self._goto(0))
        next_btn.clicked.connect(self._go_to_calibrate)
        vl.addWidget(nav)

        self.btn_add.clicked.connect(self._add)
        self.btn_rem.clicked.connect(self._rem)
        self.btn_clr.clicked.connect(self._clr)

        return page

    # ── Page 3: Calibrate & Save ──────────────────────────────────────

    def _page_calibrate(self):
        page = QWidget()
        vl = QVBoxLayout(page)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)

        banner = QLabel(
            "  Click Calibrate to compute the hand-eye transformation. "
            "Need ≥ 3 samples. More samples (6-10) with varied orientations "
            "give better accuracy."
        )
        banner.setStyleSheet(
            "background:#ddf4ff;color:#0550ae;padding:6px 12px;"
            "font-size:12px;border-bottom:1px solid #b6e3ff"
        )
        banner.setWordWrap(True)
        vl.addWidget(banner)

        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setContentsMargins(20, 16, 20, 8)
        cl.setSpacing(12)

        # sample summary
        self._lbl_summary = QLabel("Samples collected: 0")
        self._lbl_summary.setStyleSheet("font-size:13px;font-weight:600")
        cl.addWidget(self._lbl_summary)

        # calibrate button
        self.btn_cal = QPushButton("🎯  Calibrate Now")
        self.btn_cal.setObjectName("b")
        self.btn_cal.setFixedHeight(44)
        self.btn_cal.setStyleSheet("font-size:14px;font-weight:700;border-radius:6px")
        cl.addWidget(self.btn_cal)

        # result group
        res = QGroupBox("Calibration Result")
        resl = QVBoxLayout(res)
        self.lbl_err = QLabel("Error: --")
        self.lbl_err.setObjectName("v")
        self.lbl_err.setStyleSheet("font-size:13px;font-weight:600")
        resl.addWidget(self.lbl_err)
        self.txt_res = QTextEdit()
        self.txt_res.setReadOnly(True)
        self.txt_res.setMinimumHeight(110)
        self.txt_res.setStyleSheet("font-family:monospace;font-size:11px")
        resl.addWidget(self.txt_res)
        cl.addWidget(res)

        # action buttons row
        act = QHBoxLayout()
        self.btn_save = QPushButton("💾 Save…")
        self.btn_load = QPushButton("📂 Load…")
        self.btn_brd = QPushButton("🖨 Print Board")
        for b in [self.btn_save, self.btn_load, self.btn_brd]:
            b.setFixedHeight(36)
            act.addWidget(b)
        cl.addLayout(act)
        cl.addStretch()

        vl.addWidget(content, 1)

        nav, back_btn, _ = self._nav_bar("Back: Add More Samples")
        back_btn.clicked.connect(lambda: self._goto(1))
        vl.addWidget(nav)

        self.btn_cal.clicked.connect(self._calibrate)
        self.btn_save.clicked.connect(self._save)
        self.btn_load.clicked.connect(self._load)
        self.btn_brd.clicked.connect(self._gen_board)

        return page

    # ── camera bar helpers ─────────────────────────────────────────────

    def _start_cam(self):
        self._calib_thread.active = True
        if not self._cam.isRunning():
            self._cam.start()

    def _on_cam_status(self, s: str):
        ok = "Connected" in s and "Error" not in s
        self._lbl_cam_status.setText(f"Camera: {s}")
        self._lbl_cam_status.setObjectName("ok" if ok else "ng")
        self._lbl_cam_status.style().unpolish(self._lbl_cam_status)
        self._lbl_cam_status.style().polish(self._lbl_cam_status)
        self._cam_led.setStyleSheet(
            f"color:{'#1a7f37' if ok else '#8c959f'};font-size:14pt"
        )
        self._btn_cam_start.setEnabled(not ok)
        self._btn_cam_stop.setEnabled(ok)

    # ── CalibThread result (main thread via queued connection) ─────────

    def on_result(self, annotated, rvec, tvec, ok: bool):
        """Receives board detection from CalibThread — UI updates only."""
        self._rvec, self._tvec = rvec, tvec

        # Update both page-1 and page-2 image views
        if annotated is not None:
            self.img_board.update_frame(annotated)
            self._img_board2.update_frame(annotated)

        if ok and tvec is not None:
            try:
                t = float(np.array(tvec).flatten()[2]) * 1000
                txt = f"Board detected  Z = {t:.1f} mm"
            except Exception:
                txt = "Board detected"
            for lbl in (self.lbl_board, self._lbl_board2):
                lbl.setText(txt)
                lbl.setObjectName("ok")
        else:
            for lbl in (self.lbl_board, self._lbl_board2):
                lbl.setText("Board: Not detected")
                lbl.setObjectName("ng")

        for lbl in (self.lbl_board, self._lbl_board2):
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)

        self.btn_add.setEnabled(ok)

        if self._rob.connected and self._rob.pose:
            for i, k in enumerate(["X", "Y", "Z", "Rx", "Ry", "Rz"]):
                self._pf[k].setValue(self._rob.pose[i])

    # ── navigation helpers ─────────────────────────────────────────────

    def _go_to_calibrate(self):
        n = len(self._cal.samples)
        self._lbl_summary.setText(f"Samples collected: {n}")
        self._goto(2)

    # ── board config helpers ───────────────────────────────────────────

    def _robot_T(self):
        p = [self._pf[k].value() for k in ["X", "Y", "Z", "Rx", "Ry", "Rz"]]
        return RobotInterface.pose_to_matrix(p)

    def _add(self):
        if self._rvec is None:
            QMessageBox.warning(
                self, "Add Sample", "Board not detected — wait for green status."
            )
            return
        try:
            n = self._cal.add_sample(self._rvec, self._tvec, self._robot_T())
        except ValueError as e:
            QMessageBox.warning(self, "Add Sample Failed", str(e))
            return
        s = self._cal.samples[-1]
        r = self.tbl.rowCount()
        self.tbl.insertRow(r)
        self.tbl.setItem(r, 0, QTableWidgetItem(str(n)))
        self.tbl.setItem(r, 1, QTableWidgetItem(s.label))
        self.tbl.setItem(r, 2, QTableWidgetItem(f"{s.t_t2c.flatten()[2]*1000:.1f}"))
        need = max(0, 3 - n)
        if need:
            self._lbl_sample_count.setText(f"Samples: {n}  (need {need} more)")
            self._lbl_sample_count.setStyleSheet("color:#9a6700;font-size:11px")
        else:
            self._lbl_sample_count.setText(f"Samples: {n}  ✓  Ready to calibrate")
            self._lbl_sample_count.setStyleSheet("color:#1a7f37;font-size:11px")

    def _rem(self):
        self._cal.remove_last()
        if self.tbl.rowCount():
            self.tbl.removeRow(self.tbl.rowCount() - 1)
        n = len(self._cal.samples)
        need = max(0, 3 - n)
        self._lbl_sample_count.setText(
            f"Samples: {n}  (need {need} more)"
            if need
            else f"Samples: {n}  ✓  Ready to calibrate"
        )
        self._lbl_sample_count.setStyleSheet(
            "color:#9a6700;font-size:11px" if need else "color:#1a7f37;font-size:11px"
        )

    def _clr(self):
        self._cal.clear()
        self.tbl.setRowCount(0)
        self.txt_res.clear()
        self.lbl_err.setText("Error: --")
        self._lbl_sample_count.setText("Samples: 0  (need ≥ 3)")
        self._lbl_sample_count.setStyleSheet("color:#57606a;font-size:11px")

    def _on_board_type(self, btype):
        is_charuco = btype == "ChArUco"
        is_frustum = btype == "3D Block (Frustum)"
        is_flat = not is_frustum
        self.lbl_mk.setVisible(is_charuco)
        self.spn_mk.setVisible(is_charuco)
        for w in (
            self.btn_auto,
            self.spn_cols,
            self.spn_rows,
            self.spn_sq,
            self.lbl_hint,
        ):
            w.setVisible(is_flat)
        self.grp_frustum.setVisible(is_frustum)
        if is_charuco:
            self.lbl_hint.setText("ChArUco: enter total squares per side")
        elif is_flat:
            c, r = self.spn_cols.value(), self.spn_rows.value()
            self.lbl_hint.setText(
                f"Board has {c+1}×{r+1} squares  →  {c}×{r} inner corners"
            )
        self._apply_cfg()

    def _apply_cfg(self, *_):
        btype = self.cmb_board.currentText()
        self._cal.eye_in_hand = self.cmb_mode.currentIndex() == 0
        if btype == "3D Block (Frustum)":
            self._cal.configure_frustum(
                w_top=self.spn_ft_w.value(),
                d_top=self.spn_ft_d.value(),
                w_bot=self.spn_fb_w.value(),
                d_bot=self.spn_fb_d.value(),
                h=self.spn_fh.value(),
                board_type=btype,
            )
        else:
            c = self.spn_cols.value()
            r = self.spn_rows.value()
            self.lbl_hint.setText(
                f"Board has {c+1}×{r+1} squares  →  {c}×{r} inner corners"
            )
            self._cal.configure_board(
                cols=c,
                rows=r,
                square_mm=self.spn_sq.value(),
                marker_mm=self.spn_mk.value(),
                board_type=btype,
            )

    def _auto_detect_size(self):
        frame = self.img_board._arr
        if frame is None:
            self.lbl_autodet.setText("No frame — start camera first")
            self.lbl_autodet.setStyleSheet("color:#cf222e;font-size:11px")
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.lbl_autodet.setText("Searching… please wait")
        self.lbl_autodet.setStyleSheet("color:#9a6700;font-size:11px")
        self.btn_auto.setEnabled(False)
        self._autodet_thread = _AutoDetectThread(gray, self)
        self._autodet_thread.done.connect(self._on_autodet_done)
        self._autodet_thread.start()

    def _on_autodet_done(self, result):
        self.btn_auto.setEnabled(True)
        if result is not None:
            cols, rows = result
            self.spn_cols.blockSignals(True)
            self.spn_rows.blockSignals(True)
            self.spn_cols.setValue(cols)
            self.spn_rows.setValue(rows)
            self.spn_cols.blockSignals(False)
            self.spn_rows.blockSignals(False)
            self._apply_cfg()
            self.lbl_autodet.setText(
                f"Found! {cols}×{rows} inner corners ({cols+1}×{rows+1} squares)"
            )
            self.lbl_autodet.setStyleSheet("color:#1a7f37;font-size:11px")
        else:
            self.lbl_autodet.setText(
                "Not found — ensure ALL corners visible & board is flat"
            )
            self.lbl_autodet.setStyleSheet("color:#cf222e;font-size:11px")

    def _calibrate(self):
        try:
            T, err = self._cal.calibrate(self.cmb_meth.currentText())
            self.lbl_err.setText(f"Error: {err:.3f} mm")
            rows = ["T_cam2gripper:"] + [
                "  " + "  ".join(f"{v:9.4f}" for v in row) for row in T
            ]
            self.txt_res.setText("\n".join(rows))
        except ValueError as e:
            QMessageBox.warning(self, "Calibration", str(e))

    def _save(self):
        p, _ = QFileDialog.getSaveFileName(
            self, "Save", "handeye_calibration.json", "JSON (*.json)"
        )
        if p:
            try:
                self._cal.save(p)
                QMessageBox.information(self, "Saved", p)
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def _load(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load", ".", "JSON (*.json)")
        if p:
            try:
                T = self._cal.load(p)
                self.txt_res.setText(
                    "\n".join(
                        ["Loaded:"]
                        + ["  " + "  ".join(f"{v:9.4f}" for v in row) for row in T]
                    )
                )
                self.lbl_err.setText(f"Error: {self._cal.error_mm:.3f} mm")
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def _gen_board(self):
        img = self._cal.generate_board_image()
        btype = self.cmb_board.currentText()
        defaults = {
            "ChArUco": "charuco_board.png",
            "3D Block (Frustum)": "frustum_diagram.png",
        }
        default = defaults.get(btype, "checkerboard.png")
        p, _ = QFileDialog.getSaveFileName(
            self, "Save Board Image", default, "PNG (*.png)"
        )
        if p:
            cv2.imwrite(p, img)
            QMessageBox.information(self, "Saved", f"Saved: {p}")


# ─────────────────────────────────────────────────────────────────────────────
# Robot Control Tab  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────


class RobotTab(QWidget):
    # Emitted when PLC/Robot sends a trigger packet → MainWindow fires camera trigger
    plc_trigger_received = pyqtSignal(str)  # arg: source label, e.g. 'PLC'
    recv_log_signal = pyqtSignal(bytes)
    recv_signal = pyqtSignal(str)
    def _on_recv_message(self, msg):
        try:
            self.txt_recv_log.append(msg)

            self._recv_pkt_count += 1
            self.lbl_recv_count.setText(f"Packets received: {self._recv_pkt_count}")

        except Exception as e:
            print("❌ Receive UI error:", e)
    def __init__(self, robot: RobotInterface, parent=None):
        super().__init__(parent)
        self._rob = robot
        #self._plc = None
        self._auto_send = False
        self.recv_signal.connect(self._on_recv_message)
        self._build()
        
    def _build(self):
        _outer = QVBoxLayout(self)
        _outer.setContentsMargins(0, 0, 0, 0)
        _scroll = QScrollArea()
        _scroll.setWidgetResizable(True)
        _scroll.setFrameShape(QFrame.NoFrame)
        _scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        _inner = QWidget()
        root = QVBoxLayout(_inner)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        conn = QGroupBox("Connection")
        cl = QHBoxLayout(conn)
        cl.addWidget(QLabel("Host:"))
        self.edt_host = QLineEdit("192.168.1.100")
        self.edt_host.setFixedWidth(150)
        cl.addWidget(self.edt_host)
        cl.addWidget(QLabel("Port:"))
        self.spn_port = QSpinBox()
        self.spn_port.setRange(1, 65535)
        self.spn_port.setValue(30002)
        cl.addWidget(self.spn_port)
        self.btn_con = QPushButton("Connect")
        self.btn_con.setObjectName("g")
        self.btn_dis = QPushButton("Disconnect")
        self.btn_dis.setObjectName("r")
        self.btn_dis.setEnabled(False)
        self._led = led("gray")
        cl.addWidget(self.btn_con)
        cl.addWidget(self.btn_dis)
        cl.addWidget(self._led)
        cl.addStretch()
        root.addWidget(conn)

        body = QHBoxLayout()

        # ── Current Pose ──────────────────────────────────────────────
        pg = QGroupBox("Current Pose")
        pgl = QVBoxLayout(pg)

        # mode badge: "2D  X·Y·R" or "3D  X·Y·Z·W·P·R"
        self._lbl_cam_mode = QLabel("● 2D  (X · Y · R)")
        self._lbl_cam_mode.setStyleSheet("color:#58a6ff;font-size:10px;font-weight:700")
        pgl.addWidget(self._lbl_cam_mode)

        self._plbls = {}

        def _pose_row(ax):
            rw = QWidget()
            rl = QHBoxLayout(rw)
            rl.setContentsMargins(0, 1, 0, 1)
            lbl = QLabel(f"{ax}:")
            lbl.setFixedWidth(28)
            lv = QLabel("--")
            lv.setObjectName("v")
            rl.addWidget(lbl)
            rl.addWidget(lv)
            rl.addStretch()
            self._plbls[ax] = lv
            return rw

        # always-visible: X, Y, R (in-plane rotation / Yaw)
        for ax in ["X", "Y", "R"]:
            pgl.addWidget(_pose_row(ax))

        # 3D-only container: Z, W (roll), P (pitch)
        self._grp_3d_pose = QWidget()
        _v = QVBoxLayout(self._grp_3d_pose)
        _v.setContentsMargins(0, 0, 0, 0)
        _v.setSpacing(0)
        for ax in ["Z", "W", "P"]:
            _v.addWidget(_pose_row(ax))
        self._grp_3d_pose.setVisible(False)  # hidden until 3D cam detected
        pgl.addWidget(self._grp_3d_pose)

        self.btn_get = QPushButton("Refresh Pose")
        pgl.addWidget(self.btn_get)

        # ── Camera Detection sub-section ──────────────────────────────
        _cam_sep = QLabel("Camera Detection:")
        _cam_sep.setStyleSheet(
            "color:#0969da;font-size:10px;font-weight:700;margin-top:4px"
        )
        pgl.addWidget(_cam_sep)

        self._cam_plbls = {}

        def _cam_row(ax, color="#1a7f37"):
            rw = QWidget()
            rl = QHBoxLayout(rw)
            rl.setContentsMargins(0, 1, 0, 1)
            lbl = QLabel(f"{ax}:")
            lbl.setFixedWidth(36)
            lv = QLabel("--")
            lv.setFont(QFont("Consolas", 10, QFont.Bold))
            lv.setStyleSheet(f"color:{color}")
            rl.addWidget(lbl)
            rl.addWidget(lv)
            rl.addStretch()
            self._cam_plbls[ax] = lv
            return rw

        for ax, col in [("X", "#1a7f37"), ("Y", "#1a7f37"), ("Yaw", "#9a6700")]:
            pgl.addWidget(_cam_row(ax, col))

        self._grp_3d_cam_pose = QWidget()
        _vc = QVBoxLayout(self._grp_3d_cam_pose)
        _vc.setContentsMargins(0, 0, 0, 0)
        _vc.setSpacing(0)
        for ax, col in [("Z", "#0969da"), ("Rx", "#9a6700"), ("Ry", "#9a6700")]:
            _vc.addWidget(_cam_row(ax, col))
        self._grp_3d_cam_pose.setVisible(False)
        pgl.addWidget(self._grp_3d_cam_pose)

        body.addWidget(pg)

        # ── Send / Jog Pose ───────────────────────────────────────────
        jg = QGroupBox("Send Pose")
        jgl = QVBoxLayout(jg)
        self._jf = {}

        def _jog_row(ax):
            rw = QWidget()
            rl = QHBoxLayout(rw)
            rl.setContentsMargins(0, 1, 0, 1)
            lbl = QLabel(f"{ax}:")
            lbl.setFixedWidth(28)
            sp = QDoubleSpinBox()
            sp.setRange(-9999, 9999)
            sp.setValue(0)
            sp.setFixedWidth(90)
            rl.addWidget(lbl)
            rl.addWidget(sp)
            rl.addStretch()
            self._jf[ax] = sp
            return rw

        for ax in ["X", "Y", "R"]:
            jgl.addWidget(_jog_row(ax))

        self._grp_3d_jog = QWidget()
        _vj = QVBoxLayout(self._grp_3d_jog)
        _vj.setContentsMargins(0, 0, 0, 0)
        _vj.setSpacing(0)
        for ax in ["Z", "W", "P"]:
            _vj.addWidget(_jog_row(ax))
        self._grp_3d_jog.setVisible(False)
        jgl.addWidget(self._grp_3d_jog)

        r_spd = QHBoxLayout()
        r_spd.addWidget(QLabel("Speed %:"))
        self.spn_spd = QSpinBox()
        self.spn_spd.setRange(1, 100)
        self.spn_spd.setValue(30)
        r_spd.addWidget(self.spn_spd)
        r_spd.addStretch()
        jgl.addLayout(r_spd)

        self.btn_mv = QPushButton("Move to Pose")
        self.btn_mv.setObjectName("b")
        self.btn_stp = QPushButton("STOP")
        self.btn_stp.setObjectName("r")
        jgl.addWidget(self.btn_mv)
        jgl.addWidget(self.btn_stp)
        body.addWidget(jg)
        root.addLayout(body)

        # ── 3D Camera Pose (6-DOF) ────────────────────────────────────
        p3d_grp = QGroupBox("3D Camera Pose  (6-DOF  ·  X · Y · Z · Rx · Ry · Rz)")
        p3d_grp.setStyleSheet(
            "QGroupBox{border:2px solid #0969da;border-radius:6px;margin-top:12px;"
            "padding-top:10px;font-weight:bold;font-size:12px;color:#0969da}"
            "QGroupBox::title{subcontrol-origin:margin;left:10px;color:#0969da}"
        )
        p3d_outer = QVBoxLayout(p3d_grp)
        p3d_outer.setSpacing(6)

        # 6-value grid: 3 columns × 2 rows
        p3d_grid = QGridLayout()
        p3d_grid.setSpacing(8)
        self._3d_plbls = {}

        _axes_row0 = [
            ("X", "mm", "#0969da"),
            ("Y", "mm", "#0969da"),
            ("Z", "mm", "#1a7f37"),
        ]
        _axes_row1 = [
            ("Rx", "°", "#9a6700"),
            ("Ry", "°", "#9a6700"),
            ("Rz", "°", "#9a6700"),
        ]

        def _3d_cell(ax, unit, color):
            cell = QWidget()
            cell.setStyleSheet(
                "QWidget{background:#f0f6ff;border:1px solid #d0d7de;"
                "border-radius:5px;padding:4px}"
            )
            cl = QVBoxLayout(cell)
            cl.setContentsMargins(8, 6, 8, 6)
            cl.setSpacing(2)
            hdr = QLabel(f'{ax}  <small style="color:#656d76">({unit})</small>')
            hdr.setStyleSheet(
                "font-weight:bold;font-size:11px;"
                f"color:{color};background:transparent;border:none"
            )
            val = QLabel("—")
            val.setFont(QFont("Consolas", 14, QFont.Bold))
            val.setAlignment(Qt.AlignCenter)
            val.setStyleSheet(
                f"color:{color};font-size:15px;font-weight:800;"
                "background:transparent;border:none"
            )
            cl.addWidget(hdr)
            cl.addWidget(val)
            self._3d_plbls[ax] = val
            return cell

        for col, (ax, unit, color) in enumerate(_axes_row0):
            p3d_grid.addWidget(_3d_cell(ax, unit, color), 0, col)
        for col, (ax, unit, color) in enumerate(_axes_row1):
            p3d_grid.addWidget(_3d_cell(ax, unit, color), 1, col)
        p3d_grid.setColumnStretch(0, 1)
        p3d_grid.setColumnStretch(1, 1)
        p3d_grid.setColumnStretch(2, 1)

        p3d_outer.addLayout(p3d_grid)

        # Status row
        p3d_status_row = QHBoxLayout()
        self._lbl_3d_pose_status = QLabel("● No 3D data yet")
        self._lbl_3d_pose_status.setStyleSheet("color:#656d76;font-size:11px")
        p3d_status_row.addWidget(self._lbl_3d_pose_status)
        p3d_status_row.addStretch()
        btn_copy_3d = QPushButton("📋  Copy Pose")
        btn_copy_3d.setFixedWidth(110)
        btn_copy_3d.setToolTip("Copy all 6 values to clipboard")
        btn_copy_3d.clicked.connect(self._copy_3d_pose)
        p3d_status_row.addWidget(btn_copy_3d)
        btn_clear_3d = QPushButton("Clear")
        btn_clear_3d.setFixedWidth(60)
        btn_clear_3d.clicked.connect(self._clear_3d_pose)
        p3d_status_row.addWidget(btn_clear_3d)
        p3d_outer.addLayout(p3d_status_row)

        self._p3d_grp = p3d_grp  # ref for show/hide in set_camera_mode
        root.addWidget(p3d_grp)

        # ── PLC Communication ─────────────────────────────────────────
        plcg = QGroupBox("PLC Communication  (Send Coordinates)")
        plcl = QVBoxLayout(plcg)

        # row 1 — protocol + IP + port
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Protocol:"))
        self.cmb_proto = QComboBox()
        from svision_plc_comm import PROTOCOL_NAMES, TCP_DATA_FORMATS

        self.cmb_proto.addItems(PROTOCOL_NAMES)
        self.cmb_proto.setFixedWidth(155)
        r1.addWidget(self.cmb_proto)

        self.lbl_data_fmt = QLabel("Data Format:")
        self.cmb_data_fmt = QComboBox()
        self.cmb_data_fmt.addItems(TCP_DATA_FORMATS)
        self.cmb_data_fmt.setFixedWidth(165)
        self.cmb_data_fmt.setToolTip(
            "SVision Binary — 30-byte binary packet (SV header + floats)\n"
            "ASCII CSV      — X,Y,Z,Roll,Pitch,Yaw,Count,Status\\r\\n\n"
            "ASCII Labeled  — X=10.5 Y=20.3 Z=0.0 R=5.2 N=1 S=0\\r\\n"
        )
        r1.addWidget(self.lbl_data_fmt)
        r1.addWidget(self.cmb_data_fmt)

        r1.addWidget(QLabel("PLC IP:"))
        self.edt_plc_ip = QLineEdit("192.168.0.10")
        self.edt_plc_ip.setFixedWidth(130)
        r1.addWidget(self.edt_plc_ip)

        r1.addWidget(QLabel("Port:"))
        self.spn_plc_port = QSpinBox()
        self.spn_plc_port.setRange(1, 65535)
        self.spn_plc_port.setValue(502)
        self.spn_plc_port.setFixedWidth(70)
        r1.addWidget(self.spn_plc_port)
        r1.addStretch()
        plcl.addLayout(r1)

        # row 2 — connect / disconnect / status
        r2 = QHBoxLayout()
        self.btn_plc_con = QPushButton("🔌  Connect PLC")
        self.btn_plc_con.setObjectName("g")
        self.btn_plc_dis = QPushButton("✖  Disconnect")
        self.btn_plc_dis.setObjectName("r")
        self.btn_plc_dis.setEnabled(False)
        self._plc_led = led("gray")
        self.lbl_plc_status = QLabel("Not connected")
        self.lbl_plc_status.setObjectName("ng")
        self.lbl_trig_flash = QLabel("")
        self.lbl_trig_flash.setStyleSheet(
            "color:#ffd700;font-weight:700;font-size:12px;"
            "background:#1a1400;border-radius:4px;padding:2px 8px"
        )
        self.lbl_trig_flash.setVisible(False)
        r2.addWidget(self.btn_plc_con)
        r2.addWidget(self.btn_plc_dis)
        r2.addWidget(self._plc_led)
        r2.addWidget(self.lbl_plc_status)
        r2.addWidget(self.lbl_trig_flash)
        r2.addStretch()
        plcl.addLayout(r2)

        # row 3 — auto-send toggle + manual send + last sent display
        r3 = QHBoxLayout()
        self.chk_auto = QCheckBox("Auto-send on detection")
        self.btn_send_now = QPushButton("▶  Send Now")
        self.btn_send_now.setObjectName("b")
        self.btn_send_now.setEnabled(False)
        self.lbl_last_sent = QLabel("Last sent: —")
        self.lbl_last_sent.setStyleSheet("color:#656d76;font-size:11px")
        r3.addWidget(self.chk_auto)
        r3.addWidget(self.btn_send_now)
        r3.addWidget(self.lbl_last_sent)
        r3.addStretch()
        plcl.addLayout(r3)

        # info label — per-protocol reminder (updated dynamically)
        self.lbl_proto_info = QLabel()
        self.lbl_proto_info.setStyleSheet("color:#57606a;font-size:11px")
        self.lbl_proto_info.setWordWrap(True)
        plcl.addWidget(self.lbl_proto_info)
        root.addWidget(plcg)

        # ── Send Log ──────────────────────────────────────────────────
        lg = QGroupBox("Send Log  (SVision → PLC)")
        ll = QVBoxLayout(lg)
        lh = QHBoxLayout()
        lh.addStretch()
        btn_clr_send = QPushButton("Clear")
        btn_clr_send.setFixedHeight(20)
        btn_clr_send.setFixedWidth(55)
        btn_clr_send.setStyleSheet(
            "QPushButton{background:#2a2a2a;color:#aaa;border:1px solid #555;"
            "border-radius:3px;font-size:10px}"
            "QPushButton:hover{background:#3a3a3a}"
        )
        lh.addWidget(btn_clr_send)
        ll.addLayout(lh)
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(130)
        _log_style = (
            "QTextEdit{"
            "background:#0c0c0c;color:#33ff33;"
            'font-family:Consolas,"Courier New",monospace;'
            "font-size:11px;border:1px solid #1a1a1a;"
            "border-radius:4px;padding:4px}"
        )
        self.txt_log.setStyleSheet(_log_style)
        btn_clr_send.clicked.connect(self.txt_log.clear)
        ll.addWidget(self.txt_log)
        root.addWidget(lg)

        # ── Received Log (PLC / Hercules → SVision) ───────────────────
        rg = QGroupBox("Received from PLC / Hercules  (incoming packets)")
        rg.setStyleSheet(
            "QGroupBox{font-weight:700;color:#0969da;border:1px solid #0969da;"
            "border-radius:6px;margin-top:6px;padding-top:4px}"
            "QGroupBox::title{subcontrol-origin:margin;left:10px;padding:0 4px}"
        )
        rl = QVBoxLayout(rg)
        rh = QHBoxLayout()
        self.lbl_recv_count = QLabel("Packets received: 0")
        self.lbl_recv_count.setStyleSheet(
            "color:#0969da;font-size:11px;font-weight:700"
        )
        rh.addWidget(self.lbl_recv_count)
        rh.addStretch()
        btn_clr_recv = QPushButton("Clear")
        btn_clr_recv.setFixedHeight(20)
        btn_clr_recv.setFixedWidth(55)
        btn_clr_recv.setStyleSheet(
            "QPushButton{background:#2a2a2a;color:#aaa;border:1px solid #555;"
            "border-radius:3px;font-size:10px}"
            "QPushButton:hover{background:#3a3a3a}"
        )
        rh.addWidget(btn_clr_recv)
        rl.addLayout(rh)
        self.txt_recv_log = QTextEdit()
        self.txt_recv_log.setReadOnly(True)
        self.txt_recv_log.setMinimumHeight(140)
        self.txt_recv_log.setStyleSheet(
            "QTextEdit{"
            "background:#050d1a;color:#00cfff;"
            'font-family:Consolas,"Courier New",monospace;'
            "font-size:11px;border:1px solid #0d47a1;"
            "border-radius:4px;padding:4px}"
        )
        btn_clr_recv.clicked.connect(self._clear_recv_log)
        rl.addWidget(self.txt_recv_log)
        root.addWidget(rg)
        root.addStretch()
        self._recv_pkt_count = 0
        _scroll.setWidget(_inner)
        _outer.addWidget(_scroll)

        # ── wiring ────────────────────────────────────────────────────
      #  self.btn_con.clicked.connect(self._connect)
        self.btn_con.clicked.connect(self._rob.connect)
        self.btn_dis.clicked.connect(self._rob.disconnect)
        self.btn_get.clicked.connect(self._rob.get_pose)
        self.btn_mv.clicked.connect(self._move)
        self.btn_stp.clicked.connect(self._rob.stop_motion)
        self._rob.connected_changed.connect(self._on_conn)
        self._rob.pose_updated.connect(self._on_pose)
        self._rob.log_message.connect(self._log)

        self.cmb_proto.currentTextChanged.connect(self._on_proto_changed)
        self.btn_plc_con.clicked.connect(self._plc_connect)
        self.btn_plc_dis.clicked.connect(self._plc_disconnect)
        self.btn_send_now.clicked.connect(self._send_now)
        self.chk_auto.toggled.connect(self._on_auto_toggled)
        self._on_proto_changed(self.cmb_proto.currentText())

    def _copy_3d_pose(self):
        try:
            print("📋 Copy 3D Pose clicked")

            # Example values (change according to your UI fields)
            x = self.txt_x.text() if hasattr(self, "txt_x") else "0"
            y = self.txt_y.text() if hasattr(self, "txt_y") else "0"
            z = self.txt_z.text() if hasattr(self, "txt_z") else "0"

            pose = f"X:{x}, Y:{y}, Z:{z}"

            from PyQt5.QtWidgets import QApplication

            QApplication.clipboard().setText(pose)

            print("✅ Pose copied:", pose)

        except Exception as e:
            print("❌ Copy error:", e)

    def _clear_3d_pose(self):
        try:
            print("🧹 Clear 3D Pose clicked")

            # Clear all 3D labels
            if hasattr(self, "_3d_plbls"):
                for key in self._3d_plbls:
                    self._3d_plbls[key].setText("—")

            # Optional: reset status
            if hasattr(self, "_lbl_3d_pose_status"):
                self._lbl_3d_pose_status.setText("● No 3D data yet")

            print("✅ 3D pose cleared")

        except Exception as e:
            print("❌ Clear error:", e)

    def _clear_recv_log(self):
        try:
            print("🧹 Clear received log clicked")

            # Clear text box
            self.txt_recv_log.clear()

            # Reset counter
            self._recv_pkt_count = 0
            self.lbl_recv_count.setText("Packets received: 0")

            print("✅ Received log cleared")

        except Exception as e:
            print("❌ Clear log error:", e)

    def _move(self):
        try:
            print("🚀 Move button clicked")

            # Get values from UI
            x = self._jf["X"].value() if "X" in self._jf else 0
            y = self._jf["Y"].value() if "Y" in self._jf else 0
            z = self._jf.get("Z").value() if "Z" in self._jf else 0

            speed = self.spn_spd.value()

            print(f"➡ Moving to X:{x}, Y:{y}, Z:{z}, Speed:{speed}%")

            # Call robot (if available)
            if hasattr(self, "_rob"):
                self._rob.move_to(x, y, z, speed)

        except Exception as e:
            print("❌ Move error:", e)

    def _on_conn(self, connected):
        try:
            print(f"🔌 Connection status: {connected}")

            if connected:
                self._led.setStyleSheet("background-color: green; border-radius: 8px;")
                self.btn_con.setEnabled(False)
                self.btn_dis.setEnabled(True)
            else:
                self._led.setStyleSheet("background-color: red; border-radius: 8px;")
                self.btn_con.setEnabled(True)
                self.btn_dis.setEnabled(False)

        except Exception as e:
            print("❌ Connection UI error:", e)

    def _on_pose(self, pose):
        try:
            print(f"📡 Pose received: {pose}")

            # Example: pose may be tuple/list (X, Y, Z, W, P, R)
            if isinstance(pose, (list, tuple)) and len(pose) >= 3:

                # Basic 2D values
                self._plbls["X"].setText(str(pose[0]))
                self._plbls["Y"].setText(str(pose[1]))
                self._plbls["R"].setText(str(pose[5] if len(pose) > 5 else 0))

                # 3D values if available
                if len(pose) >= 6:
                    if "Z" in self._plbls:
                        self._plbls["Z"].setText(str(pose[2]))
                    if "W" in self._plbls:
                        self._plbls["W"].setText(str(pose[3]))
                    if "P" in self._plbls:
                        self._plbls["P"].setText(str(pose[4]))

            print("✅ UI pose updated")

        except Exception as e:
            print("❌ Pose update error:", e)

    def _log(self, msg):
        try:
            print(f"📝 Log: {msg}")

            # Append to send log box
            if hasattr(self, "txt_log"):
                #self.txt_log.append(str(msg))
                self.txt_log.append(f"📤 Sent: X={x:.2f}, Y={y:.2f}, Z={z:.2f}")

        except Exception as e:
            print("❌ Log UI error:", e)

    def _on_proto_changed(self, proto):
        try:
            print(f"🔄 Protocol changed: {proto}")

            # Update port dynamically (example mapping)
            try:
                from svision_plc_comm import PROTOCOL_PORTS

                port = PROTOCOL_PORTS.get(proto, 502)
                self.spn_plc_port.setValue(port)
            except:
                pass

            # Update UI info label
            info = {
                "Modbus TCP": "Modbus TCP (port 502)",
                "TCP Socket": "TCP Socket (port 2000)",
                "KUKA EthernetKRL": "KUKA EthernetKRL (port 54600)",
            }

            if hasattr(self, "lbl_proto_info"):
                self.lbl_proto_info.setText(info.get(proto, ""))

        except Exception as e:
            print("❌ Error:", e)

    def _plc_connect(self):
        import socket

        try:
            print("🔌 Connecting to PLC...")

            ip = self.edt_plc_ip.text().strip()
            port = int(self.spn_plc_port.value())

            # ✅ DIRECT SOCKET (NO CLASS)
            self._plc = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

            self._plc.connect((ip, port))
            self._plc.setblocking(False)
            print("✅ PLC CONNECTED")

            # ✅ UI
            self._plc_led.setStyleSheet("background-color: green; border-radius: 8px;")
            self.lbl_plc_status.setText(f"Connected to {ip}:{port}")

            self.btn_plc_con.setEnabled(False)
            self.btn_plc_dis.setEnabled(True)
            self.btn_send_now.setEnabled(True)

        except Exception as e:
            print("❌ Connection failed:", e)
            self._plc = None

            try:
                print("🔌 Connecting to PLC...")

                ip = self.edt_plc_ip.text().strip()
                port = self.spn_plc_port.value()

                # ✅ Create object FIRST
                plc_obj = TCPSocketComm(ip, port)

                print("PLC object created:", plc_obj)

                # ✅ Make sure it is valid
                if plc_obj is None:
                    print("❌ PLC object creation failed")
                    return

                # ✅ Assign to self AFTER success
                self._plc = plc_obj

                # ✅ Check signal exists
                if not hasattr(self._plc, "recv_signal"):
                    print("❌ recv_signal missing in TCPSocketComm")
                    return

                # ✅ Connect signal
                self._plc.recv_signal.connect(self._log_received)

                # ✅ Try connecting socket
                #ok = self._plc.connect()
                self._plc.connect()
                ok = True

                if ok:
                    self._plc.start_trigger_listener(self._on_plc_trigger)

                    self._plc_led.setStyleSheet(
                        "background-color: green; border-radius: 8px;"
                    )
                    self.lbl_plc_status.setText(f"Connected to {ip}:{port}")

                    self.btn_plc_con.setEnabled(False)
                    self.btn_plc_dis.setEnabled(True)
                    self.btn_send_now.setEnabled(True)

                    print("✅ PLC connected")

                else:
                    print("❌ TCP connection failed")
                    #self._plc = None  # ✅ IMPORTANT

            except Exception as e:
                print("❌ PLC connect error:", e)
                #self._plc = None

    def _plc_disconnect(self):
        try:
            if self._plc:
                self._plc.close()
                #self._plc = None

            print("🔌 PLC Disconnected")

            self._plc_led.setStyleSheet("color: red; font-size: 18px;")
            self.lbl_plc_status.setText("❌ Disconnected")

            self.btn_plc_con.setEnabled(True)
            self.btn_plc_dis.setEnabled(False)
            self.btn_send_now.setEnabled(False)

        except Exception as e:
            print("❌ Disconnect error:", e)
    
        try:
            print("📤 Send Now clicked")

            # ✅ Check PLC connection
            if not self._plc:
                print("❌ PLC not connected")
                return

            # ✅ Get values from UI
            x = float(self._plbls["X"].text()) if "X" in self._plbls else 0.0
            y = float(self._plbls["Y"].text()) if "Y" in self._plbls else 0.0
            z = float(self._plbls["Z"].text()) if "Z" in self._plbls else 0.0

            # ✅ Send to PLC
            success = self._plc.send_pose(x, y, z)

            if success:
                self.lbl_last_sent.setText(f"Last sent: X={x}, Y={y}, Z={z}")
                print("✅ Data sent to PLC")
            else:
                print("❌ Failed to send data")

        except Exception as e:
            print("❌ Send error:", e)
    
        def send_detection(self, x, y, z, rx, ry, rz, count=0):
            try:
                print("📡 Sending detection to PLC...")

                if not self._plc:
                    print("❌ PLC not connected")
                    return

                msg = f"{x:.2f},{y:.2f},{z:.2f},{count}\n"

                print("📤 Sending:", msg)

                self._plc.send(msg.encode())   # ✅ DIRECT SOCKET

                print("✅ SEND SUCCESS")

                self.txt_log.append(f"📤 {msg}")

            except Exception as e:
                print("❌ send error:", e)
    

    def _on_auto_toggled(self, checked):
        try:
            print(f"🔄 Auto-send toggled: {checked}")

            # Store state
            self._auto_send = checked

            # Optional UI feedback
            if checked:
                self.lbl_last_sent.setText("Auto-send enabled")
                print("✅ Auto-send ON")
            else:
                self.lbl_last_sent.setText("Auto-send disabled")
                print("❌ Auto-send OFF")

        except Exception as e:
            print("❌ Auto toggle error:", e)

    def _log_received(self, data, msg):
        try:
            hex_str = data.hex().upper()
            ascii_str = data.decode(errors="ignore")

            final_msg = f"{msg} | HEX: {hex_str} | ASCII: {ascii_str}"

            self.txt_recv_log.append(final_msg)

           # current = int(self.lbl_pkt_count.text().split(":")[-1])
           # current += 1
            current = int(self.lbl_recv_count.text().split(":")[-1])
            current += 1

            self.lbl_pkt_count.setText(f"Packets received: {current}")

        except Exception as e:
            print("UI log error:", e)
        is3d = getattr(self, "_is_3d", False)
        x = self._jf["X"].value()
        y = self._jf["Y"].value()
        r = self._jf["R"].value()
        z = self._jf["Z"].value() if is3d else 0.0
        w = self._jf["W"].value() if is3d else 0.0
        p = self._jf["P"].value() if is3d else 0.0
        # robot interface expects (x, y, z, roll=W, pitch=P, yaw=R)
        self._rob.move_pose(x, y, z, w, p, r, speed=self.spn_spd.value())

    def update_camera_detection(self, x, y, z, rx, ry, rz):
        try:
            x = float(x)
            y = float(y)
            rz = float(rz)

            print("✅ UI update:", x, y, z)

            # ✅ MUST match exact keys
            if "X" in self._cam_plbls:
                self._cam_plbls["X"].setText(f"{x:.2f}")

            if "Y" in self._cam_plbls:
                self._cam_plbls["Y"].setText(f"{y:.2f}")

            if "Yaw" in self._cam_plbls:
                self._cam_plbls["Yaw"].setText(f"{rz:.2f}")

            # ✅ FORCE 3D visible
            if hasattr(self, "_grp_3d_cam_pose"):
                self._grp_3d_cam_pose.setVisible(True)

        except Exception as e:
            print("❌ Camera update error:", e)
    def _send_now(self):
        try:
            print("📤 Send Now clicked")

            if not self._plc:
                print("❌ PLC not connected")
                return

            # ✅ Get values from UI
            x = float(self._cam_plbls["X"].text()) if "X" in self._cam_plbls else 0.0
            y = float(self._cam_plbls["Y"].text()) if "Y" in self._cam_plbls else 0.0
            z = 0.0

            # ✅ call main send function
            self.send_detection(x, y, z, 0.0, 0.0, 0.0, 0)

        except Exception as e:
            print("❌ Send Now error:", e)

    def send_detection(self, x, y, z, rx, ry, rz, count=0):
        try:
            print("📡 Sending detection to PLC...")

            if not self._plc:
                print("❌ PLC not connected")
                return

            msg = f"{x:.2f},{y:.2f},{z:.2f},{count}\n"

            print("📤 Sending:", msg)

            # ✅ DIRECT SEND (NO _sock)
            self._plc.send(msg.encode())

            print("✅ SEND SUCCESS")

            self.txt_log.append(f"📤 {msg}")

        except Exception as e:
            print("❌ send error:", e)

    def clear_camera_detection(self):
        try:
            print("🧹 Clearing camera detection UI...")

            # Reset 2D camera values
            for key in ["X", "Y", "Yaw"]:
                if key in self._cam_plbls:
                    self._cam_plbls[key].setText("--")

            # Reset 3D camera values
            for key in ["Z", "Rx", "Ry"]:
                if key in self._cam_plbls:
                    self._cam_plbls[key].setText("--")

            print("✅ Camera detection cleared")

        except Exception as e:
            print("❌ clear_camera_detection error:", e)

# ─────────────────────────────────────────────────────────────────────────────
# Settings Tab
# ─────────────────────────────────────────────────────────────────────────────


class SettingsTab(QWidget):
    gpu_changed = pyqtSignal(bool, str)  # (use_gpu, backend_label)
    def _connect(self):
        try:
            print("🔌 Connecting to Robot...")

            host = self.edt_host.text().strip()
            port = self.spn_port.value()

            self._rob.host = host
            self._rob.port = port

            self._rob.connect()

            print(f"✅ Robot connected to {host}:{port}")

        except Exception as e:
            print("❌ Robot connect error:", e)
            # emitted when user toggles GPU/CPU so main window can update the toolbar
    

    def __init__(
        self,
        detector: ObjectDetector,
        det_thread=None,
        cam: CameraThread = None,
        parent=None,
    ):
        super().__init__(parent)
        self._det = detector
        self._det_thread = det_thread  # DetectorThread — for set_use_gpu()
        self._cam = cam
        self._live_tab = None
        self._build()

    def _build(self):
        _outer = QVBoxLayout(self)
        _outer.setContentsMargins(0, 0, 0, 0)
        _scroll = QScrollArea()
        _scroll.setWidgetResizable(True)
        _scroll.setFrameShape(QFrame.NoFrame)
        _scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        _inner = QWidget()
        root = QVBoxLayout(_inner)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(10)

        # ── GPU / CPU Acceleration ────────────────────────────────────
        from svision_gpu import get_gpu_info

        self._gpu_info = get_gpu_info()

        gg = QGroupBox("Processing Acceleration")
        ggl = QVBoxLayout(gg)

        # Status row — GPU name / availability
        status_row = QHBoxLayout()
        self._lbl_gpu_led = QLabel("●")
        self._lbl_gpu_led.setFont(QFont("Arial", 14))
        gpu_ok = self._gpu_info.available
        led_color = "#1a7f37" if gpu_ok else "#8c959f"
        self._lbl_gpu_led.setStyleSheet(f"color:{led_color}")
        status_row.addWidget(self._lbl_gpu_led)

        self._lbl_gpu_name = QLabel(self._gpu_info.details)
        self._lbl_gpu_name.setWordWrap(True)
        self._lbl_gpu_name.setStyleSheet(
            f"color:{'#1a7f37' if gpu_ok else '#cf222e'};"
            "font-size:11px;font-weight:600"
        )
        status_row.addWidget(self._lbl_gpu_name, 1)

        btn_redetect = QPushButton("🔍 Re-detect")
        btn_redetect.setFixedWidth(120)
        btn_redetect.setToolTip(
            "Scan for GPU again (plug in eGPU or after driver install)"
        )
        btn_redetect.clicked.connect(self._redetect_gpu)
        status_row.addWidget(btn_redetect)
        ggl.addLayout(status_row)

        # Radio buttons — CPU / GPU
        radio_row = QHBoxLayout()
        self.rdo_cpu = QRadioButton("CPU  (always available)")
        self.rdo_gpu = QRadioButton("GPU  (CUDA acceleration)")
        self.rdo_cpu.setChecked(True)  # default: CPU
        self.rdo_gpu.setEnabled(gpu_ok)
        if not gpu_ok:
            self.rdo_gpu.setToolTip(
                "No CUDA GPU detected.\n"
                "Install CUDA-enabled OpenCV:  pip install opencv-contrib-python\n"
                "Or install PyTorch CUDA:       pip install torch --index-url "
                "https://download.pytorch.org/whl/cu121"
            )
        radio_row.addWidget(self.rdo_cpu)
        radio_row.addWidget(self.rdo_gpu)
        radio_row.addStretch()
        ggl.addLayout(radio_row)

        # Active backend label
        self._lbl_active_be = QLabel("Active: CPU")
        self._lbl_active_be.setStyleSheet("color:#57606a;font-size:11px")
        ggl.addWidget(self._lbl_active_be)

        # Apply button
        btn_apply_gpu = QPushButton("✔  Apply GPU/CPU Setting")
        btn_apply_gpu.setObjectName("g")
        btn_apply_gpu.clicked.connect(self._apply_gpu)
        ggl.addWidget(btn_apply_gpu)

        root.addWidget(gg)

        # ── Pixel scale ───────────────────────────────────────────────
        cal = QGroupBox("Pixel Scale  (mm per pixel)")
        cl = QHBoxLayout(cal)
        cl.addWidget(QLabel("mm / px:"))
        self.spn_mmpx = QDoubleSpinBox()
        self.spn_mmpx.setRange(0.000001, 10.0)
        self.spn_mmpx.setDecimals(6)
        self.spn_mmpx.setValue(self._det.mm_per_pixel)
        cl.addWidget(self.spn_mmpx)
        btn_load = QPushButton("Load calibration.json")
        cl.addWidget(btn_load)
        self.btn_apply = QPushButton("Apply")
        cl.addWidget(self.btn_apply)
        cl.addStretch()
        root.addWidget(cal)

        # ── Coordinate frame ──────────────────────────────────────────
        cf = QGroupBox("Coordinate Frame  (camera → robot/world mapping)")
        cfl = QGridLayout(cf)
        cfl.setColumnStretch(0, 0)  # label: natural width
        cfl.setColumnStretch(1, 0)  # spinbox: natural width
        cfl.setColumnStretch(2, 1)  # empty absorber: takes all leftover space
        cfl.setColumnMinimumWidth(1, 120)

        # Diagram label
        diag = QLabel(
            '<pre style="color:#0969da;font-size:11px">'
            "  Camera image:           Robot / World:\n"
            "  ┌──→ u (col)            Y ↑\n"
            "  │                         │\n"
            "  ↓ v (row)            ──── O ────→ X\n"
            "\n"
            "  Set origin O and rotation so X,Y match your robot.</pre>"
        )
        cfl.addWidget(diag, 0, 0, 1, 4)

        # Origin
        cfl.addWidget(QLabel("Origin X (0=left … 0.5=centre … 1=right):"), 1, 0)
        self.spn_ox = QDoubleSpinBox()
        self.spn_ox.setRange(0.0, 1.0)
        self.spn_ox.setDecimals(3)
        self.spn_ox.setValue(self._det.origin_x_frac)
        self.spn_ox.setSingleStep(0.05)
        self.spn_ox.setToolTip(
            "Fraction of image width for world origin (0.5 = centre)"
        )
        cfl.addWidget(self.spn_ox, 1, 1)

        cfl.addWidget(QLabel("Origin Y (0=top … 0.5=centre … 1=bottom):"), 2, 0)
        self.spn_oy = QDoubleSpinBox()
        self.spn_oy.setRange(0.0, 1.0)
        self.spn_oy.setDecimals(3)
        self.spn_oy.setValue(self._det.origin_y_frac)
        self.spn_oy.setSingleStep(0.05)
        self.spn_oy.setToolTip(
            "Fraction of image height for world origin (0.5 = centre)"
        )
        cfl.addWidget(self.spn_oy, 2, 1)

        # Rotation
        cfl.addWidget(QLabel("Frame rotation (°):"), 3, 0)
        self.spn_angle = QDoubleSpinBox()
        self.spn_angle.setRange(-180.0, 180.0)
        self.spn_angle.setDecimals(1)
        self.spn_angle.setValue(self._det.frame_angle_deg)
        self.spn_angle.setToolTip(
            "CCW rotation from camera X to robot X\n"
            "0° = camera right is robot +X\n"
            "90° = camera down is robot +X\n"
            "-90° = camera up is robot +X"
        )
        cfl.addWidget(self.spn_angle, 3, 1)

        # Flip
        self.chk_flipx = QCheckBox("Flip X  (robot X = −camera X)")
        self.chk_flipy = QCheckBox("Flip Y  (robot Y = −camera Y)")
        self.chk_flipx.setChecked(self._det.flip_x)
        self.chk_flipy.setChecked(self._det.flip_y)
        self.chk_flipx.setToolTip(
            "Check if robot +X points opposite to camera +X\n"
            "(common when camera is mounted upside-down)"
        )
        self.chk_flipy.setToolTip(
            "Check if robot +Y points up in the image\n"
            "(camera Y goes down; robot Y often goes up)"
        )
        cfl.addWidget(self.chk_flipx, 4, 0, 1, 2)
        cfl.addWidget(self.chk_flipy, 5, 0, 1, 2)

        self.btn_apply_frame = QPushButton("Apply Coordinate Frame")
        self.btn_apply_frame.setObjectName("g")
        cfl.addWidget(self.btn_apply_frame, 6, 0, 1, 2)

        hint = QLabel(
            "<small><b>How to align:</b><br>"
            "1. Start camera → look at Live View axes (red=X, green=Y, white dot=origin).<br>"
            "2. Move origin fractions until O(0,0) is at your robot reference point.<br>"
            "3. Adjust rotation until red X arrow points in your robot +X direction.<br>"
            "4. Use Flip Y if robot Y goes opposite to camera Y (usually needed).</small>"
        )
        hint.setWordWrap(True)
        hint.setObjectName("v")
        cfl.addWidget(hint, 7, 0, 1, 4)
        root.addWidget(cf)

        # ── Stereo Camera Parameters ───────────────────────────────────
        sg = QGroupBox("Stereo Camera  (pypylon-stereo backend)")
        sgl = QGridLayout(sg)
        sgl.setColumnStretch(0, 0)  # left labels: natural width
        sgl.setColumnStretch(1, 0)  # left spinboxes: natural width
        sgl.setColumnStretch(2, 0)  # right labels: natural width
        sgl.setColumnStretch(3, 0)  # right spinboxes: natural width
        sgl.setColumnStretch(4, 1)  # empty absorber: takes all leftover space
        sgl.setColumnMinimumWidth(0, 160)
        sgl.setColumnMinimumWidth(1, 120)
        sgl.setColumnMinimumWidth(2, 160)
        sgl.setColumnMinimumWidth(3, 120)
        sgl.setHorizontalSpacing(14)

        sgl.addWidget(
            QLabel(
                "<small><b>Measure these from your physical camera rig or stereo calibration.</b><br>"
                "Baseline = distance between left & right lens optical axes.<br>"
                "Focal length = from camera datasheet or single-camera calibration.</small>"
            ),
            0,
            0,
            1,
            4,
        )

        # Baseline
        sgl.addWidget(QLabel("Baseline (mm):"), 1, 0)
        self.spn_baseline = QDoubleSpinBox()
        self.spn_baseline.setRange(1.0, 1000.0)
        self.spn_baseline.setDecimals(2)
        self.spn_baseline.setValue(60.0)
        self.spn_baseline.setToolTip(
            "Physical distance (mm) between left and right camera lens centres.\n"
            "Measure with a ruler or take from mechanical drawing.\n"
            "Typical compact stereo rigs: 40–120 mm."
        )
        sgl.addWidget(self.spn_baseline, 1, 1)

        # Focal length fx
        sgl.addWidget(QLabel("Focal length fx (px):"), 2, 0)
        self.spn_fx = QDoubleSpinBox()
        self.spn_fx.setRange(10.0, 100000.0)
        self.spn_fx.setDecimals(1)
        self.spn_fx.setValue(1000.0)
        self.spn_fx.setToolTip(
            "Camera focal length in pixels (horizontal).\n"
            "From datasheet: fx = f_mm × sensor_width_px / sensor_width_mm\n"
            "Or from Camera Cal tab after single-camera calibration (K[0,0])."
        )
        sgl.addWidget(self.spn_fx, 2, 1)

        sgl.addWidget(QLabel("Focal length fy (px):"), 3, 0)
        self.spn_fy = QDoubleSpinBox()
        self.spn_fy.setRange(10.0, 100000.0)
        self.spn_fy.setDecimals(1)
        self.spn_fy.setValue(1000.0)
        self.spn_fy.setToolTip(
            "Camera focal length in pixels (vertical). Usually ≈ fx."
        )
        sgl.addWidget(self.spn_fy, 3, 1)

        # Principal point
        sgl.addWidget(QLabel("Principal point cx (px):"), 4, 0)
        self.spn_cx = QDoubleSpinBox()
        self.spn_cx.setRange(0.0, 10000.0)
        self.spn_cx.setDecimals(1)
        self.spn_cx.setValue(0.0)
        self.spn_cx.setToolTip(
            "Camera optical centre X in pixels. 0 = auto (image centre)."
        )
        sgl.addWidget(self.spn_cx, 4, 1)

        sgl.addWidget(QLabel("Principal point cy (px):"), 5, 0)
        self.spn_cy = QDoubleSpinBox()
        self.spn_cy.setRange(0.0, 10000.0)
        self.spn_cy.setDecimals(1)
        self.spn_cy.setValue(0.0)
        self.spn_cy.setToolTip(
            "Camera optical centre Y in pixels. 0 = auto (image centre)."
        )
        sgl.addWidget(self.spn_cy, 5, 1)

        # Camera device indices
        sgl.addWidget(QLabel("Left camera index:"), 2, 2)
        self.spn_cam_left = QSpinBox()
        self.spn_cam_left.setRange(0, 15)
        self.spn_cam_left.setValue(0)
        self.spn_cam_left.setToolTip(
            "Device index of the LEFT camera in the Basler device list.\n"
            "Use Pylon Viewer to check which index is left/right."
        )
        sgl.addWidget(self.spn_cam_left, 2, 3)

        sgl.addWidget(QLabel("Right camera index:"), 3, 2)
        self.spn_cam_right = QSpinBox()
        self.spn_cam_right.setRange(0, 15)
        self.spn_cam_right.setValue(1)
        self.spn_cam_right.setToolTip("Device index of the RIGHT camera.")
        sgl.addWidget(self.spn_cam_right, 3, 3)

        # Stereo calibration from file pairs
        sgl.addWidget(QLabel("Auto-calibrate:"), 4, 2)
        self.btn_stereo_cal = QPushButton("📐  From Image Pairs…")
        self.btn_stereo_cal.setToolTip(
            "Load matched left/right checkerboard image pairs.\n"
            "Runs cv2.stereoCalibrate and fills Baseline, fx, fy, cx, cy."
        )
        sgl.addWidget(self.btn_stereo_cal, 4, 3)

        self.btn_apply_stereo = QPushButton("✔  Apply Stereo Params")
        self.btn_apply_stereo.setObjectName("g")
        sgl.addWidget(self.btn_apply_stereo, 6, 0, 1, 4)

        self.lbl_stereo_status = QLabel("Not applied")
        self.lbl_stereo_status.setStyleSheet("color:#656d76;font-size:11px")
        sgl.addWidget(self.lbl_stereo_status, 7, 0, 1, 4)

        root.addWidget(sg)

        # ── Camera Trigger Settings ───────────────────────────────────
        tg = QGroupBox("Camera Trigger  (GigE / GenICam)")
        tgl = QGridLayout(tg)
        tgl.setSpacing(8)
        tgl.setColumnStretch(0, 0)
        tgl.setColumnStretch(1, 0)
        tgl.setColumnStretch(2, 0)
        tgl.setColumnStretch(3, 0)
        tgl.setColumnStretch(4, 1)  # absorber

        tgl.addWidget(QLabel("Trigger Mode:"), 0, 0)
        self.cmb_trig_mode = QComboBox()
        self.cmb_trig_mode.addItems(["FreeRun", "Hardware", "Software"])
        self.cmb_trig_mode.setFixedWidth(120)
        self.cmb_trig_mode.setToolTip(
            "FreeRun: camera runs continuously\n"
            "Hardware: trigger on digital input line (hardwire)\n"
            "Software: PLC / UI sends one trigger per frame"
        )
        tgl.addWidget(self.cmb_trig_mode, 0, 1)

        tgl.addWidget(QLabel("Trigger Source:"), 0, 2)
        self.cmb_trig_src = QComboBox()
        self.cmb_trig_src.addItems(["Line1", "Line2", "Line3", "Line4"])
        self.cmb_trig_src.setFixedWidth(100)
        self.cmb_trig_src.setToolTip("Hardware digital input line (I/O connector)")
        tgl.addWidget(self.cmb_trig_src, 0, 3)

        tgl.addWidget(QLabel("Trigger Activation:"), 1, 0)
        self.cmb_trig_act = QComboBox()
        self.cmb_trig_act.addItems(
            ["RisingEdge", "FallingEdge", "AnyEdge", "LevelHigh", "LevelLow"]
        )
        self.cmb_trig_act.setFixedWidth(120)
        self.cmb_trig_act.setToolTip("Edge / level that fires the trigger")
        tgl.addWidget(self.cmb_trig_act, 1, 1)

        self.btn_apply_trigger = QPushButton("Apply Trigger")
        self.btn_apply_trigger.setObjectName("b")
        self.btn_apply_trigger.setFixedWidth(120)
        tgl.addWidget(self.btn_apply_trigger, 1, 2)

        self.btn_soft_trig = QPushButton("▶  Fire Now")
        self.btn_soft_trig.setObjectName("y")
        self.btn_soft_trig.setFixedWidth(100)
        self.btn_soft_trig.setToolTip("Send one software trigger to the camera")
        tgl.addWidget(self.btn_soft_trig, 1, 3)

        # Trigger delay row
        tgl.addWidget(QLabel("Trigger Delay:"), 2, 0)
        self.spn_trig_delay = QDoubleSpinBox()
        self.spn_trig_delay.setRange(0, 60000)
        self.spn_trig_delay.setDecimals(0)
        self.spn_trig_delay.setValue(80)
        self.spn_trig_delay.setSuffix(" ms")
        self.spn_trig_delay.setFixedWidth(120)
        self.spn_trig_delay.setToolTip(
            "Delay between trigger signal reception and sending detection result.\n"
            "0 ms = immediate  |  max 60 000 ms (60 s)"
        )
        tgl.addWidget(self.spn_trig_delay, 2, 1)
        self._lbl_delay_s = QLabel("= 0.080 s")
        self._lbl_delay_s.setStyleSheet("color:#656d76;font-size:11px")
        tgl.addWidget(self._lbl_delay_s, 2, 2)
        self.spn_trig_delay.valueChanged.connect(
            lambda v: self._lbl_delay_s.setText(f"= {v/1000:.3f} s")
        )

        trig_hint = QLabel(
            "💡  Hardware mode: wire PLC output to camera Line1 (opto-isolated input).\n"
            "    Software mode: PLC sends TR packet — SVision fires one grab per packet.\n"
            "    FreeRun: continuous acquisition (default, no wiring needed)."
        )
        trig_hint.setStyleSheet("color:#656d76;font-size:11px")
        trig_hint.setWordWrap(True)
        tgl.addWidget(trig_hint, 3, 0, 1, 5)

        # disable source/activation when not in Hardware mode
        def _trig_mode_changed(text):
            hw = text == "Hardware"
            sw = text == "Software"
            self.cmb_trig_src.setEnabled(hw)
            self.cmb_trig_act.setEnabled(hw)
            self.btn_soft_trig.setEnabled(sw)

        self.cmb_trig_mode.currentTextChanged.connect(_trig_mode_changed)
        _trig_mode_changed(self.cmb_trig_mode.currentText())

        root.addWidget(tg)

        # ── License Information ───────────────────────────────────────
        from svision_license import validate, format_machine_id, LicenseStatus

        lic = validate()
        mid = format_machine_id()

        lg = QGroupBox("License Information")
        lgl = QVBoxLayout(lg)
        lgl.setSpacing(6)

        # Status badge — light-theme colors
        status_row = QHBoxLayout()
        status_colors = {
            LicenseStatus.OK: ("#d1f8d9", "#1a7f37", "✅  ACTIVE"),
            LicenseStatus.TRIAL: ("#fff8c5", "#9a6700", "⏳  TRIAL"),
            LicenseStatus.EXPIRED: ("#ffe4e4", "#cf222e", "❌  EXPIRED"),
            LicenseStatus.WRONG_MACHINE: ("#ffe4e4", "#cf222e", "⚠  WRONG MACHINE"),
            LicenseStatus.INVALID: ("#ffe4e4", "#cf222e", "⚠  INVALID"),
            LicenseStatus.NOT_FOUND: ("#fff3d1", "#bc4c00", "📋  NOT ACTIVATED"),
        }
        bg, fg, badge_txt = status_colors.get(
            lic.status, ("#eaeef2", "#57606a", lic.status.upper())
        )
        lbl_badge = QLabel(badge_txt)
        lbl_badge.setFont(QFont("Segoe UI", 11, QFont.Bold))
        lbl_badge.setAlignment(Qt.AlignCenter)
        lbl_badge.setFixedHeight(34)
        lbl_badge.setStyleSheet(
            f"background:{bg};color:{fg};border:2px solid {fg};"
            "border-radius:6px;padding:4px 16px;font-weight:800"
        )
        status_row.addWidget(lbl_badge)
        status_row.addStretch()
        lgl.addLayout(status_row)

        # Info grid — wrap in a container so it doesn't fill full window width
        grid_container = QWidget()
        grid_container.setMaximumWidth(700)
        grid = QGridLayout(grid_container)
        grid.setSpacing(6)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnMinimumWidth(0, 100)
        grid.setColumnMinimumWidth(1, 300)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)

        def _info_row(row, label, value, value_color="#1f2328"):
            lbl = QLabel(label)
            lbl.setStyleSheet("color:#57606a;font-size:12px")
            val = QLabel(str(value))
            val.setFont(QFont("Consolas", 11, QFont.Bold))
            val.setStyleSheet(f"color:{value_color};font-size:12px")
            val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            val.setWordWrap(True)
            grid.addWidget(lbl, row, 0)
            grid.addWidget(val, row, 1)
            return val

        _info_row(0, "Customer:", lic.customer or "—")
        _info_row(1, "Type:", lic.type.upper() if lic.type else "—")
        _info_row(2, "Issued:", str(lic.issued) if lic.issued else "—")
        exp_color = (
            "#1a7f37"
            if lic.days_left > 30
            else "#9a6700" if lic.days_left > 0 else "#cf222e"
        )
        exp_val = (
            f"{lic.expires}  ({lic.days_left} days remaining)"
            if lic.expires
            else "Perpetual — never expires"
        )
        _info_row(3, "Expires:", exp_val, exp_color)

        # Machine ID row with copy button
        mid_lbl = QLabel("Machine ID:")
        mid_lbl.setStyleSheet("color:#57606a;font-size:12px")
        mid_edt = QLineEdit(mid)
        mid_edt.setReadOnly(True)
        mid_edt.setFont(QFont("Consolas", 11, QFont.Bold))
        mid_edt.setStyleSheet(
            "background:#f0f6ff;color:#0969da;border:1px solid #0969da;"
            "border-radius:4px;padding:4px 8px;font-size:12px"
        )
        mid_edt.setMinimumWidth(180)
        mid_edt.setMaximumWidth(280)
        btn_copy_mid = QPushButton("📋")
        btn_copy_mid.setFixedWidth(34)
        btn_copy_mid.setFixedHeight(28)
        btn_copy_mid.setToolTip("Copy Machine ID")
        btn_copy_mid.clicked.connect(lambda: QApplication.clipboard().setText(mid))
        mid_row2 = QHBoxLayout()
        mid_row2.addWidget(mid_edt)
        mid_row2.addWidget(btn_copy_mid)
        grid.addWidget(mid_lbl, 4, 0)
        grid.addLayout(mid_row2, 4, 1)

        # Features
        feat_str = ",  ".join(lic.features) if lic.features else "—"
        _info_row(5, "Features:", feat_str, "#0969da")

        lgl.addWidget(grid_container)

        # Action buttons
        lic_btn_row = QHBoxLayout()
        btn_browse_lic = QPushButton("📂  Load License File (svision.lic)")
        btn_browse_lic.setObjectName("b")
        btn_browse_lic.clicked.connect(self._load_license_file)
        lic_btn_row.addWidget(btn_browse_lic)
        lic_btn_row.addStretch()
        lgl.addLayout(lic_btn_row)

        root.addWidget(lg)
        root.addStretch()
        _scroll.setWidget(_inner)
        _outer.addWidget(_scroll)

        btn_load.clicked.connect(self._load_cal)
        self.btn_apply.clicked.connect(self._apply_scale)
        self.btn_apply_frame.clicked.connect(self._apply_frame)
        self.btn_apply_stereo.clicked.connect(self._apply_stereo)
        self.btn_stereo_cal.clicked.connect(self._run_stereo_calibration)
        self.btn_apply_trigger.clicked.connect(self._apply_trigger)
        self.btn_soft_trig.clicked.connect(self._fire_soft_trigger)
        # keep fy in sync with fx unless user changes it manually
        self.spn_fx.valueChanged.connect(
            lambda v: (
                self.spn_fy.setValue(v)
                if abs(self.spn_fy.value() - self.spn_fx.value()) < 2
                else None
            )
        )

    # ── Camera trigger slots ──────────────────────────────────────────

    def _apply_trigger(self):
        """Write trigger settings to the camera."""
        if not self._cam:
            return
        mode = self.cmb_trig_mode.currentText()
        src = self.cmb_trig_src.currentText()
        act = self.cmb_trig_act.currentText()
        self._cam.set_trigger_mode(mode, src, act)

    def _fire_soft_trigger(self):
        """Execute one software trigger on the camera."""
        if self._cam:
            self._cam.software_trigger()

    # ── GPU / CPU slots ───────────────────────────────────────────────

    def _redetect_gpu(self):
        """Re-probe GPU (e.g. after driver install) and refresh the UI."""
        from svision_gpu import get_gpu_info

        self._gpu_info = get_gpu_info(force_refresh=True)
        gpu_ok = self._gpu_info.available
        led_color = "#1a7f37" if gpu_ok else "#8c959f"
        txt_color = "#1a7f37" if gpu_ok else "#cf222e"
        self._lbl_gpu_led.setStyleSheet(f"color:{led_color}")
        self._lbl_gpu_name.setText(self._gpu_info.details)
        self._lbl_gpu_name.setStyleSheet(
            f"color:{txt_color};font-size:11px;font-weight:600"
        )
        self.rdo_gpu.setEnabled(gpu_ok)
        if not gpu_ok:
            self.rdo_cpu.setChecked(True)

    def _apply_gpu(self):
        """Apply GPU/CPU selection to the DetectorThread."""
        use_gpu = self.rdo_gpu.isChecked()
        if self._det_thread is not None:
            self._det_thread.set_use_gpu(use_gpu)
        label = self._det.active_backend
        self._lbl_active_be.setText(f"Active: {label}")
        self.gpu_changed.emit(use_gpu, label)

    # ── calibration / scale slots ─────────────────────────────────────

    def _load_cal(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Load Cal", "calibration.json", "JSON (*.json)"
        )
        if not p:
            return
        try:
            with open(p) as f:
                data = json.load(f)
            v = float(data.get("mm_per_pixel", 0))
            if v > 0:
                self.spn_mmpx.setValue(v)
            if "origin_x_frac" in data:
                self.spn_ox.setValue(data["origin_x_frac"])
            if "origin_y_frac" in data:
                self.spn_oy.setValue(data["origin_y_frac"])
            if "frame_angle_deg" in data:
                self.spn_angle.setValue(data["frame_angle_deg"])
            if "flip_x" in data:
                self.chk_flipx.setChecked(data["flip_x"])
            if "flip_y" in data:
                self.chk_flipy.setChecked(data["flip_y"])
            # stereo params
            if "stereo_baseline_mm" in data:
                self.spn_baseline.setValue(data["stereo_baseline_mm"])
            if "stereo_fx" in data:
                self.spn_fx.setValue(data["stereo_fx"])
            if "stereo_fy" in data:
                self.spn_fy.setValue(data["stereo_fy"])
            if "stereo_cx" in data:
                self.spn_cx.setValue(data["stereo_cx"])
            if "stereo_cy" in data:
                self.spn_cy.setValue(data["stereo_cy"])
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _load_license_file(self):
        import shutil
        from svision_license import _lic_path

        src, _ = QFileDialog.getOpenFileName(
            self, "Load License", "", "License (svision.lic);;All Files (*)"
        )
        if not src:
            return
        dest = str(_lic_path())
        try:
            if os.path.normcase(src) == os.path.normcase(dest):
                QMessageBox.information(
                    self, "License", "This is already the active license file."
                )
                return
            shutil.copy(src, dest)
            QMessageBox.information(
                self,
                "License Installed",
                "License file installed.\nPlease restart SVision for it to take effect.",
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _apply_scale(self):
        v = self.spn_mmpx.value()
        self._det.mm_per_pixel = v
        if self._live_tab is not None:
            self._live_tab.lbl_mmpx.setText(f"{v:.6f}")
        QMessageBox.information(self, "Applied", f"mm_per_pixel = {v:.6f}")

    def _apply_frame(self):
        self._det.origin_x_frac = self.spn_ox.value()
        self._det.origin_y_frac = self.spn_oy.value()
        self._det.frame_angle_deg = self.spn_angle.value()
        self._det.flip_x = self.chk_flipx.isChecked()
        self._det.flip_y = self.chk_flipy.isChecked()
        # save to calibration.json
        try:
            data = {}
            if os.path.isfile("calibration.json"):
                with open("calibration.json") as f:
                    data = json.load(f)
            data.update(
                {
                    "mm_per_pixel": self._det.mm_per_pixel,
                    "origin_x_frac": self._det.origin_x_frac,
                    "origin_y_frac": self._det.origin_y_frac,
                    "frame_angle_deg": self._det.frame_angle_deg,
                    "flip_x": self._det.flip_x,
                    "flip_y": self._det.flip_y,
                    "stereo_baseline_mm": self.spn_baseline.value(),
                    "stereo_fx": self.spn_fx.value(),
                    "stereo_fy": self.spn_fy.value(),
                    "stereo_cx": self.spn_cx.value(),
                    "stereo_cy": self.spn_cy.value(),
                }
            )
            with open("calibration.json", "w") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass
        QMessageBox.information(
            self,
            "Coordinate Frame Applied",
            f"Origin: ({self._det.origin_x_frac:.2f}, {self._det.origin_y_frac:.2f})\n"
            f"Rotation: {self._det.frame_angle_deg:.1f}°\n"
            f"Flip X: {self._det.flip_x}   Flip Y: {self._det.flip_y}\n\n"
            "Saved to calibration.json",
        )

    def sync_from_live_view(self, angle: float, flip_x: bool, flip_y: bool):
        """Update Settings tab spinboxes when Live View dial/checkboxes change."""
        self.spn_angle.blockSignals(True)
        self.chk_flipx.blockSignals(True)
        self.chk_flipy.blockSignals(True)
        self.spn_angle.setValue(angle)
        self.chk_flipx.setChecked(flip_x)
        self.chk_flipy.setChecked(flip_y)
        self.spn_angle.blockSignals(False)
        self.chk_flipx.blockSignals(False)
        self.chk_flipy.blockSignals(False)

    def _apply_stereo(self):
        bl = self.spn_baseline.value()
        fx = self.spn_fx.value()
        fy = self.spn_fy.value()
        cx = self.spn_cx.value()
        cy = self.spn_cy.value()

        # Push to camera thread (used for disparity→depth conversion)
        if self._cam is not None:
            self._cam.stereo_baseline_mm = bl
            self._cam.stereo_focal_px = fx  # camera uses single focal value

        # Push to detector (used for 3-D back-projection in plane fitting)
        self._det.cam_fx = fx
        self._det.cam_fy = fy
        self._det.cam_cx = cx  # 0 = auto (image centre)
        self._det.cam_cy = cy

        # Save to calibration.json
        try:
            data = {}
            if os.path.isfile("calibration.json"):
                with open("calibration.json") as f:
                    data = json.load(f)
            data.update(
                {
                    "stereo_baseline_mm": bl,
                    "stereo_fx": fx,
                    "stereo_fy": fy,
                    "stereo_cx": cx,
                    "stereo_cy": cy,
                }
            )
            with open("calibration.json", "w") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

        self.lbl_stereo_status.setText(
            f"Applied  baseline={bl:.1f} mm   fx={fx:.0f} fy={fy:.0f}   "
            f'cx={"auto" if cx == 0 else f"{cx:.0f}"}  '
            f'cy={"auto" if cy == 0 else f"{cy:.0f}"}'
        )
        self.lbl_stereo_status.setStyleSheet("color:#1a7f37;font-size:11px")

    def _run_stereo_calibration(self):
        """
        Load matched left/right checkerboard image pairs, run stereoCalibrate,
        extract baseline + intrinsics, fill the spinboxes.
        """
        # ── ask user for board size ───────────────────────────────────
        from PyQt5.QtWidgets import QInputDialog

        cols, ok1 = QInputDialog.getInt(
            self, "Stereo Calibration", "Inner corners per row (cols):", 9, 3, 30
        )
        if not ok1:
            return
        rows, ok2 = QInputDialog.getInt(
            self, "Stereo Calibration", "Inner corners per column (rows):", 6, 3, 30
        )
        if not ok2:
            return
        sq_mm, ok3 = QInputDialog.getDouble(
            self, "Stereo Calibration", "Square size (mm):", 25.0, 1.0, 500.0, 1
        )
        if not ok3:
            return

        # ── pick left images then right images ────────────────────────
        left_files, _ = QFileDialog.getOpenFileNames(
            self,
            "LEFT camera images (checkerboard)",
            "",
            "Images (*.png *.jpg *.bmp *.tiff)",
        )
        if not left_files:
            return
        right_files, _ = QFileDialog.getOpenFileNames(
            self,
            "RIGHT camera images (same pairs as left)",
            "",
            "Images (*.png *.jpg *.bmp *.tiff)",
        )
        if not right_files or len(right_files) != len(left_files):
            QMessageBox.warning(
                self,
                "Stereo Cal",
                f"Left images: {len(left_files)}  "
                f"Right images: {len(right_files)}\n"
                "Must be equal and in the same order.",
            )
            return

        # ── detect corners ────────────────────────────────────────────
        pattern = (cols, rows)
        obj_pt = np.zeros((cols * rows, 3), np.float32)
        obj_pt[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq_mm

        obj_pts, left_pts, right_pts = [], [], []
        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_NORMALIZE_IMAGE
            + cv2.CALIB_CB_FAST_CHECK
        )
        for lf, rf in zip(left_files, right_files):
            lg = cv2.cvtColor(cv2.imread(lf), cv2.COLOR_BGR2GRAY)
            rg = cv2.cvtColor(cv2.imread(rf), cv2.COLOR_BGR2GRAY)
            ok_l, cl = cv2.findChessboardCorners(lg, pattern, flags)
            ok_r, cr = cv2.findChessboardCorners(rg, pattern, flags)
            if not ok_l or not ok_r:
                continue
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            cl = cv2.cornerSubPix(lg, cl, (11, 11), (-1, -1), crit)
            cr = cv2.cornerSubPix(rg, cr, (11, 11), (-1, -1), crit)
            obj_pts.append(obj_pt)
            left_pts.append(cl)
            right_pts.append(cr)

        if len(obj_pts) < 5:
            QMessageBox.warning(
                self,
                "Stereo Cal",
                f"Only {len(obj_pts)} valid pairs found (need ≥ 5).\n"
                "Check image quality and board size.",
            )
            return

        ih, iw = lg.shape
        img_size = (iw, ih)

        # ── run calibration ───────────────────────────────────────────
        try:
            flags_cal = cv2.CALIB_FIX_ASPECT_RATIO
            _, K1, _, _, _, _, T, _, _ = cv2.stereoCalibrate(
                obj_pts,
                left_pts,
                right_pts,
                None,
                None,
                None,
                None,
                img_size,
                flags=flags_cal,
                criteria=(
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    100,
                    1e-5,
                ),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Stereo Cal", f"Calibration failed:\n{exc}")
            return

        # ── extract parameters ────────────────────────────────────────
        baseline_mm = float(np.linalg.norm(T))
        fx = float(K1[0, 0])
        fy = float(K1[1, 1])
        cx = float(K1[0, 2])
        cy = float(K1[1, 2])

        # Fill UI
        self.spn_baseline.setValue(round(baseline_mm, 2))
        self.spn_fx.setValue(round(fx, 1))
        self.spn_fy.setValue(round(fy, 1))
        self.spn_cx.setValue(round(cx, 1))
        self.spn_cy.setValue(round(cy, 1))

        QMessageBox.information(
            self,
            "Stereo Calibration Complete",
            f"Pairs used: {len(obj_pts)} / {len(left_files)}\n\n"
            f"Baseline  : {baseline_mm:.2f} mm\n"
            f"fx = {fx:.1f} px    fy = {fy:.1f} px\n"
            f"cx = {cx:.1f} px    cy = {cy:.1f} px\n\n"
            'Click "Apply Stereo Params" to activate.',
        )

    def set_cam(self, cam: CameraThread):
        self._cam = cam

    def set_live_tab(self, tab):
        self._live_tab = tab


# ─────────────────────────────────────────────────────────────────────────────
# Live Board Detector  — background thread, updated from calibrate_camera.py
# Runs findChessboardCorners on a half-resolution copy so the UI never hangs.
# The result (found, corners) is polled by the main thread's preview timer.
# ─────────────────────────────────────────────────────────────────────────────


class LiveBoardDetector:
    """Background worker that detects a checkerboard in submitted frames."""

    _DETECT_SCALE = 0.5
    _PAD = 30  # white border added before detection
    _FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    def __init__(self):
        self.cols = 7
        self.rows = 7
        self._job = None
        self._result = (False, None)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_board(self, cols, rows):
        with self._lock:
            self.cols, self.rows = cols, rows

    def submit(self, gray, iw, ih):
        with self._lock:
            self._job = (gray.copy(), iw, ih)
        self._event.set()

    def get_result(self):
        with self._lock:
            return self._result

    def stop(self):
        self._stop.set()
        self._event.set()

    def _run(self):
        HAS_SB = hasattr(cv2, "findChessboardCornersSB")
        SB_EX = getattr(cv2, "CALIB_CB_EXHAUSTIVE", 16)
        PAD = self._PAD
        while not self._stop.is_set():
            if not self._event.wait(timeout=0.05):
                continue
            self._event.clear()
            with self._lock:
                job = self._job
                cols = self.cols
                rows = self.rows
            if job is None:
                continue
            gray, iw, ih = job
            dw = max(320, int(iw * self._DETECT_SCALE))
            dh = max(240, int(ih * self._DETECT_SCALE))
            g_s = cv2.resize(gray, (dw, dh), interpolation=cv2.INTER_LINEAR)
            # White border helps boards that touch the image edge
            g_p = cv2.copyMakeBorder(
                g_s, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255
            )
            pat = (cols, rows)
            found, corners = False, None

            if HAS_SB:
                try:
                    found, corners = cv2.findChessboardCornersSB(
                        g_p, pat, cv2.CALIB_CB_NORMALIZE_IMAGE | SB_EX
                    )
                except Exception:
                    found = False

            if not found:
                for g in (self._clahe.apply(g_p), cv2.equalizeHist(g_p), g_p):
                    found, corners = cv2.findChessboardCorners(g, pat, self._FLAGS)
                    if found:
                        break

            if found and corners is not None:
                # Map padded-half-res → original full-res coordinates
                corners[:, :, 0] = (corners[:, :, 0] - PAD) * (iw / dw)
                corners[:, :, 1] = (corners[:, :, 1] - PAD) * (ih / dh)
                np.clip(corners[:, :, 0], 0, iw - 1, out=corners[:, :, 0])
                np.clip(corners[:, :, 1], 0, ih - 1, out=corners[:, :, 1])
                with self._lock:
                    self._result = (True, corners.copy())
            else:
                with self._lock:
                    self._result = (False, None)


# ─────────────────────────────────────────────────────────────────────────────
# Offline Camera Calibration Tab  (load images from disk)
# ─────────────────────────────────────────────────────────────────────────────


class OfflineCalibTab(QWidget):
    """
    Calibrate camera intrinsics (K, D) from PNG/BMP/JPG images on disk
    OR captured live from the connected camera.
    All detection and computation runs in OfflineCalibThread — zero UI lag.
    """

    def __init__(self, detector: ObjectDetector, live_tab, cal=None, parent=None):
        super().__init__(parent)
        self._det = detector
        self._live_tab = live_tab
        self._cal = cal  # HandEyeCalibrator — receives K/D on Apply
        self._crop_roi = None  # (x1,y1,x2,y2) in image pixels, or None
        self._paths: list = []
        self._K = self._D = None
        self._previews: dict = {}  # idx → annotated BGR
        self._auto_run_pending = False  # run calibrate after auto-detect finishes
        self._thread = OfflineCalibThread()
        self._cap_dir = os.path.join(os.getcwd(), "calib_images")
        self._cap_count = 0
        # Live board detector (background thread from calibrate_camera.py logic)
        self._live_det = LiveBoardDetector()
        # Smart-capture state machine: SEARCH → STEADY → COOLDOWN → capture
        self._sc_state = "SEARCH"
        self._sc_steady = 0
        self._sc_cooldown = 0
        self._sc_last_corners = None
        self._sc_frame_idx = 0
        # Timer drives the live camera preview (10 fps, runs only when tab visible)
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(100)
        self._build()
        self._wire()

    # ── show / hide → start / stop live preview timer ─────────────────
    def showEvent(self, e):
        super().showEvent(e)
        self._preview_timer.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self._preview_timer.stop()
        self._auto_cap_timer.stop()
        self.btn_auto_cap.setChecked(False)
        self.btn_smart_cap.setChecked(False)

    def _build(self):
        root = QVBoxLayout(self)

        # ── board settings ────────────────────────────────────────────
        bg = QGroupBox("Board Settings")
        bl = QHBoxLayout(bg)
        bl.addWidget(QLabel("Type:"))
        self.cmb_btype = QComboBox()
        self.cmb_btype.addItems(["Checkerboard", "ChArUco", "Harris Grid"])
        self.cmb_btype.setFixedWidth(120)
        bl.addWidget(self.cmb_btype)
        bl.addWidget(QLabel("   Inner cols (sq−1):"))
        self.spn_cols = QSpinBox()
        self.spn_cols.setRange(2, 50)
        self.spn_cols.setValue(13)
        self.spn_cols.setToolTip("Horizontal squares − 1  (e.g. 14-square board → 13)")
        bl.addWidget(self.spn_cols)
        bl.addWidget(QLabel("Inner rows (sq−1):"))
        self.spn_rows = QSpinBox()
        self.spn_rows.setRange(2, 50)
        self.spn_rows.setValue(10)
        self.spn_rows.setToolTip("Vertical squares − 1  (e.g. 11-square board → 10)")
        bl.addWidget(self.spn_rows)
        bl.addWidget(QLabel("Square mm:"))
        self.spn_sq = QDoubleSpinBox()
        self.spn_sq.setRange(1.0, 500.0)
        self.spn_sq.setValue(25.0)
        self.spn_sq.setDecimals(2)
        bl.addWidget(self.spn_sq)
        bl.addStretch()
        self.lbl_hint = QLabel(
            "Inner corners = squares − 1   (14×11 board → 13 cols, 10 rows)"
        )
        self.lbl_hint.setObjectName("v")
        bl.addWidget(self.lbl_hint)
        root.addWidget(bg)

        # ── middle: camera capture | image list | preview ─────────────
        mid = QSplitter(Qt.Horizontal)
        mid.setHandleWidth(4)
        mid.setChildrenCollapsible(False)

        # ── LEFT: live camera capture panel ───────────────────────────
        cam_g = QGroupBox("Camera Capture")
        cam_l = QVBoxLayout(cam_g)

        self.img_cam = ImageWidget()
        self.img_cam.setMinimumSize(260, 180)
        self.img_cam.setText("Start the camera\nin Live View first")
        cam_l.addWidget(self.img_cam, 1)

        # Save folder row
        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("Save to:"))
        self.lbl_cap_dir = QLabel(os.path.basename(self._cap_dir))
        self.lbl_cap_dir.setObjectName("v")
        self.lbl_cap_dir.setToolTip(self._cap_dir)
        self.lbl_cap_dir.setWordWrap(False)
        dir_row.addWidget(self.lbl_cap_dir, 1)
        self.btn_set_cap_dir = QPushButton("…")
        self.btn_set_cap_dir.setFixedWidth(28)
        self.btn_set_cap_dir.setToolTip("Choose folder for captured images")
        dir_row.addWidget(self.btn_set_cap_dir)
        cam_l.addLayout(dir_row)

        # Capture button + counter
        self.btn_capture = QPushButton("📷  Capture Image")
        self.btn_capture.setObjectName("g")
        self.btn_capture.setFixedHeight(34)
        self.btn_capture.setToolTip(
            "Save the current camera frame to the capture folder\n"
            "and add it to the calibration image list.\n"
            "Position the calibration board clearly before clicking."
        )
        cam_l.addWidget(self.btn_capture)

        # Countdown auto-capture row
        auto_row = QHBoxLayout()
        auto_row.addWidget(QLabel("Auto every"))
        self.spn_auto_sec = QDoubleSpinBox()
        self.spn_auto_sec.setRange(0.5, 30.0)
        self.spn_auto_sec.setValue(2.0)
        self.spn_auto_sec.setDecimals(1)
        self.spn_auto_sec.setSuffix(" s")
        self.spn_auto_sec.setFixedWidth(70)
        auto_row.addWidget(self.spn_auto_sec)
        self.btn_auto_cap = QPushButton("▶ Start")
        self.btn_auto_cap.setCheckable(True)
        self.btn_auto_cap.setToolTip("Capture images automatically at the set interval")
        self.btn_auto_cap.setFixedWidth(70)
        auto_row.addWidget(self.btn_auto_cap)
        auto_row.addStretch()
        cam_l.addLayout(auto_row)

        # Smart capture row — board-detection-based auto-capture
        smart_row = QHBoxLayout()
        self.btn_smart_cap = QPushButton("🎯 Smart Capture")
        self.btn_smart_cap.setCheckable(True)
        self.btn_smart_cap.setObjectName("b")
        self.btn_smart_cap.setFixedHeight(28)
        self.btn_smart_cap.setToolTip(
            "Automatically captures frames when the board is\n"
            "detected and stays steady (20 frames ≈ 2 s).\n"
            "Move the board after each capture.\n"
            "Captures stop automatically at 20 images."
        )
        smart_row.addWidget(self.btn_smart_cap)
        self.lbl_smart_status = QLabel("Board: searching…")
        self.lbl_smart_status.setObjectName("v")
        self.lbl_smart_status.setVisible(False)
        smart_row.addWidget(self.lbl_smart_status, 1)
        cam_l.addLayout(smart_row)

        self.lbl_cap_count = QLabel("Captured: 0")
        self.lbl_cap_count.setObjectName("v")
        self.lbl_cap_count.setAlignment(Qt.AlignCenter)
        cam_l.addWidget(self.lbl_cap_count)

        mid.addWidget(cam_g)

        # ── CENTRE: calibration image list ────────────────────────────
        lg = QGroupBox("Calibration Images")
        ll = QVBoxLayout(lg)
        self.tbl_imgs = QTableWidget(0, 2)
        self.tbl_imgs.setHorizontalHeaderLabels(["File", "Detection"])
        self.tbl_imgs.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_imgs.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents
        )
        self.tbl_imgs.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_imgs.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_imgs.setMinimumWidth(240)
        ll.addWidget(self.tbl_imgs)

        # Load / Delete / Clear row
        btn_row = QHBoxLayout()
        self.btn_load = QPushButton("📂  Load…")
        self.btn_load.setObjectName("b")
        self.btn_del_img = QPushButton("🗑 Remove")
        self.btn_del_img.setToolTip(
            "Remove selected image from list (does not delete file)"
        )
        self.btn_clear = QPushButton("✕  Clear All")
        btn_row.addWidget(self.btn_load)
        btn_row.addWidget(self.btn_del_img)
        btn_row.addWidget(self.btn_clear)
        ll.addLayout(btn_row)
        mid.addWidget(lg)

        # ── RIGHT: preview of selected image ──────────────────────────
        pg = QGroupBox("Preview  (click row to view)")
        pl = QVBoxLayout(pg)
        self.img_prev = ImageWidget()
        self.img_prev.setToolTip(
            "Drag to select a crop region (ROI) around the board.\n"
            "Detection will only use the cropped area — useful when\n"
            "board fills the full frame with no white margin."
        )
        pl.addWidget(self.img_prev, 1)

        # ROI crop controls
        roi_row = QHBoxLayout()
        self.lbl_roi = QLabel("Crop ROI: none")
        self.lbl_roi.setStyleSheet("color:#57606a;font-size:11px")
        self.btn_roi_mode = QPushButton("✂ Set Crop Region")
        self.btn_roi_mode.setCheckable(True)
        self.btn_roi_mode.setFixedHeight(24)
        self.btn_roi_mode.setToolTip(
            "Click then drag on the preview to set a crop region.\n"
            "Board will be detected only inside this area."
        )
        self.btn_roi_clear = QPushButton("✕ Clear Crop")
        self.btn_roi_clear.setFixedHeight(24)
        roi_row.addWidget(self.btn_roi_mode)
        roi_row.addWidget(self.btn_roi_clear)
        roi_row.addWidget(self.lbl_roi, 1)
        pl.addLayout(roi_row)
        mid.addWidget(pg)

        mid.setSizes([280, 260, 360])
        mid.setStretchFactor(2, 1)
        root.addWidget(mid, 1)

        # ── controls row ──────────────────────────────────────────────
        ctrl = QHBoxLayout()
        self.btn_run = QPushButton("🔍  Detect + Calibrate")
        self.btn_run.setObjectName("g")
        self.btn_run.setEnabled(False)
        self.btn_run.setFixedHeight(34)
        ctrl.addWidget(self.btn_run)

        self.btn_auto_size = QPushButton("⚡  Auto-detect Size")
        self.btn_auto_size.setObjectName("b")
        self.btn_auto_size.setEnabled(False)
        self.btn_auto_size.setToolTip("Try common board sizes on the selected image")
        ctrl.addWidget(self.btn_auto_size)

        self.btn_stop_run = QPushButton("■  Abort")
        self.btn_stop_run.setObjectName("r")
        self.btn_stop_run.setEnabled(False)
        ctrl.addWidget(self.btn_stop_run)

        self.btn_wizard = QPushButton("🧙  Calibration Wizard")
        self.btn_wizard.setToolTip(
            "Step-by-step guided calibration:\n"
            "  1. Board setup\n  2. Collect images\n"
            "  3. Detect & calibrate\n  4. Save results"
        )
        self.btn_wizard.setStyleSheet(
            "QPushButton{background:#6f42c1;color:#fff;border:none;"
            "border-radius:6px;padding:4px 14px;font-weight:700}"
            "QPushButton:hover{background:#5a32a3}"
        )
        ctrl.addWidget(self.btn_wizard)

        ctrl.addStretch()
        self.lbl_info = QLabel("Load or capture calibration images to begin.")
        self.lbl_info.setObjectName("v")
        ctrl.addWidget(self.lbl_info)
        root.addLayout(ctrl)

        self.prog = QProgressBar()
        self.prog.setRange(0, 100)
        self.prog.setValue(0)
        self.prog.setTextVisible(True)
        self.prog.setVisible(False)
        root.addWidget(self.prog)

        # ── result panel ──────────────────────────────────────────────
        rg = QGroupBox("Calibration Result")
        rl = QVBoxLayout(rg)
        self.txt_result = QTextEdit()
        self.txt_result.setReadOnly(True)
        self.txt_result.setMaximumHeight(110)
        rl.addWidget(self.txt_result)
        sr = QHBoxLayout()
        self.btn_save = QPushButton("💾  Save calibration.json")
        self.btn_save.setObjectName("g")
        self.btn_save.setEnabled(False)
        self.btn_apply_det = QPushButton("⚡  Apply K/D to Detector + Hand-Eye")
        self.btn_apply_det.setObjectName("b")
        self.btn_apply_det.setEnabled(False)
        sr.addWidget(self.btn_save)
        sr.addWidget(self.btn_apply_det)
        sr.addStretch()
        rl.addLayout(sr)
        root.addWidget(rg)

        # Internal auto-capture timer (separate from preview timer)
        self._auto_cap_timer = QTimer(self)

    def _wire(self):
        self.btn_load.clicked.connect(self._load_images)
        self.btn_del_img.clicked.connect(self._delete_selected)
        self.btn_clear.clicked.connect(self._clear)
        self.btn_run.clicked.connect(self._run)
        self.btn_auto_size.clicked.connect(self._auto_detect_size)
        self.btn_roi_mode.toggled.connect(self._toggle_roi_mode)
        self.btn_roi_clear.clicked.connect(self._clear_crop_roi)
        self.img_prev.roi_selected.connect(self._on_crop_roi_selected)
        self.btn_stop_run.clicked.connect(self._abort)
        self.btn_wizard.clicked.connect(self._open_wizard)
        self.btn_save.clicked.connect(self._save)
        self.btn_apply_det.clicked.connect(self._apply_det)
        self.tbl_imgs.currentCellChanged.connect(self._on_select)
        # Camera capture
        self.btn_set_cap_dir.clicked.connect(self._choose_cap_dir)
        self.btn_capture.clicked.connect(self._capture_frame)
        self.btn_auto_cap.toggled.connect(self._toggle_auto_capture)
        self.btn_smart_cap.toggled.connect(self._toggle_smart_capture)
        self.spn_auto_sec.valueChanged.connect(
            lambda v: self._auto_cap_timer.setInterval(int(v * 1000))
        )
        self._preview_timer.timeout.connect(self._refresh_cam_preview)
        self._auto_cap_timer.timeout.connect(self._capture_frame)

        self._thread.progress.connect(self._on_progress)
        self._thread.image_done.connect(self._on_image_done)
        self._thread.finished_ok.connect(self._on_finished)
        self._thread.error_msg.connect(self._on_error)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.auto_detect_done.connect(self._on_autodet_done)

    # ── camera capture helpers ─────────────────────────────────────────

    # Smart capture constants (mirrors calibrate_camera.py settings)
    _SC_STEADY_FRAMES = 20  # frames board must stay still before auto-capture
    _SC_COOLDOWN_FRAMES = 40  # frames to wait after capture before searching again
    _SC_MIN_MOVE_PX = 50  # minimum corner movement to accept new position
    _SC_MAX_IMAGES = 20  # stop auto-capturing after this many images

    def _refresh_cam_preview(self):
        """Poll live_tab for the latest camera frame.
        When Smart Capture is active, runs live board detection + state machine."""
        frame = getattr(self._live_tab, "_raw_frame", None)
        if frame is None:
            return

        bgr = frame.copy()

        if self.btn_smart_cap.isChecked():
            bgr = self._smart_cap_tick(bgr)

        self.img_cam.update_frame(bgr)

    def _smart_cap_tick(self, bgr):
        """One tick of the SEARCH/STEADY/COOLDOWN state machine (from calibrate_camera.py)."""
        ih, iw = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Submit every other frame to keep the detector busy but not flooded
        self._sc_frame_idx += 1
        if self._sc_frame_idx % 2 == 0:
            self._live_det.set_board(self.spn_cols.value(), self.spn_rows.value())
            self._live_det.submit(gray, iw, ih)

        found, corners = self._live_det.get_result()
        pat = (self.spn_cols.value(), self.spn_rows.value())

        # Draw corners overlay when board is detected
        if found and corners is not None:
            cv2.drawChessboardCorners(bgr, pat, corners, True)

        # ── State machine ────────────────────────────────────────────
        state = self._sc_state

        if state == "SEARCH":
            if found and corners is not None:
                move = self._sc_corners_moved(corners, self._sc_last_corners)
                if move >= self._SC_MIN_MOVE_PX:
                    self._sc_state = "STEADY"
                    self._sc_steady = 0

        elif state == "STEADY":
            if not found:
                self._sc_state = "SEARCH"
                self._sc_steady = 0
            else:
                self._sc_steady += 1
                if self._sc_steady >= self._SC_STEADY_FRAMES:
                    # AUTO-CAPTURE
                    self._sc_last_corners = (
                        corners.copy() if corners is not None else None
                    )
                    self._capture_frame_silent()  # save image quietly
                    self._sc_state = "COOLDOWN"
                    self._sc_cooldown = 0
                    # Stop when enough images collected
                    if len(self._paths) >= self._SC_MAX_IMAGES:
                        self.btn_smart_cap.setChecked(False)

        elif state == "COOLDOWN":
            self._sc_cooldown += 1
            if self._sc_cooldown >= self._SC_COOLDOWN_FRAMES:
                self._sc_state = "SEARCH"

        # ── Overlay ─────────────────────────────────────────────────
        # Status bar (top)
        cv2.rectangle(bgr, (0, 0), (iw, 46), (0, 0, 0), -1)
        if state == "SEARCH":
            if found:
                move = self._sc_corners_moved(corners, self._sc_last_corners)
                if move < self._SC_MIN_MOVE_PX:
                    msg = "Board detected — move to a new position"
                    col = (0, 160, 255)
                else:
                    msg = "Board detected — hold STEADY to capture"
                    col = (0, 220, 60)
            else:
                msg = (
                    f"Searching {pat[0]}x{pat[1]} board…  "
                    f"[Auto-detect Size if wrong]"
                )
                col = (60, 60, 220)
        elif state == "STEADY":
            pct = int(100 * self._sc_steady / self._SC_STEADY_FRAMES)
            msg = f"HOLD STEADY  {pct}% — capturing soon…"
            col = (0, 220, 255)
            # Green countdown bar (bottom area of status)
            bar_y = 38
            cv2.rectangle(bgr, (0, bar_y), (iw, bar_y + 8), (0, 50, 0), -1)
            frac = self._sc_steady / self._SC_STEADY_FRAMES
            cv2.rectangle(
                bgr, (0, bar_y), (int(iw * frac), bar_y + 8), (0, 255, 80), -1
            )
        else:  # COOLDOWN
            msg = f"Captured {len(self._paths)} — move board to new position"
            col = (0, 220, 180)

        cv2.putText(
            bgr, msg, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA
        )

        # Capture progress bar (bottom)
        n_imgs = len(self._paths)
        frac = min(1.0, n_imgs / max(self._SC_MAX_IMAGES, 1))
        cv2.rectangle(bgr, (0, ih - 18), (iw, ih), (30, 30, 30), -1)
        cv2.rectangle(bgr, (0, ih - 18), (int(iw * frac), ih), (0, 160, 60), -1)
        cv2.putText(
            bgr,
            f"{n_imgs}/{self._SC_MAX_IMAGES} images captured",
            (8, ih - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
        )

        # Update status label
        self.lbl_smart_status.setText(f"{state}  |  {n_imgs} images")

        return bgr

    def _capture_frame_silent(self):
        """Save current frame to disk and add to list — no dialog on error (smart capture)."""
        frame = getattr(self._live_tab, "_raw_frame", None)
        if frame is None:
            return
        try:
            os.makedirs(self._cap_dir, exist_ok=True)
        except OSError:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        path = os.path.join(self._cap_dir, f"calib_{ts}.png")
        if not cv2.imwrite(path, frame.copy()):
            return
        self._cap_count += 1
        self.lbl_cap_count.setText(f"Captured: {self._cap_count}")
        if path not in self._paths:
            self._paths.append(path)
            self._rebuild_table()
            self.tbl_imgs.selectRow(len(self._paths) - 1)
            self.lbl_info.setText(f"{len(self._paths)} images  |  smart capture")

    def _toggle_smart_capture(self, checked: bool):
        if checked:
            # Reset state machine
            self._sc_state = "SEARCH"
            self._sc_steady = 0
            self._sc_cooldown = 0
            self._sc_last_corners = None
            self._sc_frame_idx = 0
            # Disable the basic timer-based auto-capture (they conflict)
            self.btn_auto_cap.setChecked(False)
            self.lbl_smart_status.setVisible(True)
            self.btn_smart_cap.setText("■ Stop Smart")
        else:
            self.lbl_smart_status.setVisible(False)
            self.btn_smart_cap.setText("🎯 Smart Capture")

    @staticmethod
    def _sc_corners_moved(c1, c2):
        """Mean per-corner displacement between two corner sets."""
        if c1 is None or c2 is None or c1.shape != c2.shape:
            return float("inf")
        return float(
            np.mean(np.linalg.norm(c1.reshape(-1, 2) - c2.reshape(-1, 2), axis=1))
        )

    def _choose_cap_dir(self):
        d = QFileDialog.getExistingDirectory(
            self, "Choose Save Folder for Captured Images", self._cap_dir
        )
        if d:
            self._cap_dir = d
            self.lbl_cap_dir.setText(os.path.basename(d) or d)
            self.lbl_cap_dir.setToolTip(d)

    def _capture_frame(self):
        """Grab the current raw camera frame, save it, and add to the list."""
        frame = getattr(self._live_tab, "_raw_frame", None)
        if frame is None:
            QMessageBox.warning(
                self,
                "No Camera Frame",
                "No camera frame available.\n"
                "Start the camera in Live View first, then switch to Camera Cal.",
            )
            return
        # Ensure save folder exists
        try:
            os.makedirs(self._cap_dir, exist_ok=True)
        except OSError as e:
            QMessageBox.critical(self, "Folder Error", str(e))
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        name = f"calib_{ts}.png"
        path = os.path.join(self._cap_dir, name)
        ok = cv2.imwrite(
            path, frame.copy()
        )  # copy: save raw, unaffected by concurrent threads
        if not ok:
            QMessageBox.critical(self, "Save Error", f"Could not write:\n{path}")
            return
        self._cap_count += 1
        self.lbl_cap_count.setText(f"Captured: {self._cap_count}")
        # Add to image list
        if path not in self._paths:
            self._paths.append(path)
            self._rebuild_table()
            self.tbl_imgs.selectRow(len(self._paths) - 1)
            self.lbl_info.setText(f"{len(self._paths)} images  |  last: {name}")

    def _toggle_auto_capture(self, checked: bool):
        if checked:
            interval_ms = int(self.spn_auto_sec.value() * 1000)
            self._auto_cap_timer.setInterval(interval_ms)
            self._auto_cap_timer.start()
            self.btn_auto_cap.setText("■ Stop")
        else:
            self._auto_cap_timer.stop()
            self.btn_auto_cap.setText("▶ Start")

    def _delete_selected(self):
        row = self.tbl_imgs.currentRow()
        if row < 0 or row >= len(self._paths):
            return
        self._paths.pop(row)
        self._previews.pop(row, None)
        # Re-index previews above removed row
        new_prev = {}
        for k, v in self._previews.items():
            new_prev[k if k < row else k - 1] = v
        self._previews = new_prev
        self._rebuild_table()
        self.lbl_info.setText(f"{len(self._paths)} images")

    # ── slots ─────────────────────────────────────────────────────────

    def _load_images(self):
        new_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Calibration Images",
            "",
            "Images (*.png *.bmp *.jpg *.jpeg *.tiff *.tif)",
        )
        if not new_paths:
            return
        added = 0
        for p in new_paths:
            if p not in self._paths:
                self._paths.append(p)
                added += 1
        self._rebuild_table()
        self.lbl_info.setText(f"{len(self._paths)} images loaded  (+{added} new)")
        # Auto-show first new image so user sees something immediately
        if added > 0:
            first_new = len(self._paths) - added
            self.tbl_imgs.selectRow(first_new)
            self._on_select(first_new)

    def _rebuild_table(self):
        self.tbl_imgs.setRowCount(len(self._paths))
        for i, p in enumerate(self._paths):
            self.tbl_imgs.setItem(i, 0, QTableWidgetItem(os.path.basename(p)))
            if i not in self._previews:
                self.tbl_imgs.setItem(i, 1, QTableWidgetItem("Pending"))
        has = len(self._paths) > 0
        self.btn_run.setEnabled(has)
        self.btn_auto_size.setEnabled(has)

    def _clear(self):
        if self._thread.isRunning():
            return
        self._paths.clear()
        self._previews.clear()
        self._K = self._D = None
        self._cap_count = 0
        self.lbl_cap_count.setText("Captured: 0")
        self.tbl_imgs.setRowCount(0)
        self.txt_result.clear()
        self.btn_run.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_apply_det.setEnabled(False)
        self.lbl_info.setText("Load or capture calibration images to begin.")
        self.img_prev._arr = None
        self.img_prev.setText("No image selected")

    def _run(self):
        if self._thread.isRunning():
            return
        self._K = self._D = None
        self._previews.clear()
        self.txt_result.clear()
        self.btn_save.setEnabled(False)
        self.btn_apply_det.setEnabled(False)
        for i in range(self.tbl_imgs.rowCount()):
            self.tbl_imgs.setItem(i, 1, QTableWidgetItem("Pending"))

        self._thread.image_paths = list(self._paths)
        self._thread.board_type = self.cmb_btype.currentText()
        self._thread.cols = self.spn_cols.value()
        self._thread.rows = self.spn_rows.value()
        self._thread.square_mm = self.spn_sq.value()
        self._thread.crop_roi = self._crop_roi  # pass crop region to worker

        self.prog.setRange(0, len(self._paths))
        self.prog.setValue(0)
        self.prog.setVisible(True)
        self.btn_run.setEnabled(False)
        self.btn_stop_run.setEnabled(True)
        self.lbl_info.setText("Detecting boards…")
        self._thread.start()

    def _abort(self):
        if self._thread.isRunning():
            self._thread.requestInterruption()
            self.lbl_info.setText("Aborting…")

    def _on_progress(self, done, total):
        self.prog.setValue(done)
        n_found = sum(
            1
            for r in range(self.tbl_imgs.rowCount())
            if self.tbl_imgs.item(r, 1)
            and self.tbl_imgs.item(r, 1).text().startswith("✔")
        )
        self.lbl_info.setText(
            f"Processing {done}/{total}  —  found: {n_found}  |  computing…"
        )

    def _on_image_done(self, idx, found, ann):
        txt = "✔  Found" if found else "✗  Not found"
        item = QTableWidgetItem(txt)
        item.setForeground(QColor("#1a7f37" if found else "#cf222e"))
        self.tbl_imgs.setItem(idx, 1, item)
        if ann is not None:
            self._previews[idx] = ann
        if self.tbl_imgs.currentRow() == idx and ann is not None:
            self.img_prev.update_frame(ann)

    def _on_finished(self, mm_per_px, rms_um, mean_px, std_um, K, D):
        """
        mm_per_px  — pixel scale (mm per pixel)
        rms_um     — RMS deviation of inter-corner distances in µm
        mean_px    — mean inter-corner distance in pixels
        std_um     — standard deviation of deviations in µm
        K, D       — camera matrix / distortion (None if < 5 images)
        """
        self._K, self._D = K, D

        # Store scale in detector
        if mm_per_px > 0:
            self._det.mm_per_pixel = mm_per_px

        # Quality rating based on RMS in µm
        # With RATIONAL_MODEL + reprojection error: < 50 µm is good for 0.5 mm/px camera
        if rms_um < 10.0:
            quality = "Excellent  ✔✔"
        elif rms_um < 50.0:
            quality = "Good  ✔"
        elif rms_um < 150.0:
            quality = "Acceptable  ~"
        else:
            quality = "Poor — use 10+ images at different angles/distances  ✗"

        rms_mm = rms_um / 1000.0
        rms_label = "Reprojection RMS" if K is not None else "Corner spacing RMS"
        lines = [
            "━━━━  PIXEL SCALE CALIBRATION  ━━━━",
            "",
            f"  Scale          : {mm_per_px:.6f} mm/pixel",
            f"  Mean spacing   : {mean_px:.2f} px  ({mean_px * mm_per_px:.4f} mm/square)",
            "",
            f"  {rms_label}: {rms_um:.3f} µm  ({rms_mm:.6f} mm)",
            f"  Quality        : {quality}",
            "",
        ]

        if K is not None:
            fx, fy = K[0, 0], K[1, 1]
            cx, cy = K[0, 2], K[1, 2]
            d_coeffs = D.flatten() if D is not None else []
            dist_model = (
                "Rational (8-param)" if len(d_coeffs) >= 8 else "Standard (5-param)"
            )
            lines += [
                "━━━━  INTRINSIC CALIBRATION (5+ images)  ━━━━",
                f"  Distortion model: {dist_model}",
                "",
                f"  fx = {fx:.2f} px  ({fx * mm_per_px:.3f} mm)",
                f"  fy = {fy:.2f} px  ({fy * mm_per_px:.3f} mm)",
                f"  cx = {cx:.2f} px    cy = {cy:.2f} px",
                "",
                "  Camera Matrix K:",
                np.array2string(K, precision=3, suppress_small=True),
                "",
                "  Distortion D:",
                f"  {np.array2string(d_coeffs, precision=6)}",
                "",
                "  TIP: Save and Apply to improve detection accuracy.",
            ]
        else:
            lines += [
                "TIP: Load 10+ images at different angles, distances and",
                "tilt orientations to compute full K + D intrinsic calibration.",
                "More variety = lower reprojection error.",
            ]

        self.lbl_info.setText(
            f"Done — {mm_per_px:.6f} mm/px   RMS: {rms_um:.3f} µm  ({quality})"
        )
        self.txt_result.setText("\n".join(lines))
        self.btn_save.setEnabled(True)
        self.btn_apply_det.setEnabled(True)

    def _on_error(self, msg):
        self.lbl_info.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Calibration Failed", msg)

    def _on_thread_finished(self):
        self.prog.setVisible(False)
        has = len(self._paths) > 0
        self.btn_run.setEnabled(has)
        self.btn_auto_size.setEnabled(has)
        self.btn_stop_run.setEnabled(False)
        # Auto-detect sets this flag; we trigger calibration now that the
        # thread is fully done (avoids isRunning() race in _run()).
        if self._auto_run_pending:
            self._auto_run_pending = False
            self._run()

    def _on_select(self, row, *_):
        if row < 0 or row >= len(self._paths):
            return
        if row in self._previews:
            # Show annotated image (corners drawn) after detection
            self.img_prev.update_frame(self._previews[row])
        else:
            # Show raw image before detection runs
            bgr = imread_safe(self._paths[row])
            if bgr is not None:
                self.img_prev.update_frame(bgr)
            else:
                self.img_prev.setText(f"Cannot read:\n{self._paths[row]}")

    def _auto_detect_size(self):
        """Run on the currently selected image in the background (non-blocking)."""
        if self._thread.isRunning():
            return
        row = self.tbl_imgs.currentRow()
        if row < 0 or row >= len(self._paths):
            row = 0
        if row >= len(self._paths):
            return
        bgr = imread_safe(self._paths[row])
        if bgr is None:
            QMessageBox.warning(self, "Auto-detect", "Cannot read selected image.")
            return
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.lbl_info.setText("Auto-detecting board size… (searching in background)")
        self.btn_auto_size.setEnabled(False)
        self.btn_run.setEnabled(False)
        self._thread.start_auto_detect(gray)

    def _on_autodet_done(self, result):
        """Called on main thread when background auto-detect finishes.
        NOTE: the thread may still be in run() when this slot fires (queued signal).
        We set _auto_run_pending and let _on_thread_finished() do the actual _run()
        after the thread has fully exited."""
        if result:
            c, r = result
            self.spn_cols.setValue(c)
            self.spn_rows.setValue(r)
            self.lbl_info.setText(
                f"Auto-detected: {c} × {r} inner corners — starting detection…"
            )
            self._auto_run_pending = True  # _on_thread_finished will call _run()
        else:
            self.lbl_info.setText(
                "Auto-detect failed — board not recognisable in image"
            )
            QMessageBox.warning(
                self,
                "Auto-detect Failed",
                "Could not find any standard checkerboard pattern.\n\n"
                "Try:\n"
                '• Type → "Harris Grid" mode (no white margin needed)\n'
                '• "✂ Set Crop Region" to focus on the board area\n'
                "• Ensure all corners are visible and image is sharp",
            )

    def _save(self):
        mmpx = self._det.mm_per_pixel
        if mmpx <= 0:
            QMessageBox.warning(self, "Nothing to save", "Run calibration first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Calibration", "calibration.json", "JSON (*.json)"
        )
        if not path:
            return
        data = {
            "mm_per_pixel": mmpx,
            "pixels_per_mm": (1.0 / mmpx) if mmpx > 0 else 0.0,
        }
        if self._K is not None:
            data["camera_matrix"] = self._K.tolist()
            data["dist_coeffs"] = self._D.tolist()
        # Harris Grid extra fields (origin, axes, square_size)
        he = getattr(self._thread, "harris_extra", {})
        for k in ("square_size_mm", "origin_abs_px", "x_dir_image", "y_dir_image"):
            if he.get(k) is not None:
                data[k] = he[k]
        try:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            QMessageBox.information(self, "Saved", f"Saved to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def _apply_det(self):
        mmpx = self._det.mm_per_pixel
        if mmpx <= 0:
            QMessageBox.warning(self, "Not ready", "Run calibration first.")
            return

        lines = [f"mm/pixel = {mmpx:.6f}"]

        # ── Push K/D to live detector ─────────────────────────────────
        if self._K is not None:
            self._det.cam_fx = float(self._K[0, 0])
            self._det.cam_fy = float(self._K[1, 1])
            self._det.cam_cx = float(self._K[0, 2])
            self._det.cam_cy = float(self._K[1, 2])
            lines.append(f"fx={self._K[0,0]:.1f}  fy={self._K[1,1]:.1f}")
            lines.append("Detector intrinsics updated ✔")
        else:
            lines.append("(No K/D — run with 5+ images for full intrinsics)")

        # ── Push K/D to HandEyeCalibrator ────────────────────────────
        if self._cal is not None and self._K is not None:
            self._cal.set_intrinsics(self._K, self._D)
            lines.append("Hand-Eye calibrator intrinsics updated ✔")

        # ── Update Live View label ────────────────────────────────────
        if self._live_tab is not None:
            self._live_tab.lbl_mmpx.setText(f"{mmpx:.6f}")

        QMessageBox.information(self, "Applied", "\n".join(lines))

    # ── Crop ROI helpers ───────────────────────────────────────────────

    def _toggle_roi_mode(self, checked):
        self.img_prev.set_roi_mode(checked)
        if checked:
            self.lbl_roi.setText("Drag on preview to select board area…")

    def _on_crop_roi_selected(self, x1, y1, x2, y2):
        self._crop_roi = (x1, y1, x2, y2)
        self.btn_roi_mode.setChecked(False)
        self.lbl_roi.setText(
            f"Crop: ({x1},{y1})→({x2},{y2})  "
            f"{x2-x1}×{y2-y1} px  — detection uses this region only"
        )
        self.lbl_roi.setStyleSheet("color:#1a7f37;font-size:11px")

    def _clear_crop_roi(self):
        self._crop_roi = None
        self.img_prev._perm_roi = None
        self.img_prev.update()
        self.lbl_roi.setText("Crop ROI: none")
        self.lbl_roi.setStyleSheet("color:#57606a;font-size:11px")

    def _open_wizard(self):
        """Launch the step-by-step Calibration Wizard."""
        wiz = CalibrationWizard(self._det, self._live_tab, self._cal, parent=self)
        # Only inherit tab settings if they look reasonable — avoid propagating
        # obviously wrong values (e.g. very large col/row counts)
        tab_cols = self.spn_cols.value()
        tab_rows = self.spn_rows.value()
        wiz._btype = self.cmb_btype.currentText()
        wiz._cols = tab_cols if 3 <= tab_cols <= 20 else 9
        wiz._rows = tab_rows if 3 <= tab_rows <= 15 else 6
        wiz._sq_mm = self.spn_sq.value()
        wiz._paths = list(self._paths)
        p1 = wiz.page(CalibrationWizard.PG_BOARD)
        p1.spn_cols.setValue(wiz._cols)
        p1.spn_rows.setValue(wiz._rows)
        p1.spn_sq.setValue(wiz._sq_mm)
        p1.cmb_type.setCurrentText(wiz._btype)
        if wiz.exec_() == QWizard.Accepted and wiz._K is not None:
            self._K = wiz._K
            self._D = wiz._D
            rms = wiz._rms_um or 0.0
            mm = wiz._mm_per_px or 0.0
            self.txt_result.setPlainText(
                f"Wizard calibration complete\n"
                f"RMS = {rms:.1f} µm\n"
                f"mm/pixel = {mm:.6f}"
            )
            self.btn_save.setEnabled(True)
            self.btn_apply_det.setEnabled(True)

    def cleanup(self):
        if self._thread.isRunning():
            self._thread.requestInterruption()
            self._thread.wait(2000)
        self._live_det.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Quick-test helper thread — keeps the UI responsive during single-image detect
# ─────────────────────────────────────────────────────────────────────────────


class _QuickTestThread(QThread):
    """Runs _try_detect on one image in the background; never blocks the UI."""

    result_ready = pyqtSignal(bool, object, object, str)
    # (found, corners_or_None, ann_bgr, message)

    def __init__(self, gray, bgr, cols, rows, parent=None):
        super().__init__(parent)
        self._gray = gray
        self._bgr = bgr
        self._cols = cols
        self._rows = rows

    def run(self):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        found, corners, _, _, _ = OfflineCalibThread._try_detect(
            self._gray, (self._cols, self._rows), clahe, thorough=True
        )
        ann = self._bgr.copy()
        if found and corners is not None:
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 300, 1e-7)
            corners = cv2.cornerSubPix(self._gray, corners, (15, 15), (-1, -1), crit)
            cv2.drawChessboardCorners(ann, (self._cols, self._rows), corners, True)
            msg = f"✅  Found all {self._cols * self._rows} corners  ({self._cols}×{self._rows})"
        else:
            cv2.putText(
                ann,
                f"{self._cols}x{self._rows} NOT found — check Inner Cols/Rows",
                (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 220),
                2,
            )
            msg = (
                f"✗  Board not found  —  "
                f"adjust inner cols/rows or try Auto-detect in Step 3"
            )
        self.result_ready.emit(found, corners, ann, msg)


# ─────────────────────────────────────────────────────────────────────────────
# Calibration Wizard  — 4-step guided camera calibration
# ─────────────────────────────────────────────────────────────────────────────


class CalibrationWizard(QWizard):
    """Step-by-step wizard: Board Setup → Collect Images → Detect & Calibrate → Save."""

    PG_BOARD = 0
    PG_IMAGES = 1
    PG_CALIB = 2
    PG_RESULT = 3

    def __init__(self, det, live_tab, cal=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SVision — Calibration Wizard")
        self.setWizardStyle(QWizard.ModernStyle)
        self.resize(960, 700)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setOption(QWizard.NoBackButtonOnStartPage, True)
        self.setOption(QWizard.HaveHelpButton, False)

        # Shared state
        self._det = det
        self._live_tab = live_tab
        self._cal = cal
        self._paths: list = []
        self._crop_roi = None
        self._btype = "Checkerboard"
        self._cols = 11
        self._rows = 9
        self._sq_mm = 25.0
        self._K = self._D = None
        self._mm_per_px = None
        self._rms_um = None
        self._n_detected = 0
        self._high_distortion: bool = False  # fisheye / GoPro mode
        self._partial_detect: bool = False  # allow partial board detections

        # Own worker thread (independent from the main CalibTab thread)
        self._thread = OfflineCalibThread()

        self.addPage(_WizBoardPage(self))
        self.addPage(_WizImagesPage(self))
        self.addPage(_WizCalibPage(self))
        self.addPage(_WizResultPage(self))
        self.setStyleSheet(STYLE)

    def reject(self):
        if self._thread.isRunning():
            self._thread.requestInterruption()
            self._thread.wait(500)
        super().reject()

    def accept(self):
        if self._thread.isRunning():
            self._thread.requestInterruption()
            self._thread.wait(500)
        super().accept()


# ── Page 1: board type & dimensions ──────────────────────────────────────────


class _WizBoardPage(QWizardPage):
    def __init__(self, wiz):
        super().__init__()
        self._wiz = wiz
        self.setTitle("Step 1 of 4 — Board Configuration")
        self.setSubTitle(
            "Choose your calibration board type and enter its physical dimensions."
        )
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Board type
        tg = QGroupBox("Board Type")
        tl = QHBoxLayout(tg)
        tl.addWidget(QLabel("Type:"))
        self.cmb_type = QComboBox()
        self.cmb_type.addItems(["Checkerboard", "ChArUco", "Harris Grid"])
        self.cmb_type.setFixedWidth(130)
        tl.addWidget(self.cmb_type)
        tl.addStretch()
        root.addWidget(tg)

        # Dimensions
        dg = QGroupBox("Board Dimensions")
        dl = QGridLayout(dg)
        dl.setSpacing(8)
        self.spn_cols = QSpinBox()
        self.spn_cols.setRange(2, 50)
        self.spn_cols.setValue(11)
        self.spn_rows = QSpinBox()
        self.spn_rows.setRange(2, 50)
        self.spn_rows.setValue(9)
        self.spn_sq = QDoubleSpinBox()
        self.spn_sq.setRange(1.0, 500.0)
        self.spn_sq.setValue(25.0)
        self.spn_sq.setDecimals(2)
        self.spn_sq.setSuffix(" mm")
        for w in (self.spn_cols, self.spn_rows, self.spn_sq):
            w.setFixedWidth(90)
        dl.addWidget(QLabel("Inner cols  (squares − 1):"), 0, 0)
        dl.addWidget(self.spn_cols, 0, 1)
        dl.addWidget(QLabel("e.g. 14-square board → 13"), 0, 2)
        dl.addWidget(QLabel("Inner rows  (squares − 1):"), 1, 0)
        dl.addWidget(self.spn_rows, 1, 1)
        dl.addWidget(QLabel("e.g. 11-square board → 10"), 1, 2)
        dl.addWidget(QLabel("Square size:"), 2, 0)
        dl.addWidget(self.spn_sq, 2, 1)
        dl.addWidget(QLabel("measured on the printed sheet"), 2, 2)
        dl.setColumnStretch(2, 1)
        root.addWidget(dg)

        # Detection options  (MATLAB equivalents)
        og = QGroupBox("Detection & Calibration Options")
        ol = QVBoxLayout(og)
        self.chk_hd = QCheckBox(
            "High Distortion  —  Fisheye / GoPro / wide-angle lens  "
            "(uses cv2.fisheye, equivalent to MATLAB HighDistortion=true)"
        )
        self.chk_hd.setToolTip(
            "Enables the fisheye calibration model (cv2.fisheye.calibrate).\n"
            "Use this for cameras with strong barrel distortion such as\n"
            "GoPro, fisheye, or very wide-angle lenses.\n"
            "Equivalent to: detectCheckerboardPoints(..., HighDistortion=true)"
        )
        ol.addWidget(self.chk_hd)
        self.chk_partial = QCheckBox(
            "Allow Partial Detections  "
            "(use images where board is only partially visible — not recommended)"
        )
        self.chk_partial.setToolTip(
            "When enabled, images where only part of the board is\n"
            "visible are still included in calibration.\n"
            "Equivalent to: detectCheckerboardPoints(..., PartialDetections=true)\n"
            "Not recommended — partial detections reduce accuracy."
        )
        ol.addWidget(self.chk_partial)
        root.addWidget(og)

        # Capture guide
        gg = QGroupBox("Capture Guidance")
        gl = QVBoxLayout(gg)
        guide = QLabel(
            '• Print the board at 100% scale — no "fit to page"\n'
            "• Use a flat, rigid surface (laminate or aluminium plate)\n"
            "• Capture 15–25 images covering varied angles and distances\n"
            "  → Tilt left/right/up/down 20–40°, fill the frame from all corners\n"
            "• Board must be sharp and fully visible in every image"
        )
        guide.setWordWrap(True)
        guide.setStyleSheet("font-size: 11px; color: #24292f;")
        gl.addWidget(guide)
        root.addWidget(gg)

        # Quick Test section
        qt = QGroupBox(
            "Quick Detection Test  (verify settings before collecting images)"
        )
        qtl = QVBoxLayout(qt)
        tr = QHBoxLayout()
        self.btn_test = QPushButton("🔍  Test on Image…")
        self.btn_test.setObjectName("b")
        self.btn_test.setFixedHeight(28)
        self.btn_test.clicked.connect(self._run_quick_test)
        tr.addWidget(self.btn_test)
        self.lbl_test = QLabel("Load an image to verify your board dimensions.")
        self.lbl_test.setStyleSheet("font-size: 11px; color: #57606a;")
        tr.addWidget(self.lbl_test, 1)
        qtl.addLayout(tr)
        self.img_test = ImageWidget()
        self.img_test.setMinimumSize(300, 180)
        self.img_test.setMaximumHeight(200)
        self.img_test.setText("No test image loaded")
        qtl.addWidget(self.img_test)
        root.addWidget(qt)
        root.addStretch()

    def validatePage(self):
        w = self._wiz
        w._btype = self.cmb_type.currentText()
        w._cols = self.spn_cols.value()
        w._rows = self.spn_rows.value()
        w._sq_mm = self.spn_sq.value()
        w._high_distortion = self.chk_hd.isChecked()
        w._partial_detect = self.chk_partial.isChecked()
        return True

    def _run_quick_test(self):
        """Launch background detection — never blocks the UI thread."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Test Image",
            "",
            "Images (*.png *.bmp *.jpg *.jpeg *.tiff *.tif)",
        )
        if not path:
            return
        bgr = imread_safe(path)
        if bgr is None:
            self.lbl_test.setText("Cannot load image.")
            return
        cols = self.spn_cols.value()
        rows = self.spn_rows.value()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        self.btn_test.setEnabled(False)
        self.lbl_test.setText("Detecting… (running in background)")
        self.lbl_test.setStyleSheet("color: #0969da; font-size: 12px;")

        self._qt = _QuickTestThread(gray, bgr, cols, rows, parent=self)
        self._qt.result_ready.connect(self._on_quick_test_done)
        self._qt.finished.connect(lambda: self.btn_test.setEnabled(True))
        self._qt.start()

    def _on_quick_test_done(self, found, _corners, ann, msg):
        self.img_test.update_frame(ann)
        self.lbl_test.setText(msg)
        if found:
            self.lbl_test.setStyleSheet(
                "color: #1a7f37; font-weight: 700; font-size: 12px;"
            )
        else:
            self.lbl_test.setStyleSheet(
                "color: #cf222e; font-weight: 700; font-size: 12px;"
            )


# ── Page 2: collect calibration images ───────────────────────────────────────


class _WizImagesPage(QWizardPage):
    _SC_STEADY = 20
    _SC_COOLDOWN = 40
    _SC_MAX = 25

    def __init__(self, wiz):
        super().__init__()
        self._wiz = wiz
        self.setTitle("Step 2 of 4 — Collect Images")
        self.setSubTitle(
            "Capture 15–25 images or load from disk. "
            "Cover the full frame at varied angles and distances."
        )
        self._cap_dir = os.path.join(os.getcwd(), "calib_images")
        self._sc_state = "SEARCH"
        self._sc_cnt = 0
        self._live_det = LiveBoardDetector()
        self._prev_tmr = QTimer(self)
        self._prev_tmr.setInterval(100)
        self._prev_tmr.timeout.connect(self._tick_prev)
        self._sc_tmr = QTimer(self)
        self._sc_tmr.setInterval(100)
        self._sc_tmr.timeout.connect(self._tick_smart)
        self._build()

    def initializePage(self):
        self._live_det.set_board(self._wiz._cols, self._wiz._rows)
        self._prev_tmr.start()
        self._sync_list()

    def cleanupPage(self):
        self._prev_tmr.stop()
        self._sc_tmr.stop()
        self.btn_smart.setChecked(False)

    def isComplete(self):
        return len(self._wiz._paths) >= 5

    def _build(self):
        root = QHBoxLayout(self)
        root.setSpacing(10)

        # LEFT: camera live preview
        left = QVBoxLayout()
        left.setSpacing(6)
        self.img_cam = ImageWidget()
        self.img_cam.setMinimumSize(320, 240)
        self.img_cam.setText("Camera preview\n(start camera in Live View first)")
        left.addWidget(self.img_cam, 1)
        self.lbl_board = QLabel("Board: waiting for camera…")
        self.lbl_board.setStyleSheet("font-size: 11px; color: #57606a;")
        left.addWidget(self.lbl_board)
        self.btn_capture = QPushButton("📷  Capture Image")
        self.btn_capture.setObjectName("g")
        self.btn_capture.setFixedHeight(32)
        self.btn_capture.clicked.connect(self._capture)
        left.addWidget(self.btn_capture)
        self.btn_smart = QPushButton("🎯  Smart Capture  (auto when board steady)")
        self.btn_smart.setCheckable(True)
        self.btn_smart.setObjectName("b")
        self.btn_smart.setFixedHeight(32)
        self.btn_smart.toggled.connect(self._toggle_smart)
        left.addWidget(self.btn_smart)
        root.addLayout(left, 5)

        # RIGHT: image list
        right = QVBoxLayout()
        right.setSpacing(6)
        self.lbl_count = QLabel("0 images  —  need at least 5 to proceed")
        self.lbl_count.setStyleSheet(
            "font-size: 12px; font-weight: 700; color: #cf222e;"
        )
        right.addWidget(self.lbl_count)
        self.lst = QListWidget()
        self.lst.setSelectionMode(QListWidget.ExtendedSelection)
        right.addWidget(self.lst, 1)
        br = QHBoxLayout()
        self.btn_load = QPushButton("📂  Load…")
        self.btn_load.setObjectName("b")
        self.btn_load.clicked.connect(self._load)
        self.btn_rm = QPushButton("🗑 Remove")
        self.btn_rm.clicked.connect(self._remove)
        self.btn_clr = QPushButton("✕ Clear")
        self.btn_clr.clicked.connect(self._clear)
        for b in (self.btn_load, self.btn_rm, self.btn_clr):
            b.setFixedHeight(28)
            br.addWidget(b)
        right.addLayout(br)
        root.addLayout(right, 3)

    def _tick_prev(self):
        frame = getattr(self._wiz._live_tab, "_raw_frame", None)
        if frame is None:
            return
        bgr = frame.copy()
        ih, iw = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self._live_det.submit(gray, iw, ih)
        found, corners = self._live_det.get_result()
        if found and corners is not None:
            cv2.drawChessboardCorners(
                bgr, (self._wiz._cols, self._wiz._rows), corners, True
            )
        self.img_cam.update_frame(bgr)

    def _toggle_smart(self, on):
        if on:
            self._sc_state = "SEARCH"
            self._sc_cnt = 0
            self._sc_tmr.start()
        else:
            self._sc_tmr.stop()
            self.lbl_board.setText("Smart capture off.")

    def _tick_smart(self):
        found, _ = self._live_det.get_result()
        if self._sc_state == "SEARCH":
            if found:
                self._sc_cnt += 1
                self.lbl_board.setText(
                    f"Board detected — hold steady ({self._sc_cnt}/{self._SC_STEADY})…"
                )
                if self._sc_cnt >= self._SC_STEADY:
                    self._capture()
                    self._sc_state = "COOLDOWN"
                    self._sc_cnt = self._SC_COOLDOWN
            else:
                self._sc_cnt = 0
                self.lbl_board.setText("Searching for board…")
        else:
            self._sc_cnt -= 1
            self.lbl_board.setText("✓ Captured!  Move board to a new position…")
            if self._sc_cnt <= 0:
                self._sc_state = "SEARCH"
        if len(self._wiz._paths) >= self._SC_MAX:
            self.btn_smart.setChecked(False)

    def _capture(self):
        frame = getattr(self._wiz._live_tab, "_raw_frame", None)
        if frame is None:
            QMessageBox.warning(
                self, "No Frame", "Start the camera in Live View first."
            )
            return
        os.makedirs(self._cap_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:22]
        path = os.path.join(self._cap_dir, f"calib_{ts}.png")
        cv2.imwrite(path, frame)
        self._add(path)

    def _load(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Load Calibration Images",
            "",
            "Images (*.png *.bmp *.jpg *.jpeg *.tiff *.tif)",
        )
        for p in paths:
            self._add(p)

    def _add(self, path):
        if path not in self._wiz._paths:
            self._wiz._paths.append(path)
            self.lst.addItem(os.path.basename(path))
            self._refresh_count()
            self.completeChanged.emit()

    def _remove(self):
        rows = sorted({self.lst.row(i) for i in self.lst.selectedItems()}, reverse=True)
        for r in rows:
            del self._wiz._paths[r]
            self.lst.takeItem(r)
        self._refresh_count()
        self.completeChanged.emit()

    def _clear(self):
        self._wiz._paths.clear()
        self.lst.clear()
        self._refresh_count()
        self.completeChanged.emit()

    def _sync_list(self):
        self.lst.clear()
        for p in self._wiz._paths:
            self.lst.addItem(os.path.basename(p))
        self._refresh_count()

    def _refresh_count(self):
        n = len(self._wiz._paths)
        if n < 5:
            txt, col = f"{n} images — need {5-n} more to proceed", "#cf222e"
        elif n < 10:
            txt, col = (
                f"{n} images — add more for better accuracy (15+ ideal)",
                "#9a6700",
            )
        elif n < 15:
            txt, col = f"{n} images — good, more angles improve accuracy", "#0969da"
        else:
            txt, col = f"✅  {n} images — excellent coverage!", "#1a7f37"
        self.lbl_count.setText(txt)
        self.lbl_count.setStyleSheet(
            f"font-size: 12px; font-weight: 700; color: {col};"
        )


# ── Page 3: detect corners + calibrate (auto-starts on entry) ────────────────


class _WizCalibPage(QWizardPage):
    def __init__(self, wiz):
        super().__init__()
        self._wiz = wiz
        self._done = False
        self._ann_cache = {}  # idx → annotated BGR, filled by _on_img
        self.setTitle("Step 3 of 4 — Detect & Calibrate")
        self.setSubTitle(
            "Detecting checkerboard corners in all images, "
            "then computing calibration automatically."
        )
        self._build()

    def initializePage(self):
        self._done = False
        self.completeChanged.emit()
        self._wire()
        self._start()

    def cleanupPage(self):
        self._unwire()

    def isComplete(self):
        return self._done

    def _build(self):
        root = QHBoxLayout(self)
        root.setSpacing(10)

        # ── LEFT: detection + calibration status ─────────────────────
        left = QVBoxLayout()
        left.setSpacing(8)

        dg = QGroupBox("Phase 1 — Corner Detection")
        dl = QVBoxLayout(dg)
        self.lbl_board_hint = QLabel()
        self.lbl_board_hint.setStyleSheet(
            "font-size: 11px; font-weight: 700; color: #0969da;"
        )
        dl.addWidget(self.lbl_board_hint)
        self.lbl_det = QLabel("Waiting…")
        dl.addWidget(self.lbl_det)
        self.prog_det = QProgressBar()
        self.prog_det.setRange(0, 100)
        self.prog_det.setValue(0)
        dl.addWidget(self.prog_det)
        self.tbl = QTableWidget(0, 2)
        self.tbl.setHorizontalHeaderLabels(["Image", "Result"])
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents
        )
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl.setMaximumHeight(160)
        self.tbl.itemSelectionChanged.connect(self._preview_selected)
        dl.addWidget(self.tbl)

        # Action row
        rr = QHBoxLayout()
        self.btn_autosize = QPushButton("⚡ Auto-detect Size")
        self.btn_autosize.setObjectName("b")
        self.btn_autosize.setFixedHeight(26)
        self.btn_autosize.setVisible(False)
        self.btn_autosize.clicked.connect(self._auto_detect)
        self.btn_retry = QPushButton("↺ Retry")
        self.btn_retry.setFixedHeight(26)
        self.btn_retry.setVisible(False)
        self.btn_retry.clicked.connect(self._start)
        self.btn_back_dims = QPushButton("← Fix Board Dimensions")
        self.btn_back_dims.setFixedHeight(26)
        self.btn_back_dims.setVisible(False)
        self.btn_back_dims.clicked.connect(lambda: self.wizard().back())
        for b in (self.btn_autosize, self.btn_retry, self.btn_back_dims):
            rr.addWidget(b)
        rr.addStretch()
        dl.addLayout(rr)
        left.addWidget(dg)

        cg = QGroupBox("Phase 2 — Calibration  (calibrateCameraRO + σ-clipping)")
        cl = QVBoxLayout(cg)
        self.lbl_cal = QLabel("Waiting for detection to finish…")
        cl.addWidget(self.lbl_cal)
        self.prog_cal = QProgressBar()
        self.prog_cal.setRange(0, 0)
        self.prog_cal.setVisible(False)
        cl.addWidget(self.prog_cal)
        self.lbl_rms = QLabel()
        self.lbl_rms.setStyleSheet("font-size: 14px; font-weight: 700;")
        cl.addWidget(self.lbl_rms)
        left.addWidget(cg)
        left.addStretch()
        root.addLayout(left, 3)

        # ── RIGHT: first-image preview ───────────────────────────────
        right = QVBoxLayout()
        right.setSpacing(4)
        right.addWidget(QLabel("Image preview  (click row to inspect):"))
        self.img_prev = ImageWidget()
        self.img_prev.setMinimumSize(220, 180)
        self.img_prev.setText("Select a row\nto preview")
        right.addWidget(self.img_prev, 1)
        self.lbl_prev_name = QLabel()
        self.lbl_prev_name.setStyleSheet("font-size: 10px; color: #57606a;")
        self.lbl_prev_name.setAlignment(Qt.AlignCenter)
        right.addWidget(self.lbl_prev_name)
        root.addLayout(right, 2)

    def _wire(self):
        t = self._wiz._thread
        t.progress.connect(self._on_prog)
        t.image_done.connect(self._on_img)
        t.finished_ok.connect(self._on_ok)
        t.error_msg.connect(self._on_err)

    def _unwire(self):
        t = self._wiz._thread
        for sig, slot in [
            (t.progress, self._on_prog),
            (t.image_done, self._on_img),
            (t.finished_ok, self._on_ok),
            (t.error_msg, self._on_err),
        ]:
            try:
                sig.disconnect(slot)
            except Exception:
                pass

    def _start(self):
        w = self._wiz
        t = w._thread
        if t.isRunning():
            t.requestInterruption()
            t.wait(500)
        n = len(w._paths)
        self._ann_cache = {}  # idx → annotated BGR
        self.tbl.setRowCount(n)
        for i, p in enumerate(w._paths):
            self.tbl.setItem(i, 0, QTableWidgetItem(os.path.basename(p)))
            it = QTableWidgetItem("—")
            it.setTextAlignment(Qt.AlignCenter)
            self.tbl.setItem(i, 1, it)
        self.prog_det.setValue(0)
        self.prog_cal.setVisible(False)
        self.lbl_det.setText(f"Detecting corners in {n} images…")
        self.lbl_cal.setText("Waiting for detection to finish…")
        self.lbl_rms.setText("")
        self.lbl_board_hint.setText(
            f"Looking for {w._cols}×{w._rows} inner corners  "
            f"({w._btype},  {w._sq_mm:.1f} mm squares)"
        )
        for b in (self.btn_autosize, self.btn_retry, self.btn_back_dims):
            b.setVisible(False)
        # Show the first image immediately so user can verify it's correct
        if w._paths:
            bgr0 = imread_safe(w._paths[0])
            if bgr0 is not None:
                self.img_prev.update_frame(bgr0)
                self.lbl_prev_name.setText(os.path.basename(w._paths[0]))
        t.board_type = w._btype
        t.cols = w._cols
        t.rows = w._rows
        t.square_mm = w._sq_mm
        t.image_paths = list(w._paths)
        t.crop_roi = w._crop_roi
        t.thorough_mode = True
        t.high_distortion = w._high_distortion
        t.partial_detections = w._partial_detect
        t.start()

    def _on_prog(self, done, total):
        self.prog_det.setValue(int(done / total * 100))
        self.lbl_det.setText(f"Detection: {done} / {total} images…")
        if done == total:
            self.lbl_cal.setText("Computing calibration…")
            self.prog_cal.setVisible(True)

    def _on_img(self, idx, found, ann):
        item = self.tbl.item(idx, 1)
        if item is None:
            return
        if found:
            item.setText("✓  Found")
            item.setForeground(QColor("#1a7f37"))
        else:
            item.setText("✗  Not found")
            item.setForeground(QColor("#cf222e"))
        if ann is not None:
            self._ann_cache[idx] = ann
            # Auto-preview first result
            if idx == 0 or (
                not found
                and not any(
                    self._ann_cache.get(j) is not None
                    for j in range(idx)
                    if self.tbl.item(j, 1) and "✓" in (self.tbl.item(j, 1).text() or "")
                )
            ):
                self.img_prev.update_frame(ann)
                name = ""
                p_item = self.tbl.item(idx, 0)
                if p_item:
                    name = p_item.text()
                self.lbl_prev_name.setText(f'{"✓" if found else "✗"}  {name}')

    def _on_ok(self, mm_per_px, rms_um, _mean_px, _std_um, K, D):
        w = self._wiz
        w._mm_per_px = mm_per_px
        w._rms_um = rms_um
        w._K = K
        w._D = D
        w._n_detected = sum(
            1
            for i in range(self.tbl.rowCount())
            if self.tbl.item(i, 1) and "✓" in (self.tbl.item(i, 1).text() or "")
        )
        self.prog_cal.setVisible(False)
        if rms_um < 200:
            grade, col = "Excellent", "#1a7f37"
        elif rms_um < 500:
            grade, col = "Good", "#9a6700"
        elif rms_um < 1000:
            grade, col = "Acceptable", "#0969da"
        else:
            grade, col = "Poor — add more images", "#cf222e"
        self.lbl_rms.setText(
            f"RMS: <b>{rms_um:.1f} µm</b>  |  "
            f'Quality: <b style="color:{col}">{grade}</b>'
        )
        self.lbl_cal.setText(
            f"✅  Done — {w._n_detected} / {len(w._paths)} images used"
        )
        self.lbl_det.setText(
            f"Detection: {w._n_detected} / {len(w._paths)} boards found"
        )
        self._done = True
        self.completeChanged.emit()

    def _on_err(self, msg):
        self.prog_cal.setVisible(False)
        short = msg.split("\n")[0][:120]
        self.lbl_cal.setText(f"⚠  {short}")
        self.btn_retry.setVisible(True)
        self.btn_back_dims.setVisible(True)
        # Auto-run auto-detect so user doesn't have to click manually
        self.lbl_det.setText("Board not found — running auto-detect…")
        self.btn_autosize.setVisible(False)
        QTimer.singleShot(300, self._auto_detect)

    def _auto_detect(self):
        w = self._wiz
        if not w._paths:
            return
        bgr = imread_safe(w._paths[0])
        if bgr is None:
            return
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        t = w._thread
        if t.isRunning():
            t.requestInterruption()
            t.wait(500)
        t.auto_detect_done.connect(self._on_autodet)
        t._mode = "auto_detect"
        t._ad_gray = gray
        t.start()

    def _on_autodet(self, result):
        try:
            self._wiz._thread.auto_detect_done.disconnect(self._on_autodet)
        except Exception:
            pass
        if result:
            w = self._wiz
            w._cols, w._rows = result
            p1 = self.wizard().page(CalibrationWizard.PG_BOARD)
            p1.spn_cols.setValue(result[0])
            p1.spn_rows.setValue(result[1])
            self.lbl_board_hint.setText(
                f"Auto-detected: {result[0]}×{result[1]} inner corners — retrying…"
            )
            self.lbl_det.setText("Retrying with detected board size…")
            self._start()
        else:
            self.lbl_board_hint.setText(
                "⚠  Auto-detect failed — all sizes from 3×3 to 22×16 tried."
            )
            self.lbl_det.setText("Detection failed.  Common causes:")
            self.lbl_cal.setText(
                "1. Board fills the frame — ensure ≥1 white square of margin on all sides\n"
                "2. Image is blurry or out of focus\n"
                "3. Board size truly outside 3×3 – 22×16 range\n\n"
                '→ Click "← Fix Board Dimensions" and manually enter the inner corner count\n'
                "   (Inner corners = squares per side  minus  1)\n"
                "   e.g. a 10×8 square board → enter 9 cols, 7 rows"
            )
            self.btn_autosize.setVisible(True)
            self.btn_back_dims.setVisible(True)

    def _preview_selected(self):
        """Show annotated image for the selected table row."""
        rows = self.tbl.selectedItems()
        if not rows:
            return
        idx = self.tbl.row(rows[0])
        ann = self._ann_cache.get(idx)
        w = self._wiz
        if ann is not None:
            self.img_prev.update_frame(ann)
        elif idx < len(w._paths):
            bgr = imread_safe(w._paths[idx])
            if bgr is not None:
                self.img_prev.update_frame(bgr)
        name = ""
        p_item = self.tbl.item(idx, 0)
        if p_item:
            name = p_item.text()
        r_item = self.tbl.item(idx, 1)
        status = r_item.text() if r_item else ""
        self.lbl_prev_name.setText(f"{status}  {name}")


# ── Page 4: results, undistort preview, save ─────────────────────────────────


class _WizResultPage(QWizardPage):
    def __init__(self, wiz):
        super().__init__()
        self._wiz = wiz
        self.setTitle("Step 4 of 4 — Results & Save")
        self.setSubTitle(
            "Review calibration quality, verify undistortion, "
            "then save to disk or apply to the detector."
        )
        self._build()

    def initializePage(self):
        self._populate()

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Quality banner
        self.lbl_quality = QLabel()
        self.lbl_quality.setAlignment(Qt.AlignCenter)
        self.lbl_quality.setMinimumHeight(44)
        self.lbl_quality.setStyleSheet(
            "font-size: 17px; font-weight: 700; border-radius: 6px; padding: 6px;"
        )
        root.addWidget(self.lbl_quality)

        # Splitter: params left | undistort preview right
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(4)
        split.setChildrenCollapsible(False)

        # ── parameters panel ──────────────────────────────────────────
        pg = QGroupBox("Calibration Parameters")
        pl = QGridLayout(pg)
        pl.setSpacing(6)
        self._vals = {}
        for i, (key, lbl) in enumerate(
            [
                ("rms", "RMS error:"),
                ("mmpx", "mm / pixel:"),
                ("used", "Images used:"),
                ("fx", "Focal length fx:"),
                ("fy", "Focal length fy:"),
                ("cx", "Principal point cx:"),
                ("cy", "Principal point cy:"),
            ]
        ):
            lk = QLabel(lbl)
            lk.setStyleSheet("font-weight: 600; font-size: 11px; color: #57606a;")
            lv = QLabel("—")
            lv.setStyleSheet("font-size: 12px;")
            pl.addWidget(lk, i, 0)
            pl.addWidget(lv, i, 1)
            self._vals[key] = lv
        pl.addWidget(QLabel("Distortion coeffs:"), 7, 0)
        self.txt_dist = QTextEdit()
        self.txt_dist.setReadOnly(True)
        self.txt_dist.setMaximumHeight(48)
        pl.addWidget(self.txt_dist, 7, 1)
        pl.setColumnStretch(1, 1)

        # Action buttons
        br = QHBoxLayout()
        self.btn_save = QPushButton("💾  Save calibration.json")
        self.btn_save.setObjectName("g")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save)
        self.btn_apply = QPushButton("⚡  Apply to Detector + Hand-Eye")
        self.btn_apply.setObjectName("b")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._apply)
        br.addWidget(self.btn_save)
        br.addWidget(self.btn_apply)
        br.addStretch()

        pw = QWidget()
        pvl = QVBoxLayout(pw)
        pvl.setContentsMargins(4, 4, 4, 4)
        pvl.addWidget(pg)
        pvl.addLayout(br)
        pvl.addStretch()
        split.addWidget(pw)

        # ── undistort preview panel ───────────────────────────────────
        ug = QGroupBox("Undistortion Preview  (barrel distortion removal)")
        ul = QVBoxLayout(ug)
        self.lbl_undist_info = QLabel(
            "Select an image below to compare original vs undistorted."
        )
        self.lbl_undist_info.setStyleSheet("font-size: 11px; color: #57606a;")
        ul.addWidget(self.lbl_undist_info)

        # Before / After side-by-side
        img_row = QHBoxLayout()
        before_box = QVBoxLayout()
        before_box.addWidget(QLabel("Original (distorted)"))
        self.img_before = ImageWidget()
        self.img_before.setMinimumSize(200, 150)
        self.img_before.setText("—")
        before_box.addWidget(self.img_before, 1)
        img_row.addLayout(before_box)

        after_box = QVBoxLayout()
        after_box.addWidget(QLabel("Undistorted (barrel distortion removed)"))
        self.img_after = ImageWidget()
        self.img_after.setMinimumSize(200, 150)
        self.img_after.setText("—")
        after_box.addWidget(self.img_after, 1)
        img_row.addLayout(after_box)
        ul.addLayout(img_row, 1)

        self.cmb_undist_img = QComboBox()
        self.cmb_undist_img.setPlaceholderText("Choose image…")
        self.cmb_undist_img.currentIndexChanged.connect(self._show_undistort)
        ul.addWidget(self.cmb_undist_img)

        self.btn_save_undist = QPushButton("💾  Save All Undistorted Images…")
        self.btn_save_undist.setEnabled(False)
        self.btn_save_undist.clicked.connect(self._save_undistorted)
        ul.addWidget(self.btn_save_undist)

        split.addWidget(ug)
        split.setSizes([420, 500])
        root.addWidget(split, 1)

    def _populate(self):
        w = self._wiz
        rms = w._rms_um or 0.0
        mm = w._mm_per_px or 0.0
        if rms < 200:
            grade, bg, fg = "Excellent  ✓", "#1a7f37", "#fff"
        elif rms < 500:
            grade, bg, fg = "Good  ✓", "#9a6700", "#fff"
        elif rms < 1000:
            grade, bg, fg = "Acceptable", "#0969da", "#fff"
        else:
            grade, bg, fg = "Poor — capture more varied images", "#cf222e", "#fff"
        self.lbl_quality.setText(f"Quality: {grade}   |   RMS = {rms:.1f} µm")
        self.lbl_quality.setStyleSheet(
            f"font-size: 17px; font-weight: 700; border-radius: 6px; padding: 6px;"
            f"background: {bg}; color: {fg};"
        )
        self._vals["rms"].setText(f"<b>{rms:.2f} µm</b>")
        self._vals["mmpx"].setText(f"{mm:.6f} mm/px")
        self._vals["used"].setText(f"{w._n_detected} / {len(w._paths)} images")
        K = w._K
        if K is not None:
            self._vals["fx"].setText(f"{K[0,0]:.2f} px")
            self._vals["fy"].setText(f"{K[1,1]:.2f} px")
            self._vals["cx"].setText(f"{K[0,2]:.2f} px")
            self._vals["cy"].setText(f"{K[1,2]:.2f} px")
            D = w._D
            self.txt_dist.setText(
                "  ".join(f"{v:.6f}" for v in (D.flatten() if D is not None else []))
            )
            self.btn_save.setEnabled(True)
            self.btn_apply.setEnabled(True)
            self.btn_save_undist.setEnabled(True)
            # Populate combo box for undistort preview
            self.cmb_undist_img.clear()
            for p in w._paths:
                self.cmb_undist_img.addItem(os.path.basename(p), p)
            if self.cmb_undist_img.count():
                self.cmb_undist_img.setCurrentIndex(0)
                self._show_undistort(0)
        else:
            for key in ("fx", "fy", "cx", "cy"):
                self._vals[key].setText("N/A  (need ≥ 5 detected images)")

    def _show_undistort(self, idx):
        """Show before/after undistortion for the selected image."""
        w = self._wiz
        if w._K is None or idx < 0 or idx >= self.cmb_undist_img.count():
            return
        path = self.cmb_undist_img.itemData(idx)
        bgr = imread_safe(path)
        if bgr is None:
            self.lbl_undist_info.setText(f'Cannot load: {os.path.basename(path or "")}')
            return
        self.img_before.update_frame(bgr)
        try:
            K = np.asarray(w._K, dtype=np.float64)
            D = np.asarray(w._D, dtype=np.float64)
            h, ww = bgr.shape[:2]
            if getattr(w, "_high_distortion", False):
                # Fisheye undistortion
                D4 = D.flatten()[:4].reshape(4, 1)
                K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                    K, D4, (ww, h), np.eye(3), balance=0.0
                )
                map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                    K, D4, np.eye(3), K_new, (ww, h), cv2.CV_32FC1
                )
                undist = cv2.remap(
                    bgr,
                    map1,
                    map2,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                )
                self.img_after.update_frame(undist)
                self.lbl_undist_info.setText(
                    f"{os.path.basename(path)}  —  fisheye undistorted (4 coeffs)"
                )
            else:
                # Standard / rational model undistortion
                Df = D.flatten()
                new_K, roi = cv2.getOptimalNewCameraMatrix(K, Df, (ww, h), alpha=0)
                map1, map2 = cv2.initUndistortRectifyMap(
                    K, Df, None, new_K, (ww, h), cv2.CV_32FC1
                )
                undist = cv2.remap(
                    bgr,
                    map1,
                    map2,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                )
                x, y, rw, rh = roi
                if rw > 10 and rh > 10:
                    undist = undist[y : y + rh, x : x + rw]
                self.img_after.update_frame(undist)
                self.lbl_undist_info.setText(
                    f"{os.path.basename(path)}  —  undistorted "
                    f"({Df.shape[0]} coeffs,  ROI {rw}×{rh})"
                )
        except Exception as exc:
            self.lbl_undist_info.setText(f"Undistort error: {exc}")
            import traceback

            traceback.print_exc()

    def _save_undistorted(self):
        w = self._wiz
        if w._K is None:
            return
        out_dir = QFileDialog.getExistingDirectory(
            self, "Save Undistorted Images To…", os.getcwd()
        )
        if not out_dir:
            return
        K = np.asarray(w._K, dtype=np.float64)
        D = np.asarray(w._D, dtype=np.float64).flatten()
        saved, errors = 0, []
        for path in w._paths:
            bgr = imread_safe(path)
            if bgr is None:
                errors.append(os.path.basename(path))
                continue
            try:
                h, ww = bgr.shape[:2]
                new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, (ww, h), alpha=0)
                map1, map2 = cv2.initUndistortRectifyMap(
                    K, D, None, new_K, (ww, h), cv2.CV_32FC1
                )
                undist = cv2.remap(
                    bgr,
                    map1,
                    map2,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                )
                x, y, rw, rh = roi
                if rw > 10 and rh > 10:
                    undist = undist[y : y + rh, x : x + rw]
                name = "undist_" + os.path.basename(path)
                cv2.imwrite(os.path.join(out_dir, name), undist)
                saved += 1
            except Exception as exc:
                errors.append(f"{os.path.basename(path)}: {exc}")
        msg = f"Saved {saved} undistorted images to:\n{out_dir}"
        if errors:
            msg += f"\n\nFailed ({len(errors)}):\n" + "\n".join(errors[:5])
        QMessageBox.information(self, "Done", msg)

    def _save(self):
        w = self._wiz
        data = {"mm_per_pixel": w._mm_per_px, "rms_um": w._rms_um}
        if w._K is not None:
            data["camera_matrix"] = w._K.tolist()
            data["dist_coeffs"] = w._D.tolist()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Calibration", "calibration.json", "JSON (*.json)"
        )
        if path:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            QMessageBox.information(self, "Saved", f"Calibration saved to:\n{path}")

    def _apply(self):
        w = self._wiz
        if w._det and w._mm_per_px:
            w._det.mm_per_pixel = w._mm_per_px
        if w._cal is not None and w._K is not None:
            try:
                w._cal.set_intrinsics(w._K, w._D)
            except Exception:
                pass
        if w._live_tab is not None:
            try:
                w._live_tab.lbl_mmpx.setText(f"{w._mm_per_px:.6f}")
            except Exception:
                pass
        QMessageBox.information(
            self,
            "Applied",
            f"mm/pixel = {w._mm_per_px:.6f}\n"
            f"Camera matrix K and distortion D applied.",
        )


def _slot_btn_style(bg: str, hover: str) -> str:
    """Compact style string for slot control buttons."""
    return (
        f"QPushButton{{background:{bg};color:#fff;border:none;"
        f"border-radius:4px;font-size:11px;font-weight:700}}"
        f"QPushButton:hover{{background:{hover}}}"
        f"QPushButton:disabled{{background:#b0b8c1;color:#fff}}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Camera Discovery Dialog  — enumerate available cameras
# ─────────────────────────────────────────────────────────────────────────────


class CameraDiscoveryDialog(QDialog):
    """
    Enumerate Basler (pypylon), Baumer (neoapi), and webcam devices.
    User selects a row and clicks OK; get_selected() returns the choice dict.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Camera — Discovery")
        self.resize(820, 460)
        self._selected_info = None
        self._build()
        self._scan()

    def _build(self):
        root = QVBoxLayout(self)

        tb = QHBoxLayout()
        self.btn_scan = QPushButton("🔍  Scan / Refresh")
        self.btn_scan.setObjectName("b")
        self.lbl_status = QLabel("Scanning…")
        self.lbl_status.setStyleSheet("color:#656d76;font-size:11px")
        tb.addWidget(self.btn_scan)
        tb.addWidget(self.lbl_status)
        tb.addStretch()
        root.addLayout(tb)

        self.tbl = QTableWidget(0, 6)
        self.tbl.setHorizontalHeaderLabels(
            ["Type", "Model", "Serial Number", "IP Address", "MAC Address", "Interface"]
        )
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        root.addWidget(self.tbl, 1)

        mg = QGroupBox("Manual entry (webcam / fallback)")
        ml = QHBoxLayout(mg)
        ml.addWidget(QLabel("Backend:"))
        self.cmb_manual = QComboBox()
        self.cmb_manual.addItems(CameraThread.BACKENDS)
        self.cmb_manual.setFixedWidth(130)
        ml.addWidget(self.cmb_manual)
        ml.addWidget(QLabel("Device index:"))
        self.spn_manual = QSpinBox()
        self.spn_manual.setRange(0, 15)
        self.spn_manual.setFixedWidth(56)
        ml.addWidget(self.spn_manual)
        ml.addStretch()
        root.addWidget(mg)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        root.addWidget(btns)

        self.btn_scan.clicked.connect(self._scan)
        self.tbl.itemSelectionChanged.connect(self._on_selection)
        self.tbl.doubleClicked.connect(self.accept)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)

    def _scan(self):
        self.tbl.setRowCount(0)
        self._selected_info = None
        self.lbl_status.setText("Scanning…")
        found = []

        # Basler pypylon
        try:
            from pypylon import pylon  # type: ignore

            for idx, d in enumerate(pylon.TlFactory.GetInstance().EnumerateDevices()):
                found.append(
                    {
                        "type": "Basler",
                        "model": d.GetModelName() if d.IsModelNameAvailable() else "--",
                        "serial": (
                            d.GetSerialNumber() if d.IsSerialNumberAvailable() else "--"
                        ),
                        "ip": (d.GetIpAddress() if hasattr(d, "GetIpAddress") else "")
                        or "--",
                        "mac": (
                            d.GetMacAddress() if hasattr(d, "GetMacAddress") else ""
                        )
                        or "--",
                        "iface": (
                            d.GetDeviceClass() if hasattr(d, "GetDeviceClass") else ""
                        )
                        or "--",
                        "backend": "pypylon-mono",
                        "device_index": idx,
                        "device_serial": (
                            d.GetSerialNumber() if d.IsSerialNumberAvailable() else ""
                        ),
                    }
                )
        except Exception:
            pass

        # Baumer neoapi
        try:
            import neoapi as _neo  # type: ignore

            cam_list = _neo.CamInfoList()
            for i in range(cam_list.GetCount()):
                info = cam_list.GetCamInfo(i)
                found.append(
                    {
                        "type": "Baumer",
                        "model": getattr(info, "sModelName", "--"),
                        "serial": getattr(info, "sSerialNumber", "--"),
                        "ip": "--",
                        "mac": "--",
                        "iface": "GigE",
                        "backend": "neoapi",
                        "device_index": i,
                        "device_serial": getattr(info, "sSerialNumber", ""),
                    }
                )
        except Exception:
            pass

        # Webcam quick scan (indices 0–3)
        try:
            for idx in range(4):
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap.isOpened():
                    found.append(
                        {
                            "type": "Webcam",
                            "model": f"Webcam #{idx}",
                            "serial": "--",
                            "ip": "--",
                            "mac": "--",
                            "iface": "USB",
                            "backend": "webcam",
                            "device_index": idx,
                            "device_serial": "",
                        }
                    )
                cap.release()
        except Exception:
            pass

        for cam in found:
            r = self.tbl.rowCount()
            self.tbl.insertRow(r)
            for c, key in enumerate(["type", "model", "serial", "ip", "mac", "iface"]):
                item = QTableWidgetItem(cam.get(key, "--"))
                item.setTextAlignment(Qt.AlignCenter)
                if c == 0:
                    item.setData(Qt.UserRole, cam)
                self.tbl.setItem(r, c, item)

        self.lbl_status.setText(
            f"Found {len(found)} camera(s)"
            if found
            else "No cameras found — check connections and SDK"
        )

    def _on_selection(self):
        rows = self.tbl.selectionModel().selectedRows()
        if rows:
            item = self.tbl.item(rows[0].row(), 0)
            self._selected_info = item.data(Qt.UserRole) if item else None

    def get_selected(self) -> dict:
        """Return selected camera dict, or manual-entry dict if nothing selected."""
        if self._selected_info:
            return self._selected_info
        return {
            "type": "Manual",
            "model": "--",
            "serial": "--",
            "ip": "--",
            "mac": "--",
            "iface": "--",
            "backend": self.cmb_manual.currentText(),
            "device_index": self.spn_manual.value(),
            "device_serial": "",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Camera IP Configuration Dialog  — Basler GigE IP config
# ─────────────────────────────────────────────────────────────────────────────


class CameraIPConfigDialog(QDialog):
    """Set static IP or enable DHCP for a Basler GigE camera via pypylon."""

    def __init__(self, cam_info: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Camera IP Configuration")
        self.resize(420, 280)
        self._info = cam_info
        self._build()

    def _build(self):
        root = QVBoxLayout(self)

        ig = QGroupBox("Camera")
        gl = QGridLayout(ig)
        for row, (lbl, key) in enumerate(
            [
                ("Model:", "model"),
                ("Serial:", "serial"),
                ("Current IP:", "ip"),
                ("MAC:", "mac"),
            ]
        ):
            gl.addWidget(QLabel(lbl), row, 0)
            v = QLabel(self._info.get(key, "--") or "--")
            v.setObjectName("v")
            gl.addWidget(v, row, 1)
        root.addWidget(ig)

        ng = QGroupBox("New Settings")
        nl = QGridLayout(ng)
        nl.addWidget(QLabel("Mode:"), 0, 0)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["Static", "DHCP"])
        nl.addWidget(self.cmb_mode, 0, 1)
        nl.addWidget(QLabel("IP Address:"), 1, 0)
        self.txt_ip = QLineEdit(self._info.get("ip", "192.168.0.10") or "192.168.0.10")
        nl.addWidget(self.txt_ip, 1, 1)
        nl.addWidget(QLabel("Subnet Mask:"), 2, 0)
        self.txt_sub = QLineEdit("255.255.255.0")
        nl.addWidget(self.txt_sub, 2, 1)
        nl.addWidget(QLabel("Gateway:"), 3, 0)
        self.txt_gw = QLineEdit("192.168.0.1")
        nl.addWidget(self.txt_gw, 3, 1)
        root.addWidget(ng)

        self.cmb_mode.currentTextChanged.connect(self._on_mode)
        self._on_mode("Static")

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("Apply")
        root.addWidget(btns)
        btns.accepted.connect(self._apply)
        btns.rejected.connect(self.reject)

    def _on_mode(self, mode: str):
        dhcp = mode == "DHCP"
        for w in (self.txt_ip, self.txt_sub, self.txt_gw):
            w.setEnabled(not dhcp)

    def _apply(self):
        mac = self._info.get("mac", "")
        if not mac or mac == "--":
            QMessageBox.warning(
                self,
                "IP Config",
                "No MAC address for this camera.\n"
                "Only Basler GigE cameras support IP configuration.",
            )
            return
        try:
            from pypylon import pylon  # type: ignore

            cfg = pylon.GigEConfigurator()
            if self.cmb_mode.currentText() == "DHCP":
                cfg.SetDhcpEnable(mac, True)
                QMessageBox.information(
                    self,
                    "IP Config",
                    "DHCP enabled.\nRestart the camera to obtain a new IP address.",
                )
            else:
                cfg.SetPersistentIp(
                    mac,
                    self.txt_ip.text().strip(),
                    self.txt_sub.text().strip(),
                    self.txt_gw.text().strip(),
                )
                QMessageBox.information(
                    self,
                    "IP Config",
                    f"Static IP {self.txt_ip.text().strip()} configured.\n"
                    "Restart the camera to activate.",
                )
            self.accept()
        except ImportError:
            QMessageBox.warning(
                self, "IP Config", "pypylon not installed.\npip install pypylon"
            )
        except Exception as exc:
            QMessageBox.critical(self, "IP Config Error", str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# Camera Slot Widget  — one camera + detection display panel
# ─────────────────────────────────────────────────────────────────────────────


class CameraSlotWidget(QWidget):
    """
    Self-contained panel for one camera feed with detection overlay.
    Slot 0 is the primary camera (uses MainWindow threads).
    Slots 1-3 own their own CameraThread + DetectorThread.
    """

    request_expand = pyqtSignal(int)

    def __init__(
        self,
        slot_idx: int,
        shared_det: ObjectDetector,
        cam: CameraThread = None,
        det_thread=None,
        parent=None,
    ):
        super().__init__(parent)
        self._idx = slot_idx
        self._shared_det = shared_det
        self._cam = cam
        self._det_thread = det_thread
        self._external = cam is not None  # True = managed by MainWindow
        self._device_serial = ""  # set by discovery dialog
        self._build()
        if self._external:
            self._wire_external()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(3)
        self.setStyleSheet(
            "CameraSlotWidget{background:#ffffff;border:1px solid #d0d7de;"
            "border-radius:6px}"
        )

        # ── title row ─────────────────────────────────────────────────
        hdr = QHBoxLayout()
        self.lbl_title = QLabel(f"Camera {self._idx + 1}")
        self.lbl_title.setStyleSheet("font-weight:700;font-size:12px;color:#0969da")
        self.led = QLabel("●")
        self.led.setStyleSheet("color:#d0d7de;font-size:13px")
        self.lbl_fps = QLabel("--")
        self.lbl_fps.setStyleSheet("color:#656d76;font-size:11px")
        self.btn_expand = QPushButton("⛶")
        self.btn_expand.setFixedSize(24, 24)
        self.btn_expand.setToolTip("Expand to single view")
        self.btn_expand.setStyleSheet(
            "QPushButton{background:#eaeef2;border:1px solid #d0d7de;"
            "border-radius:4px;font-size:12px}"
            "QPushButton:hover{background:#dde1e6}"
        )
        for w in [self.lbl_title, self.led, self.lbl_fps]:
            hdr.addWidget(w)
        hdr.addStretch()
        hdr.addWidget(self.btn_expand)
        root.addLayout(hdr)

        # ── controls row (hidden for primary slot) ─────────────────────
        self._ctrl = QWidget()
        ctl = QHBoxLayout(self._ctrl)
        ctl.setContentsMargins(0, 0, 0, 0)
        ctl.setSpacing(4)

        self.cmb_backend = QComboBox()
        self.cmb_backend.addItems(CameraThread.BACKENDS)
        self.cmb_backend.setFixedWidth(115)

        self.spn_device = QSpinBox()
        self.spn_device.setRange(0, 15)
        self.spn_device.setValue(self._idx)
        self.spn_device.setFixedWidth(44)
        self.spn_device.setToolTip("Device index (used for webcam / manual)")

        self.btn_discover = QPushButton("🔍 Discover…")
        self.btn_discover.setFixedHeight(26)
        self.btn_discover.setToolTip("Scan for available cameras")
        self.btn_discover.setStyleSheet(_slot_btn_style("#0969da", "#0860ca"))

        self.btn_conn = QPushButton("Connect")
        self.btn_conn.setFixedHeight(26)
        self.btn_conn.setStyleSheet(_slot_btn_style("#1a7f37", "#2da44e"))

        self.btn_disc = QPushButton("Disconnect")
        self.btn_disc.setEnabled(False)
        self.btn_disc.setFixedHeight(26)
        self.btn_disc.setStyleSheet(_slot_btn_style("#cf222e", "#a40e26"))

        for w in [
            QLabel("Backend:"),
            self.cmb_backend,
            QLabel("Idx:"),
            self.spn_device,
            self.btn_discover,
            self.btn_conn,
            self.btn_disc,
        ]:
            ctl.addWidget(w)
        ctl.addStretch()
        root.addWidget(self._ctrl)
        self._ctrl.setVisible(not self._external)

        # ── camera details panel (hidden until camera connects) ────────
        self._det_grp = QGroupBox("Camera Details")
        self._det_grp.setStyleSheet(
            "QGroupBox{border:1px solid #d0d7de;border-radius:4px;"
            "margin-top:8px;padding-top:6px;font-size:11px;color:#656d76}"
            "QGroupBox::title{subcontrol-origin:margin;left:8px;color:#656d76}"
        )
        dg = QGridLayout(self._det_grp)
        dg.setContentsMargins(6, 4, 6, 4)
        dg.setSpacing(2)
        self._info_labels = {}
        for row, (key, lbl) in enumerate(
            [("model", "Model:"), ("serial", "Serial:"), ("ip", "IP:"), ("mac", "MAC:")]
        ):
            dg.addWidget(QLabel(lbl), row, 0)
            v = QLabel("--")
            v.setObjectName("v")
            v.setStyleSheet("font-size:11px;color:#1a7f37;font-weight:600")
            dg.addWidget(v, row, 1)
            self._info_labels[key] = v
        self.btn_ip_cfg = QPushButton("⚙ IP Config…")
        self.btn_ip_cfg.setFixedHeight(22)
        self.btn_ip_cfg.setToolTip("Configure GigE camera IP address")
        self.btn_ip_cfg.setStyleSheet(
            "QPushButton{background:#9a6700;color:#fff;border:none;"
            "border-radius:3px;font-size:10px;font-weight:700}"
            "QPushButton:hover{background:#7d5400}"
        )
        dg.addWidget(self.btn_ip_cfg, 4, 0, 1, 2)
        root.addWidget(self._det_grp)
        self._det_grp.setVisible(False)

        # ── image display ─────────────────────────────────────────────
        self.img = ImageWidget()
        self.img.setMinimumSize(180, 130)
        root.addWidget(self.img, 1)

        # ── status bar ────────────────────────────────────────────────
        ftr = QHBoxLayout()
        self.lbl_count = QLabel("Objects: --")
        self.lbl_count.setStyleSheet("color:#656d76;font-size:11px")
        self.lbl_status = QLabel(
            "Primary camera" if self._external else "Not connected"
        )
        self.lbl_status.setStyleSheet("color:#656d76;font-size:11px")
        ftr.addWidget(self.lbl_count)
        ftr.addStretch()
        ftr.addWidget(self.lbl_status)
        root.addLayout(ftr)

        # wiring
        self.btn_discover.clicked.connect(self._open_discovery)
        self.btn_conn.clicked.connect(self._connect)
        self.btn_disc.clicked.connect(self._disconnect)
        self.btn_ip_cfg.clicked.connect(self._open_ip_config)
        self.btn_expand.clicked.connect(lambda: self.request_expand.emit(self._idx))

    # ── public API ────────────────────────────────────────────────────

    def set_primary_connected(self, ok: bool, status_text: str = ""):
        """Called by MainWindow when primary camera connects/disconnects."""
        color = "#1a7f37" if ok else "#d0d7de"
        self.led.setStyleSheet(f"color:{color};font-size:13px")
        self.lbl_status.setText(status_text or ("Connected" if ok else "Not connected"))

    def force_stop_async(self):
        """Signal threads to stop without waiting (for parallel shutdown)."""
        if not self._external:
            if self._det_thread:
                self._det_thread._active = False
                self._det_thread._event.set()
            if self._cam:
                self._cam.force_stop()

    def cleanup(self):
        if not self._external:
            self._cleanup_own_threads()

    # ── private ───────────────────────────────────────────────────────

    def _wire_external(self):
        if self._cam:
            self._cam.frame_ready.connect(self._on_frame)
            self._cam.fps_updated.connect(self._on_fps)
            self._cam.status_changed.connect(self._on_ext_status)
        if self._det_thread:
            self._det_thread.result_ready.connect(self._on_result)

    def _open_discovery(self):
        dlg = CameraDiscoveryDialog(self)
        if dlg.exec_() == QDialog.Accepted:
            info = dlg.get_selected()
            # pre-fill controls from selection
            be = info.get("backend", "webcam")
            idx_be = self.cmb_backend.findText(be)
            if idx_be >= 0:
                self.cmb_backend.setCurrentIndex(idx_be)
            self.spn_device.setValue(info.get("device_index", 0))
            self._device_serial = info.get("device_serial", "")
            # show the chosen camera info immediately (before connect)
            self._update_info_panel(
                {
                    "model": info.get("model", "--"),
                    "serial": info.get("serial", "--"),
                    "ip": info.get("ip", "--"),
                    "mac": info.get("mac", "--"),
                }
            )

    def _connect(self):
        backend = self.cmb_backend.currentText()
        cam = CameraThread(
            backend,
            device_serial=self._device_serial or None,
            device_index=self.spn_device.value() if not self._device_serial else -1,
        )

        det_obj = ObjectDetector(
            mm_per_pixel=self._shared_det.mm_per_pixel,
            min_area_px=self._shared_det.min_area_px,
        )
        det_obj.max_objects = self._shared_det.max_objects
        det_obj.origin_x_frac = self._shared_det.origin_x_frac
        det_obj.origin_y_frac = self._shared_det.origin_y_frac
        det_obj.frame_angle_deg = self._shared_det.frame_angle_deg
        det_obj.flip_x = self._shared_det.flip_x
        det_obj.flip_y = self._shared_det.flip_y

        det_thread = DetectorThread(det_obj)

        cam.frame_ready.connect(self._on_frame)
        cam.fps_updated.connect(self._on_fps)
        cam.status_changed.connect(self._on_cam_status)
        cam.frame_ready.connect(det_thread.submit)
        det_thread.result_ready.connect(self._on_result)

        det_thread.start()
        cam.start()

        self._cam = cam
        self._det_thread = det_thread
        self.btn_conn.setEnabled(False)
        self.btn_disc.setEnabled(True)
        self.cmb_backend.setEnabled(False)
        self.spn_device.setEnabled(False)
        self.btn_discover.setEnabled(False)

    def _disconnect(self):
        self._cleanup_own_threads()
        self.btn_conn.setEnabled(True)
        self.btn_disc.setEnabled(False)
        self.cmb_backend.setEnabled(True)
        self.spn_device.setEnabled(True)
        self.btn_discover.setEnabled(True)
        self._device_serial = ""
        self.led.setStyleSheet("color:#d0d7de;font-size:13px")
        self.lbl_status.setText("Disconnected")
        self.img.setText("No Signal")
        self.img._arr = None
        self.lbl_fps.setText("--")
        self.lbl_count.setText("Objects: --")
        self._det_grp.setVisible(False)

    def _cleanup_own_threads(self):
        """Signal threads to stop and wait briefly (non-blocking for app exit)."""
        if self._det_thread and not self._external:
            self._det_thread._active = False
            self._det_thread._event.set()
        if self._cam and not self._external:
            self._cam.force_stop()
            self._cam.wait(500)  # reduced: force_stop unblocks GetImage quickly
        if not self._external:
            self._cam = None
            self._det_thread = None

    def _update_info_panel(self, info: dict):
        for key, lbl in self._info_labels.items():
            lbl.setText(info.get(key, "--") or "--")
        self._det_grp.setVisible(True)
        # show IP config button only when MAC is available (GigE cameras)
        has_mac = bool(info.get("mac", "") and info.get("mac", "") != "--")
        self.btn_ip_cfg.setVisible(has_mac)

    def _open_ip_config(self):
        if not self._cam:
            return
        dlg = CameraIPConfigDialog(self._cam.camera_info, self)
        dlg.exec_()

    def _on_frame(self, bgr, _depth):
        if bgr is not None and isinstance(bgr, np.ndarray) and bgr.size > 0:
            self.img.update_frame(bgr)

    def _on_result(self, ann, _mask, poses):
        if ann is not None and isinstance(ann, np.ndarray) and ann.size > 0:
            self.img.update_frame(ann)
        n = (
            len(poses)
            if isinstance(poses, list)
            else (1 if getattr(poses, "found", False) else 0)
        )
        self.lbl_count.setText(f"Objects: {n}")

    def _on_fps(self, fps):
        self.lbl_fps.setText(f"FPS: {fps:.1f}")

    def _on_cam_status(self, s):
        ok = "Connected" in s and "Error" not in s
        self.led.setStyleSheet(f'color:{"#1a7f37" if ok else "#cf222e"};font-size:13px')
        self.lbl_status.setText(s)
        if ok and self._cam and self._cam.camera_info:
            self._update_info_panel(self._cam.camera_info)
        elif not ok:
            self._det_grp.setVisible(False)

    def _on_ext_status(self, s):
        ok = "Connected" in s and "Error" not in s
        self.led.setStyleSheet(f'color:{"#1a7f37" if ok else "#d0d7de"};font-size:13px')
        self.lbl_status.setText(s)
        if ok and self._cam and self._cam.camera_info:
            self._update_info_panel(self._cam.camera_info)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-View Tab  — dynamic grid of independent camera slots
# ─────────────────────────────────────────────────────────────────────────────


class MultiViewTab(QWidget):
    """
    Manages up to 4 camera slots in a 2×2 grid.
    Slot 0 = primary camera (shared with MainWindow).
    Slots 1-3 = independent cameras with own threads.
    Toggle between Multi-View grid and Single-View (one camera fullscreen).
    """

    MAX_SLOTS = 4

    def __init__(self, shared_det: ObjectDetector, parent=None):
        super().__init__(parent)
        self._det = shared_det
        self._slots: list = []
        self._single_idx = -1  # -1 = grid view
        self._build()

    # ── layout ────────────────────────────────────────────────────────

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        # toolbar
        tb = QHBoxLayout()

        self.btn_add = QPushButton("＋  Add Camera")
        self.btn_add.setStyleSheet(
            "QPushButton{background:#0969da;color:#fff;border:none;"
            "border-radius:6px;padding:5px 14px;font-size:12px;font-weight:700}"
            "QPushButton:hover{background:#0860ca}"
            "QPushButton:disabled{background:#b0ccee;color:#fff}"
        )
        tb.addWidget(self.btn_add)

        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color:#d0d7de")
        tb.addWidget(sep)

        self.btn_grid = QPushButton("🖥  Multi-View")
        self.btn_single = QPushButton("📷  Single View")
        for b in (self.btn_grid, self.btn_single):
            b.setCheckable(True)
            b.setStyleSheet(
                "QPushButton{background:#eaeef2;color:#1f2328;border:1px solid #d0d7de;"
                "border-radius:6px;padding:5px 12px;font-size:12px}"
                "QPushButton:checked{background:#0969da;color:#fff;border-color:#0969da}"
                "QPushButton:hover:!checked{background:#dde1e6}"
            )
        self.btn_grid.setChecked(True)
        tb.addWidget(self.btn_grid)
        tb.addWidget(self.btn_single)

        tb.addWidget(QLabel("  Camera:"))
        self.cmb_sel = QComboBox()
        self.cmb_sel.setFixedWidth(100)
        self.cmb_sel.setEnabled(False)
        tb.addWidget(self.cmb_sel)

        tb.addStretch()
        self.lbl_info = QLabel("Slot 0 = primary camera  |  Add more cameras below")
        self.lbl_info.setStyleSheet("color:#656d76;font-size:11px")
        tb.addWidget(self.lbl_info)
        root.addLayout(tb)

        # grid container
        self._grid_w = QWidget()
        self._grid_l = QGridLayout(self._grid_w)
        self._grid_l.setSpacing(6)
        root.addWidget(self._grid_w, 1)

        self.btn_add.clicked.connect(self._add_slot)
        self.btn_grid.clicked.connect(lambda: self._set_mode("grid"))
        self.btn_single.clicked.connect(lambda: self._set_mode("single"))
        self.cmb_sel.currentIndexChanged.connect(self._on_sel_changed)

    def _relayout(self):
        while self._grid_l.count():
            item = self._grid_l.takeAt(0)
            if item.widget():
                item.widget().setParent(None)

        n = len(self._slots)
        if self._single_idx >= 0 and self._single_idx < n:
            self._grid_l.addWidget(self._slots[self._single_idx], 0, 0)
            self._slots[self._single_idx].setVisible(True)
            for i, s in enumerate(self._slots):
                if i != self._single_idx:
                    s.setVisible(False)
        else:
            positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
            for i, slot in enumerate(self._slots):
                r, c = positions[i]
                self._grid_l.addWidget(slot, r, c)
                slot.setVisible(True)

    # ── public API ────────────────────────────────────────────────────

    def set_primary_slot(self, cam: CameraThread, det_thread):
        """Wire slot 0 to the MainWindow's primary camera threads."""
        slot = CameraSlotWidget(0, self._det, cam, det_thread)
        slot.request_expand.connect(self._expand)
        self._slots.append(slot)
        self.cmb_sel.addItem("Camera 1")
        self._relayout()

    def notify_primary_status(self, ok: bool, text: str):
        """Forward camera status to slot 0 indicator."""
        if self._slots:
            self._slots[0].set_primary_connected(ok, text)

    def cleanup(self):
        """Stop all non-primary slots.  Force-stop all first, then wait — parallel."""
        extra = self._slots[1:]
        for slot in extra:
            slot.force_stop_async()  # non-blocking: sets running=False + Disconnect()
        for slot in extra:
            if not slot._external and slot._cam:
                slot._cam.wait(500)  # camera exits within 500 ms after force_stop
            if not slot._external:
                slot._cam = None
                slot._det_thread = None

    def force_stop_all(self):
        """Signal every slot (including primary placeholder) to stop — used by closeEvent."""
        for slot in self._slots[1:]:
            slot.force_stop_async()

    # ── slots ─────────────────────────────────────────────────────────

    def _add_slot(self):
        if len(self._slots) >= self.MAX_SLOTS:
            return
        idx = len(self._slots)
        slot = CameraSlotWidget(idx, self._det)
        slot.request_expand.connect(self._expand)
        self._slots.append(slot)
        self.cmb_sel.addItem(f"Camera {idx + 1}")
        self._relayout()
        self.lbl_info.setText(
            f"{len(self._slots)} camera slot(s)  —  "
            f'{"Add more" if len(self._slots) < self.MAX_SLOTS else "Max reached"}'
        )
        self.btn_add.setEnabled(len(self._slots) < self.MAX_SLOTS)

    def _set_mode(self, mode: str):
        if mode == "grid":
            self._single_idx = -1
            self.btn_grid.setChecked(True)
            self.btn_single.setChecked(False)
            self.cmb_sel.setEnabled(False)
        else:
            self._single_idx = max(0, self.cmb_sel.currentIndex())
            self.btn_single.setChecked(True)
            self.btn_grid.setChecked(False)
            self.cmb_sel.setEnabled(True)
        self._relayout()

    def _expand(self, slot_idx: int):
        """Expand a slot to fill the tab (single-view mode)."""
        self._single_idx = slot_idx
        self.btn_single.setChecked(True)
        self.btn_grid.setChecked(False)
        self.cmb_sel.setEnabled(True)
        self.cmb_sel.setCurrentIndex(slot_idx)
        self._relayout()

    def _on_sel_changed(self, idx: int):
        if self.btn_single.isChecked():
            self._single_idx = idx
            self._relayout()


# ─────────────────────────────────────────────────────────────────────────────
# Main Window
# ─────────────────────────────────────────────────────────────────────────────


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SVision 3D  —  Any-Object Pose Detection")
        # Logo: place your logo file as  logo.png  (or logo.ico) in the project folder
        for _lp in ("logo.png", "logo.ico", "svision_logo.png", "icon.png"):
            if os.path.isfile(_lp):
                self.setWindowIcon(QIcon(_lp))
                break
        _ag = QApplication.primaryScreen().availableGeometry()
        _w = min(1400, _ag.width() - 40)
        _h = min(860, _ag.height() - 40)
        self.resize(_w, _h)
        self.move(_ag.x() + (_ag.width() - _w) // 2, _ag.y() + (_ag.height() - _h) // 2)

        # ── load calibration ──────────────────────────────────────────
        mmpx = 0.1
        cal_data = {}
        if os.path.isfile("calibration.json"):
            try:
                with open("calibration.json") as f:
                    cal_data = json.load(f)
                mmpx = float(cal_data.get("mm_per_pixel", 0.1))
            except Exception:
                pass

        # stereo params loaded here; applied to cam + det after both are created
        _stereo = {
            "baseline": float(cal_data.get("stereo_baseline_mm", 60.0)),
            "fx": float(cal_data.get("stereo_fx", 0.0)),
            "fy": float(cal_data.get("stereo_fy", 0.0)),
            "cx": float(cal_data.get("stereo_cx", 0.0)),
            "cy": float(cal_data.get("stereo_cy", 0.0)),
        }

        # ── create shared objects ─────────────────────────────────────
        self._cam = CameraThread("neoapi")
        self._det = ObjectDetector(mm_per_pixel=mmpx, min_area_px=500)
        # restore coordinate frame from saved calibration
        self._det.origin_x_frac = float(cal_data.get("origin_x_frac", 0.5))
        self._det.origin_y_frac = float(cal_data.get("origin_y_frac", 0.5))
        self._det.frame_angle_deg = float(cal_data.get("frame_angle_deg", 0.0))
        self._det.flip_x = bool(cal_data.get("flip_x", False))
        self._det.flip_y = bool(cal_data.get("flip_y", False))
        # restore stereo calibration params
        self._cam.stereo_baseline_mm = _stereo["baseline"]
        self._cam.stereo_focal_px = _stereo["fx"] if _stereo["fx"] > 0 else 1000.0
        self._det.cam_fx = _stereo["fx"]
        self._det.cam_fy = _stereo["fy"]
        self._det.cam_cx = _stereo["cx"]
        self._det.cam_cy = _stereo["cy"]
        self._cal = HandEyeCalibrator(eye_in_hand=True)
        self._rob = RobotInterface()

        # ── background worker threads (CV never runs on main thread) ──
        self._det_thread = DetectorThread(self._det)
        self._calib_thread = CalibThread(self._cal)

        # ── build tabs ────────────────────────────────────────────────
        self._tab_live = LiveViewTab(self._cam, self._det_thread)
        self._tab_calib = CalibrationTab(
            self._cal, self._calib_thread, self._rob, self._cam
        )
        self._tab_robot = RobotTab(self._rob)
        self._tab_set = SettingsTab(self._det, self._det_thread, self._cam)
        self._tab_set.set_live_tab(self._tab_live)
        self._tab_offline = OfflineCalibTab(self._det, self._tab_live, self._cal)
        self._tab_pcloud = PointCloudTab()

        # ── 3D View container: inner QTabWidget ──────────────────────
        # Holds the point cloud viewer AND the hand-eye calibration side-by-side
        self._3d_container = QWidget()
        _3d_outer = QVBoxLayout(self._3d_container)
        _3d_outer.setContentsMargins(0, 0, 0, 0)
        _3d_outer.setSpacing(0)

        self._tabs_3d = QTabWidget()
        self._tabs_3d.setTabPosition(QTabWidget.North)
        self._tabs_3d.setStyleSheet(
            "QTabBar::tab{padding:6px 18px;font-size:12px;font-weight:600}"
            "QTabBar::tab:selected{border-top:3px solid #0969da;color:#0969da}"
        )
        self._tabs_3d.addTab(self._tab_pcloud, "🌐  3D Point Cloud")
        self._tabs_3d.addTab(self._tab_calib, "🎯  Hand-Eye Calibration")
        _3d_outer.addWidget(self._tabs_3d)

        # Tab order: 0-Live  1-CameraCal  2-Robot  3-3DView(+HandEye)  4-Settings
        self._tabs = QTabWidget()
        self._tabs.tabBar().setUsesScrollButtons(True)
        self._tabs.tabBar().setElideMode(Qt.ElideNone)
        self._tabs.addTab(self._tab_live, "📷 Live View")
        self._tabs.addTab(self._tab_offline, "📂 Camera Cal")
        self._tabs.addTab(self._tab_robot, "🤖 Robot")
        self._tabs.addTab(self._3d_container, "🌐 3D View")
        self._tabs.addTab(self._tab_set, "⚙ Settings")

        # ── global camera toolbar (ONE control for ALL tabs) ──────────
        cam_bar = QWidget()
        cam_bar.setStyleSheet(
            "background:#ffffff;border-bottom:2px solid #d0d7de;"
            "font-size:12px;font-weight:600"
        )
        cb = QHBoxLayout(cam_bar)
        cb.setContentsMargins(10, 5, 10, 5)
        cb.setSpacing(10)

        lbl_be = QLabel("Backend:")
        lbl_be.setStyleSheet("color:#656d76;font-size:12px")
        cb.addWidget(lbl_be)
        self._cmb_backend = QComboBox()
        self._cmb_backend.addItems(
            ["neoapi", "pypylon-mono", "pypylon-stereo", "webcam"]
        )
        self._cmb_backend.setFixedWidth(130)
        if NEOAPI_OK:
            self._cmb_backend.setCurrentText("neoapi")
        elif PYPYLON_OK:
            self._cmb_backend.setCurrentText("pypylon-mono")
        else:
            self._cmb_backend.setCurrentText("webcam")
        cb.addWidget(self._cmb_backend)

        # separator
        sep_line = QFrame()
        sep_line.setFrameShape(QFrame.VLine)
        sep_line.setStyleSheet("color:#d0d7de")
        cb.addWidget(sep_line)

        self._btn_cam_start = QPushButton("▶  Start Camera")
        self._btn_cam_start.setFixedSize(140, 32)
        self._btn_cam_start.setStyleSheet(
            "QPushButton{background:#1a7f37;color:#ffffff;border:none;"
            "border-radius:6px;font-size:12px;font-weight:700}"
            "QPushButton:hover{background:#2da44e}"
            "QPushButton:pressed{background:#116329}"
            "QPushButton:disabled{background:#b0d4bb;color:#ffffff}"
        )

        self._btn_cam_stop = QPushButton("■  Stop")
        self._btn_cam_stop.setFixedSize(90, 32)
        self._btn_cam_stop.setStyleSheet(
            "QPushButton{background:#cf222e;color:#ffffff;border:none;"
            "border-radius:6px;font-size:12px;font-weight:700}"
            "QPushButton:hover{background:#a40e26}"
            "QPushButton:pressed{background:#82071e}"
            "QPushButton:disabled{background:#e8a0a3;color:#ffffff}"
        )
        self._btn_cam_stop.setEnabled(False)
        cb.addWidget(self._btn_cam_start)
        cb.addWidget(self._btn_cam_stop)

        sep_trig = QFrame()
        sep_trig.setFrameShape(QFrame.VLine)
        sep_trig.setStyleSheet("color:#d0d7de")
        cb.addWidget(sep_trig)

        # ── Trigger mode toggle buttons ───────────────────────────────
        _btn_trig_style = (
            "QPushButton{{"
            "background:{bg};color:{fg};border:2px solid {brd};"
            "border-radius:6px;font-size:11px;font-weight:700;padding:0 10px}}"
            "QPushButton:hover{{background:{hover}}}"
            "QPushButton:pressed{{background:{press}}}"
            "QPushButton:disabled{{background:#eaeef2;color:#8c959f;border-color:#d0d7de}}"
        )
        _style_active = _btn_trig_style.format(
            bg="#0969da", fg="#ffffff", brd="#0969da", hover="#0860ca", press="#0757ba"
        )
        _style_inactive = _btn_trig_style.format(
            bg="#f6f8fa", fg="#1f2328", brd="#d0d7de", hover="#eaeef2", press="#dde1e6"
        )

        self._btn_trig_cont = QPushButton("▶  Continue")
        self._btn_trig_cont.setFixedHeight(32)
        self._btn_trig_cont.setToolTip("FreeRun — camera streams continuously")
        self._btn_trig_ext = QPushButton("⚡  Ext. Trigger")
        self._btn_trig_ext.setFixedHeight(32)
        self._btn_trig_ext.setToolTip(
            "Hardware trigger — camera waits for signal on Line1\n"
            "(configure source/activation in Settings → Camera Trigger)"
        )
        # Continue is active by default
        self._btn_trig_cont.setStyleSheet(_style_active)
        self._btn_trig_ext.setStyleSheet(_style_inactive)
        self._btn_trig_cont.setEnabled(False)
        self._btn_trig_ext.setEnabled(False)
        cb.addWidget(self._btn_trig_cont)
        cb.addWidget(self._btn_trig_ext)
        # store styles for toggling
        self._trig_style_active = _style_active
        self._trig_style_inactive = _style_inactive

        sep_line2 = QFrame()
        sep_line2.setFrameShape(QFrame.VLine)
        sep_line2.setStyleSheet("color:#d0d7de")
        cb.addWidget(sep_line2)

        lbl_exp = QLabel("Exp (µs):")
        lbl_exp.setStyleSheet("color:#656d76;font-size:12px")
        cb.addWidget(lbl_exp)
        self._sld_exp = QSlider(Qt.Horizontal)
        self._sld_exp.setFixedWidth(120)
        self._sld_exp.setRange(100, 100_000)
        self._sld_exp.setValue(18000)
        self._lbl_exp = QLabel("18000")
        self._lbl_exp.setFixedWidth(55)
        self._lbl_exp.setObjectName("v")
        cb.addWidget(self._sld_exp)
        cb.addWidget(self._lbl_exp)

        lbl_gain = QLabel("Gain:")
        lbl_gain.setStyleSheet("color:#656d76;font-size:12px")
        cb.addWidget(lbl_gain)
        self._sld_gain = QSlider(Qt.Horizontal)
        self._sld_gain.setFixedWidth(90)
        self._sld_gain.setRange(0, 240)
        self._sld_gain.setValue(0)
        self._lbl_gain = QLabel("0.0")
        self._lbl_gain.setFixedWidth(38)
        self._lbl_gain.setObjectName("v")
        cb.addWidget(self._sld_gain)
        cb.addWidget(self._lbl_gain)

        cb.addStretch()

        # ── GPU / CPU indicator in toolbar ────────────────────────────
        from svision_gpu import get_gpu_info as _ggi

        _gi = _ggi()
        self._lbl_gpu_indicator = QLabel()
        self._lbl_gpu_indicator.setFixedWidth(60)
        self._lbl_gpu_indicator.setAlignment(Qt.AlignCenter)
        self._update_gpu_indicator(
            _gi.available,
            (
                _gi.active_backend
                if hasattr(_gi, "active_backend")
                else ("GPU" if _gi.available else "CPU")
            ),
        )
        cb.addWidget(self._lbl_gpu_indicator)

        sep_gpu = QFrame()
        sep_gpu.setFrameShape(QFrame.VLine)
        sep_gpu.setStyleSheet("color:#d0d7de")
        cb.addWidget(sep_gpu)

        self._lbl_fps2 = QLabel("FPS: --")
        self._lbl_fps2.setObjectName("v")
        self._lbl_fps2.setStyleSheet("color:#1a7f37;font-size:12px;font-weight:700")
        self._lbl_cam_status = QLabel("● Not connected")
        self._lbl_cam_status.setObjectName("ng")
        self._lbl_cam_status.setStyleSheet(
            "color:#cf222e;font-size:12px;font-weight:700"
        )
        cb.addWidget(self._lbl_fps2)
        cb.addWidget(self._lbl_cam_status)

        sep_line3 = QFrame()
        sep_line3.setFrameShape(QFrame.VLine)
        sep_line3.setStyleSheet("color:#d0d7de")
        cb.addWidget(sep_line3)

        # ── Exit button — amber to distinguish from Stop ───────────────
        self._btn_exit = QPushButton("⏻  Exit")
        self._btn_exit.setFixedSize(80, 32)
        self._btn_exit.setToolTip("Stop camera and close SVision")
        self._btn_exit.setStyleSheet(
            "QPushButton{background:#9a6700;color:#ffffff;border:none;"
            "border-radius:6px;font-size:12px;font-weight:700}"
            "QPushButton:hover{background:#7d5400}"
            "QPushButton:pressed{background:#633e00}"
        )
        cb.addWidget(self._btn_exit)

        # central widget = toolbar + tabs stacked vertically
        central = QWidget()
        vl = QVBoxLayout(central)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)
        vl.addWidget(cam_bar)
        vl.addWidget(self._tabs, 1)
        self.setCentralWidget(central)

        # wire global camera bar
        self._btn_cam_start.clicked.connect(self._cam_start)
        self._btn_cam_stop.clicked.connect(self._cam_stop)
        self._btn_trig_cont.clicked.connect(self._set_trig_freerun)
        self._btn_trig_ext.clicked.connect(self._set_trig_hardware)
        self._sld_exp.valueChanged.connect(self._cam_exp)
        self._sld_gain.valueChanged.connect(self._cam_gain)
        self._btn_exit.clicked.connect(self._shutdown)

        # "Change in Settings tab" button → switch to Settings tab (index 5)
        self._tab_live.btn_edit_mmpx.clicked.connect(
            lambda: self._tabs.setCurrentIndex(5)
        )

        # ── status bar ────────────────────────────────────────────────
        sb = QStatusBar()
        self.setStatusBar(sb)
        self._led_cam = led("gray")
        self._led_robot = led("gray")
        self._lbl_fps = QLabel("FPS: --")
        self._lbl_time = QLabel()
        for w in [
            QLabel("Camera:"),
            self._led_cam,
            QLabel("  Robot:"),
            self._led_robot,
            QLabel("  "),
            self._lbl_fps,
            QLabel("  "),
            self._lbl_time,
        ]:
            sb.addWidget(w)

        self._clock = QTimer(self)
        self._clock.timeout.connect(
            lambda: self._lbl_time.setText(datetime.now().strftime("%H:%M:%S"))
        )
        self._clock.start(1000)

        # ── wire signals ──────────────────────────────────────────────
        # Camera → worker threads (non-blocking; workers only keep latest frame)
        self._cam.frame_ready.connect(self._det_thread.submit)
        self._cam.frame_ready.connect(self._calib_thread.submit)
        # Camera → live view raw frame store (for Raw BMP save)
        self._cam.frame_ready.connect(self._tab_live.on_raw_frame)
        # Camera → 3D point-cloud tab
        self._cam.frame_ready.connect(self._on_frame_for_pcloud)

        # Worker results → UI tabs (queued connection: always runs on main thread)
        self._det_thread.result_ready.connect(self._tab_live.on_result)
        self._det_thread.result_ready.connect(self._on_detection_for_plc)
        self._det_thread.result_ready.connect(self._on_detection_for_3d)
        self._det_thread.det_error.connect(self._tab_live.on_det_error)
        self._calib_thread.result_ready.connect(self._tab_calib.on_result)

        # Camera status / FPS → status bar and live view
        self._cam.fps_updated.connect(self._on_fps)
        self._cam.status_changed.connect(self._on_cam_status)
        self._rob.connected_changed.connect(self._on_robot_conn)

        # Tab change: enable/disable calib thread to save CPU
        # Outer tab changes + inner 3D-View sub-tab changes both control the thread
        self._tabs.currentChanged.connect(lambda _: self._on_tab_changed())
        self._tabs_3d.currentChanged.connect(self._on_3d_inner_tab_changed)
        # set initial active state
        self._on_tab_changed()

        # GPU/CPU selection → toolbar indicator
        self._tab_set.gpu_changed.connect(self._update_gpu_indicator)

        # Live View Robot Direction ↔ Settings tab sync (bidirectional)
        self._tab_live.coord_frame_changed.connect(self._tab_set.sync_from_live_view)
        self._tab_set.btn_apply_frame.clicked.connect(self._sync_settings_to_live)

        # PLC trigger → camera software trigger + detection send
        self._tab_robot.plc_trigger_received.connect(self._on_plc_trigger)

        # Camera type detection → Robot tab DOF mode (2D vs 3D)
        self._cam_mode_set = False
        self._cam.frame_ready.connect(self._check_camera_type)

        # ── start worker threads ──────────────────────────────────────
        self._det_thread.start()
        self._calib_thread.start()

        self.setStyleSheet(STYLE)
        self._tab_live.on_status("Disconnected")

    # ── PLC trigger handler ───────────────────────────────────────────
    def _on_plc_trigger(self, source: str):
        self._tab_robot.flash_trigger_received(source)  # move before the timer
        if getattr(self._cam, "trigger_mode", "FreeRun") == "Software":
            self._cam.software_trigger()
        _ds = getattr(self._tab_set, "spn_trig_delay", None)
        delay_ms = int(_ds.value()) if _ds is not None else 80
        QTimer.singleShot(delay_ms, self._tab_robot._send_now)
        self.statusBar().showMessage(f"⚡ Trigger ← {source}  (camera fired)", 3000)

    # ── global camera controls ────────────────────────────────────────
    def _on_detection_for_plc(self, frame, mask, detections):
        try:
            print("📡 Detection received")

            # ✅ Check detections exist
            if not detections or len(detections) == 0:
                print("❌ No objects detected")

                # clear UI
                self._tab_robot.update_camera_detection(0, 0, 0, 0, 0, 0)
                return

            # ✅ Take first detected object
            obj = detections[0]

            print("✅ Object:", obj)

            # ✅ Extract correct values
            x = float(obj.x_mm)
            y = float(obj.y_mm)
            z = float(getattr(obj, "z_mm", 0.0))

            rx = float(getattr(obj, "roll_deg", 0.0))
            ry = float(getattr(obj, "pitch_deg", 0.0))
            rz = float(getattr(obj, "yaw_deg", 0.0))

            # ✅ Update UI
            self._tab_robot.update_camera_detection(x, y, z, rx, ry, rz)

            # ✅ Send to PLC
            if self._tab_robot._auto_send:self._tab_robot.send_detection(x, y, z, rx, ry, rz, 1)

        except Exception as e:
            print("❌ Detection pipeline error:", e)
    def _on_frame_for_pcloud(self, bgr, depth_mm):
        """Route raw camera frame to the 3D point cloud tab (only when tab is visible)."""
        if self._tabs.currentWidget() is self._tab_pcloud:
            self._tab_pcloud.update_frame(bgr, depth_mm)

    def _on_detection_for_3d(self, ann, _, poses):
        """Forward annotated frame + poses to the 3D View tab."""
        pose_list = (
            poses
            if isinstance(poses, list)
            else ([poses] if getattr(poses, "found", False) else [])
        )
        self._tab_pcloud.update_annotated(ann, pose_list)
        # Mirror PLC connection state so the 3D tab always shows current status
        plc = getattr(self._tab_robot, "_plc", None)
        #connected = plc.is_connected if plc else False
        connected = plc is not None

        last = self._tab_robot.lbl_last_sent.text() if connected else ""
        self._tab_pcloud.set_plc_status(connected, last)
    def _plc_connect(self):
        import socket
        import threading

        try:
            print("🔌 Connecting PLC...")

            ip = self.edt_plc_ip.text().strip()
            port = int(self.spn_plc_port.value())

            # ✅ Create socket
            self._plc = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

            # ✅ Connect
            self._plc.connect((ip, port))

            print("✅ SOCKET CONNECTED")

            # ✅ UI update
            self._plc_led.setStyleSheet("background-color: green; border-radius: 8px;")
            self.lbl_plc_status.setText(f"Connected to {ip}:{port}")

            self.btn_plc_con.setEnabled(False)
            self.btn_plc_dis.setEnabled(True)
            self.btn_send_now.setEnabled(True)

            # ✅ ✅ RECEIVE THREAD INSIDE FUNCTION (IMPORTANT)
            def recv_loop():
                import time

                while True:
                    try:
                        if not self._plc:
                            break

                        try:
                            data = self._plc.recv(1024)
                        except:
                            time.sleep(0.05)
                            continue

                        if not data:
                            continue

                        print("📥 RAW:", data)

                        msg = data.decode(errors="ignore").strip()

                        print("📥 Received:", msg)

                        # ✅ send to UI
                        self.recv_signal.emit(msg)

                    except Exception as e:
                        print("❌ Receive error:", e)
                        break

            # ✅ START THREAD
            threading.Thread(target=recv_loop, daemon=True).start()

        except Exception as e:
            print("❌ Connection failed:", e)
            self._plc = None

    def _cam_start(self):
        self._cam.backend = self._cmb_backend.currentText()
        if not self._cam.isRunning():
            self._cam.start()
        self._btn_trig_cont.setEnabled(True)
        self._btn_trig_ext.setEnabled(True)

    def _cam_stop(self):
        self._cam_mode_set = False
        self._cam.force_stop()
        self._btn_trig_cont.setEnabled(False)
        self._btn_trig_ext.setEnabled(False)

    # ── trigger mode toolbar handlers ────────────────────────────────
    def _set_trig_freerun(self):
        """Switch camera to continuous free-run (live stream)."""
        self._cam.set_trigger_mode("FreeRun")
        self._btn_trig_cont.setStyleSheet(self._trig_style_active)
        self._btn_trig_ext.setStyleSheet(self._trig_style_inactive)
        # sync Settings tab dropdown if visible
        if hasattr(self._tab_set, "cmb_trig_mode"):
            self._tab_set.cmb_trig_mode.setCurrentText("FreeRun")
        self.statusBar().showMessage("Trigger: FreeRun — continuous live stream", 2000)

    def _set_trig_hardware(self):
        """Switch camera to hardware (external) trigger mode."""
        # read source/activation from Settings tab if available
        src = "Line1"
        act = "RisingEdge"
        if hasattr(self._tab_set, "cmb_trig_src"):
            src = self._tab_set.cmb_trig_src.currentText()
        if hasattr(self._tab_set, "cmb_trig_act"):
            act = self._tab_set.cmb_trig_act.currentText()
        self._cam.set_trigger_mode("Hardware", src, act)
        self._btn_trig_ext.setStyleSheet(self._trig_style_active)
        self._btn_trig_cont.setStyleSheet(self._trig_style_inactive)
        if hasattr(self._tab_set, "cmb_trig_mode"):
            self._tab_set.cmb_trig_mode.setCurrentText("Hardware")
        self.statusBar().showMessage(
            f"Trigger: Hardware ({src} / {act}) — waiting for external signal", 3000
        )

    def _sync_settings_to_live(self):
        """Push Settings tab coordinate frame values to the Live View Robot Direction panel."""
        ang = self._tab_set.spn_angle.value()
        fx = self._tab_set.chk_flipx.isChecked()
        fy = self._tab_set.chk_flipy.isChecked()
        self._tab_live.sync_coord_frame_from_settings(ang, fx, fy)

    def _check_camera_type(self, _, depth_mm):
        """Detect 2D vs 3D camera on the first frame after connect."""
        if self._cam_mode_set:
            return
        self._cam_mode_set = True
        is_3d = depth_mm is not None
        self._tab_robot.set_camera_mode(is_3d)

    def _cam_exp(self, v):
        self._lbl_exp.setText(str(v))
        self._cam.set_exposure(v)

    def _cam_gain(self, v):
        g = v / 10.0
        self._lbl_gain.setText(f"{g:.1f}")
        self._cam.set_gain(g)

    def _on_tab_changed(self):
        # Calib thread runs only when 3D View outer tab AND Hand-Eye inner tab are active
        is_3d_view = self._tabs.currentWidget() is self._3d_container
        self._calib_thread.active = is_3d_view and self._tabs_3d.currentIndex() == 1

    def _on_3d_inner_tab_changed(self, inner_idx):
        # Also re-evaluate when user switches between Point Cloud and Hand-Eye sub-tabs
        is_3d_view = self._tabs.currentWidget() is self._3d_container
        self._calib_thread.active = is_3d_view and inner_idx == 1

    def _on_fps(self, fps):
        self._lbl_fps.setText(f"FPS: {fps:.1f}")
        self._lbl_fps2.setText(f"FPS: {fps:.1f}")
        self._tab_live.on_fps(fps)

    def _on_cam_status(self, s):
        ok = "Connected" in s and "Error" not in s
        color = "#1a7f37" if ok else "#cf222e"
        self._led_cam.setStyleSheet(f"color:{color};font-size:14pt")
        # global bar
        self._lbl_cam_status.setText(f"● {s}")
        self._lbl_cam_status.setObjectName("ok" if ok else "ng")
        self._lbl_cam_status.style().unpolish(self._lbl_cam_status)
        self._lbl_cam_status.style().polish(self._lbl_cam_status)
        self._btn_cam_start.setEnabled(not ok)
        self._btn_cam_stop.setEnabled(ok)
        self._btn_trig_cont.setEnabled(ok)
        self._btn_trig_ext.setEnabled(ok)
        if not ok:
            # reset to Continue visual when camera disconnects
            self._btn_trig_cont.setStyleSheet(self._trig_style_active)
            self._btn_trig_ext.setStyleSheet(self._trig_style_inactive)
        # propagate to live and calibration tabs
        self._tab_live.on_status(s)
        self._tab_calib._on_cam_status(s)
        self.statusBar().showMessage(f"Camera: {s}", 3000)

    def _update_gpu_indicator(self, use_gpu: bool, label: str):
        """Update the GPU/CPU pill in the global toolbar."""
        if use_gpu:
            fg = "#ffffff"
            bg = "#1a7f37"
            text = "● GPU"
        else:
            fg = "#ffffff"
            bg = "#0969da"
            text = "● CPU"
        self._lbl_gpu_indicator.setText(text)
        self._lbl_gpu_indicator.setToolTip(label)
        self._lbl_gpu_indicator.setStyleSheet(
            f"color:{fg};background:{bg};"
            f"font-size:10px;font-weight:700;"
            f"border-radius:4px;padding:2px 6px"
        )

    def _on_robot_conn(self, ok):
        self._led_robot.setStyleSheet(
            f"color:{'#1a7f37' if ok else '#8c959f'};font-size:14pt"
        )

    def _shutdown(self):
        reply = QMessageBox.question(
            self,
            "Exit SVision",
            "Stop camera and close?\n\nAll unsaved calibration data will be lost.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.close()

    @staticmethod
    def _kill_thread(t, timeout_ms=600):
        """Wait for a QThread to exit; terminate() if it hangs beyond timeout."""
        if not t.isRunning():
            return
        # quit() is a no-op for threads that override run() without an event loop;
        # force_stop() / _event.set() was already called — just wait and terminate.
        if not t.wait(timeout_ms):
            t.terminate()
            t.wait(200)

    def closeEvent(self, e):
        # ── Step 1: unblock ALL blocking camera calls FIRST ───────────
        # force_stop() calls Disconnect()/StopGrabbing() immediately so
        # GetImage() returns within one 500 ms timeout — must happen
        # before any wait() calls or the UI freezes until timeout expires.
        self._cam.force_stop()

        # ── Step 2: signal worker threads to stop ─────────────────────
        self._det_thread._active = False
        self._det_thread._event.set()
        self._calib_thread._active = False
        self._calib_thread._event.set()

        # ── Step 3: lightweight tab cleanup (no blocking waits) ────────
        self._tab_offline.cleanup()
        self._tab_pcloud.cleanup()

        # ── Step 4: wait briefly; terminate stragglers ─────────────────
        self._kill_thread(self._cam, timeout_ms=600)
        self._kill_thread(self._det_thread, timeout_ms=400)
        self._kill_thread(self._calib_thread, timeout_ms=400)

        try:
            self._rob.disconnect()
        except Exception:
            pass

        e.accept()

        # os._exit() bypasses any remaining SDK-level threads that
        # Python's normal shutdown can't join.
        import os as _os

        _os._exit(0)


# ─────────────────────────────────────────────────────────────────────────────
# License activation dialog
# ─────────────────────────────────────────────────────────────────────────────


class LicenseDialog(QDialog):
    """
    Shown on startup when no valid license is found.
    Displays machine ID and instructions for obtaining a license file.
    """

    def __init__(self, info, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SVision — License Activation")
        self.setFixedWidth(520)
        self.setModal(True)

        from svision_license import format_machine_id, LicenseStatus

        mid = format_machine_id()

        vl = QVBoxLayout(self)
        vl.setSpacing(12)

        # Header
        hdr = QLabel("SVision 3D  —  License Activation")
        hdr.setFont(QFont("Segoe UI", 13, QFont.Bold))
        hdr.setAlignment(Qt.AlignCenter)
        hdr.setStyleSheet("color:#0969da;padding:8px")
        vl.addWidget(hdr)

        # Status
        status_color = {
            LicenseStatus.NOT_FOUND: "#9a6700",
            LicenseStatus.EXPIRED: "#cf222e",
            LicenseStatus.WRONG_MACHINE: "#cf222e",
            LicenseStatus.INVALID: "#cf222e",
            LicenseStatus.TRIAL: "#1a7f37",
        }.get(info.status, "#57606a")
        status_bg = {
            LicenseStatus.NOT_FOUND: "#fff8c5",
            LicenseStatus.EXPIRED: "#ffe4e4",
            LicenseStatus.WRONG_MACHINE: "#ffe4e4",
            LicenseStatus.INVALID: "#ffe4e4",
            LicenseStatus.TRIAL: "#d1f8d9",
        }.get(info.status, "#f6f8fa")
        lbl_status = QLabel(str(info))
        lbl_status.setWordWrap(True)
        lbl_status.setStyleSheet(
            f"color:{status_color};font-size:12px;font-weight:700;"
            f"background:{status_bg};border-radius:4px;padding:8px"
        )
        vl.addWidget(lbl_status)

        # Machine ID box (user needs to send this to developer)
        mid_grp = QGroupBox("Your Machine ID  —  send this to obtain a license")
        mid_grp.setStyleSheet(
            "QGroupBox{border:1px solid #d0d7de;border-radius:4px;"
            "margin-top:8px;color:#0969da;font-size:12px;font-weight:bold}"
            "QGroupBox::title{subcontrol-origin:margin;left:8px;padding:0 4px}"
        )
        mg = QVBoxLayout(mid_grp)
        self._mid_edit = QLineEdit(mid)
        self._mid_edit.setReadOnly(True)
        self._mid_edit.setFont(QFont("Consolas", 13, QFont.Bold))
        self._mid_edit.setStyleSheet(
            "background:#f0f6ff;color:#0969da;border:1px solid #0969da;"
            "border-radius:4px;padding:6px;letter-spacing:2px"
        )
        self._mid_edit.setAlignment(Qt.AlignCenter)
        mg.addWidget(self._mid_edit)
        btn_copy = QPushButton("📋  Copy Machine ID")
        btn_copy.setObjectName("b")
        btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(mid))
        mg.addWidget(btn_copy)
        vl.addWidget(mid_grp)

        # Instructions
        inst = QLabel(
            "<b>How to activate:</b><br>"
            "1. Copy your Machine ID above<br>"
            "2. Send it to <b>suraj.w@wipropari.com</b> with your order details<br>"
            "3. You will receive a <b>svision.lic</b> file<br>"
            "4. Place <b>svision.lic</b> in the same folder as <b>svision_main.py</b><br>"
            "5. Restart SVision"
        )
        inst.setStyleSheet("color:#1f2328;font-size:12px")
        inst.setWordWrap(True)
        vl.addWidget(inst)

        # License file drop zone
        lic_row = QHBoxLayout()
        lic_row.addWidget(QLabel("Have a license file?"))
        btn_open = QPushButton("📂  Browse for svision.lic")
        btn_open.setObjectName("g")
        btn_open.clicked.connect(self._browse_lic)
        lic_row.addWidget(btn_open)
        vl.addLayout(lic_row)

        # Buttons
        bb = QHBoxLayout()
        if info.status == LicenseStatus.TRIAL:
            btn_cont = QPushButton(f"Continue Trial  ({info.days_left} days left)")
            btn_cont.setObjectName("b")
            btn_cont.clicked.connect(self.accept)
            bb.addWidget(btn_cont)
        btn_exit = QPushButton("Exit")
        btn_exit.setObjectName("r")
        btn_exit.clicked.connect(self.reject)
        bb.addStretch()
        bb.addWidget(btn_exit)
        vl.addLayout(bb)

    def _browse_lic(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open License File", "", "License (*.lic);;All (*)"
        )
        if not path:
            return
        import shutil

        dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "svision.lic")
        src = os.path.abspath(path)
        # Already in the right place — no copy needed
        if os.path.normcase(src) == os.path.normcase(dest):
            QMessageBox.information(
                self,
                "License Ready",
                "This file is already in the SVision folder.\nClick OK to activate.",
            )
            self.accept()
            return
        try:
            shutil.copy(src, dest)
            QMessageBox.information(
                self,
                "License Installed",
                "License file installed.\nClick OK to activate.",
            )
            self.accept()
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # ── License check ──────────────────────────────────────────────────
    from svision_license import validate, LicenseStatus

    lic = validate()

    if not lic.valid:
        dlg = LicenseDialog(lic)
        dlg.setStyleSheet(app.styleSheet())
        if dlg.exec_() != QDialog.Accepted:
            sys.exit(0)
        # Re-validate after user may have dropped a license file
        lic = validate()
        if not lic.valid:
            sys.exit(0)

    elif lic.status == LicenseStatus.TRIAL:
        # Show trial warning briefly but don't block
        dlg = LicenseDialog(lic)
        dlg.setStyleSheet(app.styleSheet())
        if dlg.exec_() != QDialog.Accepted:
            sys.exit(0)

    win = MainWindow()
    # Show license info in status bar
    if lic.expires:
        win.statusBar().showMessage(
            f"Licensed to: {lic.customer}  |  {lic.type}  |  Expires: {lic.expires}  "
            f"({lic.days_left} days remaining)",
            0,
        )
    elif lic.status == LicenseStatus.TRIAL:
        win.statusBar().showMessage(
            f"Trial version  —  {lic.days_left} days remaining  |  "
            "Contact suraj.w@wipropari.com to purchase a license",
            0,
        )
    else:
        win.statusBar().showMessage(
            f"Licensed to: {lic.customer}  |  {lic.type}  |  Perpetual license", 0
        )
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
