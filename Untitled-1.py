"""
svision_gpu.py
GPU detection and accelerated image-processing helpers for SVision.

Detection order
---------------
1. cv2.cuda   — OpenCV CUDA build  (fastest, no extra dep)
2. torch.cuda — PyTorch CUDA       (if installed)
3. nvidia-smi — driver probe       (name/VRAM even without Python CUDA)
4. CPU only   — graceful fallback

Usage
-----
    from svision_gpu import gpu_info, GpuBackend

    info = gpu_info()          # GPUInfo(available, name, vram_mb, backend, …)
    be   = GpuBackend(info)    # wraps cv2.cuda / numpy depending on info
    gray_out = be.clahe(gray)  # runs on GPU if available, CPU otherwise
"""

import cv2
import numpy as np
import subprocess
import logging
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# GPU info dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GPUInfo:
    available:    bool   = False
    name:         str    = 'No GPU detected'
    vram_mb:      int    = 0
    driver:       str    = ''
    cuda_version: str    = ''
    backend:      str    = 'none'   # 'cv2.cuda' | 'torch' | 'driver-only' | 'none'
    device_count: int    = 0
    details:      str    = ''       # human-readable summary line

    def summary(self) -> str:
        if not self.available:
            return 'No GPU — running on CPU'
        parts = [self.name]
        if self.vram_mb:
            parts.append(f'{self.vram_mb} MB VRAM')
        if self.cuda_version:
            parts.append(f'CUDA {self.cuda_version}')
        parts.append(f'[{self.backend}]')
        return '  |  '.join(parts)


def gpu_info() -> GPUInfo:
    """
    Probe the system for GPU/CUDA availability.
    Returns a GPUInfo — never raises.
    """
    info = GPUInfo()

    # ── 1. cv2.cuda ───────────────────────────────────────────────────
    try:
        n = cv2.cuda.getCudaEnabledDeviceCount()
        if n > 0:
            cv2.cuda.setDevice(0)
            dev  = cv2.cuda.DeviceInfo()
            info.available    = True
            info.device_count = n
            info.name         = dev.name()
            info.vram_mb      = dev.totalMemory() // (1024 * 1024)
            info.cuda_version = f'{cv2.cuda.getComputeCapability(0)}'
            info.backend      = 'cv2.cuda'
            info.details      = info.summary()
            return info
    except Exception as exc:
        log.debug('cv2.cuda probe: %s', exc)

    # ── 2. torch.cuda ─────────────────────────────────────────────────
    try:
        import torch
        if torch.cuda.is_available():
            info.available    = True
            info.device_count = torch.cuda.device_count()
            info.name         = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info.vram_mb      = props.total_memory // (1024 * 1024)
            info.cuda_version = torch.version.cuda or ''
            info.backend      = 'torch'
            info.details      = info.summary()
            return info
    except Exception as exc:
        log.debug('torch.cuda probe: %s', exc)

    # ── 3. nvidia-smi (driver probe — no Python bindings needed) ──────
    try:
        result = subprocess.run(
            ['nvidia-smi',
             '--query-gpu=name,memory.total,driver_version',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            line = result.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(',')]
            info.available = True
            info.name      = parts[0] if len(parts) > 0 else 'NVIDIA GPU'
            if len(parts) > 1:
                try:
                    info.vram_mb = int(parts[1].replace('MiB', '').strip())
                except ValueError:
                    pass
            if len(parts) > 2:
                info.driver = parts[2]
            info.backend = 'driver-only'
            info.details = (
                f'{info.name}  |  {info.vram_mb} MB VRAM  '
                f'|  Driver {info.driver}  '
                f'[Python CUDA libs NOT installed — running CPU]')
            return info
    except Exception as exc:
        log.debug('nvidia-smi probe: %s', exc)

    # ── 4. No GPU ─────────────────────────────────────────────────────
    info.details = 'No GPU detected — all processing on CPU'
    return info


# ─────────────────────────────────────────────────────────────────────────────
# Accelerated image backend
# ─────────────────────────────────────────────────────────────────────────────

class GpuBackend:
    """
    Wraps common image operations.
    When use_gpu=True AND cv2.cuda is available, runs on GPU GpuMat.
    Falls back to CPU numpy/cv2 transparently.

    Supported ops
    -------------
    clahe(gray)          → enhanced gray
    gaussian_blur(img)   → blurred img
    canny(gray)          → edge map
    threshold(gray)      → binary mask
    morphology(mask, op, kernel) → processed mask
    """

    def __init__(self, info: GPUInfo, use_gpu: bool = True):
        self._gpu_ok = use_gpu and info.available and info.backend == 'cv2.cuda'
        self._info   = info

        # CPU CLAHE (always needed as fallback)
        self._clahe_cpu = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # GPU CLAHE
        self._clahe_gpu = None
        if self._gpu_ok:
            try:
                self._clahe_gpu = cv2.cuda.createCLAHE(
                    clipLimit=2.0, tileGridSize=(8, 8))
            except Exception:
                self._gpu_ok = False

    @property
    def active_backend(self) -> str:
        return 'GPU (cv2.cuda)' if self._gpu_ok else 'CPU'

    # ── CLAHE contrast enhancement ────────────────────────────────────

    def clahe(self, gray: np.ndarray) -> np.ndarray:
        if self._gpu_ok and self._clahe_gpu is not None:
            try:
                gpu_in  = cv2.cuda_GpuMat()
                gpu_in.upload(gray)
                gpu_out = self._clahe_gpu.apply(gpu_in, cv2.cuda_Stream.Null())
                return gpu_out.download()
            except Exception:
                pass
        return self._clahe_cpu.apply(gray)

    # ── Gaussian blur ─────────────────────────────────────────────────

    def gaussian_blur(self, img: np.ndarray,
                      ksize: tuple = (3, 3), sigma: float = 0.8) -> np.ndarray:
        if self._gpu_ok:
            try:
                f = cv2.cuda.createGaussianFilter(
                    img.dtype, img.dtype, ksize, sigma)
                gpu_in = cv2.cuda_GpuMat(); gpu_in.upload(img)
                gpu_out = cv2.cuda_GpuMat()
                f.apply(gpu_in, gpu_out)
                return gpu_out.download()
            except Exception:
                pass
        return cv2.GaussianBlur(img, ksize, sigma)

    # ── Canny edge detection ──────────────────────────────────────────

    def canny(self, gray: np.ndarray,
              low: float = 30.0, high: float = 100.0) -> np.ndarray:
        if self._gpu_ok:
            try:
                detector = cv2.cuda.createCannyEdgeDetector(low, high)
                gpu_in   = cv2.cuda_GpuMat(); gpu_in.upload(gray)
                gpu_out  = cv2.cuda_GpuMat()
                detector.detect(gpu_in, gpu_out)
                return gpu_out.download()
            except Exception:
                pass
        return cv2.Canny(gray, low, high)

    # ── Threshold ─────────────────────────────────────────────────────

    def threshold(self, gray: np.ndarray,
                  thresh: float = 0, maxval: float = 255,
                  ttype: int = cv2.THRESH_OTSU | cv2.THRESH_BINARY) -> np.ndarray:
        if self._gpu_ok:
            try:
                gpu_in  = cv2.cuda_GpuMat(); gpu_in.upload(gray)
                gpu_out = cv2.cuda_GpuMat()
                cv2.cuda.threshold(gpu_in, thresh, maxval, ttype, gpu_out)
                return gpu_out.download()
            except Exception:
                pass
        _, out = cv2.threshold(gray, thresh, maxval, ttype)
        return out

    # ── Morphology ────────────────────────────────────────────────────

    def morphology(self, mask: np.ndarray, op: int,
                   kernel: np.ndarray, iterations: int = 1) -> np.ndarray:
        if self._gpu_ok:
            try:
                filt   = cv2.cuda.createMorphologyFilter(
                    op, mask.dtype, kernel, iterations=iterations)
                gpu_in = cv2.cuda_GpuMat(); gpu_in.upload(mask)
                gpu_out = cv2.cuda_GpuMat()
                filt.apply(gpu_in, gpu_out)
                return gpu_out.download()
            except Exception:
                pass
        return cv2.morphologyEx(mask, op, kernel, iterations=iterations)


# ─────────────────────────────────────────────────────────────────────────────
# Module-level singleton — detect once at import
# ─────────────────────────────────────────────────────────────────────────────

_GPU_INFO: Optional[GPUInfo] = None


def get_gpu_info(force_refresh: bool = False) -> GPUInfo:
    """Return cached GPU info (detects once on first call)."""
    global _GPU_INFO
    if _GPU_INFO is None or force_refresh:
        _GPU_INFO = gpu_info()
        log.info('GPU probe: %s', _GPU_INFO.details)
    return _GPU_INFO

