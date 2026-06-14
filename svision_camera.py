"""
svision_camera.py
Camera capture thread — supports Baumer neoapi, Basler pypylon (mono + stereo),
and OpenCV webcam.

Backends
--------
neoapi          Baumer industrial camera via neoapi SDK
pypylon-mono    Single Basler camera via pypylon
pypylon-stereo  Basler stereo camera pair (left+right) via pypylon;
                emits disparity as depth array
webcam          Any OpenCV-compatible camera (USB, RTSP, etc.)

Emits frame_ready(bgr_ndarray, depth_ndarray|None) on every frame.
depth_ndarray is a float32 array in millimetres when available.
"""

import cv2
import numpy as np
import time
from PyQt5.QtCore import QThread, pyqtSignal

try:
    import neoapi  # type: ignore
    NEOAPI_OK = True
except ImportError:
    NEOAPI_OK = False

try:
    from pypylon import pylon, genicam  # type: ignore
    PYPYLON_OK = True
except ImportError:
    PYPYLON_OK = False


# ── stereo depth helper ───────────────────────────────────────────────────────

def _compute_disparity(left: np.ndarray, right: np.ndarray,
                       baseline_mm: float = 60.0,
                       focal_px: float = 1000.0) -> np.ndarray:
    """
    Simple SGBM stereo disparity → depth map in mm.
    baseline_mm and focal_px should come from stereo calibration.
    Returns float32 depth array (0 = no depth data).
    """
    stereo = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=64, blockSize=7,
        P1=8 * 3 * 7 ** 2, P2=32 * 3 * 7 ** 2,
        disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=32,
        preFilterCap=63, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = stereo.compute(left, right).astype(np.float32) / 16.0
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = np.where(disp > 0, (focal_px * baseline_mm) / disp, 0.0)
    return depth


class CameraThread(QThread):
    frame_ready    = pyqtSignal(np.ndarray, object)   # bgr, depth_mm|None
    fps_updated    = pyqtSignal(float)
    status_changed = pyqtSignal(str)

    BACKENDS = ['neoapi', 'pypylon-mono', 'pypylon-stereo', 'webcam']

    def __init__(self, backend: str = 'neoapi',
                 device_serial: str = None,
                 device_index: int = -1,
                 parent=None):
        super().__init__(parent)
        self.backend        = backend
        self.device_serial  = device_serial
        self.device_index   = device_index
        self.running        = False
        self._cam           = None
        self._cam_right     = None
        self.exposure       = 18000
        self.gain           = 0.0
        # trigger settings — applied on connect and via set_trigger_mode()
        # mode: 'FreeRun' | 'Hardware' | 'Software'
        # source: 'Line1' | 'Line2' | 'Line3' | 'Line4'  (hardware only)
        # activation: 'RisingEdge' | 'FallingEdge'         (hardware only)
        self.trigger_mode       = 'FreeRun'
        #self.camera.ExecuteSoftwareTrigger('Software')
        self.trigger_source     = 'Line1'
        self.trigger_activation = 'RisingEdge'
        self.camera_info: dict  = {}
        self.stereo_baseline_mm = 60.0
        self.stereo_focal_px    = 1000.0
        self._t0  = time.time()
        self._cnt = 0

    # ── live controls ─────────────────────────────────────────────────

    def set_exposure(self, value: int):
        self.exposure = int(value)
        if not self._cam:
            return
        try:
            if self.backend == 'neoapi' and NEOAPI_OK:
                self._cam.f.ExposureTime.Set(self.exposure)
            elif self.backend.startswith('pypylon') and PYPYLON_OK:
                self._cam.ExposureTime.SetValue(self.exposure)
                if self._cam_right:
                    self._cam_right.ExposureTime.SetValue(self.exposure)
        except Exception:
            pass

    def set_gain(self, value: float):
        self.gain = float(value)
        if not self._cam:
            return
        try:
            if self.backend == 'neoapi' and NEOAPI_OK:
                self._cam.f.Gain.Set(self.gain)
            elif self.backend.startswith('pypylon') and PYPYLON_OK:
                self._cam.Gain.SetValue(self.gain)
                if self._cam_right:
                    self._cam_right.Gain.SetValue(self.gain)
        except Exception:
            pass

    # ── trigger control ───────────────────────────────────────────────

    def set_trigger_mode(self, mode: str, source: str = 'Line1',
                         activation: str = 'RisingEdge'):
        """
        Apply trigger configuration to live camera.
        mode:       'FreeRun' | 'Hardware' | 'Software'
        source:     'Line1' | 'Line2' | 'Line3' | 'Line4'  (hardware only)
        activation: 'RisingEdge' | 'FallingEdge'            (hardware only)
        """
        print(f"📌 set_trigger_mode called: mode={mode}, source={source}, activation={activation}")
        self.trigger_mode       = mode
        self.trigger_source     = source
        #self.camera.ExecuteSoftwareTrigger('Software')
        self.trigger_activation = activation
        if not self._cam:
            print("   No camera connected yet - will apply on connect")
            return
        try:
            if self.backend == 'neoapi' and NEOAPI_OK:
                self._apply_trigger_neoapi(self._cam)
            elif self.backend.startswith('pypylon') and PYPYLON_OK:
                was = self._cam.IsGrabbing()
                if was:
                    self._cam.StopGrabbing()
                self._apply_trigger_pypylon(self._cam)
                if self._cam_right:
                    was_r = self._cam_right.IsGrabbing()
                    if was_r:
                        self._cam_right.StopGrabbing()
                    self._apply_trigger_pypylon(self._cam_right)
                    if was_r:
                        self._cam_right.StartGrabbing(
                            pylon.GrabStrategy_LatestImageOnly)
                if was:
                    self._cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        except Exception:
            pass

    def software_trigger(self):
        """Fire one software trigger frame capture (Software mode only)."""
        if not self._cam or self.trigger_mode != 'Software':
            print(f"⚠️ Cannot trigger - cam: {self._cam is not None}, mode: {self.trigger_mode}")
            return
        try:
            if self.backend == 'neoapi' and NEOAPI_OK:
                # Fix: neoapi uses Execute() method correctly
                try:
                    self._cam.f.TriggerSoftware.Execute()
                    print("✅ Software trigger sent to Baumer camera")
                except AttributeError:
                    # Fallback for older neoapi versions
                    self._cam.f.TriggerSoftware.Set(True)
                    print("✅ Software trigger sent (fallback) to Baumer camera")
            elif self.backend.startswith('pypylon') and PYPYLON_OK:
                if self._cam.WaitForFrameTriggerReady(
                        200, pylon.TimeoutHandling_Return):
                    self._cam.TriggerSoftware.Execute()
                    print("✅ Software trigger sent to Basler camera")
                if self._cam_right and self._cam_right.WaitForFrameTriggerReady(
                        200, pylon.TimeoutHandling_Return):
                    self._cam_right.TriggerSoftware.Execute()
        except Exception as e:
            print(f"❌ Failed to send software trigger: {e}")

    @staticmethod
    def _neo_set(feature, const_name: str, string_val: str):
        """
        Set a neoapi enum feature.
        Tries neoapi enum constant first (e.g. neoapi.TriggerMode_Off),
        then falls back to SetString for older SDK versions.
        """
        enum_val = getattr(neoapi, const_name, None) if NEOAPI_OK else None
        if enum_val is not None:
            feature.Set(enum_val)
        else:
            try:
                feature.SetString(string_val)
            except Exception:
                feature.value = string_val

    def _apply_trigger_neoapi(self, cam):
        """Write trigger GenICam features to a connected neoapi camera."""
        _ns = self._neo_set
        if self.trigger_mode == 'FreeRun':
            _ns(cam.f.TriggerMode, 'TriggerMode_Off', 'Off')
        else:
            _ns(cam.f.TriggerMode, 'TriggerMode_On', 'On')
            if self.trigger_mode == 'Hardware':
                _src_const = f'TriggerSource_{self.trigger_source}'
                _act_const = f'TriggerActivation_{self.trigger_activation}'
                _ns(cam.f.TriggerSource,     _src_const, self.trigger_source)
                _ns(cam.f.TriggerActivation, _act_const, self.trigger_activation)
            else:  # Software
                _ns(cam.f.TriggerSource, 'TriggerSource_Software', 'Software')

    def _apply_trigger_pypylon(self, cam):
        """Write trigger GenICam features to a connected pypylon InstantCamera."""
        if self.trigger_mode == 'FreeRun':
            cam.TriggerMode.SetValue('Off')
        else:
            cam.TriggerMode.SetValue('On')
            if self.trigger_mode == 'Hardware':
                cam.TriggerSource.SetValue(self.trigger_source)
                cam.TriggerActivation.SetValue(self.trigger_activation)
            else:
                cam.TriggerSource.SetValue('Software')

    def stop(self):
        self.running = False

    def force_stop(self):
        """Disconnect camera device immediately so blocking GetImage() returns."""
        self.running = False
        for cam in (self._cam, self._cam_right):
            if cam is None:
                continue
            try:
                if self.backend == 'neoapi' and NEOAPI_OK:
                    cam.Disconnect()
                elif self.backend.startswith('pypylon') and PYPYLON_OK:
                    try:
                        cam.StopGrabbing()
                    except Exception:
                        pass
                    cam.Close()
                elif self.backend == 'webcam':
                    cam.release()
            except Exception:
                pass

    # ── QThread.run ───────────────────────────────────────────────────

    def run(self):
        if not self._connect():
            return
        self.running = True
        while self.running:
            try:
                frame, depth = self._grab()
                if frame is not None:
                    self.frame_ready.emit(frame, depth)
                    self._tick()
            except Exception as exc:
                self.status_changed.emit(f'Error: {exc}')
                break
        self._release()
        self.status_changed.emit('Disconnected')

    # ── connection ────────────────────────────────────────────────────

    def _connect(self) -> bool:
        self.camera_info = {}
        try:
            if self.backend == 'neoapi':
                if not NEOAPI_OK:
                    raise RuntimeError('neoapi not installed  —  pip install neoapi')
                self._cam = neoapi.Cam()
                if self.device_index >= 0:
                    self._cam.Connect(self.device_index)
                elif self.device_serial:
                    self._cam.Connect(self.device_serial)
                else:
                    self._cam.Connect()
                self._cam.f.ExposureTime.Set(self.exposure)
                self._cam.f.Gain.Set(self.gain)
                if self.trigger_mode != 'Software':
                    try:
                        self._apply_trigger_neoapi(self._cam)
                    except Exception:
                        pass
                # collect camera info from neoapi features
                try:
                    self.camera_info = {
                        'model':    str(self._cam.f.DeviceModelName.Get()),
                        'serial':   str(self._cam.f.DeviceSerialNumber.Get()),
                        'firmware': str(self._cam.f.DeviceFirmwareVersion.Get()),
                        'ip':       '',
                        'mac':      '',
                        'iface':    'GigE',
                    }
                except Exception:
                    pass

            elif self.backend == 'pypylon-mono':
                if not PYPYLON_OK:
                    raise RuntimeError('pypylon not installed  —  pip install pypylon')
                factory = pylon.TlFactory.GetInstance()
                if self.device_serial:
                    devs = factory.EnumerateDevices()
                    dev = next((d for d in devs
                                if d.GetSerialNumber() == self.device_serial), None)
                    if dev is None:
                        raise RuntimeError(
                            f'Basler camera serial {self.device_serial!r} not found')
                    self._cam = pylon.InstantCamera(factory.CreateDevice(dev))
                elif self.device_index >= 0:
                    devs = factory.EnumerateDevices()
                    if self.device_index >= len(devs):
                        raise RuntimeError(
                            f'Basler camera index {self.device_index} out of range '
                            f'({len(devs)} camera(s) found)')
                    self._cam = pylon.InstantCamera(
                        factory.CreateDevice(devs[self.device_index]))
                else:
                    self._cam = pylon.InstantCamera(factory.CreateFirstDevice())
                self._cam.Open()
                self._cam.ExposureTime.SetValue(self.exposure)
                try:
                    self._cam.Gain.SetValue(self.gain)
                except Exception:
                    pass
                self._apply_trigger_pypylon(self._cam)
                self._cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
                # collect camera info
                try:
                    di = self._cam.GetDeviceInfo()
                    self.camera_info = {
                        'model':    di.GetModelName()      if di.IsModelNameAvailable()     else '',
                        'serial':   di.GetSerialNumber()   if di.IsSerialNumberAvailable()  else '',
                        'ip':       di.GetIpAddress()      if hasattr(di, 'GetIpAddress')   else '',
                        'mac':      di.GetMacAddress()     if hasattr(di, 'GetMacAddress')  else '',
                        'firmware': di.GetDeviceVersion()  if hasattr(di, 'GetDeviceVersion') else '',
                        'iface':    di.GetDeviceClass()    if hasattr(di, 'GetDeviceClass') else '',
                    }
                except Exception:
                    pass

            elif self.backend == 'pypylon-stereo':
                if not PYPYLON_OK:
                    raise RuntimeError('pypylon not installed  —  pip install pypylon')
                devs = pylon.TlFactory.GetInstance().EnumerateDevices()
                if len(devs) < 2:
                    raise RuntimeError(
                        f'Stereo needs 2 Basler cameras — found {len(devs)}')
                self._cam       = pylon.InstantCamera(
                    pylon.TlFactory.GetInstance().CreateDevice(devs[0]))
                self._cam_right = pylon.InstantCamera(
                    pylon.TlFactory.GetInstance().CreateDevice(devs[1]))
                for cam in (self._cam, self._cam_right):
                    cam.Open()
                    cam.ExposureTime.SetValue(self.exposure)
                    try:
                        cam.Gain.SetValue(self.gain)
                    except Exception:
                        pass
                    self._apply_trigger_pypylon(cam)
                    cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
                try:
                    di = self._cam.GetDeviceInfo()
                    self.camera_info = {
                        'model':  di.GetModelName()    if di.IsModelNameAvailable()  else '',
                        'serial': di.GetSerialNumber() if di.IsSerialNumberAvailable() else '',
                        'ip':     di.GetIpAddress()    if hasattr(di, 'GetIpAddress') else '',
                        'mac':    di.GetMacAddress()   if hasattr(di, 'GetMacAddress') else '',
                        'iface':  'Stereo-GigE',
                    }
                except Exception:
                    pass

            else:  # webcam / index
                idx = (self.device_index if self.device_index >= 0
                       else (0 if self.backend == 'webcam' else int(self.backend)))
                self._cam = cv2.VideoCapture(idx)
                if not self._cam.isOpened():
                    raise RuntimeError(f'Cannot open webcam index {idx}')
                self._cam.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
                self._cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                self.camera_info = {
                    'model':  f'Webcam #{idx}',
                    'serial': '',
                    'ip':     '',
                    'mac':    '',
                    'iface':  'USB',
                }

            self.status_changed.emit('Connected')
            return True
        except Exception as exc:
            self.status_changed.emit(f'Error: {exc}')
            return False

    # ── frame grab ────────────────────────────────────────────────────

    @staticmethod
    def _to_bgr(arr: np.ndarray) -> np.ndarray:
        if arr.dtype != np.uint8:
            arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.ndim == 3 and arr.shape[2] == 1:
            return cv2.cvtColor(arr.squeeze(), cv2.COLOR_GRAY2BGR)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        return arr

    @staticmethod
    def _grab_pypylon(cam, timeout_ms=500):
        """Grab one frame from a pypylon InstantCamera. Returns ndarray or None."""
        try:
            res = cam.RetrieveResult(timeout_ms,
                                     pylon.TimeoutHandling_Return)
            if res is None or not res.GrabSucceeded():
                if res is not None:
                    res.Release()
                return None
            arr = res.Array.copy()
            res.Release()
            return arr
        except genicam.TimeoutException:
            return None

    def _grab(self):
        # hardware trigger: wait up to 5 s for signal; software/free-run: 500 ms
        grab_timeout = 5000 if self.trigger_mode == 'Hardware' else 500

        if self.backend == 'neoapi':
            img = self._cam.GetImage(grab_timeout)
            if img.IsEmpty():
                return None, None
            return self._to_bgr(img.GetNPArray()), None

        elif self.backend == 'pypylon-mono':
            if self.trigger_mode == 'Software':
                try:
                    if self._cam.WaitForFrameTriggerReady(
                            100, pylon.TimeoutHandling_Return):
                        self._cam.TriggerSoftware.Execute()
                except Exception:
                    pass
            arr = self._grab_pypylon(self._cam, grab_timeout)
            if arr is None:
                return None, None
            return self._to_bgr(arr), None

        elif self.backend == 'pypylon-stereo':
            if self.trigger_mode == 'Software':
                for cam in (self._cam, self._cam_right):
                    try:
                        if cam.WaitForFrameTriggerReady(
                                100, pylon.TimeoutHandling_Return):
                            cam.TriggerSoftware.Execute()
                    except Exception:
                        pass
            left_arr  = self._grab_pypylon(self._cam,       grab_timeout)
            right_arr = self._grab_pypylon(self._cam_right, grab_timeout)
            if left_arr is None or right_arr is None:
                return None, None
            left_bgr   = self._to_bgr(left_arr)
            left_gray  = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
            right_gray = cv2.cvtColor(self._to_bgr(right_arr), cv2.COLOR_BGR2GRAY)
            depth = _compute_disparity(left_gray, right_gray,
                                       self.stereo_baseline_mm,
                                       self.stereo_focal_px)
            return left_bgr, depth

        else:  # webcam
            ret, frame = self._cam.read()
            return (frame, None) if ret else (None, None)

    # ── release ───────────────────────────────────────────────────────

    def _release(self):
        for cam in (self._cam, self._cam_right):
            if cam is None:
                continue
            try:
                if self.backend == 'neoapi' and NEOAPI_OK:
                    cam.Disconnect()
                elif self.backend.startswith('pypylon') and PYPYLON_OK:
                    cam.StopGrabbing()
                    cam.Close()
                elif self.backend == 'webcam':
                    cam.release()
            except Exception:
                pass
        self._cam = None
        self._cam_right = None

    def _tick(self):
        self._cnt += 1
        now = time.time()
        dt  = now - self._t0
        if dt >= 1.0:
            self.fps_updated.emit(self._cnt / dt)
            self._cnt = 0
            self._t0  = now
