"""
svision_robot.py
TCP/IP robot interface — JSON-over-TCP protocol.

Commands  ->  {"cmd":"move_pose","x":…,"y":…,"z":…,"rx":…,"ry":…,"rz":…,"speed":50}
              {"cmd":"get_pose"}  {"cmd":"stop"}
Responses <-  {"status":"ok","pose":[x,y,z,rx,ry,rz]}

Euler angle convention: ZYX (extrinsic roll-pitch-yaw).
rz = yaw (rotation about world Z), ry = pitch (about world Y),
rx = roll (about world X).  This matches UR and ABB controller output.
"""

import socket, json, threading, logging, numpy as np
from typing import Optional, List
from PyQt5.QtCore import QObject, pyqtSignal

logger = logging.getLogger(__name__)

_BUFFER_MAX = 65536          # bytes — guard against unbounded buffer growth


class RobotInterface(QObject):
    connected_changed = pyqtSignal(bool)
    pose_updated      = pyqtSignal(list)   # [x,y,z,rx,ry,rz] mm/deg
    log_message       = pyqtSignal(str)

    def __init__(self, host='192.168.1.100', port=30002, parent=None):
        super().__init__(parent)
        self.host = host; self.port = port
        self._sock   = None
        self._lock   = threading.Lock()   # guards self.connected AND socket sends
        self._conn_lock = threading.Lock()  # dedicated lock for self.connected flag
        self._thread = None
        self._connected = False           # always access via property below
        self.pose: Optional[List[float]] = None

    # ── connected property (thread-safe) ─────────────────────────────

    @property
    def connected(self) -> bool:
        with self._conn_lock:
            return self._connected

    @connected.setter
    def connected(self, value: bool):
        with self._conn_lock:
            self._connected = value

    # ── connection ───────────────────────────────────────────────────

    def connect(self) -> bool:
        try:
            s = socket.socket()
            s.settimeout(5.0)
            s.connect((self.host, self.port))

            # Keep recv() from blocking forever if the network partitions.
            s.settimeout(10.0)

            # Ask the OS to probe the TCP connection periodically so we detect
            # dead peers without waiting for an application-level heartbeat.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)

            self._sock = s
            self.connected = True
            self._thread = threading.Thread(target=self._recv, daemon=True)
            self._thread.start()
            self.connected_changed.emit(True)
            self.log_message.emit(f'Connected to {self.host}:{self.port}')
            return True
        except Exception as e:
            self.log_message.emit(f'Connect failed: {e}')
            return False

    def disconnect(self):
        self.connected = False
        if self._sock:
            try: self._sock.close()
            except Exception: pass
            self._sock = None
        self.connected_changed.emit(False)
        self.log_message.emit('Disconnected')

    # ── commands ─────────────────────────────────────────────────────

    def get_pose(self):    return self._send({'cmd': 'get_pose'})
    def stop_motion(self): return self._send({'cmd': 'stop'})

    def move_pose(self, x, y, z, rx=0., ry=0., rz=0., speed=50):
        return self._send({'cmd': 'move_pose',
                           'x':  round(x,  3), 'y': round(y, 3), 'z': round(z, 3),
                           'rx': round(rx, 3), 'ry': round(ry, 3), 'rz': round(rz, 3),
                           'speed': int(speed)})

    # ── pose math ────────────────────────────────────────────────────

    @staticmethod
    def pose_to_matrix(pose: List[float]) -> np.ndarray:
        """Convert [x, y, z, rx, ry, rz] (mm / deg) to a 4×4 homogeneous
        transformation matrix using the ZYX Euler convention (extrinsic):
        apply rz first, then ry, then rx — identical to UR and ABB robots."""
        x, y, z, rx, ry, rz = pose
        cr, sr = np.cos(np.radians(rx)), np.sin(np.radians(rx))
        cp, sp = np.cos(np.radians(ry)), np.sin(np.radians(ry))
        cy, sy = np.cos(np.radians(rz)), np.sin(np.radians(rz))
        R = np.array([[cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
                      [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
                      [  -sp,            cp*sr,             cp*cr]])
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [x, y, z]
        return T

    @staticmethod
    def matrix_to_pose(T: np.ndarray) -> List[float]:
        """Convert a 4×4 homogeneous matrix to [x, y, z, rx, ry, rz] (mm / deg)
        using the ZYX Euler convention (extrinsic) — matches UR and ABB robots."""
        x, y, z = T[:3, 3]
        R = T[:3, :3]
        ry = np.degrees(np.arctan2(-R[2, 0], np.sqrt(R[0, 0]**2 + R[1, 0]**2)))
        rx = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        rz = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
        return [x, y, z, rx, ry, rz]

    # ── internal ─────────────────────────────────────────────────────

    def _send(self, data) -> bool:
        if not self.connected or not self._sock:
            return False
        try:
            with self._lock:
                self._sock.sendall((json.dumps(data) + '\n').encode())
            return True
        except Exception as e:
            self.log_message.emit(f'Send error: {e}')
            self._drop()
            return False

    def _recv(self):
        buf = ''
        while self.connected:
            try:
                chunk = self._sock.recv(4096).decode('utf-8', 'replace')
                if not chunk:
                    break
                buf += chunk

                # Buffer overflow guard: if the buffer grows beyond _BUFFER_MAX
                # without a newline delimiter the peer is misbehaving — discard
                # accumulated data to prevent unbounded memory growth.
                if len(buf) > _BUFFER_MAX and '\n' not in buf:
                    msg = (f'Buffer overflow ({len(buf)} bytes, no newline) — '
                           f'clearing buffer')
                    logger.error(msg)
                    self.log_message.emit(f'ERROR: {msg}')
                    buf = ''
                    continue

                while '\n' in buf:
                    line, buf = buf.split('\n', 1)
                    self._parse(line.strip())

            except socket.timeout:
                # 10-second recv timeout expired — peer may be gone; keep
                # looping so we can check self.connected and try again.
                continue
            except Exception as e:
                logger.warning(f'Recv error: {e}')
                break

        self._drop()

    def _parse(self, line):
        if not line:
            return
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            msg = f'JSON parse error ({e}): {line!r}'
            logger.warning(msg)
            self.log_message.emit(f'WARNING: {msg}')
            return

        if 'pose' in d:
            pose = d['pose']
            # Validate every component is a real, finite number before
            # forwarding to callers — NaN / Inf would corrupt matrix math.
            if not (isinstance(pose, list) and
                    len(pose) == 6 and
                    all(np.isfinite(p) for p in pose)):
                msg = f'Ignoring invalid pose (non-finite or wrong length): {pose}'
                logger.warning(msg)
                self.log_message.emit(f'WARNING: {msg}')
            else:
                self.pose = pose
                self.pose_updated.emit(self.pose)

        self.log_message.emit(line)

    def _drop(self):
        if self.connected:
            self.connected = False
            self.connected_changed.emit(False)
            self.log_message.emit('Connection lost')
