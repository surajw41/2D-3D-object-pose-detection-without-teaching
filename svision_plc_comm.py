"""
svision_plc_comm.py
PLC communication module for SVision.

Supported protocols
-------------------
ModbusTCPComm  — Modbus TCP (standard, works on S7-1200/1500 via MB_SERVER FB)
TCPSocketComm  — Raw TCP socket (uses S7 T-block: TCON / TSEND / TRCV)

Packet layout sent to PLC (both protocols carry the same data)
--------------------------------------------------------------
  X_mm    REAL  4 bytes  (signed float, mm)
  Y_mm    REAL  4 bytes
  R_deg   REAL  4 bytes
  Count   INT   2 bytes  (number of detected objects)
  Status  UINT  2 bytes  (0=OK, 1=No object, 2=Error)

Modbus register map (holding registers, start address 0)
---------------------------------------------------------
  HR0–HR1    X_mm      REAL big-endian
  HR2–HR3    Y_mm      REAL big-endian
  HR4–HR5    Z_mm      REAL big-endian  (depth from camera, 0 if 2-D only)
  HR6–HR7    Roll_deg  REAL big-endian
  HR8–HR9    Pitch_deg REAL big-endian
  HR10–HR11  Yaw_deg   REAL big-endian  (in-plane rotation in robot frame)
  HR12       Count     INT
  HR13       Status    UINT  (0=OK, 1=no object)
"""

import socket
import struct
import threading
import time
import logging
from typing import Optional, Callable

log = logging.getLogger(__name__)

# ── packet helpers ────────────────────────────────────────────────────────────

PACKET_FMT  = '>ffffffHH'  # X,Y,Z,Roll,Pitch,Yaw (float×6), count,status (uint16×2)
PACKET_SIZE = struct.calcsize(PACKET_FMT)   # 28 bytes
PACKET_HDR  = b'SV'                          # 2-byte magic header for TCP socket

# ── heartbeat / trigger register addresses (Modbus) ──────────────────────────
HR_HEARTBEAT = 14   # SVision writes alive counter  (0-255 cycling)
HR_TRIGGER   = 15   # PLC/Robot writes trigger code → SVision reads + resets to 0
                    #   1 = triggered by PLC
                    #   2 = triggered by Robot teach-pendant

# ── TCP socket bidirectional packet headers ───────────────────────────────────
HB_HDR  = b'HB'    # heartbeat from SVision → PLC:  HB + uint16 counter (4 bytes)
TR_HDR  = b'TR'    # trigger from PLC → SVision:    TR + uint8 source + uint8 cam_id (4 bytes)

TRIGGER_SOURCE = {0: 'PLC', 1: 'Robot', 2: 'External'}

def build_packet(x_mm: float, y_mm: float, z_mm: float,
                 roll_deg: float, pitch_deg: float, yaw_deg: float,
                 count: int = 1, status: int = 0) -> bytes:
    return PACKET_HDR + struct.pack(PACKET_FMT,
                                    x_mm, y_mm, z_mm,
                                    roll_deg, pitch_deg, yaw_deg,
                                    count, status)


# ── TCP Socket data formats ───────────────────────────────────────────────────
# Formats available when using TCP Socket protocol.
# SVision Binary  — 30-byte binary packet (SV header + 6×float32 BE + 2×uint16)
# ASCII CSV       — "X,Y,Z,Roll,Pitch,Yaw,Count,Status\r\n"  (easy to parse on PLC)
# ASCII Labeled   — "X=10.500 Y=20.300 Z=0.000 R=5.200 N=1 S=0\r\n"
TCP_DATA_FORMATS = ['SVision Binary', 'ASCII CSV', 'ASCII Labeled']


def _build_ascii_csv(x, y, z, roll, pitch, yaw, count, status) -> bytes:
    return (f'{x:.3f},{y:.3f},{z:.3f},{roll:.3f},{pitch:.3f},{yaw:.3f},'
            f'{count},{status}\r\n').encode('ascii')


def _build_ascii_labeled(x, y, z, roll, pitch, yaw, count, status) -> bytes:
    return (f'X={x:.3f} Y={y:.3f} Z={z:.3f} '
            f'Roll={roll:.3f} Pitch={pitch:.3f} R={yaw:.3f} '
            f'N={count} S={status}\r\n').encode('ascii')


def float_to_regs(value: float):
    """Pack a big-endian float into two 16-bit Modbus registers."""
    raw = struct.pack('>f', value)
    hi, lo = struct.unpack('>HH', raw)
    return hi, lo


# ── base class ────────────────────────────────────────────────────────────────
from PyQt5.QtCore import QObject, pyqtSignal
class PLCCommBase(QObject):
    """Common interface for all PLC backends."""
    recv_signal = pyqtSignal(bytes, str)
    status_signal = pyqtSignal(bool, str)

    def __init__(self):
        self._connected   = False
        self._lock        = threading.Lock()
        self.on_status:       Optional[Callable[[bool, str], None]]   = None
        # Called on every inbound packet: on_raw_received(raw_bytes, description)
        self.on_raw_received: Optional[Callable[[bytes, str], None]]  = None

    def _emit_recv(self, raw: bytes, desc: str):
        """Emit received data to UI (Qt Signal)"""
        try:
            # ✅ MAIN SIGNAL to RobotTab
            self.recv_signal.emit(raw, desc)

            # ✅ Optional backward compatibility callback
            if self.on_raw_received:
                self.on_raw_received(raw, desc)

        except Exception as e:
            print("Emit error:", e)
  

    # -- public API -----------------------------------------------------------

    def connect(self) -> bool:
        raise NotImplementedError

    def disconnect(self):
        raise NotImplementedError

    def send_pose(self, x_mm: float, y_mm: float, z_mm: float = 0.0,
                  roll_deg: float = 0.0, pitch_deg: float = 0.0,
                  yaw_deg: float = 0.0,
                  count: int = 1, status: int = 0) -> bool:
        raise NotImplementedError

    @property
    def is_connected(self) -> bool:
        return self._connected

    # -- heartbeat / trigger (override in supported backends) -----------------

    def send_heartbeat(self) -> bool:
        """Write alive signal to PLC. Returns True if sent."""
        return False

    def start_trigger_listener(self,
                               _on_trigger: 'Callable[[str], None]') -> None:
        """Start background thread/poll watching for trigger from PLC/Robot."""
        del _on_trigger  # no-op in base; override in supported subclasses

    def stop_trigger_listener(self) -> None:
        """Stop the trigger listener thread."""

    # -- helpers --------------------------------------------------------------

    def _set_status(self, connected: bool, msg: str):
        self._connected = connected
        log.info('PLC %s: %s', 'connected' if connected else 'disconnected', msg)
        if self.on_status:
            self.on_status(connected, msg)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Modbus TCP
# ══════════════════════════════════════════════════════════════════════════════

class ModbusTCPComm(PLCCommBase):
    """
    Modbus TCP client — connects to MB_SERVER running on the Siemens PLC.

    TIA Portal setup
    ----------------
    1. Add a global DB (e.g. DB10 "VisionData") with:
         x_mm   : REAL
         y_mm   : REAL
         r_deg  : REAL
         count  : INT
         status : INT
    2. Add MB_SERVER FB in a cyclic OB:
         MB_HOLD_REG → P#DB10.DBX0.0 WORD 14  (14 registers = 28 bytes)
         PORT        → 502
    3. Enable Modbus in hardware config if needed.
    """

    DEFAULT_PORT    = 502
    UNIT_ID         = 1
    START_REGISTER  = 0    # HR0 = X_mm high word

    def __init__(self, ip: str = '192.168.0.10', port: int = DEFAULT_PORT):
        super().__init__()
        self.ip   = ip
        self.port = port
        self._client = None

    def connect(self) -> bool:
        self.disconnect()
        try:
            from pymodbus.client import ModbusTcpClient
            self._client = ModbusTcpClient(self.ip, port=self.port,
                                           timeout=3)
            if not self._client.connect():
                raise ConnectionError(f'Cannot reach {self.ip}:{self.port}')
            self._set_status(True, f'Modbus TCP  {self.ip}:{self.port}')
            return True
        except ImportError:
            self._set_status(False, 'pymodbus not installed  →  pip install pymodbus')
        except Exception as exc:
            self._set_status(False, str(exc))
        return False

    def send_pose(self, x_mm: float, y_mm: float, z_mm: float = 0.0,
                  roll_deg: float = 0.0, pitch_deg: float = 0.0,
                  yaw_deg: float = 0.0,
                  count: int = 1, status: int = 0) -> bool:
        # one retry on Modbus write error — close, reconnect, retry once.
        if not self._connected or self._client is None:
            return False
        regs = []
        for val in (x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg):
            regs.extend(float_to_regs(val))
        regs.append(int(count))
        regs.append(int(status))

        for attempt in range(2):          # attempt 0 = first try, attempt 1 = retry
            try:
                with self._lock:
                    result = self._client.write_registers(
                        address=self.START_REGISTER,
                        values=regs,
                        slave=self.UNIT_ID)
                if result.isError():
                    raise IOError(f'Modbus write error: {result}')
                return True
            except Exception as exc:
                if attempt == 0:
                    # First failure — try to reconnect then retry
                    log.warning('Modbus send failed (%s), reconnecting for retry…', exc)
                    try:
                        self._client.close()
                    except Exception:
                        pass
                    try:
                        if not self._client.connect():
                            self._set_status(False, f'Reconnect failed before retry: {exc}')
                            return False
                    except Exception as reconn_exc:
                        self._set_status(False, f'Reconnect error: {reconn_exc}')
                        return False
                else:
                    # Second attempt also failed
                    self._set_status(False, f'Send error after retry: {exc}')
                    return False
        return False

    # ── heartbeat ─────────────────────────────────────────────────────────────

    def send_heartbeat(self) -> bool:
        """Write cycling alive counter to HR14 (0–255). PLC monitors this."""
        if not self._connected or self._client is None:
            return False
        self._hb_counter = (getattr(self, '_hb_counter', 0) + 1) % 256
        try:
            with self._lock:
                res = self._client.write_register(
                    HR_HEARTBEAT, self._hb_counter, slave=self.UNIT_ID)
            return not res.isError()
        except Exception:
            return False

    # ── trigger listener ──────────────────────────────────────────────────────

    def start_trigger_listener(self, on_trigger) -> None:
        """Poll HR15 every 200 ms; call on_trigger(source) when non-zero."""
        self._trig_cb     = on_trigger
        self._trig_stop   = threading.Event()
        self._trig_thread = threading.Thread(
            target=self._poll_trigger, daemon=True)
        self._trig_thread.start()

    def stop_trigger_listener(self) -> None:
        if hasattr(self, '_trig_stop'):
            self._trig_stop.set()

    def _poll_trigger(self) -> None:
        while not self._trig_stop.is_set():
            self._trig_stop.wait(0.2)
            if not self._connected or self._client is None:
                continue
            try:
                with self._lock:
                    res = self._client.read_holding_registers(
                        HR_TRIGGER, 1, slave=self.UNIT_ID)
                if res.isError():
                    continue
                val = res.registers[0]
                if val == 0:
                    continue
                # Reset register immediately
                self._client.write_register(HR_TRIGGER, 0, slave=self.UNIT_ID)
                source = TRIGGER_SOURCE.get(val, f'Source-{val}')
                # Emit raw receive log: 2-byte register value
                self._emit_recv(
                    val.to_bytes(2, 'big'),
                    f'Modbus HR15 = {val}  →  Trigger from {source}')
                cb = getattr(self, '_trig_cb', None)
                if cb:
                    cb(source)
            except Exception:
                pass

    def disconnect(self):
        self.stop_trigger_listener()
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        self._set_status(False, 'Disconnected')


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Raw TCP Socket
# ══════════════════════════════════════════════════════════════════════════════
class TCPSocketComm(PLCCommBase):
    """
    Raw TCP socket — connects to a TCP server running on the Siemens PLC.
    """

    DEFAULT_PORT         = 2000
    RECONNECT_DELAY_MIN  = 1.0
    RECONNECT_DELAY_MAX  = 30.0
    SEND_TIMEOUT         = 2.0

    def __init__(self, ip: str = '127.0.0.1', port: int = DEFAULT_PORT,
                 auto_reconnect: bool = True, max_retries: int = 0,
                 data_format: str = 'SVision Binary'):
        super().__init__()
        self.ip              = ip
        self.port            = port
        self.auto_reconnect  = auto_reconnect
        self.max_retries     = max_retries
        self.data_format     = data_format
        self._sock: Optional[socket.socket] = None
        self._reconnect_thread: Optional[threading.Thread] = None
        self._stop_reconnect  = threading.Event()
        self._recv_stop = None
        self._recv_thread = None
        self._trig_cb = None

    # -- connection management ------------------------------------------------

    def connect(self):
        import socket

        print("🔌 Creating socket...")

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        print(f"➡ Connecting to {self.ip}:{self.port}")

        self._sock.connect((self.ip, self.port))

        print("✅ SOCKET CONNECTED")


    def _try_connect(self) -> bool:
        self._close_socket()
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(3.0)
            sock.connect((self.ip, self.port))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.settimeout(None)
            self._sock = sock
            self._set_status(True, f'TCP Socket  {self.ip}:{self.port}')
            return True
        except Exception as exc:
            self._close_socket()
            self._set_status(False, str(exc))
            if self.auto_reconnect:
                self._start_reconnect_loop()
            return False

    def _close_socket(self):
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _start_reconnect_loop(self):
        if (self._reconnect_thread and
                self._reconnect_thread.is_alive()):
            return
        self._reconnect_thread = threading.Thread(
            target=self._reconnect_loop, daemon=True)
        self._reconnect_thread.start()

    def _reconnect_loop(self):
        delay = self.RECONNECT_DELAY_MIN
        retries = 0

        while not self._stop_reconnect.is_set():
            self._stop_reconnect.wait(delay)
            if self._stop_reconnect.is_set():
                break

            retries += 1
            self._set_status(False,
                f'Reconnecting {self.ip}:{self.port} '
                f'(attempt {retries}{"" if self.max_retries == 0 else f"/{self.max_retries}"})…')

            if self._try_connect_no_loop():
                delay = self.RECONNECT_DELAY_MIN
                break

            if self.max_retries > 0 and retries >= self.max_retries:
                self._set_status(False, 'Max retries reached — stopped reconnecting')
                break

            delay = min(delay * 2, self.RECONNECT_DELAY_MAX)

    def _try_connect_no_loop(self) -> bool:
        self._close_socket()
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(3.0)
            sock.connect((self.ip, self.port))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.settimeout(None)
            self._sock = sock
            self._set_status(True, f'TCP Socket  {self.ip}:{self.port}')
            return True
        except Exception as exc:
            self._close_socket()
            self._set_status(False, str(exc))
            return False

    # -- send -----------------------------------------------------------------

    def send_pose(self, x_mm: float, y_mm: float, z_mm: float = 0.0,
                  roll_deg: float = 0.0, pitch_deg: float = 0.0,
                  yaw_deg: float = 0.0,
                  count: int = 1, status: int = 0) -> bool:
        if not self._connected or self._sock is None:
            return False
        fmt = getattr(self, 'data_format', 'SVision Binary')
        if fmt == 'ASCII CSV':
            payload = _build_ascii_csv(x_mm, y_mm, z_mm,
                                       roll_deg, pitch_deg, yaw_deg,
                                       count, status)
        elif fmt == 'ASCII Labeled':
            payload = _build_ascii_labeled(x_mm, y_mm, z_mm,
                                           roll_deg, pitch_deg, yaw_deg,
                                           count, status)
        else:
            payload = build_packet(x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg,
                                   count, status)
        try:
            with self._lock:
                self._sock.settimeout(self.SEND_TIMEOUT)
                try:
                    self._sock.sendall(payload)
                finally:
                    self._sock.settimeout(None)
            return True
        except Exception as exc:
            self._set_status(False, f'Send error: {exc}')
            self._close_socket()
            if self.auto_reconnect:
                self._start_reconnect_loop()
            return False

    # ── heartbeat ─────────────────────────────────────────────────────────────

    def send_heartbeat(self) -> bool:
        """Send 4-byte HB packet to PLC: b'HB' + uint16 alive counter."""
        if not self._connected or self._sock is None:
            return False
        self._hb_counter = (getattr(self, '_hb_counter', 0) + 1) % 65536
        pkt = HB_HDR + struct.pack('>H', self._hb_counter)
        try:
            with self._lock:
                self._sock.settimeout(1.0)
                try:
                    self._sock.sendall(pkt)
                finally:
                    self._sock.settimeout(None)
            return True
        except Exception:
            return False

    # ── trigger listener ──────────────────────────────────────────────────────

    def start_trigger_listener(self, on_trigger) -> None:
        """Start background recv thread watching for TR packets from PLC."""
        print(f"🔧 start_trigger_listener called")
        self._trig_cb    = on_trigger
        self._recv_stop  = threading.Event()
        self._recv_thread = threading.Thread(
            target=self._recv_loop, daemon=True)
        self._recv_thread.start()
        print(f"   Receive thread started")

    def stop_trigger_listener(self) -> None:
        """Stop the receive thread."""
        print(f"🔧 stop_trigger_listener called")
        if hasattr(self, '_recv_stop') and self._recv_stop:
            self._recv_stop.set()
            if hasattr(self, '_recv_thread') and self._recv_thread:
                self._recv_thread.join(timeout=1.0)

    def _recv_loop(self) -> None:
        """Receive loop - runs in background thread - THIS MUST BE A SEPARATE METHOD"""
        print(f"🔧 _recv_loop STARTED!")
        
        while not self._recv_stop.is_set():
            sock = self._sock
            if sock is None:
                self._recv_stop.wait(0.5)
                continue
                
            try:
                sock.settimeout(1.0)
                data = sock.recv(1024)
               

                if not data:
                    continue
                self._emit_recv(data, f'{len(data)} bytes received')  
                print(f"\n📥 RECEIVED {len(data)} bytes: {data.hex()}")
                print(f"   Ascii: {data}")
                
                # Emit raw for UI display
                self._emit_recv(data, f'{len(data)} bytes received')
                
                # Check for trigger packet (starts with 'TR')
                if len(data) >= 2 and data[:2] == TR_HDR:
                    if len(data) >= 4:
                        src_byte = data[2]
                        cam_byte = data[3] if len(data) > 3 else 0
                        source = TRIGGER_SOURCE.get(src_byte, f'Source-{src_byte}')
                        print(f"✅ TRIGGER DETECTED! Source: {source}")
                        
                        # Emit trigger description
                        self._emit_recv(data, f'TRIGGER  source={source}  cam_id={cam_byte}')
                        
                        # CALL THE TRIGGER CALLBACK - THIS IS THE KEY!
                        if self._trig_cb:
                            print(f"   🔔 Calling trigger callback...")
                            self._trig_cb(source)
                            print(f"   ✅ Trigger callback completed")
                        else:
                            print(f"   ❌ No trigger callback registered!")
                            
                elif len(data) >= 2 and data[:2] == HB_HDR:
                    if len(data) >= 4:
                        counter = int.from_bytes(data[2:4], 'big')
                        print(f"💓 HEARTBEAT received: counter={counter}")
                        
            except socket.timeout:
                continue
            except Exception as e:
                print(f"❌ Receive error: {e}")
                
        print(f"🔧 _recv_loop EXITING")

    
    def disconnect(self):
        """Disconnect from PLC."""
        print(f"🔧 disconnect called")
        self.stop_trigger_listener()
        self._stop_reconnect.set()
        if self._reconnect_thread and self._reconnect_thread.is_alive():
            self._reconnect_thread.join(timeout=0.5)
        self._close_socket()
        self._set_status(False, 'Disconnected')

# ══════════════════════════════════════════════════════════════════════════════
# 3.  KUKA EthernetKRL  (XML/TCP — free, built-in to KRC4/KRC5)
# ══════════════════════════════════════════════════════════════════════════════

class KUKAEthernetKRLComm(PLCCommBase):
    """
    KUKA EthernetKRL (EKI) — PC is TCP client, KRL program is TCP server.

    Controller-side setup (KRC4 / KRC5)
    ────────────────────────────────────
    1. Copy EKI XML config to  C:\\KRC\\ROBOTER\\Config\\User\\Common\\EthernetKRL\\
       File: SVision.xml
       ┌─────────────────────────────────────────────────────────────┐
       │ <?xml version="1.0" encoding="UTF-8"?>                      │
       │ <ETHERNETKRL>                                               │
       │   <CONFIGURATION>                                           │
       │     <EXTERNAL>                                              │
       │       <TYPE>Server</TYPE>                                   │
       │       <IP>0.0.0.0</IP>                                      │
       │       <PORT>54600</PORT>                                    │
       │       <ALIVE><TIME>10</TIME></ALIVE>                        │
       │     </EXTERNAL>                                             │
       │   </CONFIGURATION>                                          │
       │   <RECEIVE>                                                 │
       │     <XML>                                                   │
       │       <ELEMENT Tag="SVision/Pos/@X" Type="REAL"/>           │
       │       <ELEMENT Tag="SVision/Pos/@Y" Type="REAL"/>           │
       │       <ELEMENT Tag="SVision/Pos/@Z" Type="REAL"/>           │
       │       <ELEMENT Tag="SVision/Pos/@A" Type="REAL"/>           │
       │       <ELEMENT Tag="SVision/Pos/@B" Type="REAL"/>           │
       │       <ELEMENT Tag="SVision/Pos/@C" Type="REAL"/>           │
       │       <ELEMENT Tag="SVision/Count"  Type="INT"/>            │
       │       <ELEMENT Tag="SVision/Status" Type="INT"/>            │
       │     </XML>                                                  │
       │   </RECEIVE>                                                │
       │   <SEND>                                                    │
       │     <XML>                                                   │
       │       <ELEMENT Tag="RobotState/Pos/@X" Type="REAL"/>        │
       │       <ELEMENT Tag="RobotState/Pos/@Y" Type="REAL"/>        │
       │       <ELEMENT Tag="RobotState/Pos/@Z" Type="REAL"/>        │
       │       <ELEMENT Tag="RobotState/Pos/@A" Type="REAL"/>        │
       │       <ELEMENT Tag="RobotState/Pos/@B" Type="REAL"/>        │
       │       <ELEMENT Tag="RobotState/Pos/@C" Type="REAL"/>        │
       │     </XML>                                                  │
       │   </SEND>                                                   │
       │ </ETHERNETKRL>                                              │
       └─────────────────────────────────────────────────────────────┘

    2. KRL program (src/dat file on teach pendant):
       DEF SVision_EKI()
         DECL EKI_STATUS RET
         RET = EKI_Init("SVision")
         RET = EKI_Open("SVision")
         LOOP
           WAIT FOR EKI_CheckBuffer("SVision", "SVision/Pos/@X") <> 0
           RET = EKI_GetReal("SVision", "SVision/Pos/@X", XPOS.X)
           RET = EKI_GetReal("SVision", "SVision/Pos/@Y", XPOS.Y)
           RET = EKI_GetReal("SVision", "SVision/Pos/@Z", XPOS.Z)
           RET = EKI_GetReal("SVision", "SVision/Pos/@A", XPOS.A)
           RET = EKI_GetReal("SVision", "SVision/Pos/@B", XPOS.B)
           RET = EKI_GetReal("SVision", "SVision/Pos/@C", XPOS.C)
           PTP {X (XPOS.X), Y (XPOS.Y), Z (XPOS.Z), A (XPOS.A), B (XPOS.B), C (XPOS.C)}
         ENDLOOP
         RET = EKI_Close("SVision")
       END

    Packet sent by SVision (null-terminated XML string):
        <SVision>
          <Pos X="123.4" Y="56.7" Z="890.1" A="90.0" B="0.0" C="0.0"/>
          <Count>1</Count><Status>0</Status>
        </SVision>\\0
    """

    DEFAULT_PORT = 54600

    def __init__(self, ip: str = '192.168.1.100', port: int = DEFAULT_PORT):
        super().__init__()
        self.ip   = ip
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._reconnect_thread: Optional[threading.Thread] = None
        self._stop_reconnect = threading.Event()

    def connect(self) -> bool:
        self._stop_reconnect.set()
        time.sleep(0.05)
        self._stop_reconnect.clear()
        return self._try_connect()

    def _try_connect(self) -> bool:
        self._close_socket()
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5.0)
            sock.connect((self.ip, self.port))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.settimeout(None)
            self._sock = sock
            self._set_status(True, f'KUKA EthernetKRL  {self.ip}:{self.port}')
            return True
        except Exception as exc:
            self._close_socket()
            self._set_status(False, f'KUKA EKI: {exc}')
            self._start_reconnect()
            return False

    def disconnect(self):
        self._stop_reconnect.set()
        if self._reconnect_thread and self._reconnect_thread.is_alive():
            self._reconnect_thread.join(timeout=0.5)
        self._close_socket()
        self._set_status(False, 'Disconnected')

    def _close_socket(self):
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _start_reconnect(self):
        if self._reconnect_thread and self._reconnect_thread.is_alive():
            return
        self._reconnect_thread = threading.Thread(
            target=self._reconnect_loop, daemon=True)
        self._reconnect_thread.start()

    def _reconnect_loop(self):
        delay = 2.0
        while not self._stop_reconnect.is_set():
            self._stop_reconnect.wait(delay)
            if self._stop_reconnect.is_set():
                break
            self._set_status(False, f'KUKA EKI: reconnecting {self.ip}:{self.port}…')
            self._close_socket()
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(5.0)
                sock.connect((self.ip, self.port))
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                sock.settimeout(None)
                self._sock = sock
                self._set_status(True, f'KUKA EthernetKRL  {self.ip}:{self.port}')
                return
            except Exception:
                delay = min(delay * 2, 30.0)

    def send_pose(self, x_mm: float, y_mm: float, z_mm: float = 0.0,
                  roll_deg: float = 0.0, pitch_deg: float = 0.0,
                  yaw_deg: float = 0.0,
                  count: int = 1, status: int = 0) -> bool:
        if not self._connected or self._sock is None:
            return False
        # KUKA convention: A=Yaw, B=Pitch, C=Roll (ZYX Euler)
        xml = (
            f'<SVision>'
            f'<Pos X="{x_mm:.3f}" Y="{y_mm:.3f}" Z="{z_mm:.3f}"'
            f' A="{yaw_deg:.3f}" B="{pitch_deg:.3f}" C="{roll_deg:.3f}"/>'
            f'<Count>{count}</Count>'
            f'<Status>{status}</Status>'
            f'</SVision>\0'
        ).encode('utf-8')
        try:
            with self._lock:
                self._sock.settimeout(2.0)
                try:
                    self._sock.sendall(xml)
                finally:
                    self._sock.settimeout(None)
            return True
        except Exception as exc:
            self._set_status(False, f'KUKA EKI send error: {exc}')
            self._close_socket()
            self._start_reconnect()
            return False


# ══════════════════════════════════════════════════════════════════════════════
# 4.  FANUC KAREL Socket  (TCP — free, built-in to R-30iB / R-30iB+)
# ══════════════════════════════════════════════════════════════════════════════

class FANUCKARELComm(PLCCommBase):
    """
    FANUC KAREL Socket Message — PC is TCP client, KAREL program is TCP server.

    Controller-side setup (R-30iB / R-30iB Plus)
    ─────────────────────────────────────────────
    Option required: R648 — User Socket Messaging (free on most controllers)

    KAREL program (save as SVISION.KL, compile to SVISION.PC):
    ──────────────────────────────────────────────────────────
    PROGRAM SVISION
    %NOLOCKGROUP
    %NOPAUSE = ERROR + COMMAND + TPENABLE
    VAR
      fd        : INTEGER
      status    : INTEGER
      buf_len   : INTEGER
      buf       : STRING[128]
      xval, yval, zval, rxval, ryval, rzval : REAL
      cnt_val, sts_val : INTEGER

    BEGIN
      -- Open server socket on port 60008
      MSG_CONNECT('S3:', TRUE, fd, status)
      IF status <> 0 THEN
        WRITE TPERROR('Socket error: ', status, CR)
        RETURN
      ENDIF

      REPEAT
        buf_len = 128
        MSG_RECV(fd, 1, buf, buf_len, status)
        IF status <> 0 THEN ABORT ENDIF

        -- Parse ASCII: "X=n Y=n Z=n RX=n RY=n RZ=n CNT=n STS=n"
        -- Use STRING_FIND / SUB_STR to extract values
        -- (simplified — use KAREL string parsing routines)
        -- Then move robot:
        -- MOVE TO target_pos AT target_speed%
      UNTIL FALSE

      MSG_DISCONNECT(fd, status)
    END SVISION

    Packet format sent by SVision:
        ASCII: "X=123.4 Y=56.7 Z=890.1 RX=0.0 RY=0.0 RZ=90.0 CNT=1 STS=0\\n"
        (one line per detection, newline-terminated, easy to parse in KAREL)

    Socket config on teach pendant:
        MENU → SETUP → Host Comm → TCP/IP → S3 = port 60008, server mode
    """

    DEFAULT_PORT = 60008

    def __init__(self, ip: str = '192.168.1.100', port: int = DEFAULT_PORT,
                 use_ascii: bool = True):
        super().__init__()
        self.ip        = ip
        self.port      = port
        self.use_ascii = use_ascii   # True=ASCII line, False=24-byte binary
        self._sock: Optional[socket.socket] = None
        self._reconnect_thread: Optional[threading.Thread] = None
        self._stop_reconnect = threading.Event()

    # ── packet builders ───────────────────────────────────────────────

    @staticmethod
    def _build_ascii(x, y, z, rx, ry, rz, count, status) -> bytes:
        return (
            f'X={x:.3f} Y={y:.3f} Z={z:.3f} '
            f'RX={rx:.3f} RY={ry:.3f} RZ={rz:.3f} '
            f'CNT={count} STS={status}\n'
        ).encode('ascii')

    @staticmethod
    def _build_binary(x, y, z, rx, ry, rz, count, status) -> bytes:
        # 6×float32 + 2×uint16 = 28 bytes, big-endian
        return struct.pack('>ffffffHH',
                           x, y, z, rx, ry, rz, count, status)

    # ── connection management ─────────────────────────────────────────

    def connect(self):
        import socket

        try:
            print("🔌 Creating socket...")

            # ✅ Create socket
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

            # ✅ Optional timeout
            self._sock.settimeout(5)

            print(f"➡ Connecting to {self.ip}:{self.port}")

            # ✅ Connect to PLC / Hercules
            self._sock.connect((self.ip, self.port))

            print("✅ SOCKET CONNECTED")

            return True

        except Exception as e:
            print("❌ Socket connection failed:", e)

            self._sock = None
            return False

    def _try_connect(self) -> bool:
        self._close_socket()
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5.0)
            sock.connect((self.ip, self.port))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.settimeout(None)
            self._sock = sock
            mode = 'ASCII' if self.use_ascii else 'Binary'
            self._set_status(True,
                f'FANUC KAREL  {self.ip}:{self.port}  [{mode}]')
            return True
        except Exception as exc:
            self._close_socket()
            self._set_status(False, f'FANUC KAREL: {exc}')
            self._start_reconnect()
            return False

    def disconnect(self):
        self._stop_reconnect.set()
        if self._reconnect_thread and self._reconnect_thread.is_alive():
            self._reconnect_thread.join(timeout=0.5)
        self._close_socket()
        self._set_status(False, 'Disconnected')

    def _close_socket(self):
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _start_reconnect(self):
        if self._reconnect_thread and self._reconnect_thread.is_alive():
            return
        self._reconnect_thread = threading.Thread(
            target=self._reconnect_loop, daemon=True)
        self._reconnect_thread.start()

    def _reconnect_loop(self):
        delay = 2.0
        while not self._stop_reconnect.is_set():
            self._stop_reconnect.wait(delay)
            if self._stop_reconnect.is_set():
                break
            self._set_status(False,
                f'FANUC KAREL: reconnecting {self.ip}:{self.port}…')
            self._close_socket()
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(5.0)
                sock.connect((self.ip, self.port))
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                sock.settimeout(None)
                self._sock = sock
                self._set_status(True,
                    f'FANUC KAREL  {self.ip}:{self.port}')
                return
            except Exception:
                delay = min(delay * 2, 30.0)

    # ── send ──────────────────────────────────────────────────────────

    def send_pose(self, x_mm: float, y_mm: float, z_mm: float = 0.0,
                  roll_deg: float = 0.0, pitch_deg: float = 0.0,
                  yaw_deg: float = 0.0,
                  count: int = 1, status: int = 0) -> bool:
        if not self._connected or self._sock is None:
            return False
        if self.use_ascii:
            pkt = self._build_ascii(x_mm, y_mm, z_mm,
                                    roll_deg, pitch_deg, yaw_deg,
                                    count, status)
        else:
            pkt = self._build_binary(x_mm, y_mm, z_mm,
                                     roll_deg, pitch_deg, yaw_deg,
                                     count, status)
        try:
            with self._lock:
                self._sock.settimeout(2.0)
                try:
                    self._sock.sendall(pkt)
                finally:
                    self._sock.settimeout(None)
            return True
        except Exception as exc:
            self._set_status(False, f'FANUC KAREL send error: {exc}')
            self._close_socket()
            self._start_reconnect()
            return False


# ══════════════════════════════════════════════════════════════════════════════
# 5.  OPC UA  (free asyncua library — works with KUKA, FANUC, Siemens, UR)
# ══════════════════════════════════════════════════════════════════════════════

class OPCUAComm(PLCCommBase):
    """
    OPC UA synchronous client — works with any controller that has an OPC UA server.

    Requirements
    ────────────
    pip install asyncua          # free, Apache 2.0

    Controller-side
    ───────────────
    KUKA   : needs KUKA.OPC-UA Server option package (paid)
    FANUC  : needs FANUC OPC-UA server option (paid)
    Siemens: built-in on S7-1500 (free since FW V2.0)
    UR     : built-in (free)

    Finding Node IDs
    ────────────────
    Use UaExpert (free GUI tool, Unified Automation) to browse the server
    address space and copy the exact Node IDs for each variable.

    Example node_ids dict:
        {
            'x_mm'     : 'ns=3;s="VisionData"."x_mm"',
            'y_mm'     : 'ns=3;s="VisionData"."y_mm"',
            'z_mm'     : 'ns=3;s="VisionData"."z_mm"',
            'roll_deg' : 'ns=3;s="VisionData"."roll_deg"',
            'pitch_deg': 'ns=3;s="VisionData"."pitch_deg"',
            'yaw_deg'  : 'ns=3;s="VisionData"."yaw_deg"',
            'count'    : 'ns=3;s="VisionData"."count"',
            'status'   : 'ns=3;s="VisionData"."status"',
        }
    """

    DEFAULT_PORT = 4840

    def __init__(self, ip: str = '192.168.1.100', port: int = DEFAULT_PORT,
                 node_ids: Optional[dict] = None):
        super().__init__()
        self.url      = f'opc.tcp://{ip}:{port}'
        self.node_ids = node_ids or {}
        self._client  = None
        self._nodes: dict = {}

    def connect(self) -> bool:
        self.disconnect()
        try:
            from asyncua.sync import Client
            self._client = Client(self.url, timeout=5)
            self._client.connect()
            # Cache node references for fast writes
            self._nodes = {k: self._client.get_node(v)
                for k, v in self.node_ids.items()}
            self._set_status(True, f'OPC UA  {self.url}')
            return True
        except ImportError:
            self._set_status(False,
                'asyncua not installed — pip install asyncua')
        except Exception as exc:
            self._set_status(False, f'OPC UA: {exc}')
        return False

    def disconnect(self):
        if self._client:
            try:
                self._client.disconnect()
            except Exception:
                pass
            self._client = None
        self._nodes = {}
        self._set_status(False, 'Disconnected')

    def send_pose(self, x_mm: float, y_mm: float, z_mm: float = 0.0,
                  roll_deg: float = 0.0, pitch_deg: float = 0.0,
                  yaw_deg: float = 0.0,
                  count: int = 1, status: int = 0) -> bool:
        if not self._connected or not self._client:
            return False
        vals = {
            'x_mm':      float(x_mm),
            'y_mm':      float(y_mm),
            'z_mm':      float(z_mm),
            'roll_deg':  float(roll_deg),
            'pitch_deg': float(pitch_deg),
            'yaw_deg':   float(yaw_deg),
            'count':     int(count),
            'status':    int(status),
        }
        try:
            from asyncua import ua
            with self._lock:
                for key, val in vals.items():
                    node = self._nodes.get(key)
                    if node is None:
                        continue
                    vtype = (ua.VariantType.Int32
                             if isinstance(val, int)
                             else ua.VariantType.Float)
                    node.set_value(
                        ua.DataValue(ua.Variant(val, vtype)))
            return True
        except Exception as exc:
            self._set_status(False, f'OPC UA write error: {exc}')
            return False


# ══════════════════════════════════════════════════════════════════════════════
# Factory
# ══════════════════════════════════════════════════════════════════════════════

_PROTO_MAP = {
    'Modbus TCP':       (ModbusTCPComm,       ModbusTCPComm.DEFAULT_PORT),
    'TCP Socket':       (TCPSocketComm,       TCPSocketComm.DEFAULT_PORT),
    'KUKA EthernetKRL': (KUKAEthernetKRLComm, KUKAEthernetKRLComm.DEFAULT_PORT),
    'FANUC KAREL':      (FANUCKARELComm,      FANUCKARELComm.DEFAULT_PORT),
    'OPC UA':           (OPCUAComm,           OPCUAComm.DEFAULT_PORT),
}

PROTOCOL_NAMES = list(_PROTO_MAP.keys())
PROTOCOL_PORTS = {k: v[1] for k, v in _PROTO_MAP.items()}


def make_comm(protocol: str, ip: str, port: int,
              **kwargs) -> PLCCommBase:
    """Return the correct backend instance for the given protocol name."""
    entry = _PROTO_MAP.get(protocol)
    if entry is None:
        log.warning('Unknown protocol %r — falling back to TCP Socket', protocol)
        entry = _PROTO_MAP['TCP Socket']
    cls, default_port = entry
    return cls(ip, port or default_port, **kwargs)
