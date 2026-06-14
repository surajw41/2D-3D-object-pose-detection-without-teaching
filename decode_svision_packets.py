"""
SVision TCP Packet Decoder
==========================
Listens on port 2000 (acts as the TCP Server / PLC simulator).
SVision connects to this as a TCP client.

Run:  python decode_svision_packets.py

Then in SVision:
  - Set camera Trigger Mode = Software
  - Protocol = TCP Socket, IP = 127.0.0.1, Port = 2000
  - Click Connect PLC

To send a trigger TO SVision:  press ENTER in this console.
Results (X, Y, Yaw/R in mm/deg) will print automatically.
"""

import socket
import struct
import threading
import time

HOST = '0.0.0.0'   # listen on all interfaces
PORT = 2000

# ── SVision 30-byte result packet ────────────────────────────────────────────
MAGIC  = b'SV'
PKT_LEN = 30

# Trigger packet SVision expects:  TR + source(0=PLC) + cam_id(0)
TRIGGER_PKT = bytes([0x54, 0x52, 0x00, 0x00])   # b'TR\x00\x00'

# ── Heartbeat packet SVision sends: HB + uint16 counter (4 bytes) ─────────
HB_MAGIC = b'HB'


def decode_packet(data: bytes) -> dict | None:
    """Parse a 30-byte SVision result packet into a dict."""
    if len(data) < PKT_LEN:
        return None
    if data[0:2] != MAGIC:
        return None
    try:
        x, y, z, roll, pitch, yaw = struct.unpack('>ffffff', data[2:26])
        count, status = struct.unpack('>HH', data[26:30])
        return {
            'X_mm':      round(x, 3),
            'Y_mm':      round(y, 3),
            'Z_mm':      round(z, 3),
            'Roll_deg':  round(roll, 3),
            'Pitch_deg': round(pitch, 3),
            'Yaw_deg':   round(yaw, 3),   # this is R (rotation)
            'Count':     count,
            'Status':    'OK' if status == 0 else 'No object',
        }
    except struct.error:
        return None


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Receive exactly n bytes from socket."""
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionResetError('SVision disconnected')
        buf += chunk
    return buf


def handle_client(conn: socket.socket, addr):
    print(f'\n[+] SVision connected from {addr[0]}:{addr[1]}')
    print('    Press ENTER here to send a trigger to SVision camera\n')

    buf = b''
    conn.settimeout(1.0)

    while True:
        try:
            chunk = conn.recv(256)
            if not chunk:
                break
            buf += chunk

            # Process all complete packets in the buffer
            while len(buf) >= 2:
                # Find 'SV' or 'HB' header
                if buf[0:2] == MAGIC and len(buf) >= PKT_LEN:
                    pkt  = buf[:PKT_LEN]
                    buf  = buf[PKT_LEN:]
                    info = decode_packet(pkt)
                    if info:
                        print(f"  X={info['X_mm']:9.3f} mm  "
                              f"Y={info['Y_mm']:9.3f} mm  "
                              f"R(Yaw)={info['Yaw_deg']:8.3f}°  "
                              f"Count={info['Count']}  "
                              f"Status={info['Status']}")
                elif buf[0:2] == HB_MAGIC and len(buf) >= 4:
                    counter = struct.unpack('>H', buf[2:4])[0]
                    buf = buf[4:]
                    print(f'  [HB] heartbeat #{counter}')
                else:
                    # Unknown or incomplete — skip one byte
                    buf = buf[1:]

        except socket.timeout:
            continue
        except ConnectionResetError:
            break
        except Exception as exc:
            print(f'[!] Recv error: {exc}')
            break

    print(f'[-] SVision disconnected from {addr[0]}')
    conn.close()


def trigger_sender(conn_ref: list):
    """Console thread — press ENTER to send trigger."""
    while True:
        input()   # wait for ENTER
        conn = conn_ref[0]
        if conn is None:
            print('[!] No SVision connection yet.')
            continue
        try:
            conn.sendall(TRIGGER_PKT)
            print(f'  [>>] Trigger sent: {TRIGGER_PKT.hex(" ").upper()}')
        except Exception as exc:
            print(f'[!] Send error: {exc}')


def main():
    print('=' * 60)
    print('  SVision TCP Decoder — listening on port', PORT)
    print('  SVision must connect as TCP Client to this machine')
    print('  Press ENTER to send a software trigger')
    print('=' * 60)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(1)

    conn_ref = [None]
    t = threading.Thread(target=trigger_sender, args=(conn_ref,), daemon=True)
    t.start()

    print(f'Waiting for SVision to connect on port {PORT}…')
    while True:
        try:
            conn, addr = srv.accept()
            conn_ref[0] = conn
            handle_client(conn, addr)
            conn_ref[0] = None
        except KeyboardInterrupt:
            print('\nExiting.')
            break
        except Exception as exc:
            print(f'[!] Server error: {exc}')
            time.sleep(1)

    srv.close()


if __name__ == '__main__':
    main()
