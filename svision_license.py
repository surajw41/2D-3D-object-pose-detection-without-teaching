"""
svision_license.py
==================
SVision License Validator  —  ships with the product.

How it works
------------
1.  On first run the app shows a dialog with the machine ID.
2.  Customer sends that ID to you (developer).
3.  You run  svision_keygen.py  →  produces  svision.lic
4.  Customer drops  svision.lic  next to  svision_main.py
5.  App validates the file every startup:
      •  signature correct  (HMAC-SHA256 with embedded verify key)
      •  machine ID matches  (or "ANY" for floating / demo)
      •  not expired

License file  (svision.lic)  — plain JSON, do NOT edit manually:
{
  "customer":  "Wipro PARI",
  "machine":   "A1B2-C3D4-E5F6-G7H8",   or  "ANY"
  "type":      "trial" | "monthly" | "annual" | "perpetual",
  "issued":    "2025-06-01",
  "expires":   "2026-06-01",             or  null  for perpetual
  "features":  ["detection","robot","plc","3dview"],
  "sig":       "<hex HMAC>"
}
"""

from __future__ import annotations

import hashlib
import hmac
import json
import socket
import uuid
from datetime import date
from pathlib import Path
from typing import Optional

# ── Embedded verify key (obfuscated — NOT the full secret) ──────────────────
# Generated once by the developer.  svision_keygen.py holds the real secret.
# Change _A, _B, _C together in BOTH files if you rotate keys.
_A = b'\x4b\x9d\x2f\x71\xa3\x58\xcc\xe0\x14\x87\xf2\x3b\x9e\x05\xd6\x1a'
_B = b'\x73\xc1\x4e\x29\x8b\xf7\x60\x35\xad\x1c\x92\xea\x56\x0d\xb4\x3f'
_C = b'\x1f\x88\xa7\x44\xdc\x6b\xe3\x27\x91\x5c\xf0\x39\x76\xba\x2d\x08'

def _verify_key() -> bytes:
    return bytes(a ^ b ^ c for a, b, c in zip(_A, _B, _C))


# ── Machine fingerprint ──────────────────────────────────────────────────────

def machine_fingerprint() -> str:
    """
    Stable 16-hex-char machine ID derived from MAC + hostname.
    Survives reboots and minor OS updates.  Changes if NIC is replaced.
    """
    mac  = format(uuid.getnode(), '012x')          # 12-char hex MAC
    host = socket.gethostname().lower()
    raw  = f"{mac}|{host}".encode()
    digest = hashlib.sha256(raw).hexdigest()[:16].upper()
    return digest

def format_machine_id(fp: str | None = None) -> str:
    """Return machine ID formatted as XXXX-XXXX-XXXX-XXXX for display."""
    fp = fp or machine_fingerprint()
    return '-'.join(fp[i:i+4] for i in range(0, 16, 4))


# ── License file location ────────────────────────────────────────────────────

def _lic_path() -> Path:
    """Look for svision.lic next to this file, then in user home."""
    candidates = [
        Path(__file__).parent / 'svision.lic',
        Path.home() / '.svision' / 'svision.lic',
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]   # default write location


# ── Signature ────────────────────────────────────────────────────────────────

def _sign_payload(payload: str) -> str:
    """Return HMAC-SHA256 hex of the canonical license payload."""
    return hmac.new(_verify_key(), payload.encode(), hashlib.sha256).hexdigest()

def _canonical(data: dict) -> str:
    """Deterministic string of the fields that are signed."""
    fields = ('customer', 'machine', 'type', 'issued', 'expires', 'features')
    parts  = [f"{k}={data.get(k, '')}" for k in fields]
    return '|'.join(parts)


# ── Validation result ────────────────────────────────────────────────────────

class LicenseStatus:
    OK          = 'ok'
    TRIAL       = 'trial'
    EXPIRED     = 'expired'
    INVALID     = 'invalid'
    NOT_FOUND   = 'not_found'
    WRONG_MACHINE = 'wrong_machine'


class LicenseInfo:
    def __init__(self, status: str, customer: str = '', lic_type: str = '',
                 issued: Optional[date] = None,
                 expires: Optional[date] = None, days_left: int = 0,
                 features: list | None = None, machine: str = '',
                 message: str = ''):
        self.status    = status
        self.customer  = customer
        self.type      = lic_type
        self.issued    = issued
        self.expires   = expires
        self.days_left = days_left
        self.features  = features or []
        self.machine   = machine
        self.message   = message

    @property
    def valid(self) -> bool:
        return self.status in (LicenseStatus.OK, LicenseStatus.TRIAL)

    @property
    def ok(self) -> bool:
        return self.status == LicenseStatus.OK

    def __str__(self):
        if self.status == LicenseStatus.OK:
            exp = f'expires {self.expires}  ({self.days_left} days left)' \
                  if self.expires else 'perpetual'
            return f'Licensed to: {self.customer}  |  {self.type}  |  {exp}'
        if self.status == LicenseStatus.TRIAL:
            return f'Trial  —  {self.days_left} days remaining'
        if self.status == LicenseStatus.EXPIRED:
            return f'License EXPIRED  (expired {self.expires})'
        if self.status == LicenseStatus.WRONG_MACHINE:
            return 'License is for a different machine'
        if self.status == LicenseStatus.NOT_FOUND:
            return 'No license file found  —  place svision.lic in the app folder'
        return f'Invalid license: {self.message}'


# ── Main validator ────────────────────────────────────────────────────────────

GRACE_DAYS  = 0    # extra days after expiry before hard-block  (set to >0 for leniency)
TRIAL_DAYS  = 30   # days of use when no license file is found


def validate() -> LicenseInfo:
    """
    Load and validate svision.lic.
    Returns LicenseInfo — call .valid to decide whether to allow startup.
    """
    path = _lic_path()

    # ── No license file ────────────────────────────────────────────────
    if not path.exists():
        # Check for trial period stored in ~/.svision/trial.json
        trial_info = _check_trial()
        if trial_info is not None:
            return trial_info
        return LicenseInfo(LicenseStatus.NOT_FOUND)

    # ── Load file ──────────────────────────────────────────────────────
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except Exception as e:
        return LicenseInfo(LicenseStatus.INVALID, message=f'Cannot read license file: {e}')

    # ── Verify signature ───────────────────────────────────────────────
    stored_sig   = data.get('sig', '')
    expected_sig = _sign_payload(_canonical(data))
    if not hmac.compare_digest(stored_sig, expected_sig):
        return LicenseInfo(LicenseStatus.INVALID, message='Signature mismatch — file may be tampered')

    # ── Machine check ──────────────────────────────────────────────────
    lic_machine = data.get('machine', '')
    if lic_machine != 'ANY':
        my_id = machine_fingerprint()
        # accept with or without dashes
        if lic_machine.replace('-', '') != my_id:
            return LicenseInfo(LicenseStatus.WRONG_MACHINE,
                               machine=format_machine_id(),
                               message=f'License machine: {lic_machine}  |  This machine: {format_machine_id()}')

    # ── Expiry check ───────────────────────────────────────────────────
    expires_str = data.get('expires')
    expires_date: Optional[date] = None
    days_left    = 999_999

    if expires_str:
        try:
            expires_date = date.fromisoformat(expires_str)
            days_left    = (expires_date - date.today()).days
        except ValueError:
            return LicenseInfo(LicenseStatus.INVALID, message='Bad expiry date format')

        if days_left < -GRACE_DAYS:
            return LicenseInfo(LicenseStatus.EXPIRED,
                               customer = data.get('customer', ''),
                               lic_type = data.get('type', ''),
                               expires  = expires_date,
                               days_left= days_left)

    issued_str  = data.get('issued')
    issued_date = date.fromisoformat(issued_str) if issued_str else None

    return LicenseInfo(
        status   = LicenseStatus.OK,
        customer = data.get('customer', ''),
        lic_type = data.get('type', ''),
        issued   = issued_date,
        expires  = expires_date,
        days_left= max(0, days_left),
        features = data.get('features', []),
        machine  = data.get('machine', ''),
    )


# ── Trial period tracking ─────────────────────────────────────────────────────

def _trial_path() -> Path:
    d = Path.home() / '.svision'
    d.mkdir(exist_ok=True)
    return d / 'trial.json'

def _check_trial() -> Optional[LicenseInfo]:
    """
    First-run trial: 30 days from first launch, tracked in ~/.svision/trial.json.
    Returns LicenseInfo(TRIAL) while valid, None if never started (caller handles).
    """
    tp = _trial_path()
    today = date.today()

    if not tp.exists():
        # First run — start the trial clock
        data = {'start': today.isoformat()}
        tp.write_text(json.dumps(data), encoding='utf-8')
        return LicenseInfo(LicenseStatus.TRIAL,
                           lic_type='trial',
                           days_left=TRIAL_DAYS,
                           expires=None,
                           message=f'Trial started — {TRIAL_DAYS} days remaining')

    try:
        data  = json.loads(tp.read_text(encoding='utf-8'))
        start = date.fromisoformat(data['start'])
        used  = (today - start).days
        left  = TRIAL_DAYS - used
    except Exception:
        return None

    if left > 0:
        return LicenseInfo(LicenseStatus.TRIAL,
                           lic_type='trial',
                           days_left=left,
                           message=f'Trial — {left} days remaining')

    # Trial expired
    return LicenseInfo(LicenseStatus.EXPIRED,
                       lic_type='trial',
                       days_left=0,
                       message='Trial period has ended — please purchase a license')


# ── Quick CLI check ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    info = validate()
    print(f'Machine ID : {format_machine_id()}')
    print(f'Status     : {info.status}')
    print(f'Detail     : {info}')
