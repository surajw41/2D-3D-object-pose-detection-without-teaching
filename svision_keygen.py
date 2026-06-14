"""
svision_keygen.py
=================
SVision License Key Generator  —  DEVELOPER GUI TOOL.

⚠  DO NOT DISTRIBUTE THIS FILE WITH THE PRODUCT.
   It contains the signing secret.  Keep it only on your development machine.

Run:
    python svision_keygen.py
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
from datetime import date
from pathlib import Path

# ── PyQt5 ────────────────────────────────────────────────────────────────────
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QLineEdit, QComboBox, QSpinBox, QDateEdit, QCheckBox,
    QGroupBox, QVBoxLayout, QHBoxLayout, QGridLayout,
    QTextEdit, QFileDialog, QMessageBox, QFrame,
)
from PyQt5.QtCore import Qt, QDate
from PyQt5.QtGui import QFont

# ── Signing secret ────────────────────────────────────────────────────────────
# ⚠  MUST match _A ^ _B ^ _C in svision_license.py
_SECRET = (
    b'\x4b\x9d\x2f\x71\xa3\x58\xcc\xe0\x14\x87\xf2\x3b\x9e\x05\xd6\x1a'
    b'\x73\xc1\x4e\x29\x8b\xf7\x60\x35\xad\x1c\x92\xea\x56\x0d\xb4\x3f'
    b'\x1f\x88\xa7\x44\xdc\x6b\xe3\x27\x91\x5c\xf0\x39\x76\xba\x2d\x08'
)
_KEY = bytes(
    _SECRET[i] ^ _SECRET[i + 16] ^ _SECRET[i + 32]
    for i in range(16)
)

ALL_FEATURES = ['detection', 'robot', 'plc', '3dview', 'handeye', 'cameracal']


# ── Core signing ──────────────────────────────────────────────────────────────

def _canonical(data: dict) -> str:
    fields = ('customer', 'machine', 'type', 'issued', 'expires', 'features')
    return '|'.join(f"{k}={data.get(k, '')}" for k in fields)

def _sign(data: dict) -> str:
    return hmac.new(_KEY, _canonical(data).encode(), hashlib.sha256).hexdigest()

def generate_license(customer: str, machine: str, lic_type: str,
                     expires: str | None, features: list[str]) -> dict:
    data = {
        'customer': customer,
        'machine':  machine,
        'type':     lic_type,
        'issued':   date.today().isoformat(),
        'expires':  expires,
        'features': features,
    }
    data['sig'] = _sign(data)
    return data


# ── Dark style ────────────────────────────────────────────────────────────────
STYLE = """
QMainWindow,QWidget{background:#1a1a2e;color:#e0e0e0;font-size:12px}
QGroupBox{border:1px solid #3a3a5c;border-radius:6px;margin-top:10px;
          color:#a0a0c0;font-weight:700;font-size:11px;padding:4px}
QGroupBox::title{subcontrol-origin:margin;left:10px;padding:0 4px;color:#7b9cff}
QLineEdit,QComboBox,QSpinBox,QDateEdit{
    background:#0d0d1a;color:#e0e0ff;border:1px solid #3a3a5c;
    border-radius:4px;padding:5px 8px;font-size:12px}
QLineEdit:focus,QComboBox:focus,QSpinBox:focus,QDateEdit:focus{
    border:1px solid #7b9cff}
QTextEdit{background:#0d0d1a;color:#4ade80;border:1px solid #3a3a5c;
          border-radius:4px;font-family:Consolas,monospace;font-size:11px}
QCheckBox{color:#a0c0a0;spacing:6px}
QCheckBox::indicator{width:14px;height:14px;border:1px solid #3a3a5c;
    border-radius:3px;background:#0d0d1a}
QCheckBox::indicator:checked{background:#4ade80;border-color:#4ade80}
QPushButton{border-radius:5px;padding:7px 18px;font-weight:700;font-size:12px}
QPushButton[role="gen"]{background:#7b9cff;color:#000;border:none}
QPushButton[role="gen"]:hover{background:#a0b8ff}
QPushButton[role="save"]{background:#4ade80;color:#000;border:none}
QPushButton[role="save"]:hover{background:#6af0a0}
QPushButton[role="clear"]{background:#3a3a5c;color:#e0e0e0;border:none}
QPushButton[role="clear"]:hover{background:#5a5a7c}
QLabel[role="title"]{color:#7b9cff;font-size:18px;font-weight:800}
QLabel[role="sub"]{color:#a0a0c0;font-size:11px}
QFrame[role="sep"]{background:#3a3a5c;max-height:1px}
"""


# ── Main window ───────────────────────────────────────────────────────────────

class KeygenWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('SVision — License Key Generator')
        self.setFixedWidth(620)
        self.setMinimumHeight(680)
        self._lic_data: dict | None = None
        self._build()

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        vl = QVBoxLayout(root)
        vl.setSpacing(10)
        vl.setContentsMargins(18, 14, 18, 14)

        # ── Header ────────────────────────────────────────────────────
        hdr = QLabel('SVision 3D  —  License Generator')
        hdr.setProperty('role', 'title')
        hdr.setAlignment(Qt.AlignCenter)
        vl.addWidget(hdr)

        sub = QLabel('Developer tool  —  Do not distribute')
        sub.setProperty('role', 'sub')
        sub.setAlignment(Qt.AlignCenter)
        vl.addWidget(sub)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine)
        sep.setProperty('role', 'sep')
        vl.addWidget(sep)

        # ── This machine ID bar ───────────────────────────────────────
        from svision_license import format_machine_id
        my_mid = format_machine_id()
        mid_bar = QHBoxLayout()
        mid_bar.addWidget(QLabel('This machine ID:'))
        self._lbl_my_mid = QLineEdit(my_mid)
        self._lbl_my_mid.setReadOnly(True)
        self._lbl_my_mid.setFont(QFont('Consolas', 11, QFont.Bold))
        self._lbl_my_mid.setStyleSheet(
            'background:#0d1a0d;color:#4ade80;border:1px solid #2d6a2d;'
            'border-radius:4px;padding:4px 10px;letter-spacing:2px')
        self._lbl_my_mid.setFixedWidth(210)
        mid_bar.addWidget(self._lbl_my_mid)
        btn_copy_mid = QPushButton('📋 Copy')
        btn_copy_mid.setProperty('role', 'clear')
        btn_copy_mid.setFixedWidth(70)
        btn_copy_mid.clicked.connect(
            lambda: QApplication.clipboard().setText(my_mid))
        mid_bar.addWidget(btn_copy_mid)
        mid_bar.addStretch()
        vl.addLayout(mid_bar)

        # ── Customer info ─────────────────────────────────────────────
        cg = QGroupBox('Customer Information')
        gl = QGridLayout(cg)

        gl.addWidget(QLabel('Customer / Company:'), 0, 0)
        self.edt_customer = QLineEdit()
        self.edt_customer.setPlaceholderText('e.g. Wipro PARI Automation')
        gl.addWidget(self.edt_customer, 0, 1)

        gl.addWidget(QLabel('Machine ID:'), 1, 0)
        mid_row = QHBoxLayout()
        self.edt_machine = QLineEdit()
        self.edt_machine.setPlaceholderText('e.g. E03D-330C-EF82-4340  or leave blank for floating')
        mid_row.addWidget(self.edt_machine)
        self.chk_floating = QCheckBox('Floating (any machine)')
        self.chk_floating.toggled.connect(self._on_floating)
        mid_row.addWidget(self.chk_floating)
        gl.addLayout(mid_row, 1, 1)

        vl.addWidget(cg)

        # ── License type ──────────────────────────────────────────────
        lg = QGroupBox('License Type & Duration')
        ll = QGridLayout(lg)

        ll.addWidget(QLabel('Type:'), 0, 0)
        self.cmb_type = QComboBox()
        self.cmb_type.addItems(['Annual (1 year)', 'Monthly (30 days)',
                                'Trial (custom days)', 'Perpetual (no expiry)'])
        self.cmb_type.currentIndexChanged.connect(self._on_type_change)
        ll.addWidget(self.cmb_type, 0, 1)

        ll.addWidget(QLabel('Duration (days):'), 1, 0)
        self.spn_days = QSpinBox()
        self.spn_days.setRange(1, 9999)
        self.spn_days.setValue(365)
        self.spn_days.setEnabled(False)
        self.spn_days.valueChanged.connect(self._update_expiry_from_days)
        ll.addWidget(self.spn_days, 1, 1)

        ll.addWidget(QLabel('Issue date:'), 2, 0)
        self.dte_issue = QDateEdit(QDate.currentDate())
        self.dte_issue.setCalendarPopup(True)
        self.dte_issue.dateChanged.connect(self._update_expiry_from_days)
        ll.addWidget(self.dte_issue, 2, 1)

        ll.addWidget(QLabel('Expiry date:'), 3, 0)
        self.dte_expiry = QDateEdit(QDate.currentDate().addDays(365))
        self.dte_expiry.setCalendarPopup(True)
        self.lbl_expiry_note = QLabel('(auto-calculated)')
        self.lbl_expiry_note.setProperty('role', 'sub')
        expiry_row = QHBoxLayout()
        expiry_row.addWidget(self.dte_expiry)
        expiry_row.addWidget(self.lbl_expiry_note)
        ll.addLayout(expiry_row, 3, 1)

        vl.addWidget(lg)

        # ── Features ──────────────────────────────────────────────────
        fg = QGroupBox('Enabled Features')
        fl = QHBoxLayout(fg)
        self._feat_chk: dict[str, QCheckBox] = {}
        labels = {
            'detection': 'Detection',
            'robot':     'Robot',
            'plc':       'PLC',
            '3dview':    '3D View',
            'handeye':   'Hand-Eye Cal',
            'cameracal': 'Camera Cal',
        }
        for key, label in labels.items():
            chk = QCheckBox(label)
            chk.setChecked(True)
            fl.addWidget(chk)
            self._feat_chk[key] = chk
        vl.addWidget(fg)

        # ── Buttons ───────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        self.btn_gen   = QPushButton('⚡  Generate License')
        self.btn_save  = QPushButton('💾  Save svision.lic')
        self.btn_clear = QPushButton('🗑  Clear')
        self.btn_gen.setProperty('role', 'gen')
        self.btn_save.setProperty('role', 'save')
        self.btn_clear.setProperty('role', 'clear')
        self.btn_save.setEnabled(False)
        for b in [self.btn_gen, self.btn_save, self.btn_clear]:
            btn_row.addWidget(b)
        vl.addLayout(btn_row)

        # ── Preview ───────────────────────────────────────────────────
        pg = QGroupBox('Generated License Preview')
        pl = QVBoxLayout(pg)
        self.txt_preview = QTextEdit()
        self.txt_preview.setReadOnly(True)
        self.txt_preview.setFixedHeight(160)
        self.txt_preview.setPlaceholderText(
            'Fill in the fields above and click "Generate License"…')
        pl.addWidget(self.txt_preview)
        vl.addWidget(pg)

        # ── License summary card ──────────────────────────────────────
        self.lbl_summary = QLabel('')
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setAlignment(Qt.AlignCenter)
        self.lbl_summary.setStyleSheet(
            'background:#0d1a0d;border:1px solid #2d6a2d;border-radius:6px;'
            'color:#4ade80;font-size:12px;font-weight:700;padding:10px;'
            'font-family:Consolas,monospace')
        self.lbl_summary.setVisible(False)
        vl.addWidget(self.lbl_summary)

        # ── Signals ───────────────────────────────────────────────────
        self.btn_gen.clicked.connect(self._generate)
        self.btn_save.clicked.connect(self._save)
        self.btn_clear.clicked.connect(self._clear)

        self._on_type_change(0)   # set initial state

    # ── Slots ─────────────────────────────────────────────────────────

    def _on_floating(self, checked: bool):
        self.edt_machine.setEnabled(not checked)
        if checked:
            self.edt_machine.setText('')
            self.edt_machine.setPlaceholderText('ANY — valid on all machines')

    def _on_type_change(self, idx: int):
        type_map = {0: 365, 1: 30, 2: 14, 3: None}
        days = type_map.get(idx)
        is_perpetual = (idx == 3)
        is_trial     = (idx == 2)
        self.spn_days.setEnabled(is_trial)
        self.dte_expiry.setEnabled(not is_perpetual)
        if days is not None:
            self.spn_days.setValue(days)
            self._update_expiry_from_days()
        else:
            self.lbl_expiry_note.setText('(no expiry)')

    def _update_expiry_from_days(self):
        if not self.dte_expiry.isEnabled():
            return
        issue = self.dte_issue.date()
        days  = self.spn_days.value()
        self.dte_expiry.setDate(issue.addDays(days))
        self.lbl_expiry_note.setText(f'({days} days from issue)')

    def _get_type_str(self) -> str:
        return ['annual', 'monthly', 'trial', 'perpetual'][self.cmb_type.currentIndex()]

    def _generate(self):
        customer = self.edt_customer.text().strip()
        if not customer:
            QMessageBox.warning(self, 'Missing Field', 'Enter a customer / company name.')
            return

        if self.chk_floating.isChecked():
            machine = 'ANY'
        else:
            mid = self.edt_machine.text().strip().replace('-', '').upper()
            if not mid:
                QMessageBox.warning(self, 'Missing Field',
                                    'Enter the customer Machine ID\nor check "Floating".')
                return
            if len(mid) != 16 or not mid.isalnum():
                QMessageBox.warning(self, 'Invalid Machine ID',
                                    'Machine ID must be 16 hex characters.\n'
                                    'Example: E03D330CEF824340')
                return
            machine = '-'.join(mid[i:i+4] for i in range(0, 16, 4))

        lic_type = self._get_type_str()
        is_perpetual = (lic_type == 'perpetual')
        expires = None if is_perpetual else self.dte_expiry.date().toString('yyyy-MM-dd')
        features = [k for k, chk in self._feat_chk.items() if chk.isChecked()]

        self._lic_data = generate_license(customer, machine, lic_type, expires, features)

        # Show preview
        preview = json.dumps(self._lic_data, indent=2)
        self.txt_preview.setPlainText(preview)

        # Show summary card
        exp_str = f'Expires: {expires}' if expires else 'Perpetual (no expiry)'
        mach_str = f'Machine: {machine}'
        self.lbl_summary.setText(
            f'✅  License Generated\n'
            f'Customer : {customer}\n'
            f'{mach_str}\n'
            f'Type     : {lic_type.upper()}\n'
            f'{exp_str}'
        )
        self.lbl_summary.setVisible(True)
        self.btn_save.setEnabled(True)

    def _save(self):
        if self._lic_data is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, 'Save License File', 'svision.lic', 'License File (*.lic)')
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(self._lic_data, indent=2),
                                  encoding='utf-8')
            QMessageBox.information(
                self, 'Saved',
                f'License saved:\n{path}\n\nSend this file to the customer.\n'
                'They place it in the same folder as SVision.exe')
        except Exception as e:
            QMessageBox.critical(self, 'Save Error', str(e))

    def _clear(self):
        self.edt_customer.clear()
        self.edt_machine.clear()
        self.chk_floating.setChecked(False)
        self.txt_preview.clear()
        self.lbl_summary.setVisible(False)
        self.btn_save.setEnabled(False)
        self._lic_data = None
        self.cmb_type.setCurrentIndex(0)
        self.dte_issue.setDate(QDate.currentDate())


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    win = KeygenWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
