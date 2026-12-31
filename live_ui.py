from collections import Counter
from copy import copy
from pathlib import Path
from time import perf_counter as clock
from threading import Lock
import sys

from PySide6.QtCore import Qt, QRectF, QPointF, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QFont, QPolygonF, QIcon, QPixmap
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QComboBox, QPushButton,
                               QHBoxLayout, QVBoxLayout, QSlider, QFileDialog, QFrame)

TITLE = "Indian Traffic Signal Detection using RF-DETR Nano and YOLO26 Nano"
WHITE = "#ffffff"
CENTER = Qt.AlignmentFlag.AlignCenter
STYLE = """
QWidget { background: #000000; color: white; font: 14px 'Segoe UI'; }
QFrame#panel { border: 1px solid #363636; border-radius: 10px; }
QLabel { background: transparent; }
QLabel#brand { font-size: 19px; font-weight: 700; }
QLabel#title { font-size: 16px; font-weight: 600; }
QLabel#muted { color: #bcbcbc; font-size: 13px; }
QLabel#caption { color: #bcbcbc; font-size: 11px; font-weight: 700; letter-spacing: 1.5px; }
QLabel#value { font-weight: 600; }
QLabel#stat { font-size: 20px; font-weight: 600; }
QFrame#rule { background: #353535; }
QPushButton, QComboBox { border-radius: 6px; padding: 9px 14px;
 border: 1px solid #525252; font-weight: 600; }
QComboBox::drop-down { border: none; width: 28px; }
QPushButton:hover, QComboBox:hover { background: #191919; border-color: white; }
QPushButton:pressed { background: #303030; }
QPushButton#primary, QPushButton#stop { color: black; background: white; border-color: white; }
QPushButton#primary:hover, QPushButton#stop:hover { background: #dedede; }
QPushButton:disabled, QComboBox:disabled { color: #999999; }
QComboBox QAbstractItemView { background: black; selection-color: black; selection-background-color: white; }
QSlider { background: transparent; min-height: 21px; }
QSlider::groove:horizontal { height: 4px; background: #393939; border-radius: 2px; }
QSlider::sub-page:horizontal { background: white; border-radius: 2px; }
QSlider::handle:horizontal { background: white; width: 14px; margin: -5px 0; border-radius: 7px; }
"""


def label(text, name=""):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setObjectName(name)
    return w


def button(text, action, name=""):
    w = QPushButton(text)
    w.setObjectName(name)
    w.setCursor(Qt.CursorShape.PointingHandCursor)
    w.clicked.connect(action)
    return w


def row(parent, *items):
    line = QHBoxLayout()
    line.setSpacing(10)
    for item in items:
        if item is None:
            line.addStretch()
        else:
            line.addWidget(item)
    parent.addLayout(line)


def divider(layout):
    rule = QFrame()
    rule.setObjectName("rule")
    rule.setFixedHeight(1)
    layout.addWidget(rule)


def polygon(p, color, *coords):
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawPolygon(QPolygonF([QPointF(*xy) for xy in coords]))


def logo():
    icon = QPixmap(36, 36)
    icon.fill(Qt.GlobalColor.transparent)
    p = QPainter(icon)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(WHITE))
    p.drawRoundedRect(0, 0, 36, 36, 10, 10)
    polygon(p, "#000000", (6, 28), (15, 8), (17, 8), (14, 28))
    polygon(p, "#000000", (22, 28), (19, 8), (21, 8), (30, 28))
    p.end()
    return icon


def stabilize(previous, boxes):
    old = {}
    for name, _, box in previous:
        old[name] = None if name in old else box
    counts = Counter(name for name, _, _ in boxes)
    display = []
    for name, score, box in boxes:
        prior = old.get(name)
        if prior is not None and counts[name] == 1:
            x, y, right, bottom = map(float, box)
            tolerance = min(6, .08 * min(right - x, bottom - y))
            edges = list(zip(map(float, prior), (x, y, right, bottom)))
            if all(abs(a - b) <= tolerance for a, b in edges):
                box = tuple(.55 * a + .45 * b for a, b in edges)
        display.append((name, score, box))
    return display


class Preview(QWidget):
    def __init__(self, width):
        super().__init__()
        self.frame = None
        self.boxes = []
        self.note = "Choose a camera or open a video"
        self.width_px = width
        self.setMinimumSize(400, 300)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#000000"))
        from PySide6.QtGui import QPainterPath
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), 10, 10)
        p.setClipPath(clip)
        if self.frame is None:
            p.setPen(QPen(QColor("#363636"), 1))
            p.drawRoundedRect(QRectF(.5, .5, w-1, h-1), 10, 10)
            p.setPen(QPen(QColor(WHITE), 2))
            p.drawRoundedRect(QRectF(w/2-20, h/2-40, 40, 28), 6, 6)
            p.drawEllipse(QPointF(w/2, h/2-26), 7, 7)
            p.setPen(QColor(WHITE))
            p.setFont(QFont("Segoe UI", 12, QFont.Weight.Normal))
            p.drawText(QRectF(24, h/2, w-48, 68), CENTER | Qt.TextFlag.TextWordWrap, self.note)
        else:
            fh, fw = self.frame.shape[:2]
            s = min(w/fw, h/fh)
            x, y = (w-fw*s)/2, (h-fh*s)/2
            image = QImage(self.frame.data, fw, fh, self.frame.strides[0], QImage.Format.Format_BGR888)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, s < 1)
            p.drawImage(QRectF(x, y, fw*s, fh*s), image)
            p.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
            for name, score, box in self.boxes:
                a,b,c,d = map(float, box)
                left, top = x+a*s, y+b*s
                color = QColor(WHITE)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor("black"), self.width_px + 2))
                p.drawRoundedRect(QRectF(left,top,(c-a)*s,(d-b)*s),4,4)
                p.setPen(QPen(color, self.width_px))
                p.drawRoundedRect(QRectF(left,top,(c-a)*s,(d-b)*s),4,4)
                text = f"{name.capitalize()}  {score:.0%}"
                tw = p.fontMetrics().horizontalAdvance(text)+16
                rect = QRectF(max(0,min(left,w-tw)), max(0,top-26), tw, 24)
                p.setPen(QPen(QColor("black"), 1))
                p.setBrush(color)
                p.drawRoundedRect(rect,5,5)
                p.setPen(QColor("#000000"))
                p.drawText(rect, CENTER, text)
        p.end()


class Window(QWidget):
    refresh = Signal()

    def __init__(self, args, session_type):
        super().__init__()
        self.args = args
        self.session_type = session_type
        self.cache = {}
        self.session = None
        self.last_view = None
        self.last_stats = 0
        self.pending = Lock()
        self.refresh.connect(self.on_refresh, Qt.ConnectionType.QueuedConnection)
        self.quitting = False
        self.setWindowTitle(TITLE)
        self.resize(1150, 730)
        self.setMinimumSize(900, 620)
        main = QVBoxLayout(self)
        main.setContentsMargins(24,20,24,20)
        main.setSpacing(18)
        mark = label("")
        mark.setPixmap(logo())
        self.setWindowIcon(QIcon(mark.pixmap()))
        self.status = label("Standby", "value")
        self.file = button("Open file", self.choose)
        self.camera = button("Start camera", self.toggle, "primary")
        heading = label(TITLE, "brand")
        heading.setWordWrap(True)
        row(main, mark, heading, self.status, self.file, self.camera)
        main.itemAt(0).layout().setStretch(1, 1)
        body = QHBoxLayout()
        body.setSpacing(18)
        main.addLayout(body, 1)
        left = QVBoxLayout()
        left.setSpacing(16)
        body.addLayout(left,1)
        self.view = Preview(args.line_width)
        left.addWidget(self.view,1)
        self.source = label("No input", "muted")
        self.source.setMinimumWidth(0)
        self.speed = label("—", "stat")
        self.delay = label("—", "stat")
        row(left,self.source,None,self.speed,label("FPS","muted"),self.delay,label("ms","muted"))
        self.delay.setToolTip("Time from receiving the frame to completing detection")
        for stat in (self.speed, self.delay):
            stat.setFixedWidth(stat.fontMetrics().horizontalAdvance("0000"))
            stat.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.speed.setToolTip("Frames analyzed per second")
        side = QFrame()
        side.setObjectName("panel")
        side.setFixedWidth(278)
        body.addWidget(side)
        panel = QVBoxLayout(side)
        panel.setContentsMargins(20,20,20,20)
        panel.setSpacing(12)
        panel.addWidget(label("DETECTOR","caption"))
        self.model = QComboBox()
        for key, name in (("rfdetr","RF-DETR Nano"),("yolo26","YOLO26 Nano")):
            self.model.addItem(name if not args.weights else key.upper()+" • Custom", key)
        self.model.setCurrentIndex(self.model.findData(args.model))
        self.model.setEnabled(not args.weights)
        panel.addWidget(self.model)
        self.index = QComboBox()
        for i in sorted({0,1,2,args.camera or 0}):
            self.index.addItem(f"Camera {i}", i)
        self.index.setCurrentIndex(self.index.findData(args.camera or 0))
        panel.addWidget(self.index)
        self.conf = self.slider(panel, "Confidence", round(args.conf*100), self.threshold)
        divider(panel)
        self.mute = button("Unmute" if args.no_audio else "Mute", self.toggle_audio)
        row(panel,label("Voice alerts","title"),None,self.mute)
        self.volume = self.slider(panel,"Volume",0 if args.no_audio else 75,self.change_volume)
        self.previous_volume = 75
        self.audio_text = label("Off" if args.no_audio else "On","muted")
        panel.addWidget(self.audio_text)
        divider(panel)
        self.total = label("0","value")
        row(panel,label("In view","title"),None,self.total)
        self.entries = []
        for i in range(4):
            name = label("No detections" if not i else "", "muted")
            score = label("","value")
            row(panel,name,None,score)
            self.entries.append((name,score))
        panel.addStretch()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        if args.source or args.camera is not None:
            QTimer.singleShot(0, lambda: self.start(args.source or args.camera))

    def slider(self, panel, name, value, callback):
        readout = label(f"{value}%","value")
        row(panel,label(name),None,readout)
        bar = QSlider(Qt.Orientation.Horizontal)
        bar.setRange(0,100)
        bar.setValue(value)
        bar.valueChanged.connect(lambda v: readout.setText(f"{v}%"))
        bar.valueChanged.connect(callback)
        panel.addWidget(bar)
        return bar

    def threshold(self, value):
        if self.session:
            self.session.args.conf = value / 100

    def change_volume(self, value):
        if value:
            self.previous_volume = value
        self.mute.setText("Mute" if value else "Unmute")
        self.audio_text.setText("On" if value else "Off")
        if self.session:
            self.session.volume = self.session.audio.volume = value / 100
            if value:
                self.session.audio_requested.set()
            else:
                self.session.audio.reset()

    def toggle_audio(self):
        self.volume.setValue(0 if self.volume.value() else self.previous_volume)

    def choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open video or image", "",
            "Media (*.mp4 *.avi *.mov *.mkv *.webm *.jpg *.jpeg *.png);;All files (*)")
        if path:
            self.start(path)

    def toggle(self):
        if self.session:
            self.session.stop()
            self.camera.setEnabled(False)
            self.status.setText("Stopping")
        else:
            self.start(self.index.currentData())

    def controls(self, running):
        self.camera.setEnabled(True)
        self.camera.setText("Stop" if running else "Start camera")
        self.camera.setObjectName("stop" if running else "primary")
        self.camera.style().polish(self.camera)
        self.file.setEnabled(not running)
        self.model.setEnabled(not running and not self.args.weights)
        self.index.setEnabled(not running)

    def start(self, source):
        if self.session:
            return
        a = copy(self.args)
        a.model = self.model.currentData()
        a.conf = self.conf.value()/100
        a.no_audio = not self.volume.value()
        self.session = self.session_type(a, source, self.cache)
        self.session.notify = self.request_refresh
        self.smoothed = None
        self.change_volume(self.volume.value())
        self.controls(True)
        self.source.setText(f"Camera {source}" if isinstance(source,int) else Path(source).name[:34])
        self.source.setToolTip(str(source))
        self.last_view = None
        self.last_stats = 0
        self.view.frame = None
        self.view.boxes = []
        self.view.note = "Loading model"
        self.view.update()
        self.speed.setText("—")
        self.delay.setText("—")
        self.list_boxes([])
        self.session.thread.start()
        self.timer.start(100)

    def request_refresh(self):
        if self.pending.acquire(blocking=False):
            self.refresh.emit()

    def on_refresh(self):
        self.pending.release()
        self.tick()

    def list_boxes(self, boxes):
        self.total.setText(str(len(boxes)))
        for i,(name, score) in enumerate(self.entries):
            if i < len(boxes):
                text = boxes[i][0].capitalize()
                name.setText(name.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, 175))
                name.setToolTip(text)
                score.setText(f"{boxes[i][1]:.0%}")
            else:
                name.setText("No detections" if not i else "")
                name.setToolTip("")
                score.clear()

    def tick(self):
        s = self.session
        if s is None:
            return
        now = clock()
        finished = s.done.is_set()
        result, packet = s.result, s.latest
        if self.status.text() != s.phase and self.camera.isEnabled():
            self.status.setText(s.phase)
        if packet:
            fresh = result and (result[0] == packet[0] or packet[1]-result[1] < .15)
            key = (packet[0], result[0] if fresh and result[3] else 0)
            if key != self.last_view:
                if not key[1]:
                    self.view.boxes = []
                elif not self.last_view or key[1] != self.last_view[1]:
                    self.view.boxes = stabilize(self.view.boxes, result[3])
                self.view.frame = packet[2]
                self.last_view = key
                self.view.update()
        elif self.view.note != s.phase:
            self.view.note = s.phase
            self.view.update()
        if now - self.last_stats > .20 or finished:
            self.last_stats = now
            self.list_boxes(self.view.boxes)
            if s.count:
                pair = (s.fps, s.latency)
                if self.smoothed and self.smoothed[0] and not finished:
                    pair = tuple(.7 * old + .3 * new for old, new in zip(self.smoothed, pair))
                self.smoothed = pair
                self.speed.setText(f"{pair[0]:.0f}" if pair[0] else "—")
                self.delay.setText(f"{pair[1]:.0f}")
            if s.volume:
                active = s.audio.active
                self.audio_text.setText((active[0].capitalize()[:28] if active else s.audio.status))
        if finished:
            self.timer.stop()
            self.session = None
            self.controls(False)
            if s.error or isinstance(s.source, int):
                self.view.frame = None
                self.view.boxes = []
                self.list_boxes([])
                self.view.note = s.error[:160] or "Camera stopped"
                self.view.update()
            self.status.setText("Check input" if s.error else "Stopped" if isinstance(s.source,int) else "Finished")
            self.audio_text.setText("On" if self.volume.value() else "Off")
            if self.quitting or self.args.max_frames:
                self.close()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
        elif event.key() == Qt.Key.Key_M:
            self.toggle_audio()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.session:
            self.quitting = True
            self.toggle()
            event.ignore()
        else:
            event.accept()


def desktop(args, session_type):
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Window(args, session_type)
    window.show()
    return app.exec()
