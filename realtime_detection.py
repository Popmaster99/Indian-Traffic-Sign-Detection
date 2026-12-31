import argparse
from collections import deque
from threading import Event, Thread
from time import perf_counter as clock, sleep
import sys

import cv2

from detectors import detector, model_options
from voice_alerts import Alerts


def parse_args():
    p = argparse.ArgumentParser(description="Live traffic recognition. Run without arguments for the desktop app.")
    model_options(p, default="rfdetr")
    p.add_argument("--source", help="Video, still image, or camera number")
    p.add_argument("--camera", type=int)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--conf", type=float, default=.5)
    p.add_argument("--line-width", type=int, default=2)
    p.add_argument("--sound-cooldown", type=float, default=4)
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--full-precision", action="store_true", help="Disable CUDA half precision")
    a = p.parse_args()
    if a.imgsz is not None and (a.imgsz < 32 or a.imgsz % 32):
        p.error("--imgsz must be a positive multiple of 32")
    if not 0 <= a.conf <= 1 or a.sound_cooldown < 0 or a.line_width < 1:
        p.error("Invalid confidence, cooldown or line width")
    if a.max_frames is not None and a.max_frames < 1:
        p.error("Frame limit must be positive")
    if a.source and a.source.isdecimal():
        a.camera, a.source = int(a.source), None
    return a


def open_capture(source):
    if isinstance(source, int):
        if sys.platform == "win32":
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    return cv2.VideoCapture(str(source))


class Session:
    def __init__(self, args, source, cache=None):
        self.args, self.source = args, source
        self.cache = cache if cache is not None else {}
        self.cancel, self.changed, self.done = Event(), Event(), Event()
        self.latest = self.result = None
        self.eof = False
        self.count = 0
        self.error = ""
        self.phase = "Loading model"
        self.audio = Alerts(args.sound_cooldown)
        self.audio_requested = Event()
        self.volume = 0 if args.no_audio else .75
        self.fps = self.latency = 0.
        self.times = deque(maxlen=30)
        self.thread = Thread(target=self.run, daemon=True)
        self.notify = None

    def stop(self):
        self.cancel.set()
        self.changed.set()
        self.audio_requested.set()

    def open_audio(self):
        if not self.volume:
            self.audio_requested.wait()
        if not self.cancel.is_set():
            self.audio.open()

    def read(self, cap, camera, first):
        try:
            rate = cap.get(cv2.CAP_PROP_FPS)
            interval = 1 / rate if 1 <= rate <= 240 else 1 / 30
            start = clock()
            seq = 0
            while not self.cancel.is_set():
                if not seq and first is not None:
                    ok, frame = True, first
                    first = None
                else:
                    ok, frame = cap.read()
                if not ok:
                    if camera or not seq:
                        self.error = "No frames received. Check the camera or file."
                    break
                if not camera:
                    deadline = start + seq * interval
                    while (remaining := deadline - clock()) > 0:
                        sleep(min(.04, remaining))
                        if self.cancel.is_set():
                            return
                seq += 1
                self.latest = (seq, clock(), frame)
                self.changed.set()
                if self.notify:
                    self.notify()
        except Exception as exc:
            self.error = str(exc)
        finally:
            cap.release()
            self.eof = True
            self.changed.set()

    def process(self, predict, packet):
        seq, captured, frame = packet
        boxes = sorted(predict(frame), key=lambda b: -float(b[1]))
        now = clock()
        if self.cancel.is_set():
            return
        self.count += 1
        self.times.append(now)
        self.latency = (now - captured) * 1000
        if len(self.times) > 1:
            self.fps = (len(self.times) - 1) / (now - self.times[0])
        self.result = (seq, captured, frame, boxes)
        if self.notify:
            self.notify()
        if self.volume:
            self.audio.update(boxes, now)
        if self.args.headless:
            for label, score, _ in boxes:
                print(f"Detected: {label} ({score:.2f})", flush=True)
        if self.args.max_frames and self.count >= self.args.max_frames:
            self.stop()

    def run(self):
        cap = reader = sound = None
        try:
            camera = isinstance(self.source, int)
            if camera:
                self.phase = "Opening camera"
                cap = open_capture(self.source)
                if not cap.isOpened():
                    raise RuntimeError("Camera unavailable. Check camera permissions and other apps.")
                reader = Thread(target=self.read, args=(cap, True, None), daemon=True)
                reader.start()
            else:
                self.phase = "Opening file"
                cap = open_capture(self.source)
                if not cap.isOpened():
                    raise RuntimeError("Could not open this file.")
                ok, first = cap.read()
                if not ok:
                    raise RuntimeError("Could not read the first frame.")
                self.latest = (0, clock(), first)
                if self.notify:
                    self.notify()
            self.phase = "Loading model"
            if self.cancel.is_set():
                return
            if not self.args.no_audio or not self.args.headless:
                sound = Thread(target=self.open_audio, daemon=True)
                sound.start()
            if self.args.model in self.cache:
                predict, settings = self.cache[self.args.model]
                settings.conf = self.args.conf
                self.args = settings
            else:
                self.cache.clear()
                predict = detector(self.args)
                if self.cancel.is_set():
                    return
                self.cache[self.args.model] = predict, self.args
            if self.cancel.is_set():
                return
            if camera:
                if not self.changed.wait(5) or self.latest is None:
                    raise RuntimeError("No camera frames received.")
                first = self.latest[2]
            self.phase = "Warming up"
            if camera or not self.args.headless:
                list(predict(first))
            if self.cancel.is_set():
                return
            self.phase = "Live" if camera else "Playing"
            if self.args.headless and not camera:
                self.latest = (1, clock(), first)
                self.process(predict, self.latest)
                while not self.cancel.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    self.latest = (self.count + 1, clock(), frame)
                    self.process(predict, self.latest)
            else:
                if not camera:
                    reader = Thread(target=self.read, args=(cap, False, first), daemon=True)
                    reader.start()
                last = 0
                while not self.cancel.is_set():
                    self.changed.wait(.1)
                    self.changed.clear()
                    packet = self.latest
                    if packet and packet[0] != last:
                        last = packet[0]
                        self.process(predict, packet)
                    elif self.eof and self.latest is packet:
                        break
            if not self.count and not self.error and not self.cancel.is_set():
                self.error = "No frames received."
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            self.stop()
            if reader:
                reader.join(timeout=1)
            elif cap is not None:
                cap.release()
            if sound:
                sound.join()
                self.audio.close()
            self.phase = "Finished"
            self.done.set()
            if self.notify:
                self.notify()


def main():
    args = parse_args()
    if not args.headless:
        from live_ui import desktop
        return desktop(args, Session)
    session = Session(args, args.source or args.camera or 0)
    try:
        session.run()
    except KeyboardInterrupt:
        return 130
    if session.error:
        print(session.error, file=sys.stderr)
        return 1
    print(f"Processed {session.count} frames with {args.model} | {session.fps:.1f} FPS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
