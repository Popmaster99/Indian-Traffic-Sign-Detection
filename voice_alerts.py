from pathlib import Path
from threading import Lock
from functools import lru_cache
import math

import numpy as np

AMY = Path(__file__).resolve().parent / "sounds" / "amy"
LIGHTS = {"green", "yellow", "red"}
PRIORITY = {"stop": 4, "red": 4, "no entry": 3, "give way": 3, "yellow": 2}


def decode(path, rate):
    import soundfile as sf
    from scipy.signal import resample_poly
    raw, source_rate = sf.read(str(path), dtype="float32", always_2d=True)
    voice = raw.mean(axis=1)
    peak = np.max(np.abs(voice), initial=0)
    if not peak:
        raise ValueError("Empty audio")
    audible = np.flatnonzero(np.abs(voice) > peak * .012)
    voice = voice[max(0, audible[0] - source_rate // 50):audible[-1] + source_rate // 12]
    common = math.gcd(rate, source_rate)
    voice = resample_poly(voice, rate // common, source_rate // common)
    voice *= min(.10 / max(float(np.sqrt(np.mean(voice ** 2))), 1e-6),
                 .85 / np.max(np.abs(voice)))
    n = min(len(voice) // 2, rate // 80)
    if n:
        fade = np.linspace(0, 1, n)
        voice[:n] *= fade
        voice[-n:] *= fade[::-1]
    return voice


@lru_cache(maxsize=1)
def load_clips(rate):
    clips = {}
    for path in AMY.glob("*.wav"):
        try:
            clips[path.stem] = decode(path, rate)
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"Audio skipped: {path.name}: {exc}")
    return clips


class Alerts:
    def __init__(self, cooldown=4, volume=.75):
        self.cooldown = cooldown
        self.volume = volume
        self.clips = {}
        self.stream = None
        self.lock = Lock()
        self.status = "Loading audio"
        self.reset()

    def reset(self):
        with self.lock:
            self.active = None
            self.seen = {}
            self.played = {}

    def open(self):
        try:
            import sounddevice as sd
            device = next((a["default_output_device"] for a in sd.query_hostapis()
                           if a["name"] == "Windows WASAPI" and a["default_output_device"] >= 0), None)
            info = sd.query_devices(device, "output")
            rate = int(info["default_samplerate"])
            self.clips = load_clips(rate)
            if not self.clips:
                raise RuntimeError("No playable speech clips")
            self.stream = sd.OutputStream(device=device, samplerate=rate, channels=min(2, info["max_output_channels"]),
                                          dtype="float32", latency="low", callback=self.render)
            self.stream.start()
            self.status = "Ready"
        except Exception as exc:
            self.status = "Audio unavailable"
            print(f"Audio unavailable: {exc}", flush=True)

    def close(self):
        if self.stream is not None:
            self.stream.close()
        self.reset()

    def render(self, output, frames, timing, status):
        output.fill(0)
        with self.lock:
            if not self.active:
                return
            label, start = self.active
            clip = self.clips[label]
            piece = clip[start:start + frames]
            output[:len(piece)] = piece[:, None] * self.volume
            self.active = (label, start + frames) if start + frames < len(clip) else None

    def update(self, detections, now):
        if self.status != "Ready":
            return
        scores = {}
        for label, score, _ in detections:
            if label in self.clips:
                scores[label] = max(scores.get(label, 0), score)
        colors = LIGHTS.intersection(scores)
        if colors:
            for label in colors - {max(colors, key=scores.get)}:
                del scores[label]
        with self.lock:
            candidates = []
            for label, score in scores.items():
                last, hits, spoken = self.seen.get(label, (-100., 0, False))
                if now - last > .75:
                    hits, spoken = 0, False
                self.seen[label] = (now, hits + 1, spoken)
                if not spoken and (hits or score >= .90) and now - self.played.get(label, -100.) >= self.cooldown:
                    candidates.append((PRIORITY.get(label, 1), score, label))
            if not candidates:
                return
            rank, _, label = max(candidates)
            if self.active:
                current = self.active[0]
                if current == label or (rank <= PRIORITY.get(current, 1)
                                        and not (current in LIGHTS and label in LIGHTS)):
                    return
            self.active = (label, 0)
            self.played[label] = now
            self.seen[label] = (now, self.seen[label][1], True)
