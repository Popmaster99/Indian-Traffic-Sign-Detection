from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

from realtime_detection import Session
from live_ui import stabilize
from voice_alerts import Alerts, decode, AMY, load_clips


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.audio = Alerts()
        self.audio.status = "Ready"
        self.audio.clips = {k: np.ones(40, np.float32) for k in ("stop", "green", "red", "hospital")}

    def test_stability_and_repeat(self):
        a = self.audio
        boxes = [("stop", .7, None)]
        a.update(boxes, 1)
        self.assertIsNone(a.active)
        a.update(boxes, 1.1)
        out = np.empty((50,2), np.float32)
        a.render(out, 50, None, None)
        self.assertTrue(np.all(out[:40] == .75))
        self.assertTrue(np.all(out[40:] == 0))
        for t in range(12, 80):
            a.update(boxes, t/10)
        self.assertIsNone(a.active)
        a.update(boxes, 10)
        a.update(boxes, 10.2)
        self.assertEqual(a.active[0], "stop")

    def test_priority_and_clear(self):
        a = self.audio
        a.update([("hospital", .99, None)], 1)
        a.update([("stop", .97, None)], 1.1)
        self.assertEqual(a.active[0], "stop")
        a.reset()
        self.assertIsNone(a.active)
        a.update([("red", .99, None), ("green", .93, None)], 2)
        self.assertEqual(a.active[0], "red")

    def test_clip(self):
        data = decode(AMY / "stop.wav", 48000)
        self.assertGreater(len(data), 1000)
        self.assertLessEqual(np.abs(data).max(), .96)

    def test_amy_pack(self):
        import yaml
        names = set(yaml.safe_load((AMY.parents[1] / "data.yaml").read_text())["names"])
        self.assertEqual({p.stem for p in AMY.glob("*.wav")}, names)
        clips = load_clips(44100)
        self.assertIs(clips, load_clips(44100))
        self.assertEqual(set(clips), names)
        for data in clips.values():
            self.assertGreater(len(data), 4410)
            self.assertTrue(np.isfinite(data).all())
            self.assertLessEqual(np.abs(data).max(), .851)


class PreviewTests(unittest.TestCase):
    def test_damp_only_small_unambiguous_motion(self):
        old = [("stop", .9, (0, 0, 100, 100))]
        new = [("stop", .8, (2, 0, 102, 100))]
        smoothed = stabilize(old, new)
        self.assertAlmostEqual(smoothed[0][2][0], .9)
        self.assertEqual(new[0][2][0], 2)
        moved = [("stop", .8, (20, 0, 120, 100))]
        for boxes in (moved, new + moved, [], [("red", .9, new[0][2])]):
            self.assertEqual(stabilize(old, boxes), boxes)


class PipelineTests(unittest.TestCase):
    @patch("realtime_detection.open_capture")
    @patch("realtime_detection.detector")
    def test_invalid_input_skips_model_loading(self, load, open_capture):
        args = SimpleNamespace(no_audio=True, headless=False, sound_cooldown=4)
        open_capture.return_value.isOpened.return_value = False
        session = Session(args, "invalid")
        session.run()
        self.assertIn("open", session.error)
        load.assert_not_called()
        open_capture.return_value.release.assert_called_once()

    @patch("realtime_detection.open_capture")
    @patch("realtime_detection.detector")
    def test_latest_frame(self, load, open_capture):
        args = SimpleNamespace(no_audio=True, headless=True, sound_cooldown=4,
                               model="yolo26", max_frames=1)
        s = Session(args, 0)
        cap = open_capture.return_value
        cap.get.return_value = 30
        cap.read.side_effect = [(True,i) for i in range(100)] + [(False,None)]
        s.read(cap, True, None)
        self.assertEqual(s.latest[2], 99)
        cap.release.assert_called_once()

    @patch("realtime_detection.open_capture")
    @patch("realtime_detection.detector")
    def test_offline_uses_input_shape(self, load, open_capture):
        args = SimpleNamespace(no_audio=True, headless=True, sound_cooldown=4,
                               model="yolo26", max_frames=2)
        s = Session(args, "file")
        load.return_value = Mock(return_value=[])
        open_capture.return_value.read.side_effect = [(True, 11), (True, 12)]
        s.run()
        self.assertEqual(s.error, "")
        self.assertEqual(s.count, 2)
        self.assertEqual([c.args[0] for c in load.return_value.call_args_list], [11, 12])

    @patch("realtime_detection.open_capture")
    @patch("realtime_detection.detector")
    def test_muted_desktop_does_not_open_device(self, load, open_capture):
        args = SimpleNamespace(no_audio=True, headless=False, sound_cooldown=4,
                               model="rfdetr", max_frames=None)
        session = Session(args, "file")
        session.audio = Mock()
        load.return_value = Mock(return_value=[])
        cap = open_capture.return_value
        cap.get.return_value = 30
        cap.read.side_effect = [(True, 11), (False, None)]
        session.run()
        self.assertFalse(session.error)
        self.assertEqual(session.count, 1)
        session.audio.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
