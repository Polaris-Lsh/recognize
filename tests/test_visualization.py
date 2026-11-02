import unittest

try:
    import cv2
    import numpy as np

    HAS_VISION_DEPS = True
except ImportError:
    HAS_VISION_DEPS = False

from claire.belief import ObjectBelief


@unittest.skipUnless(HAS_VISION_DEPS, "overlay rendering needs numpy and opencv")
class OverlayRendererTests(unittest.TestCase):
    def test_overlay_keeps_frame_size_and_renders_occluded_ghost(self):
        from claire.visualization import OverlayRenderer

        belief = ObjectBelief("target")
        belief.observe((0.3, 0.4), 0.0)
        belief.observe((0.4, 0.4), 0.1)
        snapshot = belief.observe(None, 0.6)
        frame = np.full((480, 640, 3), 60, dtype=np.uint8)

        canvas = OverlayRenderer().render(frame, [snapshot], "adaptive", 30.0)

        self.assertEqual(canvas.shape, frame.shape)
        self.assertFalse(np.array_equal(canvas, frame))

    def test_hold_mode_draws_no_prediction_dots(self):
        from claire.visualization import OverlayRenderer

        belief = ObjectBelief("target", mode="hold")
        belief.observe((0.5, 0.5), 0.0)
        belief.observe((0.6, 0.5), 0.1)
        snapshot = belief.observe(None, 0.3)
        self.assertEqual(snapshot.prediction_weight, 0.0)

        frame = np.full((480, 640, 3), 60, dtype=np.uint8)
        OverlayRenderer().render(frame, [snapshot], "hold", 30.0)


if __name__ == "__main__":
    unittest.main()
