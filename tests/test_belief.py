import math
import unittest

from claire.belief import BeliefWorld, ObjectBelief


class ObjectBeliefTests(unittest.TestCase):
    def test_hold_keeps_last_observation_during_occlusion(self):
        belief = ObjectBelief("cup", mode="hold")
        belief.observe((0.2, 0.3), 0.0)
        belief.observe((0.3, 0.3), 0.1)
        belief.observe(None, 0.2)
        snapshot = belief.observe(None, 1.2)
        self.assertAlmostEqual(snapshot.x, 0.3)
        self.assertAlmostEqual(snapshot.y, 0.3)
        self.assertFalse(snapshot.visible)

    def test_constant_velocity_uses_seconds_not_frames(self):
        belief = ObjectBelief("cup", mode="constant_velocity")
        belief.observe((0.2, 0.3), 0.0)
        belief.observe((0.3, 0.3), 0.1)
        snapshot = belief.observe(None, 0.3)
        expected_x = 0.3 + belief.vx * 0.2
        self.assertAlmostEqual(snapshot.x, expected_x)
        self.assertGreater(snapshot.x, 0.3)

    def test_reacquisition_after_occlusion_does_not_create_frame_spike(self):
        belief = ObjectBelief("cup", mode="constant_velocity")
        belief.observe((0.1, 0.3), 0.0)
        belief.observe((0.2, 0.3), 0.1)
        previous_speed = abs(belief.vx)
        belief.observe(None, 0.2)
        snapshot = belief.observe((0.22, 0.3), 1.1)
        self.assertLess(abs(snapshot.vx), previous_speed * 1.5)
        self.assertLessEqual(math.hypot(snapshot.vx, snapshot.vy), belief.max_speed)

    def test_uncertainty_grows_and_confidence_decays(self):
        belief = ObjectBelief("cup")
        belief.observe((0.2, 0.3), 0.0)
        early = belief.observe(None, 0.2)
        late = belief.observe(None, 1.2)
        self.assertGreater(late.uncertainty, early.uncertainty)
        self.assertLess(late.confidence, early.confidence)

    def test_adaptive_predictor_changes_weight_from_prediction_error(self):
        belief = ObjectBelief("cup", mode="adaptive")
        belief.observe((0.1, 0.3), 0.0)
        belief.observe((0.3, 0.3), 0.1)
        before = belief.motion_weight
        for index in range(2, 8):
            belief.observe((0.3, 0.3), index * 0.1)
        self.assertLess(belief.motion_weight, before)

    def test_world_allows_missing_observation_before_discovery(self):
        world = BeliefWorld()
        self.assertIsNone(world.observe("cup", None, 0.0))

    def test_non_monotonic_time_is_rejected(self):
        belief = ObjectBelief("cup")
        belief.observe((0.2, 0.3), 1.0)
        with self.assertRaises(ValueError):
            belief.observe((0.2, 0.3), 0.9)


if __name__ == "__main__":
    unittest.main()
