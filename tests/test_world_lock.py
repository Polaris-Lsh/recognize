import math
import unittest

from claire.geometry import CameraModel, HeadPose
from claire.world_lock import WorldLock


class WorldLockTests(unittest.TestCase):
    def setUp(self):
        self.camera = CameraModel.from_horizontal_fov(640, 480, 100.0)

    def test_static_world_object_stays_in_world_while_head_turns(self):
        true_angles = (12.0, -4.0)
        lock = WorldLock(self.camera)
        for pan in (-20.0, 0.0, 20.0):
            pose = HeadPose(pan_deg=pan)
            pixel = self.camera.world_angles_to_pixel(true_angles, pose)
            snapshot = lock.observe_pixel(pixel, pose, 0.0)
            self.assertIsNotNone(snapshot)
            self.assertAlmostEqual(snapshot.azimuth, true_angles[0], places=5)
            self.assertAlmostEqual(snapshot.elevation, true_angles[1], places=5)

    def test_world_lock_projects_to_current_pose_during_occlusion(self):
        true_angles = (12.0, -4.0)
        lock = WorldLock(self.camera)
        for pan in (-20.0, 0.0, 20.0):
            pose = HeadPose(pan_deg=pan)
            pixel = self.camera.world_angles_to_pixel(true_angles, pose)
            lock.observe_pixel(pixel, pose, 0.0)

        hidden_pose = HeadPose(pan_deg=30.0)
        snapshot = lock.observe_missing(1.0, hidden_pose)
        self.assertIsNotNone(snapshot)
        self.assertAlmostEqual(snapshot.azimuth, true_angles[0], places=5)
        expected_pixel = self.camera.world_angles_to_pixel(true_angles, hidden_pose)
        self.assertIsNotNone(expected_pixel)
        self.assertAlmostEqual(snapshot.pixel[0], expected_pixel[0], places=5)
        self.assertAlmostEqual(snapshot.pixel[1], expected_pixel[1], places=5)

    def test_pixel_lock_drifts_off_static_object_when_head_turns(self):
        true_angles = (12.0, 0.0)
        lock = WorldLock(self.camera)
        first_pose = HeadPose()
        pixel = self.camera.world_angles_to_pixel(true_angles, first_pose)
        lock.observe_pixel(pixel, first_pose, 0.0)

        hidden_pose = HeadPose(pan_deg=30.0)
        lock.observe_missing(1.0, hidden_pose)
        pixel_lock = lock.pixel_lock.snapshot()
        true_pixel = self.camera.world_angles_to_pixel(true_angles, hidden_pose)
        self.assertIsNotNone(pixel_lock)
        self.assertIsNotNone(true_pixel)
        self.assertGreater(abs(pixel_lock[0] - true_pixel[0]), 100.0)

    def test_reobservation_corrects_world_position(self):
        lock = WorldLock(self.camera)
        pose = HeadPose()
        lock.observe_pixel(self.camera.world_angles_to_pixel((10.0, 0.0), pose), pose, 0.0)
        lock.observe_missing(0.5, pose)
        corrected = lock.observe_pixel(
            self.camera.world_angles_to_pixel((14.0, 2.0), pose), pose, 1.0
        )
        self.assertAlmostEqual(corrected.azimuth, 14.0, places=5)
        self.assertAlmostEqual(corrected.elevation, 2.0, places=5)

    def test_snapshot_before_first_observation_is_none(self):
        lock = WorldLock(self.camera)
        self.assertIsNone(lock.snapshot(0.0, HeadPose()))

    def test_uncertainty_grows_in_degrees_during_occlusion(self):
        lock = WorldLock(self.camera)
        pose = HeadPose()
        lock.observe_pixel(self.camera.world_angles_to_pixel((5.0, 0.0), pose), pose, 0.0)
        early = lock.observe_missing(0.5, pose)
        late = lock.observe_missing(2.0, pose)
        self.assertGreater(late.uncertainty_deg, early.uncertainty_deg)
        self.assertLessEqual(late.uncertainty_deg, 15.0)


if __name__ == "__main__":
    unittest.main()
