import math
import unittest

from claire.geometry import CameraModel, HeadPose


class CameraGeometryTests(unittest.TestCase):
    def setUp(self):
        self.camera = CameraModel.from_horizontal_fov(640, 480, 100.0)

    def test_center_pixel_maps_to_zero_angles(self):
        az, el = self.camera.pixel_to_world_angles((319.5, 239.5), HeadPose())
        self.assertAlmostEqual(az, 0.0, places=6)
        self.assertAlmostEqual(el, 0.0, places=6)

    def test_pixel_directions_have_expected_signs(self):
        right, _ = self.camera.pixel_to_world_angles((500, 239.5), HeadPose())
        _, up = self.camera.pixel_to_world_angles((319.5, 100), HeadPose())
        self.assertGreater(right, 0.0)
        self.assertGreater(up, 0.0)

    def test_pixel_world_roundtrip_across_poses(self):
        pixels = [(0, 0), (320, 240), (639, 479), (120, 360)]
        poses = [
            HeadPose(),
            HeadPose(pan_deg=-30, tilt_deg=10),
            HeadPose(pan_deg=45, tilt_deg=-15),
        ]
        for pose in poses:
            for pixel in pixels:
                angles = self.camera.pixel_to_world_angles(pixel, pose)
                reprojected = self.camera.world_angles_to_pixel(angles, pose)
                self.assertIsNotNone(reprojected)
                self.assertAlmostEqual(reprojected[0], pixel[0], places=5)
                self.assertAlmostEqual(reprojected[1], pixel[1], places=5)

    def test_static_world_point_stays_world_locked_while_head_turns(self):
        true_angles = (12.0, -4.0)
        for pan in (-25, 0, 25):
            pose = HeadPose(pan_deg=pan)
            pixel = self.camera.world_angles_to_pixel(true_angles, pose)
            recovered = self.camera.pixel_to_world_angles(pixel, pose)
            self.assertAlmostEqual(recovered[0], true_angles[0], places=5)
            self.assertAlmostEqual(recovered[1], true_angles[1], places=5)

    def test_naive_pixel_lock_drifts_when_head_turns(self):
        true_angles = (12.0, 0.0)
        initial = self.camera.world_angles_to_pixel(true_angles, HeadPose())
        self.assertIsNotNone(initial)
        after_turn = HeadPose(pan_deg=25)
        world_of_old_pixel = self.camera.pixel_to_world_angles(initial, after_turn)
        self.assertGreater(abs(world_of_old_pixel[0] - true_angles[0]), 5.0)

    def test_points_behind_camera_are_not_projectable(self):
        self.assertIsNone(
            self.camera.world_angles_to_pixel((180.0, 0.0), HeadPose())
        )


if __name__ == "__main__":
    unittest.main()
