import unittest

from claire.geometry import CameraModel, HeadPose, homography_between_poses

try:
    import cv2
    import numpy as np

    HAS_VISION_DEPS = True
except ImportError:
    HAS_VISION_DEPS = False


class HomographyTests(unittest.TestCase):
    def test_identity_pose_produces_identity_homography(self):
        camera = CameraModel.from_horizontal_fov(640, 480, 100.0)
        homography = homography_between_poses(camera, HeadPose(), HeadPose())
        for row in range(3):
            for col in range(3):
                expected = 1.0 if row == col else 0.0
                self.assertAlmostEqual(homography[row][col], expected, places=5)

    def test_center_pixel_follows_head_rotation(self):
        camera = CameraModel.from_horizontal_fov(640, 480, 100.0)
        homography = homography_between_poses(
            camera,
            HeadPose(),
            HeadPose(pan_deg=20.0),
        )
        center = (319.5, 239.5, 1.0)
        mapped = tuple(
            sum(homography[row][col] * center[col] for col in range(3))
            for row in range(3)
        )
        mapped = (mapped[0] / mapped[2], mapped[1] / mapped[2])
        world = camera.pixel_to_world_angles(mapped[:2], HeadPose(pan_deg=20.0))
        self.assertAlmostEqual(world[0], 0.0, places=4)
        self.assertAlmostEqual(world[1], 0.0, places=4)


@unittest.skipUnless(HAS_VISION_DEPS, "ego-motion image tests need numpy and opencv")
class EgoMotionCompensatorTests(unittest.TestCase):
    def setUp(self):
        from claire.ego_motion import EgoMotionCompensator

        self.camera = CameraModel.from_horizontal_fov(640, 480, 100.0)
        self.compensator_cls = EgoMotionCompensator

    def _background(self):
        frame = np.full((480, 640, 3), 70, dtype=np.uint8)
        cv2.rectangle(frame, (60, 60), (220, 180), (120, 120, 120), -1)
        cv2.rectangle(frame, (260, 80), (430, 300), (180, 180, 180), -1)
        cv2.rectangle(frame, (470, 200), (590, 380), (105, 105, 105), -1)
        cv2.line(frame, (0, 400), (639, 400), (150, 150, 150), 6)
        return frame

    def test_head_rotation_alone_produces_little_residual_motion(self):
        pose0 = HeadPose()
        pose1 = HeadPose(pan_deg=8.0)
        frame0 = self._background()
        homography = np.asarray(
            homography_between_poses(self.camera, pose0, pose1), dtype=np.float64
        )
        frame1 = cv2.warpPerspective(frame0, homography, (640, 480))

        compensator = self.compensator_cls(self.camera)
        compensator.process(frame0, pose0)
        result = compensator.process(frame1, pose1)
        self.assertLess(np.count_nonzero(result.mask) / result.mask.size, 0.02)

    def test_independently_moving_object_is_highlighted(self):
        pose0 = HeadPose()
        pose1 = HeadPose(pan_deg=8.0)
        frame0 = self._background()
        homography = np.asarray(
            homography_between_poses(self.camera, pose0, pose1), dtype=np.float64
        )
        frame1 = cv2.warpPerspective(frame0, homography, (640, 480))
        cv2.rectangle(frame1, (300, 230), (350, 280), (255, 255, 255), -1)

        compensator = self.compensator_cls(self.camera)
        compensator.process(frame0, pose0)
        result = compensator.process(frame1, pose1)
        self.assertTrue(
            any(
                not (
                    region.bbox[0] > 350
                    or region.bbox[0] + region.bbox[2] < 300
                    or region.bbox[1] > 280
                    or region.bbox[1] + region.bbox[3] < 230
                )
                for region in result.regions
            ),
            "expected a motion region overlapping the moved square",
        )


if __name__ == "__main__":
    unittest.main()
