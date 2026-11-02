import unittest

from devices.head_client import HeadStatus, clamp_pose, encode_pose, parse_status


class HeadProtocolTests(unittest.TestCase):
    def test_pose_encoding_clamps_to_mechanical_limits(self):
        self.assertEqual(encode_pose(100, -100), b"P,60.00,-30.00\n")

    def test_pose_encoding_preserves_valid_values(self):
        self.assertEqual(encode_pose(12.345, -6.789), b"P,12.35,-6.79\n")

    def test_status_roundtrip(self):
        status = parse_status("S,1234,10.50,-5.00,12.00,-6.00\r\n")
        self.assertEqual(
            status,
            HeadStatus(1234, 10.5, -5.0, 12.0, -6.0),
        )

    def test_non_status_line_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_status("READY,claire_head,v1")

    def test_clamp_pose(self):
        self.assertEqual(clamp_pose(-80, 45), (-60.0, 30.0))


if __name__ == "__main__":
    unittest.main()
