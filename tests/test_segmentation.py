import unittest

from snitchai.segmentation import AngleSample, CurlSegment, segment_curls


class SegmentCurlsTests(unittest.TestCase):
    def test_fast_wiggles_are_skipped_without_changing_real_curl_boundaries(self):
        # At 25 fps a 5-degree change exceeds the speed threshold.
        angles = [
            (175, 175), (175, 170), (175, 175), (175, 175), (175, 175), (175, 175), (175, 175),
            (170, 175), (160, 175), (140, 170), (140, 170), (140, 170), (140, 170), (140, 170), (140, 170),
        ]
        samples = [AngleSample(i, i * 40, index, middle) for i, (index, middle) in enumerate(angles)]
        expected = CurlSegment(240, 360, 35, 5)
        self.assertEqual(list(segment_curls(samples, 80, 200)), [expected])
        self.assertEqual(list(segment_curls(samples, 80, 200, min_drop_deg=0)), [
            CurlSegment(0, 40, 0, 5), expected,
        ])

    def test_reopening_with_little_net_bend_is_skipped(self):
        angles = [
            (126, 150), (132, 141), (148, 146), (155, 147), (162, 154), (161, 150),
            (162, 150), (162, 150), (162, 150), (162, 150), (162, 150),
        ]
        samples = [AngleSample(i, i * 40, index, middle) for i, (index, middle) in enumerate(angles)]
        self.assertEqual(list(segment_curls(samples, 80, 200)), [])
        self.assertEqual(list(segment_curls(samples, 80, 200, min_drop_deg=0)), [CurlSegment(0, 200, -35, 0)])

    def test_either_finger_can_meet_the_minimum_net_drop(self):
        angles = [(170, 170), (170, 155), (170, 155), (170, 155), (170, 155), (170, 155), (170, 155)]
        samples = [AngleSample(i, i * 40, index, middle) for i, (index, middle) in enumerate(angles)]
        self.assertEqual(list(segment_curls(samples, 80, 200)), [CurlSegment(0, 40, 0, 15)])

    def test_reopening_completes_fast_curls_even_before_tracking_ends(self):
        index_angles = [175, 125, 125, 170, 175, 120, 120, 170, 175]
        samples = [AngleSample(i, i * 40, angle, 175) for i, angle in enumerate(index_angles)]
        self.assertEqual(list(segment_curls([*samples, None], 80, 200)), [
            CurlSegment(0, 40, 50, 0), CurlSegment(160, 200, 55, 0),
        ])

    def test_a_held_curl_needs_two_reopened_frames_before_counting_again(self):
        index_angles = [
            175, 45, 45, 45, 45, 45, 45,
            165, 44, 61, 42, 42, 42, 42, 42, 42,
            160, 172, 100, 100, 100, 100, 100, 100,
        ]
        samples = [AngleSample(i, i * 40, angle, 175) for i, angle in enumerate(index_angles)]
        self.assertEqual(list(segment_curls(samples, 80, 200)), [
            CurlSegment(0, 40, 130, 0), CurlSegment(680, 720, 72, 0),
        ])

    def test_angle_jitter_needs_tip_movement_in_the_same_finger(self):
        # The index angle oscillates during the hold. The middle fingertip
        # moves, but its angle stays steady, so it cannot confirm those bends.
        angles_and_radii = [
            (175, 1.9, 1.9), (120, 1.4, 1.9), (120, 1.4, 1.9),
            (175, 1.4, 1.9), (175, 1.4, 1.9),
            (110, 1.3, 1.5), (110, 1.3, 1.5),
            (175, 1.4, 1.9), (175, 1.4, 1.9),
            (175, 1.9, 1.9), (175, 1.9, 1.9),
            (115, 1.3, 1.9), (115, 1.3, 1.9),
            (175, 1.9, 1.9), (175, 1.9, 1.9),
        ]
        samples = [
            AngleSample(i, i * 40, angle, 175, index_radius, middle_radius)
            for i, (angle, index_radius, middle_radius) in enumerate(angles_and_radii)
        ]
        self.assertEqual(list(segment_curls(samples, 80, 200)), [
            CurlSegment(0, 40, 55, 0), CurlSegment(400, 440, 60, 0),
        ])

    def test_projected_tip_distance_can_increase_during_a_real_curl(self):
        samples = [
            AngleSample(0, 0, 175, 175, 1.8, 1.5),
            AngleSample(1, 40, 175, 125, 1.8, 1.9),
            AngleSample(2, 80, 175, 175, 1.8, 1.5),
            AngleSample(3, 120, 175, 175, 1.8, 1.5),
        ]
        self.assertEqual(list(segment_curls(samples, 80, 200)), [CurlSegment(0, 40, 0, 50)])
