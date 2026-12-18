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

    def test_confirmed_contraction_is_kept_when_tracking_ends_during_the_hold(self):
        angles_and_radii = [(175, 1.9), (176, 1.91), (140, 1.6), (125, 1.3), (130, 1.31)]
        samples = [
            AngleSample(i, i * 40, angle, 175, radius, 1.9)
            for i, (angle, radius) in enumerate(angles_and_radii)
        ]
        self.assertEqual(list(segment_curls([*samples, None], 80, 200)), [CurlSegment(40, 120, 51, 0)])
        # A clip ending while the fingertip is still moving inward is ambiguous.
        self.assertEqual(list(segment_curls(samples[:-1], 80, 200)), [])

    def test_fast_index_contractions_survive_unrelated_middle_angle_noise(self):
        poses = [
            (177, 175, 1.73, .20), (180, 27, 2.07, 1.31),
            (178, 24, 1.91, 1.34), (178, 8, 1.92, 1.10),
            (178, 3, 2.08, 1.01), (177, 5, 2.04, 1.03),
            (173, 10, 1.82, 1.03), (106, 24, 1.38, 1.01),
            (179, 11, 1.78, 1.02), (178, 2, 1.96, 1.00),
            (178, 1, 1.92, 1.00), (170, 6, 1.76, 1.01),
            (167, 7, 1.70, 1.01), (173, 4, 1.86, .98),
            (174, 0, 1.84, 1.00), (173, 5, 1.76, 1.00),
            (172, 5, 1.76, 1.00), (157, 17, 1.59, 1.02),
            (143, 16, 1.58, 1.06), (57, 9, 1.41, 1.22), (37, 53, 1.51, 1.43),
        ]
        samples = [AngleSample(i, i * 40, *pose) for i, pose in enumerate(poses)]
        self.assertEqual(list(segment_curls([*samples, None], 80, 200)), [
            CurlSegment(160, 280, 72, -21),
            CurlSegment(360, 480, 11, -5),
            CurlSegment(520, 760, 116, -5),
        ])

    def test_unstable_tracking_acquisition_is_not_an_extra_curl(self):
        poses = [
            (180, 168, 1.93, 2.16), (143, 116, 1.61, 1.42), (119, 70, 1.35, 1.14),
            (156, 148, 1.62, 1.56), (176, 179, 1.84, 1.76), (178, 171, 1.95, 1.98),
            (178, 173, 1.92, 1.99), (159, 141, 1.90, 1.75), (121, 91, 1.71, 1.48),
            (112, 90, 1.65, 1.47), (113, 90, 1.68, 1.47), (122, 95, 1.68, 1.48),
        ]
        samples = [AngleSample(i, i * 40, *pose) for i, pose in enumerate(poses, start=1)]
        self.assertEqual(list(segment_curls([None, *samples, None], 80, 200)), [CurlSegment(280, 400, 66, 83)])
