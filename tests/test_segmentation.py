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
