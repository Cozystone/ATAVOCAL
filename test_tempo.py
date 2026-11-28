import unittest
import numpy as np
from organ import Mouth
from gesture_clock import GestureClock


class TempoContract(unittest.TestCase):
    def test_same_motor_stream_across_chunk_boundaries(self):
        frames = np.random.default_rng(42).random((20, 8))
        for opts in ({}, {"clear": True}, {"articulate": True}):
            whole = Mouth(**opts).speak(frames)
            m = Mouth(**opts)
            pieces = [m.speak_frames(chunk) for chunk in np.split(frames, [3, 11, 18])]
            np.testing.assert_array_equal(whole, np.concatenate(pieces))

    def test_change_and_hold_without_reset(self):
        poses = np.repeat(np.arange(10)[:, None] / 10, 8, axis=1)
        clock = GestureClock(poses)
        np.testing.assert_allclose(clock.take(0.5, 4)[:, 0], [0, 0.05, 0.1, 0.15])
        np.testing.assert_allclose(clock.take(0, 2)[:, 0], [0.2, 0.2])
        np.testing.assert_allclose(clock.take(2)[:, 0], [0.2, 0.4, 0.6, 0.8])
        self.assertTrue(clock.done)
        self.assertEqual(len(clock.take()), 0)
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                clock.take(bad)
