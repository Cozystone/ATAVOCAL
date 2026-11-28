import unittest
import numpy as np
from organ import Mouth
from bridge import VocalBridge


class Contracts(unittest.TestCase):
    def test_breath_and_repeatability(self):
        for shaped, resonant, clear in (
            (False, False, False),
            (True, False, False),
            (True, True, False),
            (False, False, True),
        ):
            a, b = Mouth(shaped=shaped, resonant=resonant, clear=clear), Mouth(
                shaped=shaped, resonant=resonant, clear=clear
            )
            g = np.full(8, 0.6)
            g[0] = 1
            for i in range(45):
                y = a.speak(g)
                self.assertTrue(np.array_equal(y, b.speak(g)))
                self.assertTrue(np.isfinite(y).all() and np.max(np.abs(y)) <= 1)
            self.assertLess(a.posture[-1], 0.01)
            g[0] = 0
            for _ in range(8):
                a.speak(g)
            self.assertGreater(a.posture[-1], 0.95)

    def test_no_target_no_takeover_and_life_cut(self):
        b = VocalBridge(np.array([[0.2] * 8, [0.8] * 8]))
        sound, ear, _ = b.step(1)
        b.listen(sound)
        b.step(0, cut=True)
        self.assertEqual((b.memory.direct, b.memory.heard_count), (1, 1))
        self.assertEqual(b.motor_candidate(1, True, None), 1)
        self.assertEqual(b.motor_candidate(1, False, None, desired=ear), 1)
        self.assertEqual(b.motor_candidate(1, True, [False, True], desired=ear), 1)
