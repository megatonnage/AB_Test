
import unittest
from ab_test_utils import perform_ab_test

class TestABTestLogic(unittest.TestCase):
    def test_z_test_significant(self):
        # Case where B is significantly better than A
        n_A = 1000
        n_B = 1000
        p_A = 0.10
        p_B = 0.13 # 3% lift

        conversions_A = int(p_A * n_A)
        conversions_B = int(p_B * n_B)

        z_stat, p_value = perform_ab_test(conversions_A, conversions_B, n_A, n_B)

        self.assertLess(p_value, 0.05, "Should be significant")

    def test_z_test_not_significant(self):
        # Case where B is not better than A (same)
        n_A = 1000
        n_B = 1000
        p_A = 0.10
        p_B = 0.10

        conversions_A = int(p_A * n_A)
        conversions_B = int(p_B * n_B)

        z_stat, p_value = perform_ab_test(conversions_A, conversions_B, n_A, n_B)

        self.assertGreater(p_value, 0.05, "Should not be significant")

    def test_z_test_worse(self):
        # Case where B is worse than A
        n_A = 1000
        n_B = 1000
        p_A = 0.13
        p_B = 0.10

        conversions_A = int(p_A * n_A)
        conversions_B = int(p_B * n_B)

        z_stat, p_value = perform_ab_test(conversions_A, conversions_B, n_A, n_B)

        self.assertGreater(p_value, 0.05, "Should not be significant")

if __name__ == '__main__':
    unittest.main()
