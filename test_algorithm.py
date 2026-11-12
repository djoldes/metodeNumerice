import unittest

from algorithm import combined_tangent
from expressions import compile_expression


class CombinedTangentTests(unittest.TestCase):
    def test_square_root_of_two(self):
        _, function = compile_expression("x^2 - 2")
        _, derivative = compile_expression("2*x")

        result = combined_tangent(function, derivative, x0=2, eps=1e-12)

        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.root, 2**0.5, places=12)

    def test_zero_derivative_is_reported(self):
        with self.assertRaises(ZeroDivisionError):
            combined_tangent(lambda x: x * x + 1, lambda x: 0, x0=1)

    def test_invalid_tolerance_is_rejected(self):
        with self.assertRaises(ValueError):
            combined_tangent(lambda x: x, lambda x: 1, x0=0, eps=0)


if __name__ == "__main__":
    unittest.main()
