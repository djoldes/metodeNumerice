import unittest

from algorithm import combined_tangent, modified_newton_system, newton_system
from expressions import compile_expression, compile_system_expression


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


class NewtonSystemTests(unittest.TestCase):
    def test_circle_and_line_solution(self):
        f_expression, f = compile_system_expression("x^2 + y^2 - 1")
        g_expression, g = compile_system_expression("x - y")

        fx_expression = f_expression.diff("x")
        fy_expression = f_expression.diff("y")
        gx_expression = g_expression.diff("x")
        gy_expression = g_expression.diff("y")

        result = newton_system(
            f,
            g,
            lambda x, y: float(fx_expression.subs({"x": x, "y": y})),
            lambda x, y: float(fy_expression.subs({"x": x, "y": y})),
            lambda x, y: float(gx_expression.subs({"x": x, "y": y})),
            lambda x, y: float(gy_expression.subs({"x": x, "y": y})),
            x0=1,
            y0=1,
            eps=1e-12,
        )

        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x, 2**-0.5, places=10)
        self.assertAlmostEqual(result.y, 2**-0.5, places=10)

    def test_singular_jacobian_is_reported(self):
        with self.assertRaises(ZeroDivisionError):
            newton_system(
                lambda x, y: x + y,
                lambda x, y: 2 * x + 2 * y,
                lambda x, y: 1,
                lambda x, y: 1,
                lambda x, y: 2,
                lambda x, y: 2,
                x0=1,
                y0=1,
            )

    def test_modified_newton_circle_and_line(self):
        f_expression, f = compile_system_expression("x^2 + y^2 - 1")
        g_expression, g = compile_system_expression("x - y")
        fx_expression = f_expression.diff("x")
        fy_expression = f_expression.diff("y")
        gx_expression = g_expression.diff("x")
        gy_expression = g_expression.diff("y")

        result = modified_newton_system(
            f,
            g,
            lambda x, y: float(fx_expression.subs({"x": x, "y": y})),
            lambda x, y: float(fy_expression.subs({"x": x, "y": y})),
            lambda x, y: float(gx_expression.subs({"x": x, "y": y})),
            lambda x, y: float(gy_expression.subs({"x": x, "y": y})),
            x0=1,
            y0=1,
            eps=1e-10,
            max_iterations=100,
        )

        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x, 2**-0.5, places=8)
        self.assertAlmostEqual(result.y, 2**-0.5, places=8)


if __name__ == "__main__":
    unittest.main()
