import unittest

from solvers import (
    CombinedTangentSolver,
    FixedPointSystemSolver,
    GaussSeidelSystemSolver,
    JacobiSystemSolver,
    ModifiedNewtonSystemSolver,
    NewtonSystemSolver,
)
from expressions import compile_expression, compile_system_expression


class CombinedTangentTests(unittest.TestCase):
    def test_square_root_of_two(self):
        _, function = compile_expression("x^2 - 2")
        _, derivative = compile_expression("2*x")

        result = CombinedTangentSolver(function, derivative).solve(
            x0=2,
            eps=1e-12,
        )

        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.root, 2**0.5, places=12)

    def test_zero_derivative_is_reported(self):
        with self.assertRaises(ZeroDivisionError):
            CombinedTangentSolver(
                lambda x: x * x + 1,
                lambda x: 0,
            ).solve(x0=1)

    def test_invalid_tolerance_is_rejected(self):
        with self.assertRaises(ValueError):
            CombinedTangentSolver(lambda x: x, lambda x: 1).solve(x0=0, eps=0)


class NewtonSystemTests(unittest.TestCase):
    def test_circle_and_line_solution(self):
        f_expression, f = compile_system_expression("x^2 + y^2 - 1")
        g_expression, g = compile_system_expression("x - y")

        fx_expression = f_expression.diff("x")
        fy_expression = f_expression.diff("y")
        gx_expression = g_expression.diff("x")
        gy_expression = g_expression.diff("y")

        result = NewtonSystemSolver(
            f,
            g,
            lambda x, y: float(fx_expression.subs({"x": x, "y": y})),
            lambda x, y: float(fy_expression.subs({"x": x, "y": y})),
            lambda x, y: float(gx_expression.subs({"x": x, "y": y})),
            lambda x, y: float(gy_expression.subs({"x": x, "y": y})),
        ).solve(
            x0=1,
            y0=1,
            eps=1e-12,
        )

        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x, 2**-0.5, places=10)
        self.assertAlmostEqual(result.y, 2**-0.5, places=10)

    def test_singular_jacobian_is_reported(self):
        with self.assertRaises(ZeroDivisionError):
            NewtonSystemSolver(
                lambda x, y: x + y,
                lambda x, y: 2 * x + 2 * y,
                lambda x, y: 1,
                lambda x, y: 1,
                lambda x, y: 2,
                lambda x, y: 2,
            ).solve(x0=1, y0=1)

    def test_modified_newton_circle_and_line(self):
        f_expression, f = compile_system_expression("x^2 + y^2 - 1")
        g_expression, g = compile_system_expression("x - y")
        fx_expression = f_expression.diff("x")
        fy_expression = f_expression.diff("y")
        gx_expression = g_expression.diff("x")
        gy_expression = g_expression.diff("y")

        result = ModifiedNewtonSystemSolver(
            f,
            g,
            lambda x, y: float(fx_expression.subs({"x": x, "y": y})),
            lambda x, y: float(fy_expression.subs({"x": x, "y": y})),
            lambda x, y: float(gx_expression.subs({"x": x, "y": y})),
            lambda x, y: float(gy_expression.subs({"x": x, "y": y})),
        ).solve(
            x0=1,
            y0=1,
            eps=1e-10,
            max_iterations=100,
        )

        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x, 2**-0.5, places=8)
        self.assertAlmostEqual(result.y, 2**-0.5, places=8)


class FixedPointSystemTests(unittest.TestCase):
    def test_jacobi_name_keeps_previous_solver_alias(self):
        self.assertIs(JacobiSystemSolver, FixedPointSystemSolver)

    def test_converges_to_fixed_point(self):
        result = JacobiSystemSolver(
            lambda x, y: 0.5 * y + 0.5,
            lambda x, y: 0.5 * x + 0.5,
        ).solve(
            x0=0,
            y0=0,
            eps=1e-10,
        )

        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x, 1, places=9)
        self.assertAlmostEqual(result.y, 1, places=9)

    def test_stops_at_maximum_iterations_without_convergence(self):
        result = JacobiSystemSolver(
            lambda x, y: x + 1,
            lambda x, y: y,
        ).solve(
            x0=0,
            y0=0,
            eps=1e-12,
            max_iterations=3,
        )

        self.assertFalse(result.converged)
        self.assertEqual(len(result.iterations), 3)
        self.assertEqual(result.x, 3)


class GaussSeidelSystemTests(unittest.TestCase):
    def test_uses_updated_x_when_calculating_y(self):
        result = GaussSeidelSystemSolver(
            lambda x, y: x + y + 1,
            lambda x, y: x + y,
        ).solve(
            x0=1,
            y0=1,
            eps=1e-12,
            max_iterations=2,
        )

        self.assertFalse(result.converged)
        self.assertEqual(len(result.iterations), 2)
        self.assertEqual(result.iterations[0].x, 3)
        self.assertEqual(result.iterations[0].y, 2)
        self.assertEqual(result.iterations[1].x, 6)
        self.assertEqual(result.iterations[1].y, 8)

    def test_converges_to_fixed_point(self):
        result = GaussSeidelSystemSolver(
            lambda x, y: 0.5 * y + 0.5,
            lambda x, y: 0.5 * x + 0.5,
        ).solve(x0=0, y0=0, eps=1e-10)

        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x, 1, places=9)
        self.assertAlmostEqual(result.y, 1, places=9)


if __name__ == "__main__":
    unittest.main()
