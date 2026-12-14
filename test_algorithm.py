import unittest

from solvers import (
    CombinedTangentSolver,
    EulerSolver,
    EulerHeunSolver,
    FixedPointSystemSolver,
    GaussSeidelSystemSolver,
    JacobiSystemSolver,
    KHeunSolver,
    ModifiedNewtonSystemSolver,
    NewtonSystemSolver,
    RungeKutta2Solver,
    RungeSimpsonSolver,
)
from expressions import (
    compile_expression,
    compile_system_expression,
    evaluate_expression_at,
)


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


class ExpressionEvaluationTests(unittest.TestCase):
    def test_evaluates_exact_solution_expression(self):
        _, exact_solution = compile_expression("exp(x)")

        self.assertAlmostEqual(
            evaluate_expression_at(exact_solution, 1),
            2.718281828459045,
        )

    def test_reports_undefined_exact_solution_value(self):
        _, exact_solution = compile_expression("log(x)")

        with self.assertRaisesRegex(ValueError, "nu este definita"):
            evaluate_expression_at(exact_solution, -1, name="Soluția exactă")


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


class EulerHeunTests(unittest.TestCase):
    def test_computes_heun_steps_using_predictor(self):
        result = EulerHeunSolver(lambda x, y: x + y).solve(
            x0=0,
            y0=1,
            duration=1,
            steps=2,
        )

        self.assertEqual(len(result.steps), 2)
        self.assertAlmostEqual(result.step_size, 0.5)
        self.assertAlmostEqual(result.steps[0].k1, 1)
        self.assertAlmostEqual(result.steps[0].k2, 2)
        self.assertAlmostEqual(result.steps[0].y, 1.75)
        self.assertAlmostEqual(result.steps[1].k1, 2.25)
        self.assertAlmostEqual(result.steps[1].k2, 3.875)
        self.assertAlmostEqual(result.y, 3.28125)
        self.assertAlmostEqual(result.x, 1)

    def test_rejects_non_positive_or_non_integer_step_count(self):
        solver = EulerHeunSolver(lambda x, y: y)
        for steps in (0, -1, 1.5, True):
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    solver.solve(x0=0, y0=1, duration=1, steps=steps)

    def test_supports_backward_integration(self):
        result = EulerHeunSolver(lambda x, y: 1).solve(
            x0=1,
            y0=2,
            duration=-1,
            steps=2,
        )

        self.assertAlmostEqual(result.x, 0)
        self.assertAlmostEqual(result.y, 1)


class EulerTests(unittest.TestCase):
    def test_computes_explicit_euler_steps(self):
        result = EulerSolver(lambda x, y: x + y).solve(
            x0=0,
            y0=1,
            duration=1,
            steps=2,
        )

        self.assertEqual(len(result.steps), 2)
        self.assertAlmostEqual(result.step_size, 0.5)
        self.assertAlmostEqual(result.steps[0].slope, 1)
        self.assertAlmostEqual(result.steps[0].x, 0.5)
        self.assertAlmostEqual(result.steps[0].y, 1.5)
        self.assertAlmostEqual(result.steps[1].slope, 2)
        self.assertAlmostEqual(result.steps[1].x, 1)
        self.assertAlmostEqual(result.y, 2.5)

    def test_rejects_invalid_step_count(self):
        solver = EulerSolver(lambda x, y: y)
        for steps in (0, -1, 1.5, True):
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    solver.solve(x0=0, y0=1, duration=1, steps=steps)


class KHeunTests(unittest.TestCase):
    def test_computes_k_heun_stage_and_weighted_update(self):
        result = KHeunSolver(lambda x, y: x + y).solve(
            x0=0,
            y0=1,
            duration=1,
            steps=2,
        )

        self.assertEqual(len(result.steps), 2)
        self.assertAlmostEqual(result.steps[0].k1, 1)
        self.assertAlmostEqual(result.steps[0].k2, 5 / 3)
        self.assertAlmostEqual(result.steps[0].y, 1.75)
        self.assertAlmostEqual(result.steps[1].k1, 2.25)
        self.assertAlmostEqual(result.steps[1].k2, 10 / 3)
        self.assertAlmostEqual(result.y, 3.28125)
        self.assertAlmostEqual(result.x, 1)

    def test_rejects_invalid_step_count(self):
        solver = KHeunSolver(lambda x, y: y)
        for steps in (0, -1, 1.5, True):
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    solver.solve(x0=0, y0=1, duration=1, steps=steps)


class RungeKutta2Tests(unittest.TestCase):
    def test_computes_three_quarter_stage_and_weighted_update(self):
        result = RungeKutta2Solver(lambda x, y: x + y).solve(
            x0=0,
            y0=1,
            duration=1,
            steps=2,
        )

        self.assertEqual(len(result.steps), 2)
        self.assertAlmostEqual(result.steps[0].k1, 1)
        self.assertAlmostEqual(result.steps[0].k2, 1.75)
        self.assertAlmostEqual(result.steps[0].y, 1.75)
        self.assertAlmostEqual(result.steps[1].k1, 2.25)
        self.assertAlmostEqual(result.steps[1].k2, 3.46875)
        self.assertAlmostEqual(result.y, 3.28125)
        self.assertAlmostEqual(result.x, 1)

    def test_rejects_invalid_step_count(self):
        solver = RungeKutta2Solver(lambda x, y: y)
        for steps in (0, -1, 1.5, True):
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    solver.solve(x0=0, y0=1, duration=1, steps=steps)


class RungeSimpsonTests(unittest.TestCase):
    def test_computes_three_stages_and_weighted_update(self):
        result = RungeSimpsonSolver(lambda x, y: x + y).solve(
            x0=0,
            y0=1,
            duration=1,
            steps=1,
        )

        self.assertEqual(len(result.steps), 1)
        self.assertAlmostEqual(result.steps[0].k1, 1)
        self.assertAlmostEqual(result.steps[0].k2, 2)
        self.assertAlmostEqual(result.steps[0].k3, 5)
        self.assertAlmostEqual(result.steps[0].x, 1)
        self.assertAlmostEqual(result.y, 10 / 3)

    def test_rejects_invalid_step_count(self):
        solver = RungeSimpsonSolver(lambda x, y: y)
        for steps in (0, -1, 1.5, True):
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    solver.solve(x0=0, y0=1, duration=1, steps=steps)


if __name__ == "__main__":
    unittest.main()
