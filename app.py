"""Interfata Streamlit pentru metode numerice."""

from __future__ import annotations

import pandas as pd
import streamlit as st
import sympy as sp

from solvers import (
    CombinedTangentSolver,
    EulerSolver,
    EulerHeunSolver,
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


st.set_page_config(
    page_title="Metode numerice",
    page_icon="∑",
    layout="wide",
)

with st.sidebar:
    st.title("Metode numerice")
    st.caption("Alege metoda de calcul")
    method = st.radio(
        "Metoda",
        (
            "Rădăcină - metoda combinată",
            "Sistem - metoda Newton",
            "Sistem - metoda Newton modificată",
            "Sistem - metoda Jacobi (iterație simplă)",
            "Sistem - metoda Gauss-Seidel",
            "EDO - metoda Euler",
            "EDO - metoda Euler-Heun",
            "EDO - metoda K. Heun",
            "EDO - metoda Runge-Kutta ordinul 2",
            "EDO - metoda Runge-Simpson (ordinul 3)",
        ),
        label_visibility="collapsed",
    )


def render_root_method() -> None:
    st.title("Metoda combinată a tangentei")
    st.write(
        "Aproximarea rădăcinii ecuației **f(x) = 0** "
        "folosind formula din suportul de curs."
    )

    with st.container(border=True):
        col1, col2 = st.columns(2)
        with col1:
            function_text = st.text_input(
                "f(x)",
                value="x^2 - 2",
                help="Exemple: x^2 - 2, cos(x) - x",
            )
        with col2:
            derivative_text = st.text_input(
                "f'(x)",
                value="2*x",
                help="Introdu derivata lui f(x).",
            )

        col_a, col_b, col_x0 = st.columns(3)
        with col_a:
            a = st.number_input("Limita a", value=1.0, format="%.12g")
        with col_b:
            b = st.number_input("Limita b", value=2.0, format="%.12g")
        with col_x0:
            x0 = st.number_input("Valoarea inițială x₀", value=2.0, format="%.12g")

        col_eps, col_n = st.columns(2)
        with col_eps:
            eps = st.number_input(
                "Toleranța ε",
                min_value=1e-15,
                value=1e-10,
                format="%.1e",
            )
        with col_n:
            max_iterations = st.number_input(
                "Iterații maxime",
                min_value=1,
                max_value=10000,
                value=100,
                step=1,
            )

        run = st.button("Calculează rădăcina", type="primary", width="stretch")

    st.caption(
        "Sintaxă: +, -, *, /, ^, paranteze, sqrt, sin, cos, tan, exp, log, abs, pi, e."
    )

    if not run:
        return

    try:
        if a >= b:
            raise ValueError("Trebuie să fie a < b.")
        if not a <= x0 <= b:
            raise ValueError("Valoarea x₀ trebuie să aparțină intervalului [a, b].")

        f_expression, f = compile_expression(function_text)
        derivative_expression, derivative = compile_expression(derivative_text)
        result = CombinedTangentSolver(f, derivative).solve(
            x0=x0,
            eps=eps,
            max_iterations=int(max_iterations),
        )
    except (ValueError, ZeroDivisionError) as error:
        st.error(str(error))
        return

    if result.converged:
        st.success(result.message)
    else:
        st.warning(result.message)

    metric_1, metric_2, metric_3 = st.columns(3)
    metric_1.metric("Aproximarea rădăcinii", f"{result.root:.15g}")
    metric_2.metric("f(x)", f"{result.iterations[-1].fx:.3e}")
    metric_3.metric("Iterații efectuate", len(result.iterations))

    st.subheader("Expresiile interpretate")
    st.latex(f"f(x) = {f_expression}")
    st.latex(f"f'(x) = {derivative_expression}")

    table = pd.DataFrame(
        [
            {
                "n": row.n,
                "x[n]": row.x,
                "f(x[n])": row.fx,
                "y[n]": row.correction_point,
                "f(y[n])": row.correction_value,
                "|x[n] - x[n-1]|": row.difference,
            }
            for row in result.iterations
        ]
    )
    st.subheader("Tabelul iterațiilor")
    st.dataframe(
        table.style.format(
            {
                "x[n]": "{:.15g}",
                "f(x[n])": "{:.6e}",
                "y[n]": "{:.15g}",
                "f(y[n])": "{:.6e}",
                "|x[n] - x[n-1]|": "{:.6e}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def render_euler_heun() -> None:
    st.title("Metoda Euler-Heun")
    st.write(
        "Aproximarea soluției problemei inițiale "
        "**y' = f(x, y), y(x₀) = y₀**."
    )
    st.latex(
        r"h = \frac{T}{n}, \qquad "
        r"K_1 = f(x_i, y_i), \qquad "
        r"K_2 = f(x_i + h, y_i + hK_1)"
    )
    st.latex(r"y_{i+1} = y_i + \frac{h}{2}(K_1 + K_2)")

    with st.container(border=True):
        function_text = st.text_input(
            "f(x, y)",
            value="y",
            help="Exemple: y, x + y, sin(x) - y.",
            key="euler_heun_function",
        )
        exact_solution_text = st.text_input(
            "Soluția exactă y(x) (opțional)",
            placeholder="Exemplu: exp(x)",
            help="Se evaluează în fiecare nod x[i] pentru comparație.",
            key="euler_heun_exact_solution",
        )
        col_x0, col_y0, col_duration, col_steps = st.columns(4)
        with col_x0:
            x0 = st.number_input(
                "Valoarea inițială x₀",
                value=0.0,
                format="%.12g",
                key="euler_heun_x0",
            )
        with col_y0:
            y0 = st.number_input(
                "Valoarea inițială y₀",
                value=1.0,
                format="%.12g",
                key="euler_heun_y0",
            )
        with col_duration:
            duration = st.number_input(
                "Intervalul T",
                value=1.0,
                format="%.12g",
                help="Integrarea se face de la x₀ până la x₀ + T.",
                key="euler_heun_duration",
            )
        with col_steps:
            steps = st.number_input(
                "Numărul de pași n",
                min_value=1,
                value=10,
                step=1,
                key="euler_heun_steps",
            )

        run = st.button(
            "Calculează soluția",
            type="primary",
            width="stretch",
            key="run_euler_heun",
        )

    st.caption(
        "Sintaxă: +, -, *, /, ^, paranteze, sqrt, sin, cos, tan, exp, log, abs, pi, e."
    )

    if not run:
        return

    try:
        expression, function = compile_system_expression(function_text)
        exact_solution = (
            compile_expression(exact_solution_text)[1]
            if exact_solution_text.strip()
            else None
        )
        result = EulerHeunSolver(function).solve(
            x0=x0,
            y0=y0,
            duration=duration,
            steps=int(steps),
        )
        exact_values = [
            evaluate_expression_at(exact_solution, row.x, name="Soluția exactă")
            if exact_solution is not None
            else None
            for row in result.steps
        ]
    except (ValueError, ZeroDivisionError) as error:
        st.error(str(error))
        return

    metric_y, metric_x, metric_h = st.columns(3)
    metric_y.metric("Aproximarea y(x₀ + T)", f"{result.y:.15g}")
    metric_x.metric("Punctul final x", f"{result.x:.15g}")
    metric_h.metric("Pasul h", f"{result.step_size:.6g}")

    st.subheader("Funcția interpretată")
    st.latex(rf"y' = {sp.latex(expression)}")

    table = pd.DataFrame(
        [
            {
                "i": row.n,
                "x[i]": row.x,
                "y[i]": row.y,
                "K₁[i]": row.k1,
                "K₂[i]": row.k2,
                "Soluția exactă": exact_value,
            }
            for row, exact_value in zip(result.steps, exact_values)
        ]
    )
    st.subheader("Tabelul aproximațiilor")
    st.dataframe(
        table.style.format(
            {
                "x[i]": "{:.15g}",
                "y[i]": "{:.15g}",
                "K₁[i]": "{:.6e}",
                "K₂[i]": "{:.6e}",
                "Soluția exactă": "{:.15g}",
            },
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )


def render_k_heun() -> None:
    st.title("Metoda K. Heun")
    st.write(
        "Aproximarea soluției problemei inițiale "
        "**y' = f(x, y), y(x₀) = y₀**."
    )
    st.latex(
        r"h = \frac{T}{n}, \qquad "
        r"K_1 = f(x_i, y_i), \qquad "
        r"K_2 = f\left(x_i + \frac{2h}{3}, "
        r"y_i + \frac{2h}{3}K_1\right)"
    )
    st.latex(r"y_{i+1} = y_i + \frac{h}{4}(K_1 + 3K_2)")

    with st.container(border=True):
        function_text = st.text_input(
            "f(x, y)",
            value="y",
            help="Exemple: y, x + y, sin(x) - y.",
            key="k_heun_function",
        )
        exact_solution_text = st.text_input(
            "Soluția exactă y(x) (opțional)",
            placeholder="Exemplu: exp(x)",
            help="Se evaluează în fiecare nod x[i] pentru comparație.",
            key="k_heun_exact_solution",
        )
        col_x0, col_y0, col_duration, col_steps = st.columns(4)
        with col_x0:
            x0 = st.number_input(
                "Valoarea inițială x₀",
                value=0.0,
                format="%.12g",
                key="k_heun_x0",
            )
        with col_y0:
            y0 = st.number_input(
                "Valoarea inițială y₀",
                value=1.0,
                format="%.12g",
                key="k_heun_y0",
            )
        with col_duration:
            duration = st.number_input(
                "Intervalul T",
                value=1.0,
                format="%.12g",
                help="Integrarea se face de la x₀ până la x₀ + T.",
                key="k_heun_duration",
            )
        with col_steps:
            steps = st.number_input(
                "Numărul de pași n",
                min_value=1,
                value=10,
                step=1,
                key="k_heun_steps",
            )

        run = st.button(
            "Calculează soluția",
            type="primary",
            width="stretch",
            key="run_k_heun",
        )

    st.caption(
        "Sintaxă: +, -, *, /, ^, paranteze, sqrt, sin, cos, tan, exp, log, abs, pi, e."
    )

    if not run:
        return

    try:
        expression, function = compile_system_expression(function_text)
        exact_solution = (
            compile_expression(exact_solution_text)[1]
            if exact_solution_text.strip()
            else None
        )
        result = KHeunSolver(function).solve(
            x0=x0,
            y0=y0,
            duration=duration,
            steps=int(steps),
        )
        exact_values = [
            evaluate_expression_at(exact_solution, row.x, name="Soluția exactă")
            if exact_solution is not None
            else None
            for row in result.steps
        ]
    except (ValueError, ZeroDivisionError) as error:
        st.error(str(error))
        return

    metric_y, metric_x, metric_h = st.columns(3)
    metric_y.metric("Aproximarea y(x₀ + T)", f"{result.y:.15g}")
    metric_x.metric("Punctul final x", f"{result.x:.15g}")
    metric_h.metric("Pasul h", f"{result.step_size:.6g}")

    st.subheader("Funcția interpretată")
    st.latex(rf"y' = {sp.latex(expression)}")

    table = pd.DataFrame(
        [
            {
                "i": row.n,
                "x[i]": row.x,
                "y[i]": row.y,
                "K₁[i]": row.k1,
                "K₂[i]": row.k2,
                "Soluția exactă": exact_value,
            }
            for row, exact_value in zip(result.steps, exact_values)
        ]
    )
    st.subheader("Tabelul aproximațiilor")
    st.dataframe(
        table.style.format(
            {
                "x[i]": "{:.15g}",
                "y[i]": "{:.15g}",
                "K₁[i]": "{:.6e}",
                "K₂[i]": "{:.6e}",
                "Soluția exactă": "{:.15g}",
            },
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )


def render_runge_kutta2() -> None:
    st.title("Metoda Runge-Kutta de ordinul 2")
    st.write(
        "Aproximarea soluției problemei inițiale "
        "**y' = f(x, y), y(x₀) = y₀**."
    )
    st.latex(
        r"h = \frac{T}{n}, \qquad "
        r"K_1 = f(x_i, y_i), \qquad "
        r"K_2 = f\left(x_i + \frac{3h}{4}, "
        r"y_i + \frac{3h}{4}K_1\right)"
    )
    st.latex(r"y_{i+1} = y_i + \frac{h}{3}(K_1 + 2K_2)")

    with st.container(border=True):
        function_text = st.text_input(
            "f(x, y)",
            value="x + y",
            help="Exemple: y, x + y, sin(x) - y.",
            key="runge_kutta2_function",
        )
        exact_solution_text = st.text_input(
            "Soluția exactă y(x) (opțional)",
            placeholder="Exemplu: 2*exp(x) - x - 1",
            help="Se evaluează în fiecare nod x[i] pentru comparație.",
            key="runge_kutta2_exact_solution",
        )
        col_x0, col_y0, col_duration, col_steps = st.columns(4)
        with col_x0:
            x0 = st.number_input(
                "Valoarea inițială x₀",
                value=0.0,
                format="%.12g",
                key="runge_kutta2_x0",
            )
        with col_y0:
            y0 = st.number_input(
                "Valoarea inițială y₀",
                value=1.0,
                format="%.12g",
                key="runge_kutta2_y0",
            )
        with col_duration:
            duration = st.number_input(
                "Intervalul T",
                value=1.0,
                format="%.12g",
                help="Integrarea se face de la x₀ până la x₀ + T.",
                key="runge_kutta2_duration",
            )
        with col_steps:
            steps = st.number_input(
                "Numărul de pași n",
                min_value=1,
                value=10,
                step=1,
                key="runge_kutta2_steps",
            )

        run = st.button(
            "Calculează soluția",
            type="primary",
            width="stretch",
            key="run_runge_kutta2",
        )

    st.caption(
        "Sintaxă: +, -, *, /, ^, paranteze, sqrt, sin, cos, tan, exp, log, abs, pi, e."
    )

    if not run:
        return

    try:
        expression, function = compile_system_expression(function_text)
        exact_solution = (
            compile_expression(exact_solution_text)[1]
            if exact_solution_text.strip()
            else None
        )
        result = RungeKutta2Solver(function).solve(
            x0=x0,
            y0=y0,
            duration=duration,
            steps=int(steps),
        )
        exact_values = [
            evaluate_expression_at(exact_solution, row.x, name="Soluția exactă")
            if exact_solution is not None
            else None
            for row in result.steps
        ]
    except (ValueError, ZeroDivisionError) as error:
        st.error(str(error))
        return

    metric_y, metric_x, metric_h = st.columns(3)
    metric_y.metric("Aproximarea y(x₀ + T)", f"{result.y:.15g}")
    metric_x.metric("Punctul final x", f"{result.x:.15g}")
    metric_h.metric("Pasul h", f"{result.step_size:.6g}")

    st.subheader("Funcția interpretată")
    st.latex(rf"y' = {sp.latex(expression)}")

    table = pd.DataFrame(
        [
            {
                "i": row.n,
                "x[i]": row.x,
                "y[i]": row.y,
                "K₁[i]": row.k1,
                "K₂[i]": row.k2,
                "Soluția exactă": exact_value,
            }
            for row, exact_value in zip(result.steps, exact_values)
        ]
    )
    st.subheader("Tabelul aproximațiilor")
    st.dataframe(
        table.style.format(
            {
                "x[i]": "{:.15g}",
                "y[i]": "{:.15g}",
                "K₁[i]": "{:.6e}",
                "K₂[i]": "{:.6e}",
                "Soluția exactă": "{:.15g}",
            },
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )


def render_runge_simpson() -> None:
    st.title("Metoda Runge-Simpson (Runge-Kutta de ordinul 3)")
    st.write(
        "Aproximarea soluției problemei inițiale "
        "**y' = f(x, y), y(x₀) = y₀**."
    )
    st.latex(
        r"h = \frac{T}{n}, \qquad "
        r"K_1 = f(x_i, y_i), \qquad "
        r"K_2 = f\left(x_i + \frac{h}{2}, y_i + \frac{h}{2}K_1\right)"
    )
    st.latex(
        r"K_3 = f\left(x_i + h, y_i + h(2K_2 - K_1)\right), \qquad "
        r"y_{i+1} = y_i + \frac{h}{6}(K_1 + 4K_2 + K_3)"
    )

    with st.container(border=True):
        function_text = st.text_input(
            "f(x, y)",
            value="x + y",
            help="Exemple: y, x + y, sin(x) - y.",
            key="runge_simpson_function",
        )
        exact_solution_text = st.text_input(
            "Soluția exactă y(x) (opțional)",
            placeholder="Exemplu: 2*exp(x) - x - 1",
            help="Se evaluează în fiecare nod x[i] pentru comparație.",
            key="runge_simpson_exact_solution",
        )
        col_x0, col_y0, col_duration, col_steps = st.columns(4)
        with col_x0:
            x0 = st.number_input(
                "Valoarea inițială x₀",
                value=0.0,
                format="%.12g",
                key="runge_simpson_x0",
            )
        with col_y0:
            y0 = st.number_input(
                "Valoarea inițială y₀",
                value=1.0,
                format="%.12g",
                key="runge_simpson_y0",
            )
        with col_duration:
            duration = st.number_input(
                "Intervalul T",
                value=1.0,
                format="%.12g",
                help="Integrarea se face de la x₀ până la x₀ + T.",
                key="runge_simpson_duration",
            )
        with col_steps:
            steps = st.number_input(
                "Numărul de pași n",
                min_value=1,
                value=10,
                step=1,
                key="runge_simpson_steps",
            )

        run = st.button(
            "Calculează soluția",
            type="primary",
            width="stretch",
            key="run_runge_simpson",
        )

    st.caption(
        "Sintaxă: +, -, *, /, ^, paranteze, sqrt, sin, cos, tan, exp, log, abs, pi, e."
    )

    if not run:
        return

    try:
        expression, function = compile_system_expression(function_text)
        exact_solution = (
            compile_expression(exact_solution_text)[1]
            if exact_solution_text.strip()
            else None
        )
        result = RungeSimpsonSolver(function).solve(
            x0=x0,
            y0=y0,
            duration=duration,
            steps=int(steps),
        )
        exact_values = [
            evaluate_expression_at(exact_solution, row.x, name="Soluția exactă")
            if exact_solution is not None
            else None
            for row in result.steps
        ]
    except (ValueError, ZeroDivisionError) as error:
        st.error(str(error))
        return

    metric_y, metric_x, metric_h = st.columns(3)
    metric_y.metric("Aproximarea y(x₀ + T)", f"{result.y:.15g}")
    metric_x.metric("Punctul final x", f"{result.x:.15g}")
    metric_h.metric("Pasul h", f"{result.step_size:.6g}")

    st.subheader("Funcția interpretată")
    st.latex(rf"y' = {sp.latex(expression)}")

    table = pd.DataFrame(
        [
            {
                "i": row.n,
                "x[i]": row.x,
                "y[i]": row.y,
                "K₁[i]": row.k1,
                "K₂[i]": row.k2,
                "K₃[i]": row.k3,
                "Soluția exactă": exact_value,
            }
            for row, exact_value in zip(result.steps, exact_values)
        ]
    )
    st.subheader("Tabelul aproximațiilor")
    st.dataframe(
        table.style.format(
            {
                "x[i]": "{:.15g}",
                "y[i]": "{:.15g}",
                "K₁[i]": "{:.6e}",
                "K₂[i]": "{:.6e}",
                "K₃[i]": "{:.6e}",
                "Soluția exactă": "{:.15g}",
            },
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )


def render_euler() -> None:
    st.title("Metoda Euler explicită")
    st.write(
        "Aproximarea soluției problemei inițiale "
        "**y' = f(x, y), y(x₀) = y₀**."
    )
    st.latex(r"h = \frac{T}{n}, \qquad y_{i+1} = y_i + h f(x_i, y_i)")

    with st.container(border=True):
        function_text = st.text_input(
            "f(x, y)",
            value="y",
            help="Exemple: y, x + y, sin(x) - y.",
            key="euler_function",
        )
        exact_solution_text = st.text_input(
            "Soluția exactă y(x) (opțional)",
            placeholder="Exemplu: exp(x)",
            help="Se evaluează în fiecare nod x[i] pentru comparație.",
            key="euler_exact_solution",
        )
        col_x0, col_y0, col_duration, col_steps = st.columns(4)
        with col_x0:
            x0 = st.number_input(
                "Valoarea inițială x₀",
                value=0.0,
                format="%.12g",
                key="euler_x0",
            )
        with col_y0:
            y0 = st.number_input(
                "Valoarea inițială y₀",
                value=1.0,
                format="%.12g",
                key="euler_y0",
            )
        with col_duration:
            duration = st.number_input(
                "Intervalul T",
                value=1.0,
                format="%.12g",
                help="Integrarea se face de la x₀ până la x₀ + T.",
                key="euler_duration",
            )
        with col_steps:
            steps = st.number_input(
                "Numărul de pași n",
                min_value=1,
                value=10,
                step=1,
                key="euler_steps",
            )

        run = st.button(
            "Calculează soluția",
            type="primary",
            width="stretch",
            key="run_euler",
        )

    st.caption(
        "Sintaxă: +, -, *, /, ^, paranteze, sqrt, sin, cos, tan, exp, log, abs, pi, e."
    )

    if not run:
        return

    try:
        expression, function = compile_system_expression(function_text)
        exact_solution = (
            compile_expression(exact_solution_text)[1]
            if exact_solution_text.strip()
            else None
        )
        result = EulerSolver(function).solve(
            x0=x0,
            y0=y0,
            duration=duration,
            steps=int(steps),
        )
        exact_values = [
            evaluate_expression_at(exact_solution, row.x, name="Soluția exactă")
            if exact_solution is not None
            else None
            for row in result.steps
        ]
    except (ValueError, ZeroDivisionError) as error:
        st.error(str(error))
        return

    metric_y, metric_x, metric_h = st.columns(3)
    metric_y.metric("Aproximarea y(x₀ + T)", f"{result.y:.15g}")
    metric_x.metric("Punctul final x", f"{result.x:.15g}")
    metric_h.metric("Pasul h", f"{result.step_size:.6g}")

    st.subheader("Funcția interpretată")
    st.latex(rf"y' = {sp.latex(expression)}")

    table = pd.DataFrame(
        [
            {
                "i": row.n,
                "x[i]": row.x,
                "y[i]": row.y,
                "f(x[i-1], y[i-1])": row.slope,
                "Soluția exactă": exact_value,
            }
            for row, exact_value in zip(result.steps, exact_values)
        ]
    )
    st.subheader("Tabelul aproximațiilor")
    st.dataframe(
        table.style.format(
            {
                "x[i]": "{:.15g}",
                "y[i]": "{:.15g}",
                "f(x[i-1], y[i-1])": "{:.6e}",
                "Soluția exactă": "{:.15g}",
            },
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )


def render_system_method(modified: bool) -> None:
    title = "metoda Newton modificată" if modified else "metoda Newton"
    st.title(f"Sistem neliniar - {title}")
    st.write(
        "Aproximarea soluției pentru "
        "**F(x, y) = 0** și **G(x, y) = 0**."
    )

    with st.container(border=True):
        col_f, col_g = st.columns(2)
        with col_f:
            f_system_text = st.text_input(
                "F(x, y)",
                value="x^2 + y^2 - 1",
                key=f"f_system_{modified}",
            )
        with col_g:
            g_system_text = st.text_input(
                "G(x, y)",
                value="x - y",
                key=f"g_system_{modified}",
            )

        col_x0, col_y0, col_eps, col_n = st.columns(4)
        with col_x0:
            system_x0 = st.number_input(
                "Valoarea inițială x₀",
                value=1.0,
                format="%.12g",
                key=f"system_x0_{modified}",
            )
        with col_y0:
            system_y0 = st.number_input(
                "Valoarea inițială y₀",
                value=1.0,
                format="%.12g",
                key=f"system_y0_{modified}",
            )
        with col_eps:
            system_eps = st.number_input(
                "Toleranța ε",
                min_value=1e-15,
                value=1e-10,
                format="%.1e",
                key=f"system_eps_{modified}",
            )
        with col_n:
            system_max_iterations = st.number_input(
                "Iterații maxime",
                min_value=1,
                max_value=10000,
                value=100,
                step=1,
                key=f"system_max_iterations_{modified}",
            )

        run_system = st.button(
            "Calculează sistemul",
            type="primary",
            width="stretch",
        )

    st.caption(
        "Sintaxă: +, -, *, /, ^, paranteze, sqrt, sin, cos, tan, exp, log, abs, pi, e."
    )

    if not run_system:
        return

    try:
        f_expression, f_system = compile_system_expression(f_system_text)
        g_expression, g_system = compile_system_expression(g_system_text)
        x = sp.Symbol("x")
        y = sp.Symbol("y")

        fx_expression = f_expression.diff(x)
        fy_expression = f_expression.diff(y)
        gx_expression = g_expression.diff(x)
        gy_expression = g_expression.diff(y)
        fx_system = sp.lambdify((x, y), fx_expression, modules=["math"])
        fy_system = sp.lambdify((x, y), fy_expression, modules=["math"])
        gx_system = sp.lambdify((x, y), gx_expression, modules=["math"])
        gy_system = sp.lambdify((x, y), gy_expression, modules=["math"])

        solver_arguments = {
            "f": f_system,
            "g": g_system,
            "fx": fx_system,
            "fy": fy_system,
            "gx": gx_system,
            "gy": gy_system,
        }
        if modified:
            system = ModifiedNewtonSystemSolver(**solver_arguments)
        else:
            system = NewtonSystemSolver(**solver_arguments)
        system_result = system.solve(
            x0=system_x0,
            y0=system_y0,
            eps=system_eps,
            max_iterations=int(system_max_iterations),
        )
    except (ValueError, ZeroDivisionError) as error:
        st.error(str(error))
        return

    if system_result.converged:
        st.success(system_result.message)
    else:
        st.warning(system_result.message)

    metric_x, metric_y, metric_n = st.columns(3)
    metric_x.metric("Aproximarea lui x", f"{system_result.x:.15g}")
    metric_y.metric("Aproximarea lui y", f"{system_result.y:.15g}")
    metric_n.metric("Iterații efectuate", len(system_result.iterations))

    with st.expander("Derivatele parțiale calculate"):
        st.latex(rf"\frac{{\partial F}}{{\partial x}} = {sp.latex(fx_expression)}")
        st.latex(rf"\frac{{\partial F}}{{\partial y}} = {sp.latex(fy_expression)}")
        st.latex(rf"\frac{{\partial G}}{{\partial x}} = {sp.latex(gx_expression)}")
        st.latex(rf"\frac{{\partial G}}{{\partial y}} = {sp.latex(gy_expression)}")

    system_table = pd.DataFrame(
        [
            {
                "n": row.n,
                "x[n]": row.x,
                "y[n]": row.y,
                "F(x[n], y[n])": row.f_value,
                "G(x[n], y[n])": row.g_value,
                "det(J)": row.determinant,
                "max(|Δx|, |Δy|)": row.difference,
            }
            for row in system_result.iterations
        ]
    )
    st.subheader("Tabelul iterațiilor")
    st.dataframe(
        system_table.style.format(
            {
                "x[n]": "{:.15g}",
                "y[n]": "{:.15g}",
                "F(x[n], y[n])": "{:.6e}",
                "G(x[n], y[n])": "{:.6e}",
                "det(J)": "{:.6e}",
                "max(|Δx|, |Δy|)": "{:.6e}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def render_fixed_point_system(method_name: str) -> None:
    is_gauss_seidel = method_name == "Gauss-Seidel"
    key_prefix = method_name.lower().replace("-", "_")
    solver_class = GaussSeidelSystemSolver if is_gauss_seidel else JacobiSystemSolver

    st.title(f"Sistem neliniar - metoda {method_name}")
    st.write(
        "Aproximarea punctului fix al sistemului "
        "**x = F(x, y)** și **y = G(x, y)**."
    )
    if is_gauss_seidel:
        st.latex(
            r"x_{n+1} = F(x_n, y_n), \qquad "
            r"y_{n+1} = G(x_{n+1}, y_n)"
        )
        st.caption(
            "Prima iterație calculează ambele funcții din (x₀, y₀), "
            "conform algoritmului furnizat."
        )
    else:
        st.latex(
            r"x_{n+1} = F(x_n, y_n), \qquad "
            r"y_{n+1} = G(x_n, y_n)"
        )

    with st.container(border=True):
        col_f, col_g = st.columns(2)
        with col_f:
            f_system_text = st.text_input(
                "F(x, y)",
                value="0.5*y + 0.5",
                help="Funcția care calculează următoarea valoare x.",
                key=f"{key_prefix}_f",
            )
        with col_g:
            g_system_text = st.text_input(
                "G(x, y)",
                value="0.5*x + 0.5",
                help="Funcția care calculează următoarea valoare y.",
                key=f"{key_prefix}_g",
            )

        col_x0, col_y0, col_eps, col_n = st.columns(4)
        with col_x0:
            x0 = st.number_input(
                "Valoarea inițială x₀",
                value=0.0,
                format="%.12g",
                key=f"{key_prefix}_x0",
            )
        with col_y0:
            y0 = st.number_input(
                "Valoarea inițială y₀",
                value=0.0,
                format="%.12g",
                key=f"{key_prefix}_y0",
            )
        with col_eps:
            eps = st.number_input(
                "Toleranța ε",
                min_value=1e-15,
                value=1e-10,
                format="%.1e",
                key=f"{key_prefix}_eps",
            )
        with col_n:
            max_iterations = st.number_input(
                "Iterații maxime",
                min_value=1,
                max_value=10000,
                value=100,
                step=1,
                key=f"{key_prefix}_max_iterations",
            )

        run = st.button(
            "Calculează sistemul",
            type="primary",
            width="stretch",
            key=f"run_{key_prefix}",
        )

    st.caption(
        "Sintaxă: +, -, *, /, ^, paranteze, sqrt, sin, cos, tan, exp, log, abs, pi, e."
    )

    if not run:
        return

    try:
        f_expression, f_system = compile_system_expression(f_system_text)
        g_expression, g_system = compile_system_expression(g_system_text)
        result = solver_class(f_system, g_system).solve(
            x0=x0,
            y0=y0,
            eps=eps,
            max_iterations=int(max_iterations),
        )
    except (ValueError, ZeroDivisionError) as error:
        st.error(str(error))
        return

    if result.converged:
        st.success(result.message)
    else:
        st.warning(result.message)

    metric_x, metric_y, metric_n = st.columns(3)
    metric_x.metric("Aproximarea lui x", f"{result.x:.15g}")
    metric_y.metric("Aproximarea lui y", f"{result.y:.15g}")
    metric_n.metric("Iterații efectuate", len(result.iterations))

    st.subheader("Funcțiile interpretate")
    st.latex(rf"x = {sp.latex(f_expression)}")
    st.latex(rf"y = {sp.latex(g_expression)}")

    table = pd.DataFrame(
        [
            {
                "n": row.n,
                "x[n]": row.x,
                "y[n]": row.y,
                "|x[n] - x[n-1]|": row.difference_x,
                "|y[n] - y[n-1]|": row.difference_y,
            }
            for row in result.iterations
        ]
    )
    st.subheader("Tabelul iterațiilor")
    st.dataframe(
        table.style.format(
            {
                "x[n]": "{:.15g}",
                "y[n]": "{:.15g}",
                "|x[n] - x[n-1]|": "{:.6e}",
                "|y[n] - y[n-1]|": "{:.6e}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


if method == "Rădăcină - metoda combinată":
    render_root_method()
elif method == "Sistem - metoda Newton":
    render_system_method(modified=False)
elif method == "Sistem - metoda Newton modificată":
    render_system_method(modified=True)
elif method == "Sistem - metoda Jacobi (iterație simplă)":
    render_fixed_point_system("Jacobi")
elif method == "Sistem - metoda Gauss-Seidel":
    render_fixed_point_system("Gauss-Seidel")
elif method == "EDO - metoda Euler-Heun":
    render_euler_heun()
elif method == "EDO - metoda K. Heun":
    render_k_heun()
elif method == "EDO - metoda Runge-Kutta ordinul 2":
    render_runge_kutta2()
elif method == "EDO - metoda Runge-Simpson (ordinul 3)":
    render_runge_simpson()
else:
    render_euler()
