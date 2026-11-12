"""Interfata web pentru metoda combinata a tangentei.

Pornire:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from algorithm import combined_tangent
from expressions import compile_expression


st.set_page_config(page_title="Metoda combinata a tangentei", page_icon="∑", layout="wide")
st.title("Metoda combinată a tangentei")
st.write(
    "Aproximează numeric soluția ecuației **f(x) = 0** folosind formula din suportul de curs."
)

with st.sidebar:
    st.header("Date de intrare")
    function_text = st.text_input("f(x)", value="x^2 - 2", help="Exemple: x^2 - 2, cos(x) - x")
    derivative_text = st.text_input("f'(x)", value="2*x", help="Derivata lui f(x), calculată sau introdusă manual.")
    col_a, col_b = st.columns(2)
    with col_a:
        a = st.number_input("a", value=1.0, format="%.12g")
    with col_b:
        b = st.number_input("b", value=2.0, format="%.12g")
    x0 = st.number_input("x₀", value=2.0, format="%.12g")
    eps = st.number_input("ε", min_value=1e-15, value=1e-10, format="%.1e")
    max_iterations = st.number_input("Iterații maxime", min_value=1, max_value=10000, value=100, step=1)
    run = st.button("Calculează", type="primary", use_container_width=True)

st.markdown(
    """
    **Sintaxă acceptată:** `+`, `-`, `*`, `/`, `^`, paranteze, `sqrt`, `sin`, `cos`,
    `tan`, `exp`, `log`, `abs`, `pi`, `e`. Variabila este `x`.
    """
)

if run:
    try:
        if a >= b:
            raise ValueError("Trebuie să fie a < b.")
        if not a <= x0 <= b:
            raise ValueError("Valoarea x₀ trebuie să aparțină intervalului [a, b].")
        f_expression, f = compile_expression(function_text)
        derivative_expression, derivative = compile_expression(derivative_text)
        result = combined_tangent(
            f,
            derivative,
            x0=x0,
            eps=eps,
            max_iterations=int(max_iterations),
        )
    except (ValueError, ZeroDivisionError) as error:
        st.error(str(error))
    else:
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
                    "y[n] = x[n-1] - f/f'": row.correction_point,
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
                    "y[n] = x[n-1] - f/f'": "{:.15g}",
                    "f(y[n])": "{:.6e}",
                    "|x[n] - x[n-1]|": "{:.6e}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

with st.expander("Explicația algoritmului"):
    st.markdown(
        r"""
        Se pornește de la o valoare `x₀` aleasă în intervalul `[a, b]`. Pentru fiecare
        iterație se calculează mai întâi punctul Newton intermediar:

        $$y_n = x_n - \frac{f(x_n)}{f'(x_n)}$$

        Apoi se aplică a doua corecție, folosind aceeași derivată evaluată în `x_n`:

        $$x_{n+1} = y_n - \frac{f(y_n)}{f'(x_n)}$$

        Calculul se oprește când:

        $$|x_{n+1} - x_n| < \varepsilon$$

        `a` și `b` delimitează intervalul și sunt folosite pentru validarea lui `x₀`;
        alegerea unui punct inițial potrivit este importantă pentru convergență.
        Derivata nu este calculată automat, pentru ca algoritmul să urmeze exact datele
        din enunț și să permită experimentarea cu diferite expresii.
        """
    )
