# Metoda combinata a tangentei

Aplicație educațională în Python pentru aproximarea soluțiilor ecuației `f(x) = 0`.
Interfața web este realizată cu Streamlit.

## Instalare și pornire

În PowerShell, din acest director:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
streamlit run app.py
```

Aplicația se va deschide în browser. Introdu funcția și derivata ei, intervalul `[a, b]`,
valoarea inițială `x0`, toleranța `eps`, apoi apasă **Calculează**.

## Formula

Pentru fiecare `x_n`, se calculează:

```text
y_n     = x_n - f(x_n) / f'(x_n)
x_(n+1) = y_n - f(y_n) / f'(x_n)
```

Se repetă până când `|x_(n+1) - x_n| < eps` sau până la atingerea numărului maxim
de iterații. Tabelul afișează toate valorile intermediare.

## Metoda lui Newton pentru sisteme

Aplicația include și rezolvarea unui sistem neliniar de forma:

```text
F(x, y) = 0
G(x, y) = 0
```

Pentru iteratia curenta se construiește matricea jacobiană:

```text
J = [[dF/dx, dF/dy],
     [dG/dx, dG/dy]]
```

Corecția este calculată cu formula:

```text
[Δx]   = -J^(-1) [F]
[Δy]             [G]
```

Derivatele parțiale sunt calculate automat din expresiile introduse. Calculul se oprește
când `max(|Δx|, |Δy|) < eps` sau când se atinge numărul maxim de iterații.

Aplicația permite și varianta modificată a metodei. Iacobianul este evaluat o singură
dată, în punctul inițial `(x0, y0)`, și este folosit în toate iterațiile:

```text
J0 = J(x0, y0)

x[n+1] = x[n] - [F(x[n], y[n])*dG/dy0 - G(x[n], y[n])*dF/dy0] / det(J0)
y[n+1] = y[n] - [dF/dx0*G(x[n], y[n]) - dG/dx0*F(x[n], y[n])] / det(J0)
```

## Teste

```powershell
py -m unittest discover -v
```
