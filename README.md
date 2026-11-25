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

## Metoda Jacobi (iterația simplă) pentru sisteme

Pentru un sistem scris sub forma punctului fix `x = F(x, y)`, `y = G(x, y)`,
aplicația calculează:

```text
x[n+1] = F(x[n], y[n])
y[n+1] = G(x[n], y[n])
```

Calculul se oprește când ambele diferențe dintre iterații succesive sunt mai mici
decât `eps` sau când se atinge numărul maxim de iterații.

## Metoda Gauss-Seidel pentru sisteme

După prima pereche de valori calculată din `(x0, y0)`, metoda folosește valoarea nouă
a lui `x` imediat la calculul lui `y`:

```text
x[n+1] = F(x[n], y[n])
y[n+1] = G(x[n+1], y[n])
```

Aceasta o diferențiază de metoda Jacobi, care calculează ambele valori din perechea
precedentă. Algoritmul urmează inițializarea indicată în materialul furnizat.

## Organizarea codului

Metodele numerice sunt organizate în pachetul `solvers/`:

- fiecare algoritm are propria clasă și propriul modul;
- `SolverBase` centralizează validarea și evaluarea funcțiilor;
- `models.py` definește rezultatele și datele iterațiilor.

Funcțiile sunt furnizate la crearea solverului, iar `solve()` primește valorile inițiale
și criteriile de oprire. `algorithm.py` păstrează importurile vechi pentru compatibilitate.
Solverul metodei Jacobi este disponibil ca `JacobiSystemSolver`; numele
`FixedPointSystemSolver` este păstrat ca alias.

## Teste

```powershell
py -m unittest discover -v
```
