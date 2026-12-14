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

## Metoda Euler-Heun pentru ecuații diferențiale

Pentru problema inițială `y' = f(x, y)`, `y(x0) = y0`, integrarea pe intervalul
`[x0, x0 + T]` se face în `n` pași de lungime `h = T/n`:

```text
K1 = f(x[i], y[i])
K2 = f(x[i] + h, y[i] + h*K1)
y[i+1] = y[i] + h/2 * (K1 + K2)
```

Aplicația afișează aproximația `y[i]` și valorile intermediare `K1`, `K2` la fiecare pas.
Pentru comparație, se poate introduce opțional soluția exactă `y(x)`; aceasta este
evaluată și afișată în aceeași tabelă la fiecare nod.

## Metoda Euler explicită pentru ecuații diferențiale

Pentru problema inițială `y' = f(x, y)`, `y(x0) = y0`, integrarea pe intervalul
`[x0, x0 + T]` se face în `n` pași de lungime `h = T/n`:

```text
y[i+1] = y[i] + h*f(x[i], y[i])
```

Aplicația afișează aproximația `y[i]` și panta evaluată la începutul fiecărui pas.
Pentru comparație, se poate introduce opțional soluția exactă `y(x)`; aceasta este
evaluată și afișată în aceeași tabelă la fiecare nod.

## Metoda K. Heun pentru ecuații diferențiale

Pentru problema inițială `y' = f(x, y)`, `y(x0) = y0`, metoda folosește doi
coeficienți pe fiecare pas:

```text
K1 = f(x[i], y[i])
K2 = f(x[i] + 2h/3, y[i] + 2h*K1/3)
y[i+1] = y[i] + h/4 * (K1 + 3K2)
```

Aceasta este distinctă de metoda Euler-Heun trapezoidală implementată mai sus.
Și aici se poate introduce opțional soluția exactă `y(x)` pentru comparație în tabel.

## Metoda Runge-Kutta de ordinul 2

Această variantă folosește punctul de evaluare la `3h/4` și actualizarea ponderată:

```text
K1 = f(x[i], y[i])
K2 = f(x[i] + 3h/4, y[i] + 3h*K1/4)
y[i+1] = y[i] + h/3 * (K1 + 2K2)
```

Metoda este disponibilă separat de Euler-Heun și K. Heun și permite afișarea opțională
a soluției exacte `y(x)` în tabel.

## Metoda Runge-Simpson (Runge-Kutta de ordinul 3)

Pentru problema inițială `y' = f(x, y)`, fiecare pas calculează:

```text
K1 = f(x[i], y[i])
K2 = f(x[i] + h/2, y[i] + h*K1/2)
K3 = f(x[i] + h, y[i] + h*(2*K2 - K1))
y[i+1] = y[i] + h/6 * (K1 + 4*K2 + K3)
```

Aplicația afișează cei trei coeficienți și permite introducerea opțională a soluției
exacte `y(x)` pentru comparație în tabel.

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
