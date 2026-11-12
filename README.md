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

## Teste

```powershell
py -m unittest discover -v
```
