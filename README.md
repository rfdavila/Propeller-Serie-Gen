# Propeller Series — Curvas de Rendimiento de Hélices Marinas

Herramienta para calcular y visualizar las curvas de rendimiento en aguas
abiertas (KT, 10KQ, η) de distintas familias de hélices marinas.

---

## Series soportadas

| Clave interna          | Descripción                                    | Palas | Ae/A0          |
|------------------------|------------------------------------------------|-------|----------------|
| `SERIE_B`              | Wageningen Serie B (con corrección Reynolds)   | 2 – 7 | 0.30 – 1.05    |
| `GAWN`                 | Gawn Series                                    | 3     | 0.20 – 1.10    |
| `KAPLAN_KA470_19A`     | Kaplan KA 4-70 con tobera 19A                  | 4     | 0.70 (fijo)    |
| `KAPLAN_KA575_19A`     | Kaplan KA 5-75 con tobera 19A                  | 5     | 0.75 (fijo)    |

---

## Estructura del proyecto

```
Propeller Series/
├── biblioteca_coeficientes.py   Coeficientes polinómicos y rangos operativos
├── propulsores.py               Clases de modelos físicos (SerieB, SerieKaplan)
├── helice.py                    Clase Helice (factory) + verificar_limites()
├── app.py                       Interfaz gráfica Streamlit
└── README.md                    Este archivo
```

### Responsabilidades de cada archivo

| Archivo                    | Responsabilidad                                                        |
|----------------------------|------------------------------------------------------------------------|
| `biblioteca_coeficientes`  | Solo datos: coeficientes y límites de cada serie                       |
| `propulsores`              | Matemáticas: evalúa los polinomios y retorna KT, KQ, η                 |
| `helice`                   | Fachada: crea cualquier hélice por tipo, valida parámetros             |
| `app`                      | UI: Streamlit, gráficos interactivos, generación de reportes PDF       |

---

## Dependencias

### Obligatorias

| Librería     | Versión mínima | Uso                                       |
|--------------|----------------|-------------------------------------------|
| `numpy`      | 1.22           | Álgebra vectorizada                       |
| `streamlit`  | 1.30           | Interfaz gráfica web                      |
| `plotly`     | 5.15           | Gráficos interactivos                     |
| `matplotlib` | 3.6            | Gráfico para el reporte PDF               |
| `pandas`     | 1.5            | Tabla de configuración en la UI           |
| `fpdf2`      | 2.7            | Generación del reporte PDF                |

### Instalación rápida

```bash
pip install numpy streamlit plotly matplotlib pandas fpdf2
```

O con el archivo de requisitos (si se crea):

```bash
pip install -r requirements.txt
```

---

## Uso desde Python (sin interfaz gráfica)

```python
from helice import Helice, verificar_limites

# Crear una hélice Wageningen Serie B
h = Helice(
    tipo  = 'SERIE_B',
    pfac  = 1.0,      # P/D = 1.0
    afac  = 0.65,     # Ae/A0 = 0.65
    z     = 4,        # 4 palas
    re    = 2e6,      # Reynolds
)

# Evaluar en un punto
kt, kq, eta = h.evaluate(0.7)
print(f"KT={kt:.4f}  KQ={kq:.4f}  η={eta:.4f}")

# Evaluar en un rango
import numpy as np
j_arr = np.linspace(0, 1.4, 200)
kt_arr, kq_arr, eta_arr = h.evaluate(j_arr)

# Verificar que los parámetros están en rango
resultado = h.verificar_limites()
if not resultado['valido']:
    for msg in resultado['advertencias']:
        print("ADVERTENCIA:", msg)

# Obtener la configuración
print(h.config)
# → {'tipo': 'SERIE_B', 'pfac': 1.0, 'afac': 0.65, 'z': 4, 're': 2000000.0}
```

### Ejemplo con Kaplan

```python
h = Helice(
    tipo       = 'KAPLAN_KA470_19A',
    pfac       = 1.2,
    con_tobera = True,          # afac y z son automáticos (0.70, 4)
)
print(h.config)
# → {'tipo': 'KAPLAN_KA470_19A', 'pfac': 1.2, 'afac': 0.7, 'z': 4, 'con_tobera': True}
```

---

## Ejecución de la interfaz gráfica

Desde la carpeta del proyecto:

```bash
streamlit run app.py
```

El navegador se abrirá automáticamente en `http://localhost:8501`.

### Flujo de uso

1. **Seleccionar la serie** de hélice en el panel lateral.
2. **Introducir los parámetros** (P/D, Ae/A0, Z, Re según el tipo).
   - El panel mostrará alertas si algún parámetro está fuera del rango operativo.
3. **Definir el rango de J** (mínimo y máximo).
4. La gráfica se actualiza automáticamente con las curvas **KT**, **10KQ** y **η**.
5. Pasar el cursor sobre el gráfico para leer los valores exactos en cualquier J.
6. Pulsar **"Generar y descargar reporte PDF"** para obtener un reporte con:
   - Características de la hélice.
   - Imagen de las curvas.
   - Tabla de rendimiento con ΔJ = 0.05.

---

## Referencias

- Birk, L. (2019). *Fundamentals of Ship Hydrodynamics*. Wiley.
- Oosterveld, M. W. C. & van Oossanen, P. (1975). Further computer-analyzed data of the Wageningen B-screw series. *ISP*, 22(251).
- Kuiper, G. (1992). *The Wageningen Propeller Series*. MARIN.
- Lindgren, H. (1961). KCA Series data. SSPA.
