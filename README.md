# Ventanas climáticas seguras para escalar el nevado Huascarán

**Tesis:** *Modelo basado en LSTM y GRU para la determinación de ventanas climáticas seguras de ascenso en el nevado Huascarán*

**Autor:** Brayan Antoni Higuera Halanocca. Escuela Profesional de Ingeniería Informática y de Sistemas, UNSAAC.

> **Estado del proyecto:** en desarrollo.
> - La rama **`develop`** tiene los avances más recientes.
> - La rama **`main`** guarda la última versión entregada.

---

## ¿De qué trata? (explicado fácil)
El **Huascarán** es la montaña más alta del Perú (6768 m). Subirla es peligroso si hay **mucho viento, mucho frío o tormenta**.

Este proyecto le enseña a una computadora a **predecir si mañana será un buen día para subir**, mirando cómo estuvo el clima los **14 días anteriores**.

- Un día es **bueno (favorable)** cuando:
  - casi no llueve (menos de 1 mm);
  - el viento no está entre los más fuertes de ese mes;
  - no hace un frío extremo.
- Varios días buenos seguidos forman una **ventana climática**: el momento seguro para intentar la cumbre.

## ¿Cómo lo hace?
Usa dos tipos de **inteligencia artificial que tienen memoria**, porque el clima de hoy depende de lo que pasó los días anteriores:
- **LSTM** (memoria a largo y corto plazo)
- **GRU** (unidad recurrente con compuertas)

Para saber si de verdad funcionan, se comparan con formas más simples de predecir:

| Modelo de comparación | Qué hace |
|---|---|
| **Persistencia** | Dice que mañana será igual que hoy |
| **Climatología** | Dice que mañana será como el promedio histórico de esa fecha |
| **Chronos** | Una inteligencia artificial de Amazon ya entrenada con millones de datos de otros temas |

## ¿De dónde salen los datos?
- **NASA POWER:** clima de **cada día desde 1981 hasta 2025** (16 436 días) en la cumbre del Huascarán. Tiene 6 datos por día: temperatura media y mínima, viento, lluvia, presión y humedad.
- La NASA da la temperatura a unos 3844 m de altura, así que se **corrige a 6768 m** (unos **19 °C menos**), porque mientras más subes, más frío hace.
- Para **comprobar** que los datos de la NASA son confiables, se compararon con una estación real del **SENAMHI** en Recuay (Áncash).

## Resultado principal
Las redes **LSTM y GRU aciertan mejor** que todos los modelos de comparación:

| Modelo | Acierto de días buenos (F1, de 0 a 1) |
|---|---|
| **LSTM** | **0.83** |
| **GRU** | **0.83** |
| Chronos | 0.81 |
| Persistencia | 0.80 |
| Climatología | 0.62 |

---

## ¿Cómo lo ejecuto yo mismo? (paso a paso)
Probado en **Ubuntu 24.04** con **Python 3.12**. Copia y pega cada línea en la terminal.

**1. Descarga el proyecto**
```bash
git clone https://github.com/antonihiguerahalanocca-rgb/ventanas-climaticas-huascaran.git
cd ventanas-climaticas-huascaran
```

**2. Crea un entorno y instala lo necesario** (solo la primera vez; tarda de 5 a 10 minutos)
```bash
python3 -m venv venv_alumno
source venv_alumno/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**3. Descarga y limpia los datos** (unos 5 segundos)
```bash
python3 1_setup_data.py
```

**4. Entrena y compara los modelos** (unos 1.5 minutos con GPU y unos 6 minutos sin GPU)
```bash
python3 2_train.py
```

**O hazlo todo de una, paso a paso** (ideal para una demostración):
```bash
bash simulacion.sh
```

**¿Qué aparece al terminar?**
- `data/`: los datos crudos, los datos limpios y el reporte de limpieza.
- `outputs/`: la tabla de resultados (`resumen.txt`), los modelos entrenados y los gráficos.

---

## ¿Qué hay en cada archivo?
| Archivo | Para qué sirve |
|---|---|
| `1_setup_data.py` | Descarga los datos de la NASA, los revisa (vacíos, repetidos, valores imposibles) y corrige la temperatura por altura |
| `2_train.py` | Entrena la LSTM y la GRU, las compara con los otros modelos y guarda los resultados |
| `3_validacion.py` | Validación cruzada temporal (5 pliegues) y pruebas estadísticas de Friedman, Wilcoxon y Diebold-Mariano (unos 18 minutos con GPU) |
| `simulacion.sh` | Ejecuta todo paso a paso, para presentarlo |
| `notebooks/exploracion_datos.ipynb` | Análisis de los datos con gráficos: cajas, normalidad, mapa de calor, etc. |
| `contraste_senamhi/` | Comparación entre la NASA y la estación Recuay del SENAMHI |
| `requirements.txt` | Lista de librerías necesarias, con sus versiones exactas |

<details>
<summary><b>🔧 Detalles técnicos (para revisores)</b></summary>

- **Limpieza:** se revisan nulos y el código `-999`, duplicados, valores imposibles y días faltantes. Resultado: de 16 436 a 16 436 registros, sin pérdidas. Los atípicos se detectan con el rango intercuartílico (IQR) y se conservan, porque son eventos reales.
- **Exploración:**
  - prueba de normalidad de Kolmogorov-Smirnov con corrección de Lilliefors: ninguna variable es normal, por eso se usa Spearman;
  - Kruskal-Wallis por mes;
  - mapa de calor de Spearman;
  - factor de inflación de la varianza (VIF) máximo de 4.50.
- **Preparación:** partición cronológica 80/10/10, estandarización Z-score ajustada solo con el entrenamiento y secuencias de 14 días.
- **Modelos:** LSTM y GRU (PyTorch), con 32 unidades, dropout de 0.2, optimizador Adam y parada temprana (paciencia de 8). Cada red tiene dos salidas: los valores del día siguiente y la probabilidad de que el día sea favorable.
- **Métricas:** RMSE y MAE por variable, más precisión, exhaustividad y F1 de los días favorables.
- **Límite de recursos:** como máximo 4 GB de VRAM, 8 GB de RAM y 8 hilos de CPU. Si la GPU no es compatible, se usa la CPU automáticamente.
- **Contraste con el SENAMHI:**
  ```bash
  pip install jupyter seaborn scipy statsmodels
  python3 contraste_senamhi/contraste.py contraste_senamhi/recuay_senamhi.csv contraste_senamhi 3428
  ```
</details>
