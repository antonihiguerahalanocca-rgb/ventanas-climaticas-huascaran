# Ventanas climáticas seguras de ascenso en el nevado Huascarán (LSTM y GRU)

**Autor:** Brayan Antoni Higuera Halanocca. Seminario de Investigación II, UNSAAC.

## ¿Qué hace el modelo?
Predice el clima del **día siguiente** en la cumbre del Huascarán (6768 m) a partir de los **14 días anteriores**. A partir de esa predicción, decide si el día es **favorable** para el ascenso: precipitación menor que 1 mm, viento bajo el percentil 90 del mes y temperatura mínima sobre el percentil 10 del mes.

- **Datos:** NASA POWER (reanálisis MERRA-2), 16 436 días entre 1981 y 2025, con 6 variables: temperatura media y mínima, viento, precipitación, presión y humedad relativa.
- **Modelos:** dos redes recurrentes, **LSTM** y **GRU**, con dos salidas cada una:
  - regresión de los valores del día siguiente;
  - clasificación del día como favorable o desfavorable.
- **Referencias de comparación:**
  - persistencia (mañana igual que hoy);
  - climatología (el promedio histórico de ese día);
  - **Chronos** (`amazon/chronos-t5-small`), un modelo preentrenado usado sin ajuste (*zero-shot*).
- **Evaluación:** partición cronológica 80/10/10 y estandarización Z-score ajustada solo con el entrenamiento. Se reportan:
  - RMSE y MAE de cada variable;
  - precisión, exhaustividad y F1 de los días favorables.

## Estructura del repositorio
| Ruta | Contenido |
|---|---|
| `1_setup_data.py` | Descarga del dataset crudo, limpieza y corrección por altitud |
| `2_train.py` | Entrenamiento de LSTM y GRU y comparación con las referencias |
| `notebooks/exploracion_datos.ipynb` | Limpieza y análisis exploratorio: calidad, atípicos, normalidad, Kruskal-Wallis, Spearman, VIF y selección de variables |
| `contraste_senamhi/` | Contraste de NASA POWER con la estación Recuay del SENAMHI (1981-2013) |
| `requirements.txt` | Dependencias exactas de los scripts |

## Ejecución (Ubuntu 24.04, Python 3.12)
```bash
python3 -m venv venv_alumno
source venv_alumno/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python3 1_setup_data.py      # descarga el dataset crudo, lo limpia y lo guarda en ./data/
python3 2_train.py           # entrena y evalúa; guarda los resultados en ./outputs/
```
Opción rápida sin Chronos: `python3 2_train.py --sin-chronos`.

Análisis exploratorio (después de `1_setup_data.py`):
```bash
pip install jupyter seaborn scipy statsmodels
jupyter notebook notebooks/exploracion_datos.ipynb
```

Contraste con la estación del SENAMHI (3428 m es la altitud de la estación):
```bash
python3 contraste_senamhi/contraste.py contraste_senamhi/recuay_senamhi.csv contraste_senamhi 3428
```

## Qué genera
| Carpeta | Archivo | Contenido |
|---|---|---|
| `./data/` | `huascaran_power_crudo.csv` | Dataset crudo, tal como lo entrega la fuente |
| `./data/` | `huascaran_limpio.csv` | Dataset limpio, con la temperatura corregida a la altitud de la cumbre |
| `./data/` | `reporte_limpieza.txt` | Trazabilidad de la limpieza, valores atípicos y estadística descriptiva |
| `./outputs/` | `metricas.csv`, `resumen.txt` | Métricas de todos los modelos, tiempos y memoria usada |
| `./outputs/` | `modelo_lstm.pt`, `modelo_gru.pt` | Pesos de los modelos entrenados |
| `./outputs/` | `curvas_aprendizaje.png`, `viento_real_vs_predicho.png` | Figuras |

## Límite de recursos
`2_train.py` fija como máximo:
- **4 GB de VRAM**, por debajo de los 5 GB de la Quadro P2000;
- **8 GB de RAM**: se vigila tras cada época y el entrenamiento se detiene si se supera;
- **8 hilos de CPU**.

Si la GPU no es compatible, el script usa la CPU automáticamente. Todas las rutas son relativas al directorio del proyecto.

## Tiempo estimado de ejecución
Tiempos medidos en Ubuntu 24.04 (WSL2), con Python 3.12:

| Paso | Con GPU (RTX 5060) | Solo CPU (8 hilos) |
|---|---|---|
| `1_setup_data.py` (descarga y limpieza) | unos 5 s | unos 5 s |
| `2_train.py` (LSTM, GRU, referencias y Chronos) | **unos 1.5 min** | **unos 6 min** |
| `2_train.py --sin-chronos` | menos de 1 min | unos 1.5 min |
| Instalación de `requirements.txt` | 5 a 10 min, según la conexión | |

Uso máximo medido: 2.3 GB de RAM y 1.4 GB de VRAM.

**Nota para la Quadro P2000:** PyTorch con CUDA 13 no ofrece soporte para GPU Pascal. En ese equipo, el script detecta la incompatibilidad y continúa en CPU. En un Xeon W-2123 se estiman **entre 10 y 12 minutos** para el flujo completo. Se requiere conexión a internet para descargar el dataset y el modelo Chronos.
