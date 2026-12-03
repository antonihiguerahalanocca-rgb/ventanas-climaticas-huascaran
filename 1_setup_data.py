"""
1_setup_data.py - Descarga y preparacion del dataset
Tesis: Modelo basado en redes neuronales recurrentes (LSTM, GRU) para la
determinacion de ventanas climaticas seguras de ascenso en el nevado Huascaran.

Pasos:
  1. Descarga el dataset CRUDO (NASA POWER, 1981-2025) desde Google Drive con gdown.
     Respaldo: si no se configuro el ID de Drive, lo descarga de la API original de NASA POWER.
  2. Limpieza: texto no tabular, nulos (-999), duplicados, valores imposibles y continuidad.
  3. Transformacion: fecha unica y correccion de la temperatura por altitud (6.5 C/km).
  4. Guarda en ./data/ el dataset limpio y el reporte de trazabilidad.

Uso:  python3 1_setup_data.py
Solo usa rutas relativas al directorio del proyecto.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ---------------- Configuracion ----------------
DRIVE_ID = ""          # <-- ID del archivo huascaran_power_crudo.csv en Google Drive (modo lector)
PROYECTO = Path(__file__).resolve().parent
DATA = PROYECTO / "data"
CRUDO = DATA / "huascaran_power_crudo.csv"
LIMPIO = DATA / "huascaran_limpio.csv"
REPORTE = DATA / "reporte_limpieza.txt"

LAT, LON = -9.122, -77.604            # cumbre sur del Huascaran
INICIO, FIN = "19810101", "20251231"
VARS = ["T2M", "T2M_MIN", "WS10M", "PRECTOTCORR", "PS", "RH2M"]
ELEV_CUMBRE = 6768                    # m
GAMMA = 6.5                           # gradiente termico vertical, C/km (ICAO, 1993)


def descargar_drive(destino: Path) -> None:
    import gdown
    print(f"[1/4] Descargando dataset crudo desde Google Drive (id={DRIVE_ID}) ...")
    gdown.download(id=DRIVE_ID, output=str(destino), quiet=False)


def descargar_power(destino: Path) -> None:
    print("[1/4] DRIVE_ID vacio: descargando el dataset crudo de la API de NASA POWER (fuente original) ...")
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
           f"?parameters={','.join(VARS)}&community=RE&latitude={LAT}&longitude={LON}"
           f"&start={INICIO}&end={FIN}&format=CSV")
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    destino.write_bytes(r.content)


def leer_crudo(ruta: Path):
    lineas = ruta.read_text(encoding="utf-8", errors="replace").splitlines()
    fin = lineas.index("-END HEADER-")
    encabezado = " ".join(lineas[:fin + 1])
    m = re.search(r"=\s*([-\d.]+)\s*meters", encabezado)
    if not m:
        sys.exit("No se encontro la elevacion de la celda en el encabezado del archivo crudo.")
    df = pd.read_csv(ruta, skiprows=fin + 1)
    return df, float(m.group(1)), fin + 1


def main() -> None:
    DATA.mkdir(exist_ok=True)
    if not CRUDO.exists():
        (descargar_drive if DRIVE_ID else descargar_power)(CRUDO)
    else:
        print(f"[1/4] Dataset crudo ya presente: {CRUDO.relative_to(PROYECTO)}")

    crudo, elev_celda, n_texto = leer_crudo(CRUDO)
    print(f"[2/4] Perfilado: {len(crudo)} filas x {crudo.shape[1]} columnas | "
          f"{n_texto} lineas de texto omitidas | elevacion de la celda: {elev_celda} m")

    # ---------------- Limpieza ----------------
    traza = [("Dataset crudo", None, len(crudo))]
    df = crudo.replace(-999, np.nan)
    fechas = pd.to_datetime(dict(year=df.YEAR, month=df.MO, day=df.DY), errors="coerce")
    df = df.drop(columns=["YEAR", "MO", "DY"]).set_index(fechas.rename("fecha"))

    n = len(df)
    df = df[df.index.notna()]
    df = df[~df.index.duplicated(keep="first")]
    df = df.drop_duplicates()
    traza.append(("Menos fechas invalidas y duplicados", n - len(df), len(df)))

    n = len(df)
    nulos = int(df.isna().sum().sum())
    if nulos:   # las series no deben tener huecos: se interpola en el tiempo (no se borra el dia)
        df = df.interpolate(method="time", limit_direction="both")
    traza.append((f"Nulos o -999 interpolados ({nulos} valores)", 0, len(df)))

    n = len(df)
    imposibles = ((df[["WS10M", "PRECTOTCORR", "PS", "RH2M"]] < 0).any(axis=1)
                  | (df.RH2M > 100) | (df.T2M_MIN > df.T2M))
    df = df[~imposibles]
    traza.append(("Menos valores imposibles", n - len(df), len(df)))

    calendario = pd.date_range(df.index.min(), df.index.max(), freq="D")
    faltan = len(calendario.difference(df.index))
    df = df.sort_index()

    # ---------------- Transformacion ----------------
    ajuste = -GAMMA * (ELEV_CUMBRE - elev_celda) / 1000
    df[["T2M", "T2M_MIN"]] += ajuste
    print(f"[3/4] Correccion por altitud: {elev_celda} m -> {ELEV_CUMBRE} m | ajuste {ajuste:+.2f} C")

    # ---------------- Atipicos (solo deteccion, se conservan) ----------------
    q1, q3 = df.quantile(0.25), df.quantile(0.75)
    iqr = q3 - q1
    atipicos = ((df < q1 - 1.5 * iqr) | (df > q3 + 1.5 * iqr)).sum()

    df.to_csv(LIMPIO)
    traza.append(("Dataset limpio", sum(t[1] or 0 for t in traza[1:]), len(df)))
    tabla = pd.DataFrame(traza, columns=["Etapa", "Eliminados", "Restantes"])
    texto = ("REPORTE DE LIMPIEZA\n\n" + tabla.to_string(index=False)
             + f"\n\nDias ausentes en el calendario: {faltan}"
             + f"\nAjuste por altitud aplicado a T2M y T2M_MIN: {ajuste:+.2f} C"
             + "\n\nAtipicos (IQR, se conservan porque son eventos reales):\n" + atipicos.to_string()
             + "\n\nEstadistica descriptiva (dataset limpio):\n" + df.describe().T.round(2).to_string())
    REPORTE.write_text(texto, encoding="utf-8")
    print("[4/4] Trazabilidad de la limpieza:")
    print(tabla.to_string(index=False))
    print(f"Listo: {LIMPIO.relative_to(PROYECTO)} ({len(df)} dias x {df.shape[1]} variables) "
          f"y {REPORTE.relative_to(PROYECTO)}")


if __name__ == "__main__":
    main()
