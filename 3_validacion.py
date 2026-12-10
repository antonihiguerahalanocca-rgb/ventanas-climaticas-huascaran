"""
3_validacion.py - Validacion cruzada temporal y pruebas estadisticas (Capitulo V)
Requiere haber ejecutado antes 1_setup_data.py. Reutiliza el modelo y las metricas de 2_train.py.

  1. Validacion cruzada de origen movil con k = 5 pliegues sobre entrenamiento + validacion (90 %).
  2. Prueba de Friedman sobre RMSE, MAE y F1-score de los cinco modelos en los pliegues.
  3. Pruebas de Wilcoxon (con correccion de Holm) entre las redes y cada modelo de comparacion.
  4. Prueba de Diebold-Mariano sobre los errores diarios del conjunto de prueba (con Holm).
  5. Ventanas de ascenso (>= 3 dias favorables consecutivos) reales y predichas en la prueba.

Uso: python3 3_validacion.py      Resultados en ./outputs/validacion/
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from statsmodels.stats.multitest import multipletests

PROYECTO = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("entrenamiento", PROYECTO / "2_train.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

OUT = PROYECTO / "outputs" / "validacion"
K = 5
MODELOS = ["LSTM", "GRU", "Persistencia", "Climatologia", "Chronos"]


def datos_pliegue(df, tr_end, ev_end):
    """Pliegue: entrena con [0, tr_end) (90 % ajuste, 10 % parada temprana) y evalua en [tr_end, ev_end)."""
    ntr = int(tr_end * 0.9)
    tr = df.iloc[:ntr]
    u_v = tr.groupby(tr.index.month)["WS10M"].quantile(0.90)
    u_t = tr.groupby(tr.index.month)["T2M_MIN"].quantile(0.10)

    def favorable(d, meses):
        return ((d["WS10M"].to_numpy() < u_v.loc[meses].to_numpy())
                & (d["PRECTOTCORR"].to_numpy() < T.U_P)
                & (d["T2M_MIN"].to_numpy() > u_t.loc[meses].to_numpy())).astype(np.float32)

    sub = df.iloc[:ev_end].copy()
    sub["F"] = favorable(sub, sub.index.month)
    mx, sx = tr[T.ENTRADA].mean(), tr[T.ENTRADA].std()
    my, sy = tr[T.SALIDA].mean(), tr[T.SALIDA].std()
    X = ((sub[T.ENTRADA] - mx) / sx).to_numpy(np.float32)
    Y = ((sub[T.SALIDA] - my) / sy).to_numpy(np.float32)
    F = sub["F"].to_numpy(np.float32)

    def seq(a, b):
        idx = np.arange(max(a, T.PASOS), b)
        return (torch.from_numpy(np.stack([X[i - T.PASOS:i] for i in idx])),
                torch.from_numpy(Y[idx]), torch.from_numpy(F[idx]))

    sec = {"tr": seq(0, ntr), "va": seq(ntr, tr_end), "ev": seq(tr_end, ev_end)}
    return sub, tr, sec, favorable, my.to_numpy(), sy.to_numpy()


def climatologia(tr, fechas):
    clim = tr[T.SALIDA].groupby(tr.index.day_of_year).mean()
    return clim.reindex(fechas.day_of_year).fillna(tr[T.SALIDA].mean()).to_numpy()


def evaluar(nombre_fold, sub, tr, sec, favorable, my, sy, tr_end, ev_end, disp, guardar=None):
    ev = sub.iloc[tr_end:ev_end]
    y = ev[T.SALIDA].to_numpy()
    f = ev["F"].to_numpy().astype(int)
    meses = ev.index.month
    a_fav = lambda yh: favorable(pd.DataFrame(yh, columns=T.SALIDA), meses).astype(int)
    pred, clases, filas = {}, {}, []
    for tipo in ["LSTM", "GRU"]:
        print(f"[{nombre_fold}] entrenando {tipo} ...", flush=True)
        m, hist = T.entrenar(tipo, sec, disp)
        pv, fc = T.predecir(m, sec["ev"][0], disp)
        pred[tipo], clases[tipo] = pv * sy + my, fc
    pred["Persistencia"] = sub[T.SALIDA].to_numpy()[tr_end - 1:ev_end - 1]
    pred["Climatologia"] = climatologia(tr, ev.index)
    print(f"[{nombre_fold}] Chronos ...", flush=True)
    pred["Chronos"] = T.chronos_predicciones(sub, tr_end, disp)
    for mod in MODELOS:
        fhat = clases[mod] if mod in clases else a_fav(pred[mod])
        filas.append({"Pliegue": nombre_fold, "Modelo": mod, **T.metricas(y, pred[mod], f, fhat)})
    if guardar is not None:
        guardar.update({"y": y, "f": f, "pred": pred, "clases": {**clases,
                        **{m: a_fav(pred[m]) for m in MODELOS if m not in clases}}, "fechas": ev.index})
    return filas


def diebold_mariano(e1, e2, potencia=2):
    d = np.abs(e1) ** potencia - np.abs(e2) ** potencia
    n = len(d)
    dm = d.mean() / np.sqrt(d.var(ddof=0) / n)
    return dm, 2 * (1 - stats.norm.cdf(abs(dm)))


def ventanas(serie, minimo=3):
    n, racha = 0, 0
    for v in list(serie) + [0]:
        if v == 1:
            racha += 1
        else:
            n += racha >= minimo
            racha = 0
    return int(n)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    disp = T.configurar_recursos()
    df = pd.read_csv(T.DATA, index_col=0, parse_dates=True)
    n_dev = int(len(df) * 0.9)                       # entrenamiento + validacion; la prueba queda aislada
    bordes = np.linspace(0, n_dev, K + 2).astype(int)

    # 1. Validacion cruzada de origen movil
    filas = []
    for k in range(1, K + 1):
        tr_end, ev_end = bordes[k], bordes[k + 1]
        print(f"\n=== Pliegue {k}: entrena {df.index[0].date()} a {df.index[tr_end - 1].date()}, "
              f"evalua {df.index[tr_end].date()} a {df.index[ev_end - 1].date()} ===", flush=True)
        sub, tr, sec, fav, my, sy = datos_pliegue(df, tr_end, ev_end)
        filas += evaluar(f"P{k}", sub, tr, sec, fav, my, sy, tr_end, ev_end, disp)
    cv = pd.DataFrame(filas)
    cv.to_csv(OUT / "validacion_cruzada.csv", index=False)
    met = [c for c in cv.columns if c.startswith(("RMSE", "MAE", "R2")) or c in ("Exactitud", "Precision", "Exhaustividad", "F1")]
    resumen = cv.groupby("Modelo")[met].agg(["mean", "std"]).reindex(MODELOS)
    resumen.to_csv(OUT / "validacion_cruzada_resumen.csv")

    # 2-3. Friedman y Wilcoxon con Holm
    fr, wx = [], []
    for c in [m for m in met if m.startswith(("RMSE", "MAE")) or m == "F1"]:
        tabla = cv.pivot(index="Pliegue", columns="Modelo", values=c)[MODELOS]
        chi, p = stats.friedmanchisquare(*[tabla[m] for m in MODELOS])
        fr.append({"Metrica": c, "chi2": chi, "p": p})
        pares, ps = [], []
        for red in ["LSTM", "GRU"]:
            for otro in ["Persistencia", "Climatologia", "Chronos"] + (["GRU"] if red == "LSTM" else []):
                st, pw = stats.wilcoxon(tabla[red], tabla[otro])
                pares.append((red, otro, st)); ps.append(pw)
        holm = multipletests(ps, method="holm")[1]
        for (a, b, st), pw, ph in zip(pares, ps, holm):
            wx.append({"Metrica": c, "Par": f"{a} vs {b}", "W": st, "p": pw, "p_Holm": ph})
    pd.DataFrame(fr).to_csv(OUT / "friedman.csv", index=False)
    pd.DataFrame(wx).to_csv(OUT / "wilcoxon.csv", index=False)

    # 4. Conjunto de prueba (misma particion que 2_train.py) y Diebold-Mariano
    print("\n=== Conjunto de prueba ===", flush=True)
    n = len(df)
    i_va = int(n * 0.9)
    d = T.preparar(df)                                # misma particion 80/10/10 y mismos umbrales que 2_train.py
    sec = {"tr": d["sec"]["tr"], "va": d["sec"]["va"], "ev": d["sec"]["te"]}
    guardado = {}
    prueba = pd.DataFrame(evaluar("Prueba", d["df"], d["tr"], sec, d["favorable"], d["my"].to_numpy(),
                                  d["sy"].to_numpy(), i_va + T.PASOS, n, disp, guardado))
    prueba.to_csv(OUT / "prueba.csv", index=False)
    dmf = []
    for j, var in enumerate(T.SALIDA):
        pares, ps, sts = [], [], []
        for red in ["LSTM", "GRU"]:
            for otro in ["Persistencia", "Climatologia", "Chronos"] + (["GRU"] if red == "LSTM" else []):
                e1 = guardado["pred"][red][:, j] - guardado["y"][:, j]
                e2 = guardado["pred"][otro][:, j] - guardado["y"][:, j]
                st, p = diebold_mariano(e1, e2)
                pares.append(f"{red} vs {otro}"); ps.append(p); sts.append(st)
        holm = multipletests(ps, method="holm")[1]
        dmf += [{"Variable": var, "Par": a, "DM": s, "p": p, "p_Holm": h} for a, s, p, h in zip(pares, sts, ps, holm)]
    pd.DataFrame(dmf).to_csv(OUT / "diebold_mariano.csv", index=False)

    # 5. Ventanas de ascenso en el conjunto de prueba
    vent = {"Real": ventanas(guardado["f"])}
    vent.update({m: ventanas(guardado["clases"][m]) for m in MODELOS})
    json.dump(vent, open(OUT / "ventanas.json", "w"), indent=1)

    pd.set_option("display.width", 220)
    print("\nVALIDACION CRUZADA (media de 5 pliegues)\n", resumen.xs("mean", axis=1, level=1).round(3).to_string())
    print("\nFRIEDMAN\n", pd.DataFrame(fr).round(4).to_string(index=False))
    print("\nWILCOXON (Holm)\n", pd.DataFrame(wx).round(4).to_string(index=False))
    print("\nPRUEBA\n", prueba.set_index("Modelo").drop(columns="Pliegue").round(3).to_string())
    print("\nDIEBOLD-MARIANO (Holm)\n", pd.DataFrame(dmf).round(4).to_string(index=False))
    print("\nVENTANAS (>= 3 dias)\n", vent)


if __name__ == "__main__":
    main()
