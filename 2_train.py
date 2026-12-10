"""
2_train.py - Entrenamiento y evaluacion de los modelos
Lee ./data/huascaran_limpio.csv (generado por 1_setup_data.py), entrena LSTM y GRU,
las compara con persistencia, climatologia y Chronos (zero-shot) y guarda todo en ./outputs/.

Limite de recursos (reglamento): como maximo LIMITE_RAM_GB de RAM y LIMITE_VRAM_GB de VRAM
(por debajo de la Quadro P2000 de 5 GB y de los 62 GB de RAM del equipo del profesor).

Uso:  python3 2_train.py                # todo
      python3 2_train.py --sin-chronos  # omite Chronos (mas rapido, sin descargar el modelo)
"""
import argparse
import os
import random
import resource
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

# ---------------- Configuracion ----------------
PROYECTO = Path(__file__).resolve().parent
DATA = PROYECTO / "data" / "huascaran_limpio.csv"
OUT = PROYECTO / "outputs"
LIMITE_RAM_GB = 8.0
LIMITE_VRAM_GB = 4.0
HILOS_CPU = min(8, os.cpu_count() or 1)

SEMILLA = 42
ENTRADA = ["T2M", "T2M_MIN", "WS10M", "PRECTOTCORR", "PS", "RH2M"]
SALIDA = ["T2M_MIN", "WS10M", "PRECTOTCORR"]      # lo necesario para decidir la ventana
PASOS = 14                                        # dias de entrada
UNIDADES, DROPOUT = 32, 0.2
EPOCAS_MAX, PACIENCIA, LOTE, LR = 100, 8, 64, 1e-3
U_P = 1.0                                         # mm/dia (dia seco, ETCCDI)


# ---------------- Recursos ----------------
def ram_usada_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2   # Linux: KB -> GB


def configurar_recursos():
    torch.set_num_threads(HILOS_CPU)
    dispositivo = torch.device("cpu")
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda").sum().item()         # comprueba que la GPU sea compatible
            total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            torch.cuda.set_per_process_memory_fraction(min(1.0, LIMITE_VRAM_GB / total), 0)
            dispositivo = torch.device("cuda")
        except Exception as e:                                  # GPU antigua o sin soporte: CPU
            print(f"  GPU no utilizable ({e.__class__.__name__}); se usara CPU.")
    # RAM: se vigila la memoria residual maxima del proceso tras cada epoca (vigilar_ram);
    # VRAM: tope por fraccion de la GPU; CPU: tope de hilos (HILOS_CPU).
    return dispositivo


def vigilar_ram():
    if ram_usada_gb() > LIMITE_RAM_GB:
        sys.exit(f"Se supero el limite de RAM ({LIMITE_RAM_GB} GB). Entrenamiento detenido.")


def fijar_semilla(s=SEMILLA):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------- Datos ----------------
def preparar(df):
    n = len(df)
    i_tr, i_va = int(n * 0.8), int(n * 0.9)
    tr = df.iloc[:i_tr]
    # Umbrales por mes, calculados SOLO con entrenamiento (sin fuga de informacion)
    u_v = tr.groupby(tr.index.month)["WS10M"].quantile(0.90)
    u_t = tr.groupby(tr.index.month)["T2M_MIN"].quantile(0.10)

    def favorable(d, meses):
        return ((d["WS10M"].to_numpy() < u_v.loc[meses].to_numpy())
                & (d["PRECTOTCORR"].to_numpy() < U_P)
                & (d["T2M_MIN"].to_numpy() > u_t.loc[meses].to_numpy())).astype(np.float32)

    df = df.copy()
    df["F"] = favorable(df, df.index.month)
    tr, va, te = df.iloc[:i_tr], df.iloc[i_tr:i_va], df.iloc[i_va:]
    # Estandarizacion Z-score ajustada solo con entrenamiento
    mx, sx = tr[ENTRADA].mean(), tr[ENTRADA].std()
    my, sy = tr[SALIDA].mean(), tr[SALIDA].std()

    def secuencias(d):
        X = ((d[ENTRADA] - mx) / sx).to_numpy(np.float32)
        Y = ((d[SALIDA] - my) / sy).to_numpy(np.float32)
        F = d["F"].to_numpy(np.float32)
        idx = np.arange(PASOS, len(d))
        Xs = np.stack([X[i - PASOS:i] for i in idx])
        return torch.from_numpy(Xs), torch.from_numpy(Y[idx]), torch.from_numpy(F[idx])

    return dict(df=df, tr=tr, va=va, te=te, u_v=u_v, u_t=u_t, favorable=favorable,
                my=my, sy=sy, sec={k: secuencias(v) for k, v in (("tr", tr), ("va", va), ("te", te))})


# ---------------- Modelo ----------------
class Recurrente(nn.Module):
    """Capa recurrente (LSTM o GRU) con dos salidas: valores del dia siguiente y P(dia favorable)."""

    def __init__(self, tipo):
        super().__init__()
        celda = nn.LSTM if tipo == "LSTM" else nn.GRU
        self.rnn = celda(len(ENTRADA), UNIDADES, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.valores = nn.Linear(UNIDADES, len(SALIDA))
        self.favorable = nn.Linear(UNIDADES, 1)

    def forward(self, x):
        _, h = self.rnn(x)
        h = h[0] if isinstance(h, tuple) else h        # la LSTM devuelve (h, c)
        h = self.drop(h[-1])
        return self.valores(h), self.favorable(h).squeeze(-1)


def entrenar(tipo, sec, disp):
    fijar_semilla()
    m = Recurrente(tipo).to(disp)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()
    Xtr, Ytr, Ftr = sec["tr"]
    Xva, Yva, Fva = (t.to(disp) for t in sec["va"])
    mejor, mejor_estado, sin_mejora, hist = float("inf"), None, 0, []
    gen = torch.Generator().manual_seed(SEMILLA)
    for ep in range(1, EPOCAS_MAX + 1):
        m.train()
        orden = torch.randperm(len(Xtr), generator=gen)
        perdida = 0.0
        for i in range(0, len(orden), LOTE):
            b = orden[i:i + LOTE]
            x, y, f = Xtr[b].to(disp), Ytr[b].to(disp), Ftr[b].to(disp)
            pv, pf = m(x)
            loss = mse(pv, y) + bce(pf, f)
            opt.zero_grad(); loss.backward(); opt.step()
            perdida += loss.item() * len(b)
        m.eval()
        with torch.no_grad():
            pv, pf = m(Xva)
            val = (mse(pv, Yva) + bce(pf, Fva)).item()
        hist.append((perdida / len(Xtr), val))
        vigilar_ram()
        marca = ""
        if val < mejor - 1e-4:
            mejor, sin_mejora, marca = val, 0, " *"
            mejor_estado = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            sin_mejora += 1
        print(f"  {tipo} epoca {ep:3d} | perdida entrenamiento {hist[-1][0]:.4f} | validacion {val:.4f}{marca}")
        if sin_mejora >= PACIENCIA:
            print(f"  Parada temprana: la validacion no mejora hace {PACIENCIA} epocas.")
            break
    m.load_state_dict(mejor_estado)
    return m, hist


def predecir(m, X, disp):
    m.eval()
    with torch.no_grad():
        pv, pf = m(X.to(disp))
    return pv.cpu().numpy(), (torch.sigmoid(pf) > 0.5).cpu().numpy().astype(int)


def chronos_predicciones(df, inicio, disp):
    from chronos import ChronosPipeline
    if disp.type == "cuda":
        torch.cuda.empty_cache()
    pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small",
                                           device_map=disp.type, dtype=torch.float32)
    contexto, n, tam = 64, len(df), 32      # lotes pequenos para respetar el limite de VRAM
    pred = np.zeros((n - inicio, len(SALIDA)))
    for j, var in enumerate(SALIDA):
        serie = torch.tensor(df[var].to_numpy(), dtype=torch.float32)
        ctx = [serie[k - contexto:k] for k in range(inicio, n)]
        for b in range(0, len(ctx), tam):
            lote = ctx[b:b + tam]
            muestras = pipe.predict(lote, prediction_length=1)
            pred[b:b + len(lote), j] = muestras.median(dim=1).values[:, 0].numpy()
        print(f"  Chronos: {var} listo")
    return pred


# ---------------- Metricas ----------------
def metricas(y, yhat, f, fhat):
    fila = {}
    for j, var in enumerate(SALIDA):
        e = yhat[:, j] - y[:, j]
        fila[f"RMSE {var}"] = float(np.sqrt(np.mean(e ** 2)))
        fila[f"MAE {var}"] = float(np.mean(np.abs(e)))
        fila[f"R2 {var}"] = float(1 - np.sum(e ** 2) / np.sum((y[:, j] - y[:, j].mean()) ** 2))
    tp = int(((fhat == 1) & (f == 1)).sum()); fp = int(((fhat == 1) & (f == 0)).sum())
    fn = int(((fhat == 0) & (f == 1)).sum()); tn = int(((fhat == 0) & (f == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    fila.update({"Exactitud": (tp + tn) / len(f), "Precision": p, "Exhaustividad": r,
                 "F1": 2 * p * r / (p + r) if p + r else 0.0})
    return fila


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-chronos", action="store_true")
    args = ap.parse_args()
    if not DATA.exists():
        sys.exit("No existe ./data/huascaran_limpio.csv. Ejecute primero: python3 1_setup_data.py")
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    disp = configurar_recursos()
    nombre = torch.cuda.get_device_name(0) if disp.type == "cuda" else "CPU"
    print(f"Dispositivo: {nombre} | hilos CPU: {HILOS_CPU} | limites: RAM {LIMITE_RAM_GB} GB, "
          f"VRAM {LIMITE_VRAM_GB} GB")

    df = pd.read_csv(DATA, index_col=0, parse_dates=True)
    d = preparar(df)
    print(f"Datos: {len(df)} dias | favorables: {d['df']['F'].mean():.1%} | "
          f"entrenamiento {d['tr'].index.min().date()} a {d['tr'].index.max().date()}, "
          f"validacion hasta {d['va'].index.max().date()}, prueba hasta {d['te'].index.max().date()}")
    print(f"Secuencias de entrenamiento: {tuple(d['sec']['tr'][0].shape)}  (ejemplos, dias, variables)")

    te = d["te"]
    y_real = te[SALIDA].to_numpy()[PASOS:]
    f_real = te["F"].to_numpy()[PASOS:].astype(int)
    meses = te.index[PASOS:].month
    a_fav = lambda y: d["favorable"](pd.DataFrame(y, columns=SALIDA), meses).astype(int)
    desnorm = lambda y: y * d["sy"].to_numpy() + d["my"].to_numpy()

    filas, pred, historiales = [], {}, {}
    for tipo in ["LSTM", "GRU"]:
        print(f"\nEntrenando {tipo} ...")
        t = time.time()
        m, historiales[tipo] = entrenar(tipo, d["sec"], disp)
        yv, fc = predecir(m, d["sec"]["te"][0], disp)
        pred[tipo] = desnorm(yv)
        filas.append({"Modelo": tipo, **metricas(y_real, pred[tipo], f_real, fc),
                      "Epocas": len(historiales[tipo]), "Segundos": round(time.time() - t, 1)})
        torch.save(m.state_dict(), OUT / f"modelo_{tipo.lower()}.pt")

    pred["Persistencia"] = te[SALIDA].to_numpy()[PASOS - 1:-1]
    clim = d["tr"][SALIDA].groupby(d["tr"].index.day_of_year).mean()
    pred["Climatologia"] = clim.loc[te.index[PASOS:].day_of_year].to_numpy()
    referencias = ["Persistencia", "Climatologia"]
    if not args.sin_chronos:
        try:
            print("\nChronos (zero-shot) ...")
            pred["Chronos"] = chronos_predicciones(d["df"], len(df) - len(te) + PASOS, disp)
            referencias.append("Chronos")
        except Exception as e:
            print(f"  Chronos omitido: {e}")
    for r in referencias:
        filas.append({"Modelo": r, **metricas(y_real, pred[r], f_real, a_fav(pred[r]))})

    res = pd.DataFrame(filas).set_index("Modelo").round(3)
    res.to_csv(OUT / "metricas.csv")

    # Figuras
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, (tipo, h) in zip(ax, historiales.items()):
        h = np.array(h); a.plot(h[:, 0], label="Entrenamiento"); a.plot(h[:, 1], label="Validacion")
        a.set_title(f"Curva de aprendizaje {tipo}"); a.set_xlabel("Epoca"); a.set_ylabel("Perdida"); a.legend()
    plt.tight_layout(); plt.savefig(OUT / "curvas_aprendizaje.png", dpi=200); plt.close()
    j = SALIDA.index("WS10M"); fechas = te.index[PASOS:]
    plt.figure(figsize=(12, 4))
    plt.plot(fechas[-120:], y_real[-120:, j], color="black", label="Real")
    for nombre_m in pred:
        plt.plot(fechas[-120:], pred[nombre_m][-120:, j], alpha=.8, label=nombre_m)
    plt.plot(fechas[-120:], d["u_v"].loc[fechas[-120:].month].to_numpy(), "r--", label="Umbral de viento (P90 del mes)")
    plt.title("Velocidad del viento (m/s): real vs. predicho"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "viento_real_vs_predicho.png", dpi=200); plt.close()

    vram = torch.cuda.max_memory_allocated() / 1024 ** 3 if disp.type == "cuda" else 0.0
    resumen = (f"Dispositivo: {nombre}\nTiempo total: {time.time() - t0:.0f} s\n"
               f"RAM maxima usada: {ram_usada_gb():.2f} GB (limite {LIMITE_RAM_GB} GB)\n"
               f"VRAM maxima usada: {vram:.2f} GB (limite {LIMITE_VRAM_GB} GB)\n\n" + res.to_string())
    (OUT / "resumen.txt").write_text(resumen, encoding="utf-8")
    print("\n" + "=" * 70 + "\nRESULTADOS EN EL CONJUNTO DE PRUEBA\n" + "=" * 70)
    print(resumen)
    print(f"\nArchivos guardados en ./outputs/: {sorted(p.name for p in OUT.iterdir())}")


if __name__ == "__main__":
    main()
