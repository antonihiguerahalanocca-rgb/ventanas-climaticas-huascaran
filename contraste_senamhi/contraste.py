# Contraste POWER (MERRA-2) vs estacion SENAMHI Recuay, 1981-2013
import sys, json
sys.stdout.reconfigure(encoding="utf-8")
import requests, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

est_csv, out_dir, z_est = sys.argv[1], sys.argv[2], float(sys.argv[3])
LAT, LON = -9.72919, -77.45365
url = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M_MAX,T2M_MIN,PRECTOTCORR"
       f"&community=RE&latitude={LAT}&longitude={LON}&start=19810101&end=20131031&format=JSON")
r = requests.get(url, timeout=180); r.raise_for_status(); j = r.json()
z_celda = j["geometry"]["coordinates"][2]
p = pd.DataFrame(j["properties"]["parameter"]); p.index = pd.to_datetime(p.index, format="%Y%m%d")
p = p.replace(-999, np.nan)
p.to_csv(f"{out_dir}/power_recuay.csv")
ajuste = -6.5 * (z_est - z_celda) / 1000
print(f"elev celda POWER: {z_celda:.2f} m | elev estacion: {z_est:.0f} m | ajuste: {ajuste:+.2f} °C")

e = pd.read_csv(est_csv, index_col=0, parse_dates=True).loc["1981-01-01":"2013-10-31"]
d = e.join(p, how="inner")
d["TMAX_P"] = d.T2M_MAX + ajuste; d["TMIN_P"] = d.T2M_MIN + ajuste

def met(o, s):
    m = pd.concat([o, s], axis=1).dropna(); o, s = m.iloc[:, 0], m.iloc[:, 1]
    return {"n": len(m), "media_est": o.mean(), "media_power": s.mean(), "sesgo": (s - o).mean(),
            "MAE": (s - o).abs().mean(), "RMSE": np.sqrt(((s - o) ** 2).mean()),
            "rho_s": o.corr(s, method="spearman")}
res = {}
res["Tmax diaria (sin ajuste)"] = met(d.TMAX_C, d.T2M_MAX)
res["Tmax diaria (con ajuste)"] = met(d.TMAX_C, d.TMAX_P)
res["Tmin diaria (sin ajuste)"] = met(d.TMIN_C, d.T2M_MIN)
res["Tmin diaria (con ajuste)"] = met(d.TMIN_C, d.TMIN_P)
res["Precipitacion diaria"] = met(d.PRECIP_mm, d.PRECTOTCORR)
# anomalias diarias (quitando el ciclo anual medio de cada fuente): mide si siguen las variaciones dia a dia
for a, b, nom in [("TMAX_C", "TMAX_P", "Tmax"), ("TMIN_C", "TMIN_P", "Tmin")]:
    sub = d[[a, b]].dropna()
    an = sub - sub.groupby(sub.index.dayofyear).transform("mean")
    res[f"Anomalia {nom} diaria"] = {"n": len(an), "rho_s": an[a].corr(an[b], method="spearman")}
# mensual
mens = d[["PRECIP_mm", "PRECTOTCORR"]].dropna().resample("MS").agg(["sum", "count"])
ok = mens[("PRECIP_mm", "count")] >= 25
pm = pd.DataFrame({"est": mens[("PRECIP_mm", "sum")][ok], "pow": mens[("PRECTOTCORR", "sum")][ok]})
res["Precipitacion mensual"] = met(pm.est, pm["pow"])
for nom, (a, b) in {"Tmax mensual": ("TMAX_C", "TMAX_P"), "Tmin mensual": ("TMIN_C", "TMIN_P")}.items():
    mm = d[[a, b]].dropna().resample("MS").mean().dropna()
    res[nom] = met(mm[a], mm[b])
# dias secos (< 1 mm): coincidencia de la clasificacion, clave para U_p
sec = d[["PRECIP_mm", "PRECTOTCORR"]].dropna() < 1
res["Dia seco (<1 mm) coincidencia %"] = {"n": len(sec), "valor": (sec.PRECIP_mm == sec.PRECTOTCORR).mean() * 100,
                                          "secos_est_%": sec.PRECIP_mm.mean() * 100, "secos_power_%": sec.PRECTOTCORR.mean() * 100}
print(pd.DataFrame(res).T.round(3).to_string())

# ciclo anual
cic = d.groupby(d.index.month)[["TMAX_C", "TMAX_P", "TMIN_C", "TMIN_P"]].mean()
cicp = pm.groupby(pm.index.month).mean()
print(cic.round(2).to_string()); print(cicp.round(1).to_string())
json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in res.items()} | {"z_celda": z_celda, "ajuste": ajuste},
          open(f"{out_dir}/metricas.json", "w"), indent=1, ensure_ascii=False)

plt.rcParams.update({"font.family": "serif", "font.size": 10})
meses = ["E", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, (o, s, t) in zip(ax[:2], [("TMAX_C", "TMAX_P", "(a) Temperatura máxima (°C)"), ("TMIN_C", "TMIN_P", "(b) Temperatura mínima (°C)")]):
    a.plot(range(12), cic[o], "o-", color="black", label="Estación Recuay (SENAMHI)")
    a.plot(range(12), cic[s], "s--", color="#2171b5", label="POWER ajustado a la estación")
    a.set_title(t); a.set_xticks(range(12)); a.set_xticklabels(meses)
ax[2].bar(np.arange(12) - .2, cicp.est, .4, color="black", label="Estación Recuay (SENAMHI)")
ax[2].bar(np.arange(12) + .2, cicp["pow"], .4, color="#2171b5", label="POWER")
ax[2].set_title("(c) Precipitación mensual (mm)"); ax[2].set_xticks(range(12)); ax[2].set_xticklabels(meses)
ax[0].legend(frameon=False, fontsize=8); ax[2].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(f"{out_dir}/contraste_recuay.png", dpi=300); plt.close()
print("figura ok")
