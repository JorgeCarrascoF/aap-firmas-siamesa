"""Uso: python -m firmas.figuras [runs/a runs/b ...]   (por defecto, todos los de runs/)"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_curve

from firmas.comun import DATOS, RUNS, leer_json

SALIDA = RUNS / "figuras"


def guardar(fig, nombre):
    fig.savefig(SALIDA / nombre, dpi=200, bbox_inches="tight")
    plt.close(fig)


def mostrar_firma(ax, ruta):
    ax.imshow(Image.open(DATOS / ruta), cmap="gray")
    ax.set_xticks([])
    ax.set_yticks([])


def muestras_dataset(firmantes=(1, 2, 3), n=4):
    indice = pd.read_csv(DATOS / "indice.csv")
    grupos = [(f, g) for f in firmantes for g in (1, 0)]
    fig, ejes = plt.subplots(len(grupos), n, figsize=(n * 2.6, len(grupos) * 1.3))
    for fila, (f, genuina) in zip(ejes, grupos):
        rutas = indice[(indice.firmante == f) & (indice.genuina == genuina)].ruta
        for ax, ruta in zip(fila, rutas):
            mostrar_firma(ax, ruta)
        fila[0].set_ylabel(f"F{f} {'genuina' if genuina else 'falsa'}", fontsize=9)
    fig.suptitle("Firmas genuinas y falsificaciones de CEDAR")
    guardar(fig, "muestras_dataset.png")


def curvas(run):
    h = pd.read_csv(run / "historial.csv")
    mejor = h.loc[h.eer_val.idxmin()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.plot(h.epoca, h.loss_train, label="train")
    ax1.plot(h.epoca, h.loss_val, label="validación")
    ax1.set(title="Pérdida", xlabel="época")
    ax1.legend()
    ax2.plot(h.epoca, h.eer_val * 100, color="C1")
    ax2.plot(mejor.epoca, mejor.eer_val * 100, "o", color="C1",
             label=f"mejor: época {int(mejor.epoca)}, EER {mejor.eer_val:.1%}")
    ax2.set(title="EER de validación (%)", xlabel="época")
    ax2.legend()
    fig.suptitle(run.name)
    guardar(fig, f"curvas_{run.name}.png")


def roc(runs):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for run in runs:
        p = pd.read_csv(run / "pares_test.csv")
        p = p[p.tipo != "aleatoria"]
        fpr, tpr, _ = roc_curve(p.y, -p.distancia)
        eer = leer_json(run / "metricas_test.json")["test"]["habil"]["eer"]
        ax.plot(fpr, tpr, label=f"{run.name} (EER {eer:.1%})")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set(title="ROC en test", xlabel="FAR", ylabel="1 - FRR")
    ax.legend(fontsize=8, loc="lower right")
    guardar(fig, "roc_test.png")


def histograma_distancias(run):
    p = pd.read_csv(run / "pares_test.csv")
    umbral = leer_json(run / "metricas_test.json")["umbral_val"]
    bins = np.linspace(0, p.distancia.max(), 50)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for tipo, nombre in [("genuina", "genuina"), ("habil", "falsificación hábil"), ("aleatoria", "otro firmante")]:
        ax.hist(p[p.tipo == tipo].distancia, bins=bins, alpha=0.55, density=True, label=nombre)
    ax.axvline(umbral, color="black", linestyle="--", label=f"umbral {umbral:.2f}")
    ax.set(title=f"Distancias en test ({run.name})", xlabel="distancia", ylabel="densidad")
    ax.legend(fontsize=8)
    guardar(fig, f"distancias_{run.name}.png")


def errores(run, n=4):
    p = pd.read_csv(run / "pares_test.csv")
    umbral = leer_json(run / "metricas_test.json")["umbral_val"]
    aceptadas = p[(p.tipo == "habil") & (p.distancia <= umbral)].nsmallest(n, "distancia")
    rechazadas = p[(p.tipo == "genuina") & (p.distancia > umbral)].nlargest(n, "distancia")
    peores = pd.concat([aceptadas, rechazadas])
    if peores.empty:
        return
    fig, ejes = plt.subplots(len(peores), 2, figsize=(6, len(peores) * 1.4), squeeze=False)
    for (ax1, ax2), par in zip(ejes, peores.itertuples()):
        mostrar_firma(ax1, par.ruta_i)
        mostrar_firma(ax2, par.ruta_j)
        titulo = "Genuina rechazada" if par.y == 1 else "Falsa aceptada"
        ax1.set_ylabel(f"{titulo}\nd = {par.distancia:.2f}", fontsize=8)
    ejes[0, 0].set_title("referencia", fontsize=9)
    ejes[0, 1].set_title("consultada", fontsize=9)
    fig.suptitle(f"Peores errores en test (umbral {umbral:.2f})", fontsize=11)
    guardar(fig, f"errores_{run.name}.png")


def resumen(runs):
    columnas = ["experimento", "parámetros", "AUC", "EER hábil", "FAR", "FRR", "EER aleatoria",
                "mejor época", "minutos"]
    lineas = ["| " + " | ".join(columnas) + " |", "|" + "---|" * len(columnas)]
    for run in runs:
        info = leer_json(run / "entorno.json")
        test = leer_json(run / "metricas_test.json")["test"]
        t = test["habil"]
        fila = [run.name, f"{info['parametros']:,}", f"{t['auc']:.4f}", f"{t['eer']:.2%}", f"{t['far']:.2%}",
                f"{t['frr']:.2%}", f"{test['aleatoria']['eer']:.2%}", str(info.get("mejor_epoca", "-")),
                f"{info.get('segundos_entrenamiento', 0) / 60:.1f}"]
        lineas.append("| " + " | ".join(fila) + " |")
    texto = "\n".join(lineas) + "\n"
    (SALIDA / "resumen.md").write_text(texto, encoding="utf-8")
    print(texto)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", type=Path)
    runs = parser.parse_args().runs or sorted(p.parent for p in RUNS.glob("*/metricas_test.json"))
    SALIDA.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})
    muestras_dataset()
    for run in runs:
        if (run / "historial.csv").exists():
            curvas(run)
        histograma_distancias(run)
        errores(run)
    roc(runs)
    resumen(runs)


if __name__ == "__main__":
    main()
