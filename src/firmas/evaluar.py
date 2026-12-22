"""Uso: python -m firmas.evaluar runs/<experimento>"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from firmas.comun import cargar_config, dispositivo, guardar_json
from firmas.dataset import cargar_datos, pares_evaluacion
from firmas.modelo import construir_modelo


@torch.no_grad()
def calcular_embeddings(modelo, imagenes, indices, disp, batch=64):
    modelo.eval()
    emb = {}
    for k in range(0, len(indices), batch):
        lote = indices[k:k + batch]
        x = torch.stack([imagenes.tensor(i) for i in lote]).to(disp)
        emb.update(zip(lote, modelo(x).cpu()))
    return emb


def calcular_eer(y, d):
    """Devuelve el EER y el umbral de distancia en el que se alcanza."""
    fpr, tpr, umbrales = roc_curve(y, -d)
    fnr = 1 - tpr
    k = np.argmin(np.abs(fnr - fpr))
    return float((fpr[k] + fnr[k]) / 2), float(-umbrales[k])


def metricas(y, d, umbral=None):
    y, d = np.asarray(y), np.asarray(d)
    eer, umbral_eer = calcular_eer(y, d)
    if umbral is None:
        umbral = umbral_eer
    acepta = d <= umbral
    far = float(acepta[y == 0].mean())
    frr = float((~acepta[y == 1]).mean())
    return {
        "auc": float(roc_auc_score(y, -d)),
        "eer": eer,
        "umbral": umbral,
        "far": far,
        "frr": frr,
        "accuracy": float((acepta == (y == 1)).mean()),
        "accuracy_balanceada": 1 - (far + frr) / 2,
        "pares": len(y),
    }


def evaluar_particion(modelo, imagenes, firmantes, disp, umbral=None):
    pares = pares_evaluacion(imagenes.indice, firmantes)
    emb = calcular_embeddings(modelo, imagenes, sorted(set(pares.i) | set(pares.j)), disp)
    e1 = torch.stack([emb[i] for i in pares.i])
    e2 = torch.stack([emb[j] for j in pares.j])
    pares["distancia"] = (e1 - e2).norm(dim=1).numpy()

    habiles = pares[pares.tipo != "aleatoria"]
    aleatorias = pares[pares.tipo != "habil"]
    res = {"habil": metricas(habiles.y, habiles.distancia, umbral)}
    res["aleatoria"] = metricas(aleatorias.y, aleatorias.distancia, res["habil"]["umbral"])
    return res, pares


def evaluar_run(carpeta):
    carpeta = Path(carpeta)
    cfg = cargar_config(carpeta / "config.yaml")
    disp = dispositivo()
    imagenes, particion = cargar_datos(cfg)
    modelo = construir_modelo(cfg).to(disp)
    if cfg["entrenamiento"]["entrenar"]:
        modelo.load_state_dict(torch.load(carpeta / "mejor.pt", map_location=disp))

    # El umbral se elige en validación y se usa tal cual en test
    val, _ = evaluar_particion(modelo, imagenes, particion["val"], disp)
    umbral = val["habil"]["umbral"]
    test, pares = evaluar_particion(modelo, imagenes, particion["test"], disp, umbral)

    pares["ruta_i"] = imagenes.indice.ruta.values[pares.i]
    pares["ruta_j"] = imagenes.indice.ruta.values[pares.j]
    pares.to_csv(carpeta / "pares_test.csv", index=False)

    por_firmante = []
    for f, g in pares[pares.tipo != "aleatoria"].groupby("firmante"):
        m = metricas(g.y, g.distancia, umbral)
        por_firmante.append({"firmante": f, "eer": m["eer"], "far": m["far"], "frr": m["frr"], "auc": m["auc"]})
    pd.DataFrame(por_firmante).to_csv(carpeta / "test_por_firmante.csv", index=False)

    resultado = {"umbral_val": umbral, "val": val, "test": test}
    guardar_json(resultado, carpeta / "metricas_test.json")
    return resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("carpeta")
    r = evaluar_run(parser.parse_args().carpeta)
    t = r["test"]["habil"]
    print(f"Test: AUC {t['auc']:.4f}, EER {t['eer']:.2%}, FAR {t['far']:.2%}, FRR {t['frr']:.2%}, "
          f"umbral {r['umbral_val']:.3f}")
