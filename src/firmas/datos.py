"""Descarga CEDAR, guarda las imágenes en data/ y reparte los firmantes en train, val y test."""

import io
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image

from firmas.comun import CONFIGS, DATOS, cargar_config, guardar_json
from firmas.dataset import preprocesar

URL = ("https://huggingface.co/datasets/1aurent/individuality-of-handwriting/resolve/main/"
       "data/train-00000-of-00001-b779f81d8fe806f7.parquet")


def descargar(destino):
    if destino.exists():
        return
    print("Descargando CEDAR (unos 250 MB)")
    temporal = destino.with_suffix(".part")
    urllib.request.urlretrieve(URL, temporal)
    temporal.rename(destino)


def extraer(parquet):
    filas = []
    for fila in pd.read_parquet(parquet).itertuples(index=False):
        genuina = int(fila.label) == 0
        firmante, muestra = int(fila.individual), int(fila.figure)
        ruta = DATOS / "cedar" / ("genuina" if genuina else "falsa") / f"{firmante:02d}_{muestra:02d}.png"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(io.BytesIO(fila.image["bytes"])).convert("L")
        if not ruta.exists():
            img.save(ruta)
        filas.append({
            "ruta": ruta.relative_to(DATOS).as_posix(),
            "firmante": firmante,
            "muestra": muestra,
            "genuina": int(genuina),
            "ancho": img.width,
            "alto": img.height,
        })
    indice = pd.DataFrame(filas).sort_values(["firmante", "genuina", "muestra"])
    indice.to_csv(DATOS / "indice.csv", index=False)
    return indice


def particionar(firmantes, n_val, n_test, semilla):
    orden = np.random.default_rng(semilla).permutation(sorted(firmantes)).tolist()
    return {
        "test": sorted(orden[:n_test]),
        "val": sorted(orden[n_test:n_test + n_val]),
        "train": sorted(orden[n_test + n_val:]),
    }


def media_desviacion(rutas, alto, ancho):
    imagenes = [preprocesar(Image.open(DATOS / r), alto, ancho) for r in rutas]
    pila = np.stack(imagenes).astype(np.float32) / 255.0
    return float(pila.mean()), float(pila.std())


def main():
    cfg = cargar_config(CONFIGS / "base.yaml")
    d = cfg["datos"]
    DATOS.mkdir(exist_ok=True)
    parquet = DATOS / "cedar.parquet"
    descargar(parquet)
    indice = extraer(parquet)

    particion = particionar(indice.firmante.unique(), d["n_val"], d["n_test"], cfg["semilla"])
    rutas_train = indice[indice.firmante.isin(particion["train"])].ruta
    media, desviacion = media_desviacion(rutas_train, d["alto"], d["ancho"])
    particion.update({"semilla": cfg["semilla"], "media": media, "desviacion": desviacion})
    guardar_json(particion, DATOS / "particion.json")

    estadisticas = {
        "imagenes": len(indice),
        "firmantes": int(indice.firmante.nunique()),
        "genuinas": int(indice.genuina.sum()),
        "falsificaciones": int((1 - indice.genuina).sum()),
        "ancho": indice.ancho.describe().round(1).to_dict(),
        "alto": indice.alto.describe().round(1).to_dict(),
        "firmantes_por_particion": {k: len(particion[k]) for k in ("train", "val", "test")},
    }
    guardar_json(estadisticas, DATOS / "estadisticas.json")
    print(f"{len(indice)} imágenes, firmantes: {estadisticas['firmantes_por_particion']}")
    print(f"Media {media:.4f}, desviación {desviacion:.4f}")


if __name__ == "__main__":
    main()
