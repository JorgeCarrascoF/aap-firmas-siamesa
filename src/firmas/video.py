"""Uso: python -m firmas.video runs/<experimento> [--pares 12] [--segundos 3]"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from firmas.comun import DATOS, RAIZ, leer_json

ANCHO, ALTO, FPS = 1280, 720, 25
AZUL, NARANJA, NEGRO, GRIS = (37, 125, 224), (244, 114, 48), (25, 25, 25), (102, 102, 102)


def fuente(tam):
    try:
        return ImageFont.truetype("arial.ttf", tam)
    except OSError:
        return ImageFont.load_default(tam)


def elegir_pares(pares, umbral, n, semilla):
    """Mitad genuinos y mitad falsos, con aproximadamente un error del modelo de cada seis."""
    pares = pares[pares.tipo != "aleatoria"]
    acierto = (pares.distancia <= umbral) == (pares.y == 1)
    errores = pares[~acierto]
    genuinos = pares[acierto & (pares.y == 1)]
    falsos = pares[acierto & (pares.y == 0)]
    n_err = min(len(errores), max(1, n // 6))
    n_gen = (n - n_err) // 2
    n_fal = n - n_err - n_gen
    elegidos = pd.concat([
        genuinos.sample(min(len(genuinos), n_gen), random_state=semilla),
        falsos.sample(min(len(falsos), n_fal), random_state=semilla),
        errores.sample(n_err, random_state=semilla),
    ])
    return elegidos.iloc[np.random.default_rng(semilla).permutation(len(elegidos))]


def fotograma(par, umbral, d_max, titulo):
    img = Image.new("RGB", (ANCHO, ALTO), "white")
    dib = ImageDraw.Draw(img)
    dib.text((60, 36), "Verificación de firmas con una red siamesa", font=fuente(34), fill=NEGRO)
    dib.text((60, 82), titulo, font=fuente(20), fill=GRIS)

    for x, ruta, rotulo in [(60, par.ruta_i, "Referencia (genuina)"), (680, par.ruta_j, "Firma a verificar")]:
        dib.text((x, 140), rotulo, font=fuente(22), fill=NEGRO)
        firma = Image.open(DATOS / ruta).convert("L")
        img.paste(ImageOps.pad(firma, (540, 300), color=255), (x, 180))
        dib.rectangle((x - 2, 178, x + 542, 482), outline=GRIS, width=2)

    acepta = par.distancia <= umbral
    color = AZUL if acepta else NARANJA
    x0, largo = 60, 1160
    x_dist = x0 + largo * min(par.distancia / d_max, 1)
    x_umbral = x0 + largo * min(umbral / d_max, 1)
    dib.text((x0, 510), f"Distancia: {par.distancia:.3f}", font=fuente(22), fill=NEGRO)
    dib.rectangle((x0, 560, x0 + largo, 578), fill=(235, 235, 235))
    dib.rectangle((x0, 560, x_dist, 578), fill=color)
    dib.line((x_umbral, 550, x_umbral, 588), fill=NEGRO, width=3)
    dib.text((x_umbral + 6, 584), f"umbral {umbral:.2f}", font=fuente(16), fill=GRIS)

    genuina = par.y == 1
    decision = "genuina" if acepta else "falsa"
    realidad = "genuina" if genuina else "falsa"
    dib.text((60, 630), f"Modelo: {decision}", font=fuente(28), fill=color)
    dib.text((60, 672), f"Realidad: {realidad} ({'acierto' if acepta == genuina else 'ERROR'})",
             font=fuente(22), fill=NEGRO)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("carpeta", type=Path)
    parser.add_argument("--pares", type=int, default=12)
    parser.add_argument("--segundos", type=float, default=3.0)
    parser.add_argument("--semilla", type=int, default=0)
    args = parser.parse_args()

    run = args.carpeta
    pares = pd.read_csv(run / "pares_test.csv")
    umbral = leer_json(run / "metricas_test.json")["umbral_val"]
    elegidos = elegir_pares(pares, umbral, args.pares, args.semilla)
    d_max = max(pares.distancia.quantile(0.99), umbral * 1.5)

    salida = RAIZ / "videos" / f"{run.name}.mp4"
    salida.parent.mkdir(exist_ok=True)
    video = cv2.VideoWriter(str(salida), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (ANCHO, ALTO))
    for k, par in enumerate(elegidos.itertuples(), 1):
        titulo = f"{run.name}, firmante {par.firmante}, par {k} de {len(elegidos)}"
        frame = fotograma(par, umbral, d_max, titulo)
        for _ in range(int(args.segundos * FPS)):
            video.write(frame)
    video.release()
    print(f"Vídeo guardado en {salida}")


if __name__ == "__main__":
    main()
