import itertools

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import v2

from firmas.comun import DATOS, leer_json


def umbral_otsu(arr):
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    w0 = np.cumsum(hist)
    w1 = total - w0
    medias = np.cumsum(hist * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        varianza = (medias[-1] * w0 - medias * total) ** 2 / (w0 * w1)
    return int(np.nanargmax(varianza))


def preprocesar(img, alto, ancho):
    """Quita el fondo, recorta la firma y la centra en una imagen de alto x ancho."""
    arr = np.asarray(ImageOps.invert(img.convert("L")))
    arr = np.where(arr > umbral_otsu(arr), arr, 0).astype(np.uint8)
    filas, cols = np.nonzero(arr)
    if len(filas):
        arr = arr[filas.min():filas.max() + 1, cols.min():cols.max() + 1]

    h, w = arr.shape
    escala = min(alto / h, ancho / w)
    h, w = max(1, round(h * escala)), max(1, round(w * escala))
    firma = np.asarray(Image.fromarray(arr).resize((w, h), Image.BILINEAR))
    lienzo = np.zeros((alto, ancho), dtype=np.uint8)
    y, x = (alto - h) // 2, (ancho - w) // 2
    lienzo[y:y + h, x:x + w] = firma
    return lienzo


class Imagenes:
    """Todas las imágenes preprocesadas en memoria (unos 90 MB)."""

    def __init__(self, indice, alto, ancho, media, desviacion):
        self.indice = indice
        self.media, self.desviacion = media, desviacion
        self.pila = np.stack([preprocesar(Image.open(DATOS / r), alto, ancho) for r in indice.ruta])

    def tensor(self, i):
        x = torch.from_numpy(self.pila[i]).float().div(255.0).unsqueeze(0)
        return (x - self.media) / self.desviacion


def cargar_datos(cfg):
    particion = leer_json(DATOS / "particion.json")
    imagenes = Imagenes(pd.read_csv(DATOS / "indice.csv"), cfg["datos"]["alto"], cfg["datos"]["ancho"],
                        particion["media"], particion["desviacion"])
    return imagenes, particion


class GrosorTrazo(torch.nn.Module):
    """Engrosa o adelgaza el trazo."""

    def forward(self, x):
        if torch.rand(1).item() < 0.5:
            return F.max_pool2d(x, 3, stride=1, padding=1)
        return -F.max_pool2d(-x, 3, stride=1, padding=1)


# Sin volteos: una firma volteada ya no es la firma de esa persona
AUMENTACION = v2.Compose([
    v2.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.9, 1.05), shear=5),
    v2.RandomApply([GrosorTrazo()], p=0.3),
])


def agrupar(indice, firmantes):
    """Índices de las firmas (genuinas, falsas) de cada firmante."""
    grupos = {}
    for f in firmantes:
        sub = indice[indice.firmante == f]
        grupos[f] = (sub.index[sub.genuina == 1].tolist(), sub.index[sub.genuina == 0].tolist())
    return grupos


class Pares(Dataset):
    """Pares aleatorios (x1, x2, y), con y = 1 si las dos son genuinas del mismo firmante."""

    def __init__(self, imagenes, firmantes, n, prop_pos, prob_habil, aumentar, semilla):
        self.imagenes = imagenes
        self.firmantes = firmantes
        self.grupos = agrupar(imagenes.indice, firmantes)
        self.n = n
        self.prop_pos = prop_pos
        self.prob_habil = prob_habil
        self.aumentar = aumentar
        self.semilla = semilla
        self.fijar_epoca(0)

    def fijar_epoca(self, epoca):
        rng = np.random.default_rng(self.semilla + epoca)
        self.items = [self.muestrear(rng) for _ in range(self.n)]

    def negativo(self, rng, f):
        if rng.random() < self.prob_habil:
            return int(rng.choice(self.grupos[f][1]))
        otro = rng.choice([g for g in self.firmantes if g != f])
        return int(rng.choice(self.grupos[otro][0]))

    def muestrear(self, rng):
        f = rng.choice(self.firmantes)
        genuinas = self.grupos[f][0]
        if rng.random() < self.prop_pos:
            i, j = rng.choice(genuinas, size=2, replace=False)
            return int(i), int(j), 1.0
        return int(rng.choice(genuinas)), self.negativo(rng, f), 0.0

    def cargar(self, i):
        x = self.imagenes.tensor(i)
        return AUMENTACION(x) if self.aumentar else x

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        i, j, y = self.items[k]
        return self.cargar(i), self.cargar(j), torch.tensor(y)


class Tripletes(Pares):
    """Tripletes (ancla, positivo, negativo)."""

    def muestrear(self, rng):
        f = rng.choice(self.firmantes)
        a, p = rng.choice(self.grupos[f][0], size=2, replace=False)
        return int(a), int(p), self.negativo(rng, f)

    def __getitem__(self, k):
        return tuple(self.cargar(i) for i in self.items[k])


def pares_evaluacion(indice, firmantes, semilla=0):
    """Todos los pares genuina-genuina y genuina-falsa de cada firmante, y tantos pares
    con genuinas de otros firmantes como pares genuina-falsa."""
    grupos = agrupar(indice, firmantes)
    rng = np.random.default_rng(semilla)
    filas = []
    for f, (genuinas, falsas) in grupos.items():
        filas += [(i, j, 1, "genuina", f) for i, j in itertools.combinations(genuinas, 2)]
        filas += [(i, j, 0, "habil", f) for i, j in itertools.product(genuinas, falsas)]
        otras = [i for g in grupos if g != f for i in grupos[g][0]]
        for _ in range(len(genuinas) * len(falsas)):
            filas.append((int(rng.choice(genuinas)), int(rng.choice(otras)), 0, "aleatoria", f))
    return pd.DataFrame(filas, columns=["i", "j", "y", "tipo", "firmante"])
