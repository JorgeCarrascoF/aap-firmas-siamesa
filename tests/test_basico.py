import numpy as np
import pandas as pd
import torch
from PIL import Image

from firmas.comun import CONFIGS, cargar_config
from firmas.dataset import pares_evaluacion, preprocesar
from firmas.evaluar import metricas
from firmas.modelo import construir_modelo, perdida_contrastiva


def test_preprocesar_centra_y_respeta_tamano():
    arr = np.full((300, 500), 255, np.uint8)
    arr[100:120, 50:400] = 0
    salida = preprocesar(Image.fromarray(arr), 155, 220)
    assert salida.shape == (155, 220)
    assert salida.max() == 255 and salida[0, 0] == 0


def test_pares_evaluacion_protocolo_completo():
    filas = [{"firmante": f, "genuina": g, "muestra": m} for f in (1, 2) for g in (1, 0) for m in range(24)]
    pares = pares_evaluacion(pd.DataFrame(filas), [1, 2])
    por_tipo = pares.groupby("tipo").size()
    assert por_tipo["genuina"] == 2 * 276 and por_tipo["habil"] == 2 * 576 and por_tipo["aleatoria"] == 2 * 576


def test_metricas_separacion_perfecta():
    m = metricas([1, 1, 0, 0], [0.1, 0.2, 0.9, 1.0])
    assert m["auc"] == 1.0 and m["eer"] == 0.0 and m["far"] == 0.0 and m["frr"] == 0.0


def test_perdida_contrastiva():
    e = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    assert perdida_contrastiva(e, e, torch.ones(4), 1.0).item() < 1e-9
    assert perdida_contrastiva(e, e, torch.zeros(4), 1.0).item() > 0.0


def test_modelos_dan_embeddings_unitarios():
    for nombre in ("signet_contrastiva.yaml", "resnet18_contrastiva.yaml"):
        cfg = cargar_config(CONFIGS / nombre)
        cfg["modelo"]["preentrenado"] = False
        modelo = construir_modelo(cfg).eval()
        with torch.no_grad():
            e = modelo(torch.randn(2, 1, 155, 220))
        assert e.shape == (2, 128)
        assert torch.allclose(e.norm(dim=1), torch.ones(2), atol=1e-5)
