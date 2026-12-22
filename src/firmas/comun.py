import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
import yaml

RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "data"
RUNS = RAIZ / "runs"
CONFIGS = RAIZ / "configs"


def cargar_config(ruta):
    ruta = Path(ruta)
    with open(ruta, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "hereda" not in cfg:
        return cfg
    base = cargar_config(ruta.parent / cfg.pop("hereda"))
    for clave, valor in cfg.items():
        if isinstance(valor, dict):
            base[clave].update(valor)
        else:
            base[clave] = valor
    return base


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def entorno():
    info = {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        info["gpu"] = gpu.name
        info["memoria_gpu_mb"] = gpu.total_memory // 2**20
    return info


def guardar_json(datos, ruta):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)


def leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)
