import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


def bloque(c_in, c_out, k, **kw):
    return [nn.Conv2d(c_in, c_out, k, bias=False, **kw), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]


class SigNet(nn.Module):
    """SigNet (Dey et al., 2017) con BatchNorm en lugar de LRN y un pooling adaptativo
    antes de la capa densa para reducir el número de parámetros."""

    def __init__(self, dim, stride_conv1, dropout):
        super().__init__()
        self.features = nn.Sequential(
            *bloque(1, 96, 11, stride=stride_conv1), nn.MaxPool2d(3, 2),
            *bloque(96, 256, 5, padding=2), nn.MaxPool2d(3, 2), nn.Dropout2d(dropout),
            *bloque(256, 384, 3, padding=1),
            *bloque(384, 256, 3, padding=1), nn.MaxPool2d(3, 2), nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d((4, 6)),
        )
        self.cabeza = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 6, 1024), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(1024, dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.cabeza(self.features(x))


class ResNetFirmas(nn.Module):
    def __init__(self, dim, preentrenado, congelar):
        super().__init__()
        self.red = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if preentrenado else None)
        if congelar:
            self.red.fc = nn.Identity()
            self.red.requires_grad_(False)
        else:
            self.red.fc = nn.Linear(512, dim)

    def forward(self, x):
        # ResNet espera 3 canales
        return self.red(x.expand(-1, 3, -1, -1))


class Siamesa(nn.Module):
    def __init__(self, red):
        super().__init__()
        self.red = red

    def forward(self, x):
        # Con norma 1, la distancia entre dos embeddings está entre 0 y 2
        return F.normalize(self.red(x), dim=1)


def construir_modelo(cfg):
    m = cfg["modelo"]
    if m["tipo"] == "signet":
        return Siamesa(SigNet(m["dim_embedding"], m["stride_conv1"], m["dropout"]))
    if m["tipo"] == "resnet18":
        return Siamesa(ResNetFirmas(m["dim_embedding"], m["preentrenado"], m["congelar"]))
    raise ValueError(f"Modelo desconocido: {m['tipo']}")


def perdida_contrastiva(e1, e2, y, margen):
    d = F.pairwise_distance(e1, e2)
    return (y * d.pow(2) + (1 - y) * F.relu(margen - d).pow(2)).mean() / 2


@torch.no_grad()
def dimensiones(modelo, alto, ancho):
    """Tamaño de la salida de cada capa."""
    filas = [("entrada", (1, alto, ancho))]

    def anotar(capa, entrada, salida):
        filas.append((type(capa).__name__, tuple(salida.shape[1:])))

    tipos = (nn.Conv2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.Linear)
    hooks = [m.register_forward_hook(anotar) for m in modelo.modules() if isinstance(m, tipos)]
    modelo(torch.zeros(1, 1, alto, ancho))
    for h in hooks:
        h.remove()
    return filas
