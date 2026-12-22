"""Uso: python -m firmas.entrenar configs/signet_contrastiva.yaml [--epocas N]"""

import argparse
import time

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from firmas.comun import RUNS, cargar_config, dispositivo, entorno, fijar_semilla, guardar_json
from firmas.dataset import Pares, Tripletes, cargar_datos
from firmas.evaluar import evaluar_particion, evaluar_run
from firmas.modelo import construir_modelo, dimensiones, perdida_contrastiva


def calcular_perdida(modelo, lote, cfg, disp):
    margen = cfg["entrenamiento"]["margen"]
    lote = [t.to(disp) for t in lote]
    if cfg["entrenamiento"]["perdida"] == "triplete":
        a, p, n = modelo(torch.cat(lote)).chunk(3)
        return F.triplet_margin_loss(a, p, n, margin=margen)
    x1, x2, y = lote
    e1, e2 = modelo(torch.cat([x1, x2])).chunk(2)
    return perdida_contrastiva(e1, e2, y, margen)


def entrenar_epoca(modelo, dl, opt, cfg, disp):
    modelo.train()
    total = 0.0
    for lote in tqdm(dl, leave=False, disable=None):
        opt.zero_grad()
        loss = calcular_perdida(modelo, lote, cfg, disp)
        loss.backward()
        opt.step()
        total += loss.item() * len(lote[0])
    return total / len(dl.dataset)


@torch.no_grad()
def validar(modelo, dl, cfg, disp):
    modelo.eval()
    total = sum(calcular_perdida(modelo, lote, cfg, disp).item() * len(lote[0]) for lote in dl)
    return total / len(dl.dataset)


def entrenar(cfg):
    d, e = cfg["datos"], cfg["entrenamiento"]
    fijar_semilla(cfg["semilla"])
    disp = dispositivo()
    carpeta = RUNS / cfg["nombre"]
    carpeta.mkdir(parents=True, exist_ok=True)
    with open(carpeta / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    imagenes, particion = cargar_datos(cfg)
    modelo = construir_modelo(cfg)
    info = entorno()
    info["dispositivo"] = str(disp)
    info["parametros"] = sum(p.numel() for p in modelo.parameters())
    info["entrenables"] = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    info["dimensiones"] = dimensiones(modelo, d["alto"], d["ancho"])
    modelo.to(disp)
    print(f"{cfg['nombre']}: {info['parametros']:,} parámetros en {disp}")

    if not e["entrenar"]:
        guardar_json(info, carpeta / "entorno.json")
        return evaluar_run(carpeta)

    clase = Tripletes if e["perdida"] == "triplete" else Pares
    n = d["pares_por_epoca"]
    ds_train = clase(imagenes, particion["train"], n, d["prop_positivos"], d["prob_falsa_habil"],
                     d["aumentar"], cfg["semilla"])
    ds_val = clase(imagenes, particion["val"], n // 4, d["prop_positivos"], d["prob_falsa_habil"],
                   False, cfg["semilla"] + 10_000)
    dl_train = DataLoader(ds_train, batch_size=e["batch"], shuffle=True, num_workers=e["num_workers"])
    dl_val = DataLoader(ds_val, batch_size=e["batch"], num_workers=e["num_workers"])

    opt = torch.optim.AdamW(modelo.parameters(), lr=e["lr"], weight_decay=e["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, e["epocas"])

    historial = []
    mejor_eer, mejor_epoca = float("inf"), 0
    inicio = time.time()
    for epoca in range(1, e["epocas"] + 1):
        ds_train.fijar_epoca(epoca)
        lr = opt.param_groups[0]["lr"]
        loss_train = entrenar_epoca(modelo, dl_train, opt, cfg, disp)
        loss_val = validar(modelo, dl_val, cfg, disp)
        val = evaluar_particion(modelo, imagenes, particion["val"], disp)[0]["habil"]
        sched.step()

        historial.append({"epoca": epoca, "loss_train": loss_train, "loss_val": loss_val,
                          "eer_val": val["eer"], "auc_val": val["auc"], "lr": lr,
                          "segundos": round(time.time() - inicio, 1)})
        pd.DataFrame(historial).to_csv(carpeta / "historial.csv", index=False)
        print(f"época {epoca}: loss {loss_train:.4f}, val {loss_val:.4f}, "
              f"EER val {val['eer']:.2%}, AUC val {val['auc']:.4f}")

        if val["eer"] < mejor_eer:
            mejor_eer, mejor_epoca = val["eer"], epoca
            torch.save(modelo.state_dict(), carpeta / "mejor.pt")
        elif epoca - mejor_epoca >= e["paciencia"]:
            print(f"Early stopping en la época {epoca}")
            break

    info["segundos_entrenamiento"] = round(time.time() - inicio, 1)
    info["epocas_realizadas"] = epoca
    info["mejor_epoca"] = mejor_epoca
    if disp.type == "cuda":
        info["memoria_gpu_pico_mb"] = torch.cuda.max_memory_allocated() // 2**20
    guardar_json(info, carpeta / "entorno.json")
    return evaluar_run(carpeta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--epocas", type=int)
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    if args.epocas:
        cfg["entrenamiento"]["epocas"] = args.epocas
    t = entrenar(cfg)["test"]["habil"]
    print(f"Test: AUC {t['auc']:.4f}, EER {t['eer']:.2%}, FAR {t['far']:.2%}, FRR {t['frr']:.2%}")


if __name__ == "__main__":
    main()
