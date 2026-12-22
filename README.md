# Verificación de firmas con una red siamesa

Trabajo final de Aprendizaje Profundo (AAP), Jorge Carrasco Facundo.

La red recibe dos firmas y decide si son de la misma persona según la distancia entre sus embeddings. Se entrena con CEDAR (55 firmantes, 24 firmas genuinas y 24 falsificaciones de cada uno), con 35 firmantes para entrenar, 10 para validación y 10 para test.

## Uso

Hace falta [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python -m firmas.datos
uv run python -m firmas.entrenar configs/resnet18_contrastiva.yaml
uv run python -m firmas.figuras
uv run python -m firmas.video runs/resnet18_contrastiva
uv run pytest
```

`ejecutar_todo.ps1` lanza los cinco experimentos, las figuras y el vídeo. Los resultados se guardan en `runs/`.

## Código

- `configs/`: un archivo por experimento; todos parten de `base.yaml`
- `src/firmas/datos.py`: descarga y partición del dataset
- `src/firmas/dataset.py`: preprocesado, aumentación, pares y tripletes
- `src/firmas/modelo.py`: SigNet, ResNet18 y pérdida contrastiva
- `src/firmas/entrenar.py` y `evaluar.py`: entrenamiento y métricas
- `src/firmas/figuras.py` y `video.py`: gráficas y vídeo de demostración

## Resultados en test

FAR y FRR se calculan con el umbral elegido en validación. La columna EER es la de falsificaciones hábiles.

| Experimento | AUC | EER | FAR | FRR |
|---|---|---|---|---|
| resnet18_congelada (sin entrenar) | 0.8511 | 23.18% | 18.52% | 28.44% |
| signet_contrastiva | 0.8652 | 23.30% | 36.65% | 11.85% |
| signet_contrastiva_sin_aug | 0.8170 | 27.36% | 21.16% | 32.21% |
| resnet18_contrastiva | 0.9533 | 12.75% | 26.42% | 4.09% |
| resnet18_triplete | 0.8717 | 22.41% | 38.51% | 7.86% |

Entrenado con una GTX 1650 Ti de 4 GB.

He usado Claude como ayuda para desarrollar el código.
