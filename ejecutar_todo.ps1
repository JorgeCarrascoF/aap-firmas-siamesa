$ErrorActionPreference = "Stop"
uv sync
uv run python -m firmas.datos
$configs = "resnet18_congelada", "signet_contrastiva", "signet_contrastiva_sin_aug", "resnet18_contrastiva", "resnet18_triplete"
foreach ($c in $configs) { uv run python -m firmas.entrenar "configs/$c.yaml" }
uv run python -m firmas.figuras
uv run python -m firmas.video runs/resnet18_contrastiva
