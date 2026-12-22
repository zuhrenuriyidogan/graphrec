#!/usr/bin/env bash
# Linux sunucu ortamı (~/graphrec/venv). Sürümler Kaggle'daki olcum ortamıyla aynı (sonuclar/OLCUM_v1.8.md).
set -euo pipefail
cd "$HOME/graphrec"
[ -x venv/bin/python ] || python3 -m venv venv
V=venv/bin/python
$V -m pip install -q --upgrade pip
$V -m pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
$V -m pip install -q polars==1.35.2 numpy==2.1.3 scipy==1.16.3 implicit==0.7.3 optuna==5.1.0 \
    huggingface_hub==2.8.0 pytest==9.0.3 pyarrow
$V -c "import torch,polars,numpy,implicit; print('torch',torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
$V -m pip freeze > graphrec/requirements-lock-server.txt
echo ORTAM-TAMAM
