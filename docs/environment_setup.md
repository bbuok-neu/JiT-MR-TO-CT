# Environment Setup

This project uses the JiT README environment as the base, but installs packages with pip.
The archived `monai-generative` package is not used. `DiffusionModelUNet` and `ControlNet` are imported from current MONAI:

```python
from monai.networks.nets import DiffusionModelUNet, ControlNet
```

## Create Environment

```powershell
conda create -n jit python=3.10 pip -y
conda activate jit
```

If network access is unstable, use the local proxy:

```powershell
$env:HTTP_PROXY="http://127.0.0.1:7897"
$env:HTTPS_PROXY="http://127.0.0.1:7897"
```

Avoid mixing packages from the user site:

```powershell
$env:PYTHONNOUSERSITE="1"
```

## Install Packages

Install JiT/PyTorch requirements with pip:

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --force-reinstall --no-deps numpy==1.26.4
python -m pip install opencv-python==4.11.0.86 timm==0.9.12 tensorboard==2.10.0 einops==0.8.1 gdown==5.2.0 scipy
python -m pip install git+https://github.com/LTH14/torch-fidelity.git@master
```

Install MONAI dev without dependencies so it does not replace the JiT PyTorch version:

```powershell
python -m pip install --no-deps git+https://github.com/Project-MONAI/MONAI.git@dev
```

Current verified versions on this machine:

```text
torch 2.5.1+cu124
torchvision 0.20.1+cu124
numpy 1.26.4
monai 1.5.2+122.g586dea15
CUDA available: True
```

## Verification

```powershell
python -c "import torch, torchvision, numpy, monai; from monai.networks.nets import DiffusionModelUNet, ControlNet; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torchvision.__version__); print(numpy.__version__); print(monai.__version__); print('MONAI nets OK')"
```

Note: MONAI dev currently declares `torch>=2.8.0` in package metadata. For this project we keep JiT's `torch==2.5.1+cu124` and install MONAI with `--no-deps`; the required MONAI network classes import successfully under this configuration.