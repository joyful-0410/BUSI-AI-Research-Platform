$ErrorActionPreference = 'Stop'
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
Write-Host '請依照你的電腦環境安裝 PyTorch / torchvision。若使用 NVIDIA GPU，請至 https://pytorch.org/get-started/locally/ 選擇對應 CUDA 指令。' -ForegroundColor Yellow
pip install -r requirements.txt
