"""检查环境及一次真实 CUDA 运算，不训练模型。"""
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch

info = {"python": platform.python_version(), "executable": sys.executable,
        "torch": torch.__version__, "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available()}
info["driver"] = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
    text=True).strip()
if info["cuda_available"]:
    info["gpu"] = torch.cuda.get_device_name(0)
    info["vram_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    x = torch.tensor([[1., 2.], [3., 4.]], device="cuda")
    result = (x @ x).cpu()
    info["gpu_matmul"] = result.tolist()
    info["gpu_matmul_passed"] = torch.equal(result, torch.tensor([[7., 10.], [15., 22.]]))
else:
    info["gpu_matmul_passed"] = False
target = Path(__file__).resolve().parent / "reports" / "environment_check.json"
target.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(info, ensure_ascii=False, indent=2))
assert info["gpu_matmul_passed"], "GPU verification failed; inspect report before proceeding."
