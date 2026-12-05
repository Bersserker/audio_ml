"""Verify actual CUDA allocation, forward/backward computation and audio libraries."""
import json
import os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import torchaudio
import torchvision

if not torch.cuda.is_available():
    raise SystemExit(f'CUDA unavailable: torch={torch.__version__}, compiled CUDA={torch.version.cuda}. '
                     'Run outside the device-restricted sandbox with the CUDA uv environment.')
x = torch.randn(512, 512, device='cuda', requires_grad=True)
loss = (x @ x.T).square().mean()
loss.backward()
torch.cuda.synchronize()
assert x.is_cuda and x.grad.is_cuda and torch.isfinite(x.grad).all()
conv = torch.nn.Conv2d(1, 16, 3, padding=1).cuda()
wave_image = torch.randn(4, 1, 128, 256, device='cuda')
conv(wave_image).square().mean().backward()
torch.cuda.synchronize()
assert torch.isfinite(conv.weight.grad).all()
report = {'torch': torch.__version__, 'torchvision': torchvision.__version__, 'torchaudio': torchaudio.__version__,
          'compiled_cuda': torch.version.cuda, 'cuda_available': True,
          'gpu': torch.cuda.get_device_name(0),
          'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
          'forward_backward': 'passed', 'convolution_backward': 'passed', 'cudnn_version': torch.backends.cudnn.version()}
out = Path(__file__).resolve().parents[1] / 'artifacts/gpu_check.json'
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
