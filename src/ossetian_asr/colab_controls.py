"""Standard-library helpers for a restart-free, isolated Colab controls runtime."""

import json
import subprocess
import sys
from pathlib import Path


def stream_command(command, *, cwd=None, env=None):
    """Stream merged stdout/stderr and retain the original output on failure."""
    command = list(map(str, command))
    lines = []
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command, output="".join(lines))
    return "".join(lines)


def requirements(versions):
    # Do not import numerical packages into the notebook kernel before pip runs.
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError(f"This controls environment requires Python 3.13; got {sys.version}")
    acoustic = [f"{name}=={versions[name].split('+')[0]}" for name in (
        "torch", "transformers", "huggingface-hub", "safetensors", "numpy", "soundfile", "scipy")]
    return acoustic + ["kenlm-ex==0.2.1", "pygtrie==2.5.0", "hypothesis==6.155.0", "mlflow==3.18.1"]


SMOKE = '''
import json, sys
from importlib.metadata import version
import numpy as np
import torch, kenlm, mlflow, soundfile, scipy
from transformers import AutoProcessor, Wav2Vec2ForCTC
from pyctcdecode import build_ctcdecoder
from ossetian_asr.cv_controls import D3
decoder = build_ctcdecoder(["", "a", " "])
assert decoder.decode(np.array([[0., 10., 0.], [10., 0., 0.]], dtype=np.float32), beam_width=50) == "a"
decoder.cleanup()
print(json.dumps({"python": sys.version, "cuda_available": torch.cuda.is_available(),
                  "cuda_runtime": torch.version.cuda,
                  "versions": {n: version(n) for n in ("torch", "transformers", "huggingface-hub",
                      "safetensors", "numpy", "soundfile", "scipy", "pyctcdecode", "kenlm-ex", "mlflow")}}, indent=2))
'''


def install_environment(python, versions, *, cwd, env):
    """Install before importing; a fresh venv excludes Colab optional AV packages."""
    stream_command([python, "-m", "pip", "install", *requirements(versions)], cwd=cwd, env=env)
    # Historical pyctcdecode metadata caps NumPy below 2. Preserve the acoustic
    # NumPy pin, install its dependencies explicitly, then exercise the decoder.
    stream_command([python, "-m", "pip", "install", "--no-deps", "pyctcdecode==0.5.0"], cwd=cwd, env=env)
    report = stream_command([python, "-u", "-c", SMOKE], cwd=cwd, env=env)
    Path(cwd, "environment-smoke.txt").write_text(report, encoding="utf-8")
