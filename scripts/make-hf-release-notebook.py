"""Embed the release tools in one Colab notebook; no source sync is needed."""
import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
memory = io.BytesIO()
with ZipFile(memory, "w", ZIP_DEFLATED) as archive:
    for path in sorted((root / "src/ossetian_asr").rglob("*.py")):
        archive.write(path, str(path.relative_to(root)).replace("\\", "/"))
    for path in sorted((root / "hf").iterdir()):
        if path.is_file():
            archive.write(path, "hf/" + path.name)
payload = base64.b64encode(memory.getvalue()).decode()
cells = []
def cell(kind, source):
    value = {"cell_type": kind, "id": f"release-{len(cells)}", "metadata": {}, "source": source.splitlines(True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
        compile(source, value["id"], "exec")
    cells.append(value)

cell("markdown", """# Publish the E3.3 acoustic adapter on Hugging Face

No training, LM or raw dataset publication. The release builder and Model Card
are embedded in this notebook: no Drive source sync is needed. The adapter and
saved processor are read from MyDrive/ossetian_asr/results. Use a GPU runtime.

Run 1-3, complete the hidden token prompt if needed, then run 4-6.
Cell 3 requires your HF login (write
permission); never paste a token into chat. Cell 5 uploads privately, loads the
uploaded commit and, if MAKE_PUBLIC=True, makes it public. Review the Model Card:
MMS is CC-BY-NC-4.0; the Oral source has an attribution condition but no separate
trained-weight distribution agreement was found. D3-clean is entirely omitted.

The downloadable acoustic result is Greedy WER 48.722%, CER 11.751%, not the
25.900% WER achieved by the system with an external LM. Historical Test is not
a fully hidden independent holdout. New-audio evaluation is still pending.
""")
cell("code", """# 1. Mount Drive and unpack the embedded source snapshot
from google.colab import drive
drive.mount('/content/drive')
import base64, io, json, os, runpy, subprocess, sys, tempfile, venv, zipfile
from pathlib import Path
ROOT = Path('/content/drive/MyDrive/ossetian_asr')
WORK = Path(tempfile.mkdtemp(prefix='e33-release-', dir='/content'))
PAYLOAD = '""" + payload + """'
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as bundle:
    bundle.extractall(WORK)
ENV = {**os.environ, 'PYTHONPATH': str(WORK / 'src'), 'USE_TF': '0', 'USE_TORCH': '1', 'PYTHONUNBUFFERED': '1'}
helper = runpy.run_path(str(WORK / 'src/ossetian_asr/colab_controls.py'))
stream = helper['stream_command']
OUT = WORK / 'hf-e33'
""")
cell("code", """# 2. Reuse an existing controls venv when possible; otherwise install an isolated stack
candidates = sorted(Path('/content').glob('cv-controls-*/venv/bin/python'), key=lambda p:p.stat().st_mtime, reverse=True)
PYTHON = candidates[0] if candidates else WORK / 'venv/bin/python'
if not candidates:
    venv.create(WORK / 'venv', with_pip=False, system_site_packages=False)
    stream([sys.executable, '-m', 'pip', '--python', PYTHON, 'install', 'pip'], cwd=WORK, env=ENV)
    versions = json.loads((ROOT / 'results/e3.3/run_config.json').read_text(encoding='utf-8-sig'))['versions']
    names = ('torch','transformers','huggingface-hub','safetensors','numpy','soundfile','scipy')
    pins = [f'{n}=={versions[n].split("+")[0]}' for n in names]
    stream([PYTHON, '-m', 'pip', 'install', *pins], cwd=WORK, env=ENV)
stream([PYTHON, '-c', 'import torch; from transformers import AutoProcessor, Wav2Vec2ForCTC; import safetensors, soundfile, scipy; print("GPU:",torch.cuda.is_available()); assert torch.cuda.is_available(), "Select a GPU runtime"'], cwd=WORK, env=ENV)
def release(*arguments):
    return stream([PYTHON, '-u', '-m', 'ossetian_asr.hf_release', *arguments], cwd=WORK, env=ENV)
""")
cell("code", """# 3. Validate HF credentials and pass them explicitly to the isolated process
from getpass import getpass
from huggingface_hub import HfApi, get_token
token = get_token()
ACCOUNT = None
if token:
    try:
        ACCOUNT = HfApi(token=token).whoami()['name']
    except Exception:
        pass
if ACCOUNT is None:
    token = getpass('HF token with write permission (hidden; never paste into chat): ').strip()
    if not token:
        raise RuntimeError('No HF token supplied. Create a write token at https://huggingface.co/settings/tokens')
    ACCOUNT = HfApi(token=token).whoami()['name']
ENV['HF_TOKEN'] = token
del token
print('Authenticated HF account:', ACCOUNT)
# This also verifies access from the exact Python interpreter used for release.
whoami_output = stream([PYTHON,'-c','from huggingface_hub import HfApi; print(HfApi().whoami()["name"])'], cwd=WORK, env=ENV)
if whoami_output.strip().splitlines()[-1] != ACCOUNT:
    raise RuntimeError('HF account differs between notebook and release environment')
""")
cell("code", """# 4. Build and test on an existing CV Test clip (not uploaded as audio or transcript)
if not ENV.get('HF_TOKEN') or not ACCOUNT:
    raise RuntimeError('Run authentication cell 3 first')
REPO_ID = ACCOUNT + '/mms-ossetian-asr-e33'
release('build','--root',ROOT,'--output',OUT,'--repo-id',REPO_ID)
SMOKE = WORK / 'smoke.wav'
extract_code = '''
import sys
from pathlib import Path
import soundfile
from ossetian_asr.common_voice import open_common_voice, clip_path
from ossetian_asr.evaluate import decode_audio
root, target = map(Path, sys.argv[1:])
archive = root / 'data/1789491007526-cv-corpus-27.0-2026-09-11-os.tar.gz'
with open_common_voice(archive, ('test',)) as (metadata, clips, open_file):
    name = metadata['test'][0]['path']
    with open_file(clips[clip_path(name)]) as handle:
        waveform, duration = decode_audio(handle.read())
soundfile.write(target, waveform, 16000)
print('Smoke duration:', duration)
'''
stream([PYTHON,'-c',extract_code,ROOT,SMOKE],cwd=WORK,env=ENV)
release('smoke','--model',OUT,'--audio',SMOKE,'--device','cuda')
print('Review:', OUT / 'README.md')
print('Repo:', REPO_ID)
""")
cell("code", """# 5. Publish: private upload -> load pinned HF commit -> public visibility
# This explicitly opts into public release with the source-rights caveat above.
MAKE_PUBLIC = True
arguments = ['publish','--folder',OUT,'--repo-id',REPO_ID]
if MAKE_PUBLIC:
    arguments += ['--public','--audio',SMOKE,'--device','cuda']
release(*arguments)
print('Model:', 'https://huggingface.co/' + REPO_ID)
""")
cell("code", """# 6. Download the small release package as a local backup
import shutil
from google.colab import files
backup = shutil.make_archive(str(WORK / 'hf-e33'), 'zip', OUT)
files.download(backup)
""")
notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": cells}
destination = root / "notebooks/hf_release.ipynb"
destination.write_text(json.dumps(notebook, ensure_ascii=True, indent=1) + "\n", encoding="utf-8")
print(destination)
