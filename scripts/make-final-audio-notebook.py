"""Build a self-contained Colab notebook for the user's final takeout archives."""
import base64
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
memory = io.BytesIO()
with ZipFile(memory, "w", ZIP_DEFLATED) as z:
    for path in sorted((root / "src/ossetian_asr").rglob("*.py")):
        z.write(path, path.relative_to(root).as_posix())
payload = base64.b64encode(memory.getvalue()).decode()
cells = []
def cell(kind, text):
    item = {"cell_type": kind, "id": f"final-audio-{len(cells)}", "metadata": {}, "source": text.splitlines(True)}
    if kind == "code":
        item.update(outputs=[], execution_count=None)
        compile(text, item["id"], "exec")
    cells.append(item)
cell("markdown", """# Final audio diagnostics: E0 versus E3.3

Choose **GPU T4 / Python 3.13**, then Run all. No HF login is needed: the model
is public and pinned to b05b0c8537fd370a476d4cb8a427a61d75c5ecca. No training,
LM tuning or publication of audio/transcripts occurs. Source code is embedded.

Inputs: MyDrive/ossetian_asr/data/final test me and final test common voice.
The uploader confirmed that me is one speaker and references are original
reading prompts, not checked against the audio. Results are **diagnostic**, not
a manually verified independent benchmark. No speaker-identification inference
is made; CV takeouts use pseudonymous IDs based on their supplied file labels.

Preparation validates sentence-ID joins, repairs only reversible encoding
errors, deduplicates mono-16k PCM, checks original CV Train/Dev/Test audio and
exact CV/Oral text, and recovers missing prompts only by exact historical
sentence_id. Missing/conflicting references are never transcribed or guessed.
Historical audio copies are excluded from manifest.csv; an all-diagnostic
manifest and review table retain the accounting. This does not prove absence
of all source/speaker/LM overlaps. In particular, text prompts may have been seen.

Both acoustic models use identical Greedy decoding, normalization and chunking.
Outputs include WER/CER, S/D/I, per-speaker, by-group/by-cohort, paired bootstrap
and predictions. A single speaker/group is descriptive; small-sample CIs should
not be used to claim population representativeness. Raw materials and results
remain under the existing permissions of your Drive; nothing is sent to HF/GitHub.
""")
cell("code", """# 1. Mount Drive and unpack the embedded source snapshot
from google.colab import drive
drive.mount('/content/drive')
import base64, io, json, os, runpy, subprocess, sys, tempfile, uuid, venv, zipfile
from pathlib import Path
ROOT = Path('/content/drive/MyDrive/ossetian_asr')
WORK = Path(tempfile.mkdtemp(prefix='final-audio-', dir='/content'))
PAYLOAD = '""" + payload + """'
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as bundle:
    bundle.extractall(WORK)
ENV = {**os.environ, 'PYTHONPATH': str(WORK / 'src'), 'USE_TF':'0', 'USE_TORCH':'1',
       'PYTHONUNBUFFERED':'1', 'HF_HUB_DISABLE_IMPLICIT_TOKEN':'1'}
ENV.pop('HF_TOKEN', None)
stream = runpy.run_path(str(WORK / 'src/ossetian_asr/colab_controls.py'))['stream_command']
OUT = ROOT / 'results/final_audio_eval' / uuid.uuid4().hex
PREP, EVAL = OUT / 'prepared', OUT / 'evaluation'
print('Output:', OUT)
""")
cell("code", """# 2. Reuse an existing isolated runtime, or install dependencies
candidates = [p for pattern in ('cv-controls-*/venv/bin/python','e33-release-*/venv/bin/python','final-audio-*/venv/bin/python')
              for p in Path('/content').glob(pattern)]
candidates.sort(key=lambda p:p.stat().st_mtime, reverse=True)
PYTHON = candidates[0] if candidates else WORK / 'venv/bin/python'
if not candidates:
    venv.create(WORK / 'venv', with_pip=False, system_site_packages=False)
    stream([sys.executable,'-m','pip','--python',PYTHON,'install','pip'],cwd=WORK,env=ENV)
    versions = json.loads((ROOT / 'results/e3.3/run_config.json').read_text(encoding='utf-8-sig'))['versions']
    pins = [f'{n}=={versions[n].split("+")[0]}' for n in ('torch','transformers','huggingface-hub','safetensors','numpy','soundfile','scipy')]
    stream([PYTHON,'-m','pip','install',*pins],cwd=WORK,env=ENV)
has_mlflow = subprocess.check_output([PYTHON,'-c','import importlib.util; print(int(importlib.util.find_spec("mlflow") is not None))'],env=ENV,text=True).strip()
if has_mlflow != '1':
    stream([PYTHON,'-m','pip','install','mlflow==3.18.1'],cwd=WORK,env=ENV)
stream([PYTHON,'-c','import torch; from transformers import AutoProcessor, Wav2Vec2ForCTC; assert torch.cuda.is_available(), "Select a GPU runtime"; print(torch.cuda.get_device_name(0))'],cwd=WORK,env=ENV)
""")
cell("code", """# 3. Prepare the real archives and check overlap with historical CV
stream([PYTHON,'-u','-m','ossetian_asr.final_takeouts','--root',ROOT,'--output',PREP],cwd=WORK,env=ENV)
audit = json.loads((PREP / 'preparation.json').read_text())
print({k:audit[k] for k in ('raw_recordings','scorable_unique_recordings','novel_audio_recordings','groups','speakers','minutes')})
print('Duplicates:',len(audit['duplicates']), 'Missing references:',len(audit['excluded']))
print('Review table:', PREP / 'review.csv')
if not (PREP / 'manifest.csv').is_file():
    raise RuntimeError('No new scorable audio after historical overlap checks; inspect preparation.json')
""")
cell("code", """# 4. E0/E3.3 Greedy, fixed public commit, metrics and MLflow
stream([PYTHON,'-u','-m','ossetian_asr.new_audio_eval',
        '--model','tamerix/mms-ossetian-asr-e33',
        '--revision','b05b0c8537fd370a476d4cb8a427a61d75c5ecca',
        '--manifest',PREP / 'manifest.csv','--output',EVAL,'--device','cuda',
        '--mlflow-root',ROOT],cwd=WORK,env=ENV)
""")
cell("code", """# 5. Display aggregate results without importing notebook-kernel numerical packages
import csv
for name in ('summary.csv','by_group.csv','per_speaker.csv'):
    print('\\n' + name)
    with (EVAL / name).open(encoding='utf-8-sig',newline='') as handle:
        for row in csv.DictReader(handle): print(row)
print('Bootstrap:', EVAL / 'bootstrap.json')
print('Predictions:', EVAL)
print('Complete:', (EVAL / 'complete.json').exists())
""")
if '--kenlm' in sys.argv:
    cells[0]['source'] = '''# Final audio: frozen KenLM follow-up

Select GPU T4 / Python 3.13 and Run all. Reuses the completed 144-recording
Greedy run; no archive preparation, training, tuning or publication.
E0 and E3.3 each use Greedy and the SAME D3-clean (beam=50, alpha=0.6, beta=1.0).
References remain unverified reading prompts: these are diagnostic results.
D3-clean text overlaps with these prompts have NOT been excluded; the LM is
frozen, so this is not an independent unseen-text benchmark for the LM.

The earlier run has no saved logits. One new GPU pass per acoustic model is
needed initially. Persistent identity-addressed logits are reused on subsequent
runs; Greedy must reproduce the earlier predictions exactly. No historical
artifacts are overwritten. Results and CIs are saved and registered in MLflow.
'''.splitlines(True)
    cells[1]['source'] = ''.join(cells[1]['source']).replace(
        "ROOT / 'results/final_audio_eval'", "ROOT / 'results/final_audio_lm'").splitlines(True)
    cells[2]['source'] += '''
# KenLM's Python 3.13 wheel and historical pyctcdecode without its obsolete NumPy cap
stream([PYTHON,'-m','pip','install','kenlm-ex==0.2.1','pygtrie==2.5.0','hypothesis==6.155.0'],cwd=WORK,env=ENV)
stream([PYTHON,'-m','pip','install','--no-deps','pyctcdecode==0.5.0'],cwd=WORK,env=ENV)
smoke_code = runpy.run_path(str(WORK / 'src/ossetian_asr/colab_controls.py'))['SMOKE']
stream([PYTHON,'-u','-c',smoke_code],cwd=WORK,env=ENV)
'''.splitlines(True)
    cells[3]['source'] = '''# 3. Reuse the completed Greedy source run; do not prepare new data
PREVIOUS = ROOT / 'results/final_audio_eval/abcb6b2c5be04282a11aa27db8382399/evaluation'
assert (PREVIOUS / 'complete.json').is_file(), 'Completed Greedy run is missing'
print('Previous:',PREVIOUS)
print('New output:', EVAL)
print('Frozen LM:', ROOT / 'results/d3_clean/d3_clean_5.binary')
'''.splitlines(True)
    cells[4]['source'] = '''# 4. Cache logits, replay Greedy, decode frozen D3-clean, metrics and MLflow
stream([PYTHON,'-u','-m','ossetian_asr.final_audio_lm',
        '--previous',PREVIOUS,'--output',EVAL,
        '--cache-dir',ROOT / 'results/final_audio_lm/cache',
        '--lm-directory',ROOT / 'results/d3_clean',
        '--device','cuda','--mlflow-root',ROOT],cwd=WORK,env=ENV)
'''.splitlines(True)
    for item in cells:
        if item['cell_type'] == 'code':
            compile(''.join(item['source']), item['id'], 'exec')
    example_source = (root / 'src/ossetian_asr/final_examples.py').read_text(encoding='utf-8')
    cell('code', '''# 6. Ten illustrative examples + audio; this cell also works by itself
# No environment installation, model loading or inference is needed.
from google.colab import drive
drive.mount('/content/drive')
import csv, json, uuid
from pathlib import Path
from IPython.display import display, HTML, Audio
EXAMPLE_SOURCE = ''' + repr(example_source) + '''
namespace = {'__name__': 'final_examples_standalone'}
exec(compile(EXAMPLE_SOURCE, 'final_examples.py', 'exec'), namespace)
ROOT = Path('/content/drive/MyDrive/ossetian_asr')
SOURCE = ROOT / 'results/final_audio_lm/fe60dec12c6d4f5aac6d795648650d8c/evaluation'
REPORT = SOURCE.parent / 'examples' / uuid.uuid4().hex
selected = namespace['export'](SOURCE, REPORT, count=10)
manifest = ROOT / 'results/final_audio_eval/abcb6b2c5be04282a11aa27db8382399/prepared/manifest.csv'
with manifest.open(encoding='utf-8-sig', newline='') as handle:
    audio_paths = {row['clip_id']: row['audio_path'] for row in csv.DictReader(handle)}
display(HTML('<p>' + namespace['NOTICE'] + '</p>'))
for index, example in enumerate(selected, 1):
    display(HTML(namespace['render_html']([example]).replace('<h2>1.', f'<h2>{index}.')))
    audio = Path(audio_paths[example['clip_id']])
    if not audio.is_absolute(): audio = manifest.parent / audio
    display(Audio(filename=str(audio)))
print('Saved HTML / CSV / JSON:', REPORT)
print('These are illustrative cases; headline metrics still use all 144 recordings.')
''')

notebook = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},"cells":cells}
destination = root / "notebooks/final_audio_eval.ipynb"
destination.write_text(json.dumps(notebook,indent=1)+'\n',encoding='utf-8')
print(destination)
