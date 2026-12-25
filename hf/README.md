---
language:
- os
license: cc-by-nc-4.0
base_model: facebook/mms-1b-all
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- wav2vec2
- mms
- ossetian
- adapter
- noncommercial
metrics:
- wer
- cer
model-index:
- name: MMS Ossetian ASR E3.3 (Greedy)
  results:
  - task:
      type: automatic-speech-recognition
      name: Automatic Speech Recognition
    dataset:
      name: Common Voice 27.0 Ossetian historical Test
      type: common_voice
      config: os
      split: test
    metrics:
    - type: wer
      value: 48.7224
    - type: cer
      value: 11.7506
---

# MMS Ossetian ASR E3.3

Native MMS `oss` adapter and CTC head for **Ossetian (Iron)** speech recognition.
This is an **adapter-only** release, not standalone 1B weights and not a PEFT/LoRA
adapter. The loader downloads the pinned base model separately. Use the example
below; `pipeline(model=THIS_REPO)` alone is not supported by this package layout.

## Model and intended use

- Base: [Meta MMS-1B-All](https://huggingface.co/facebook/mms-1b-all), revision
  `3d33597edbdaaba14a8e858e2c8caa76e3cec0cd`.
- Original language adapter: `oss`; 16 kHz mono float32 input; CTC Greedy decoding.
- Changed weights: adapter layers and CTC head, 2,198,565 trainable parameters.
  The base backbone was frozen. Selected checkpoint: epoch 7 of 8, Dev WER.
- Training: seed 42, AdamW, LR 3e-4, accumulation 8, CV:Oral per-example loss
  weights 2:1, no SpecAugment; 968 completed optimizer updates.
- Intended use: noncommercial educational/research ASR and transcription drafts
  reviewed by an Ossetian speaker. Not validated for consequential decisions,
  unattended production, medical/legal transcription or identifying speakers.

## Load and transcribe a WAV

Install `pip install -r requirements.txt` in a fresh environment. A GPU is optional;
CPU inference is slower. Base weights require several GB of download/storage and
roughly 4 GB just for FP32 parameters, plus working memory. An internet connection
is needed for the initial download. Use CUDA-enabled PyTorch appropriate for your
driver when choosing `device="cuda"`.

```python
from huggingface_hub import snapshot_download
from pathlib import Path
import sys

# Replace with the published repo ID. Pin revision to its commit for reuse.
folder = snapshot_download("YOUR_USERNAME/mms-ossetian-asr-e33", revision="main")
sys.path.insert(0, folder)
from inference import load_model

asr = load_model(folder, device="cpu")
print(asr.transcribe_file("speech.wav"))
```

Command line from the downloaded folder:

```bash
python inference.py --model . --device cpu speech.wav
```

Or, after installing the [project](https://github.com/tamerix-al/ossetian-asr):

```bash
python -m ossetian_asr.hub_inference --model YOUR_USERNAME/mms-ossetian-asr-e33 speech.wav
```

The loader verifies package hashes, the pinned base revision, vocabulary, blank
ID, adapter keys/shapes and exact weight reload. It uses safetensors. No
`trust_remote_code=True` is required. The provided Python example explicitly
imports the readable loader from the downloaded snapshot; review/pin that code.
Audio is mixed to mono and resampled to 16 kHz. Files longer than 20 seconds are
split into fixed non-overlapping chunks: boundary words can be affected. For
evaluation, use the same presegmented clips and chunk settings for both systems.
The raw prediction is returned without the evaluation text normalizer.

## Training data and provenance

1. **Common Voice 27.0 Ossetian**, archive release `2026-09-11-os`: 414 Train
   clips (39.47 min); one speaker ID. Scripted read speech. [Common Voice data
   documentation](https://common-voice.github.io/common-voice-docs/en/datasets/)
   identifies language datasets as CC0. Source audio/text and speaker metadata
   are not included in this model release.
2. **Oral v2**, 551 manually reviewed segments, 57.69 min, from 23 source
   recordings and 13 corpus speaker IDs. Source: *Исследования по осетинской
   грамматике / Ossetic Studies*, [Iron texts](https://www.ossetic-studies.org/ru/texts/iron).
   Audio/transcript alignment, segment recovery, manual acceptance/rejection and
   filtering were performed in the linked project. Combined Train: 965 segments,
   approximately 97.16 min. Oral data were used for training, not a held-out test.

Recorded Oral source condition (accessed 2026-12-09): use of the original
materials requires a link to the original source. See [source project and
conditions](https://www.ossetic-studies.org/ru). This attribution is retained here.
No separate model-weight redistribution agreement or speaker-consent dossier was
located in the project records. The website condition is not a named standard
dataset license and does not specifically discuss trained weights. Do not treat
this release as evidence that all underlying audio may be redistributed.

Dataset fingerprints: CV archive
`f9865f11563d7f469610c8cb52aab4bc726ebb860a614dcf7a384f19685a5186`;
Oral v2 train CSV `0fb6aef4d368e1f86aaa8ecbac1b4d7dec7f3362756266e6cd2abe800a4a9c89`.
The release intentionally omits names, speaker IDs, individual transcripts,
raw recordings, optimizer snapshots, credentials and experiment databases.

## Evaluation: acoustic model versus external LM system

Historical CV Test: **219 clips, 32 speaker IDs, 1,722 words, 10,408 characters**
(spaces included), approximately 20.48 min. All rows use the same Test.

| Acoustic model | Decoder | WER % | CER % | S | D | I |
|---|---|---:|---:|---:|---:|---:|
| Original MMS oss (E0) | Greedy | 60.105 | 14.892 | 774 | 236 | 25 |
| **E3.3 (this release)** | **Greedy** | **48.722** | **11.751** | **653** | **115** | **71** |
| E0 | Beam 50, no LM | 59.582 | 14.729 | 789 | 202 | 35 |
| E3.3 | Beam 50, no LM | 48.722 | 11.789 | 653 | 100 | 86 |
| E3.3 | External D3-clean | 25.900 | 7.763 | 308 | 77 | 61 |
| E3.3 | External fixed D2 | 38.153 | 9.656 | 481 | 74 | 102 |

**25.900% is a system result with an external LM, not the Greedy accuracy of
this downloadable acoustic release.** D3-clean and D2, their corpora and
binaries are **not distributed here**: redistribution rights for the combined
LM sources have not been established. D3-clean used beam=50, alpha=0.6, beta=1.0;
no-LM beam disables LM scoring. Parameters were not tuned on Test.

WER/CER are corpus error totals divided by reference totals, not averages of
clip rates. The project's fixed normalizer uses NFC/casefold, maps Latin æ to
Cyrillic ӕ, replaces punctuation/symbols with spaces and normalizes whitespace.
CER includes spaces. S/D/I use one deterministic optimal word alignment.

E0→E3.3 Greedy improves WER by **11.382 percentage points** (95% paired
speaker-cluster percentile CI of E3.3−E0: **[−13.712, −8.125] p.p.**).
The full matched-decoder baseline comparison is retained in the
[historical CV control report](https://github.com/tamerix-al/ossetian-asr/blob/main/CV_CONTROLS_RESULTS.md).
The external-LM rows above describe decoding configurations of E3.3 and do not
establish that fine-tuning improves over a baseline with the same LM.
Bootstrap: 10,000 paired resamples of 32 speaker
IDs, seed 42, error counts summed before division. Intervals for 21 pairs are
descriptive, without multiplicity adjustment. One training seed was used.

## Evaluation limitations

- Historical Dev/Test transcripts were used in corpus overlap filtering and
  diagnostics. This is **not a fully hidden independent benchmark**; cleaning
  did not restore independence. MMS pretraining overlap was not audited.
- CV Train has one speaker ID; Dev has two (252 clips). Oral speakers are also
  imbalanced; different ID namespaces do not prove physical uniqueness.
- Reading accuracy does not establish accuracy on spontaneous speech, new
  dialects, noise, code switching, distant microphones or overlapping speakers.
- A genuinely new manually transcribed holdout is not yet evaluated. No new
  audio results are invented or implied. Review new predictions with a speaker.
- Unknown tokenizer characters and borrowed words can produce unavoidable
  errors. Long-file chunk boundaries and human reference conventions matter.

## License and redistribution

Meta's base model is [CC-BY-NC-4.0](https://huggingface.co/facebook/mms-1b-all).
This adapter is a modified MMS component and is offered under **CC-BY-NC-4.0**
for the model weights; retain attribution to Meta/MMS and this adaptation,
indicate modifications, link the license and use it noncommercially. The base
license permits noncommercial sharing/adaptation with its conditions; it does
not remove separate training-source, privacy or personality rights. The Oral
weight-redistribution ambiguity above is disclosed, not asserted to be resolved.
See [CC license](https://creativecommons.org/licenses/by-nc/4.0/) and
`DATA_PROVENANCE.md`. Loader code is MIT-licensed separately (`LICENSE-CODE`).

This package contains no base weights, LM, source audio or transcripts. Do not
infer commercial permission or a general redistribution license for the data.

## Reproducibility

Source and methodology: https://github.com/tamerix-al/ossetian-asr .
`release.json` pins the base identity and hashes every required model asset.
`smoke_test.json`, when present, records an actual package load/inference check;
its absence means no such check has been recorded. Re-run the supplied release
smoke test after publication against a pinned Hub commit. No new training is
needed to load this release.
