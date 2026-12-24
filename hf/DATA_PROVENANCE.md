# Components and redistribution review

Reviewed 2026-12-24; a narrow release review, not a legal opinion or a new data audit.

| Component | Origin / terms | Release decision |
|---|---|---|
| MMS backbone / original oss adapter | Meta, facebook/mms-1b-all, CC-BY-NC-4.0 | Backbone not bundled; pinned base downloaded by loader. Attribution and NC restriction retained. |
| E3.3 adapter + CTC head | Modified MMS weights, trained by this project | Package under CC-BY-NC-4.0 with modifications identified; see training-source caveat below. |
| Processor/tokenizer/config | Saved E3.3 processor, or identical-revision MMS asset with vocabulary validation | Included with MMS attribution and base license. |
| Common Voice 27.0 Ossetian | Mozilla Common Voice language dataset, CC0; versioned archive and split fingerprints recorded | No original audio, texts or speaker IDs redistributed. |
| Iron oral corpus | Ossetic Studies Iron texts; recorded condition requires attribution/link for use | Source attributed. Original recordings/transcripts and personal metadata omitted. No separate agreement expressly licensing trained-weight redistribution was found. |
| D3-clean / D2 | Mixed external text sources; redistribution rights for combined models not established | Entirely excluded, including binaries, corpora and unigram lists. |
| Loader | Project code | MIT, separately from model weights. |

Base terms: https://huggingface.co/facebook/mms-1b-all and
https://creativecommons.org/licenses/by-nc/4.0/ . CC-BY-NC permits sharing and
adaptation for noncommercial purposes, subject to attribution and other terms.
The trained adapter still includes modified MMS parameters; it must not be
presented as unrestricted or commercially licensed.

CV information: https://common-voice.github.io/common-voice-docs/en/datasets/ .
The exact downloaded Ossetian archive is identified by SHA-256 in release.json.
The general language-dataset CC0 statement is not a license grant for unrelated
domain datasets or other corpora.

Oral source and attribution: https://www.ossetic-studies.org/ru/texts/iron ;
conditions link: https://www.ossetic-studies.org/ru . The project recorded an
attribution condition on 2026-12-09; this is broader usage wording, not an explicit
model-weight license. No extra consent/permission documents were found during
this release review. An uploader should resolve any additional rights needed
for their distribution; marking a repo CC-BY-NC alone cannot settle that question.

The package can be staged and smoke-tested privately without redistributing
training data. The public/private publication switch is explicit in the uploader.
No assertion of complete clearance of Oral-derived weight redistribution is made.
