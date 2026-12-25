"""Run in authenticated Colab: documentation-only atomic HF update."""
import hashlib
import json
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

repo = 'tamerix/mms-ossetian-asr-e33'
api = HfApi()
api.whoami()
revision = api.model_info(repo).sha
def read(name):
    with open(hf_hub_download(repo, name, revision=revision), 'rb') as stream:
        return stream.read()
manifest_bytes = read('release.json')
manifest = json.loads(manifest_bytes)
card_bytes = read('README.md')
assert hashlib.sha256(card_bytes).hexdigest() == manifest['files']['README.md']
card = card_bytes.decode('utf-8')
row = '| E0 | External D3-clean | 28.862 | 8.868 | 326 | 138 | 33 |\n'
paragraph = ('With D3-clean fixed, the difference is −2.962 p.p., CI **[−5.913, +0.063]**:\n'
             'the interval includes zero. Bootstrap: 10,000 paired resamples of 32 speaker\n')
replacement = ('The full matched-decoder baseline comparison is retained in the\n'
 '[historical CV control report](https://github.com/tamerix-al/ossetian-asr/blob/main/CV_CONTROLS_RESULTS.md).\n'
 'The external-LM rows above describe decoding configurations of E3.3 and do not\n'
 'establish that fine-tuning improves over a baseline with the same LM.\n'
 'Bootstrap: 10,000 paired resamples of 32 speaker\n')
if row not in card and replacement in card:
    print('Already updated:', revision)
else:
    assert card.count(row) == 1 and card.count(paragraph) == 1, 'Card changed; review before updating'
    card = card.replace(row, '').replace(paragraph, replacement).encode('utf-8')
    manifest['files']['README.md'] = hashlib.sha256(card).hexdigest()
    result = api.create_commit(repo, parent_commit=revision,
        commit_message='Focus model card on E3.3; retain full controls in project report',
        operations=[CommitOperationAdd(path_in_repo='README.md', path_or_fileobj=card),
                    CommitOperationAdd(path_in_repo='release.json', path_or_fileobj=(json.dumps(manifest, indent=2)+'\n').encode())])
    print('Updated documentation only:', result.oid)
    print('Weights and historical smoke-test record unchanged.')
