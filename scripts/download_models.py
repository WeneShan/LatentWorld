"""Download pinned model assets with validated ranges, without ML dependencies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

root = Path(os.environ.get('LATENTWORLD_DATA_ROOT', '/gpfs/work/cpt/haoranzheng23/dataset/latentworld'))
specs = [
    ('embedded-language-flows/ELF-B-xsum-torch', 'aca4abd1c7ff5f841f0e2a3ec8a18b0a927927f1', 'elf_xsum', ['checkpoint_39800', 'config.yml']),
    ('google-t5/t5-small', 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4', 't5_small', ['config.json', 'model.safetensors', 'spiece.model', 'tokenizer.json', 'tokenizer_config.json']),
]
manifest = []
for repo, revision, name, filenames in specs:
    target = root / 'models' / name
    target.mkdir(parents=True, exist_ok=True)
    api = 'https://huggingface.co/api/models/' + repo + '/revision/' + revision + '?blobs=true'
    with urllib.request.urlopen(api, timeout=60) as stream:
        metadata = json.load(stream)
    entries = {x['rfilename']: x for x in metadata['siblings']}
    hashes = {}
    for filename in filenames:
        entry, path = entries[filename], target / filename
        url = 'https://huggingface.co/' + repo + '/resolve/' + revision + '/' + filename + '?download=true'
        if entry['size'] > 8 * 1024 * 1024:
            command = [sys.executable, str(Path(__file__).with_name('range_download.py')), url, str(path), '--size', str(entry['size'])]
            if 'lfs' in entry: command += ['--sha256', entry['lfs']['sha256']]
            subprocess.run(command, check=True)
        elif not path.exists():
            with urllib.request.urlopen(url, timeout=90) as stream:
                content = stream.read()
            assert len(content) == entry['size']
            path.write_bytes(content)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): digest.update(block)
        assert path.stat().st_size == entry['size']
        if 'lfs' in entry: assert digest.hexdigest() == entry['lfs']['sha256']
        hashes[filename] = {'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}
    manifest.append({'repo': repo, 'revision': revision, 'files': hashes})
(root / 'models/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(manifest, indent=2))
