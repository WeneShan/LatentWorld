"""Explicit pinned assets. Imports and --list never download model weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

SPECS = {
    'elf': ('embedded-language-flows/ELF-B-xsum-torch', 'aca4abd1c7ff5f841f0e2a3ec8a18b0a927927f1',
            'elf_xsum', ['checkpoint_39800', 'config.yml']),
    't5': ('google-t5/t5-small', 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4', 't5_small',
           ['config.json', 'model.safetensors', 'spiece.model', 'tokenizer.json', 'tokenizer_config.json']),
    'glm': ('zai-org/chatglm3-6b-32k', '5e12a231fe1640a5bac73363de0044be6e20b54a', 'chatglm3-6b-32k',
            ['config.json', 'configuration_chatglm.py', 'modeling_chatglm.py', 'quantization.py',
             'tokenization_chatglm.py', 'tokenizer.model', 'tokenizer_config.json', 'MODEL_LICENSE',
             'pytorch_model.bin.index.json'] + ['pytorch_model-%05d-of-00007.bin' % i for i in range(1, 8)]),
}


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def download(name, root, target_dir=None, weight_mirror='huggingface'):
    repo, revision, folder, filenames = SPECS[name]
    target = Path(target_dir) if target_dir is not None else root / 'models' / folder
    target.mkdir(parents=True, exist_ok=True)
    api = 'https://huggingface.co/api/models/' + repo + '/revision/' + revision + '?blobs=true'
    with urllib.request.urlopen(api, timeout=60) as stream:
        metadata = json.load(stream)
    if metadata['sha'] != revision:
        raise ValueError('Asset revision mismatch')
    entries = {x['rfilename']: x for x in metadata['siblings']}
    hashes = {}
    for filename in filenames:
        entry, path = entries[filename], target / filename
        url = 'https://huggingface.co/' + repo + '/resolve/' + revision + '/' + filename + '?download=true'
        if weight_mirror == 'modelscope' and name == 'glm' and filename.startswith('pytorch_model-'):
            # The mirror's master revision is accepted only when the bytes match
            # the pinned Hugging Face LFS SHA256 below.
            url = 'https://modelscope.cn/models/ZhipuAI/chatglm3-6b-32k/resolve/master/' + filename
        if entry['size'] > 8 * 1024 * 1024:
            command = [sys.executable, str(Path(__file__).with_name('range_download.py')), url, str(path),
                       '--size', str(entry['size'])]
            if 'lfs' in entry:
                command += ['--sha256', entry['lfs']['sha256']]
            subprocess.run(command, check=True)
        elif not path.exists():
            with urllib.request.urlopen(url, timeout=90) as stream:
                content = stream.read()
            if len(content) != entry['size']:
                raise ValueError('Asset size mismatch: ' + filename)
            temporary = path.with_name(path.name + '.tmp')
            temporary.write_bytes(content)
            temporary.replace(path)
        checksum = sha256(path)
        if path.stat().st_size != entry['size'] or ('lfs' in entry and checksum != entry['lfs']['sha256']):
            raise ValueError('Existing/downloaded asset differs from pinned source: ' + str(path))
        if 'lfs' not in entry and entry.get('blobId'):
            content = path.read_bytes()
            git_hash = hashlib.sha1(('blob %d\0' % len(content)).encode() + content).hexdigest()
            if git_hash != entry['blobId']:
                raise ValueError('Pinned source checksum mismatch: ' + str(path))
        hashes[filename] = {'sha256': checksum, 'bytes': path.stat().st_size}
    return {'repo': repo, 'revision': revision, 'weight_mirror': weight_mirror, 'files': hashes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['existing', 'elf', 't5', 'glm', 'all'], default='existing',
                        help='Legacy default is ELF+T5; GLM weights are always an explicit opt-in')
    parser.add_argument('--list', action='store_true', help='Print planned assets without network or downloads')
    parser.add_argument('--root', default=os.environ.get('LATENTWORLD_DATA_ROOT',
                        '/gpfs/work/cpt/haoranzheng23/dataset/latentworld'))
    parser.add_argument('--target-dir', type=Path,
                        help='Store one selected model in this exact directory')
    parser.add_argument('--weight-mirror', choices=['huggingface', 'modelscope'], default='huggingface',
                        help='GLM weights may use ModelScope; all files still match the pinned Hugging Face hashes')
    args = parser.parse_args(argv)
    names = ['elf', 't5'] if args.model == 'existing' else list(SPECS) if args.model == 'all' else [args.model]
    if args.target_dir is not None and len(names) != 1:
        parser.error('--target-dir requires exactly one selected model')
    if args.weight_mirror == 'modelscope' and names != ['glm']:
        parser.error('--weight-mirror modelscope requires --model glm')
    if args.list:
        print(json.dumps({n: {'repo': SPECS[n][0], 'revision': SPECS[n][1],
                             'directory': str(args.target_dir or Path(args.root) / 'models' / SPECS[n][2])} for n in names}, indent=2))
        return
    root = Path(args.root)
    manifest_path = args.target_dir.parent / 'manifest.json' if args.target_dir is not None else root / 'models/manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    for name in names:
        asset = download(name, root, args.target_dir, args.weight_mirror)
        manifest = [old for old in manifest if old['repo'] != asset['repo']] + [asset]
        temporary = manifest_path.with_name('manifest.json.tmp')
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(manifest, indent=2) + '\n')
        temporary.replace(manifest_path)
        print('READY', asset['repo'], asset['revision'], flush=True)


if __name__ == '__main__':
    main()
