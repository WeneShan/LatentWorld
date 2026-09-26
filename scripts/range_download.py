"""Resumable public artifact download with verified HTTP ranges and SHA256."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import os
from pathlib import Path
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument('url')
parser.add_argument('output')
parser.add_argument('--size', type=int, required=True)
parser.add_argument('--sha256')
parser.add_argument('--workers', type=int, default=8)
args = parser.parse_args()
path = Path(args.output)
path.parent.mkdir(parents=True, exist_ok=True)
# A second downloader may encounter this shard while the first is assembling it.
# The lock also makes resume safe across independent download processes.
lock_fd = os.open(str(path) + '.lock', os.O_CREAT | os.O_RDWR, 0o644)
fcntl.flock(lock_fd, fcntl.LOCK_EX)
parts = path.with_name(path.name + '.parts')
parts.mkdir(exist_ok=True)
chunk_size = 8 * 1024 * 1024


def fetch(start):
    end = min(start + chunk_size, args.size) - 1
    part = parts / ('%012d' % start)
    if part.exists() and part.stat().st_size == end - start + 1: return part
    for attempt in range(5):
        try:
            separator = '&' if '?' in args.url else '?'
            request = urllib.request.Request(args.url + separator + 'lw_range=' + str(start),
                         headers={'Range': 'bytes=%d-%d' % (start, end)})
            with urllib.request.urlopen(request, timeout=90) as response:
                assert response.status == 206, response.status
                assert response.headers.get('Content-Range') == 'bytes %d-%d/%d' % (start, end, args.size), response.headers
                temp = part.with_suffix('.tmp')
                with temp.open('wb') as stream:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block: break
                        stream.write(block)
            assert temp.stat().st_size == end - start + 1
            temp.replace(part)
            return part
        except Exception:
            if attempt == 4: raise
            time.sleep(min(attempt + 1, 5))


if not path.exists():
    with ThreadPoolExecutor(args.workers) as executor:
        futures = [executor.submit(fetch, start) for start in range(0, args.size, chunk_size)]
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            print('downloaded parts', index, '/', len(futures), flush=True)
    temporary = path.with_name(path.name + '.assembling')
    with temporary.open('wb') as stream:
        for start in range(0, args.size, chunk_size):
            with (parts / ('%012d' % start)).open('rb') as part:
                for block in iter(lambda: part.read(1024 * 1024), b''): stream.write(block)
    assert temporary.stat().st_size == args.size
    temporary.replace(path)
digest = hashlib.sha256()
with path.open('rb') as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): digest.update(block)
assert path.stat().st_size == args.size
if args.sha256: assert digest.hexdigest() == args.sha256
print('SHA256', digest.hexdigest(), str(path))
