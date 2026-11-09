"""Download exactly the author source bytes declared by the frozen manifest."""
from pathlib import Path
import hashlib
import json
import urllib.request


def main():
    root = Path(__file__).resolve().parents[2]
    config = root / 'configs/viq_only_10lodo_official_mamba_v1/OFFICIAL_SOURCES.json'
    manifest = json.loads(config.read_text(encoding='utf-8'))
    destination = root / '.cache/official_mamba_sources_v1'
    destination.mkdir(parents=True, exist_ok=True)
    for relative, expected in manifest['files'].items():
        path = destination / relative
        assert path.resolve().is_relative_to(destination.resolve())
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative
            continue
        prefix, original_path = relative.split('/', 1)
        key = 'MambaSL' if prefix == 'MambaSL' else 'Mamba3'
        repository, commit = manifest['repositories'][key].rsplit('@', 1)
        url = 'https://raw.githubusercontent.com/' + repository + '/' + commit + '/' + original_path
        request = urllib.request.Request(url, headers={'User-Agent': 'PCSA-source-authentication'})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        assert hashlib.sha256(data).hexdigest() == expected, relative
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.downloading')
        temporary.write_bytes(data)
        temporary.replace(path)
    print('ALL_PINNED_OFFICIAL_SOURCE_FILES_AUTHENTICATED')


if __name__ == '__main__':
    main()
