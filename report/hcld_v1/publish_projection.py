"""Anonymous publication views; never edits frozen execution receipts.

This post-registration output utility is not part of training or selection.
Original bytes remain at their registered local paths. Git history is not rewritten.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'report/hcld_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_name(path.name + '.publication.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def main():
    readiness = json.loads((REPORT / 'DATA_READINESS.json').read_text(encoding='utf-8-sig'))
    contract = json.loads((REPORT / 'DATA_CONTRACT.json').read_text(encoding='utf-8-sig'))
    identifier = readiness.get('real_source_structure_check', {}).get('battery_id')
    replacements = {}
    if identifier:
        replacements[str(identifier)] = '[ANONYMIZED_SOURCE_CELL]'
    for value in (str(ROOT), str(ROOT.parent), readiness.get('raw_root'), contract.get('source_data_root')):
        if value:
            for spelling in (str(value), str(value).replace('\\', '/'), str(value).replace('/', '\\')):
                replacements[spelling] = '[LOCAL_ROOT]'

    def clean_string(value):
        for old in sorted(replacements, key=len, reverse=True):
            value = value.replace(old, replacements[old])
        return value

    def clean(value, key=''):
        if isinstance(value, dict):
            return {k: clean(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v, key) for v in value]
        if isinstance(value, str):
            if key == 'battery_id':
                return '[ANONYMIZED_SOURCE_CELL]'
            if key == 'private_weight_path':
                return '[LOCAL_SELECTED_WEIGHT_RETAINED]'
            if len(value) >= 3 and value[1] == ':' and value[2] in '/\\':
                return '[LOCAL_PATH_RETAINED]'
            return clean_string(value)
        return value

    paths = [REPORT / name for name in (
        'DATA_READINESS.json', 'DATA_CONTRACT.json', 'PACKAGE_RECEIPT.json',
        'DATA_CONTRACT_GAPS.md', 'RESEARCH_REPORT_ENGINEERING_PARTIAL.md')]
    # Publish only completed source cells; running SELECTED.json is still mutable.
    paths += [p.parent / 'SELECTED.json' for p in (ROOT / 'results/hcld_v1/P1').rglob('SOURCE_DONE.json')]
    records = []
    for original in paths:
        if not original.is_file():
            continue
        original_sha = sha(original)
        public = original.with_name(original.stem + '.PUBLIC' + original.suffix)
        if original.suffix == '.json':
            content = clean(json.loads(original.read_text(encoding='utf-8-sig')))
            content['_publication'] = dict(original_sha256=original_sha,
                original_retained_locally=True, anonymous_projection=True,
                original_schema_not_replaced_for_execution=True)
            save(public, content)
        else:
            text = clean_string(original.read_text(encoding='utf-8-sig'))
            for old, new in (
                ('DATA_READINESS.json', 'DATA_READINESS.PUBLIC.json'),
                ('PACKAGE_RECEIPT.json', 'PACKAGE_RECEIPT.PUBLIC.json'),
                ('DATA_CONTRACT_GAPS.md', 'DATA_CONTRACT_GAPS.PUBLIC.md')):
                text = text.replace(old, new)
            public.write_text('<!-- Anonymous publication projection; original SHA256: ' + original_sha +
                '; original retained locally, not modified. -->\n' + text, encoding='utf-8')
        if sha(original) != original_sha:
            raise RuntimeError('FROZEN_ORIGINAL_CHANGED_DURING_PROJECTION: ' + str(original.relative_to(ROOT)))
        records.append(dict(original_path=original.relative_to(ROOT).as_posix(),
            original_sha256=original_sha, public_path=public.relative_to(ROOT).as_posix(),
            public_sha256=sha(public)))
    if identifier:
        for item in records:
            if str(identifier) in (ROOT / item['public_path']).read_text(encoding='utf-8'):
                raise RuntimeError('SOURCE_IDENTIFIER_REMAINS_IN_PUBLIC_PROJECTION')
    save(REPORT / 'PUBLICATION_PROJECTIONS.json', dict(
        status='ANONYMOUS_PROJECTIONS_ORIGINAL_BYTES_RETAINED',
        tool_sha256=sha(Path(__file__)), records=records,
        historical_commits_rewritten=False,
        historical_exposure_note='Earlier committed receipts may retain local paths and one source product identifier; projections do not erase Git history.',
        sealed_artifacts_use_original_sha256=True))
    print(json.dumps(dict(projected=len(records), originals_unchanged=True)))


if __name__ == '__main__':
    main()
