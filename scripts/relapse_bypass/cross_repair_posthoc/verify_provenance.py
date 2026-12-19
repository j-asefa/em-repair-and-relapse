"""Verify exported implementation and shared dependencies without model access."""
import hashlib
import json
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent
    repository = directory.parents[2]
    document = json.loads((directory / 'SCIENTIFIC_PROVENANCE.json').read_text())
    errors = []
    checked = 0
    groups = ((directory / 'code', document['core_code_sha256']),
              (repository, document['shared_code_sha256']),
              (directory / 'code', {'requirements.txt': document['requirements_sha256']}))
    for root, records in groups:
        for name, expected in records.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                errors.append(name + ': missing or invalid path')
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                errors.append(name + ': content differs from executed snapshot')
            checked += 1
    print(json.dumps({'checked': checked, 'errors': errors, 'model_calls': 0}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
