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
    groups = [(directory / 'code', document['core_code_sha256']),
              (repository, document['shared_code_sha256']),
              (directory / 'code', {'requirements.txt': document['requirements_sha256']})]
    result_manifest = directory / 'results' / 'RESULTS_PROVENANCE.json'
    if result_manifest.is_file():
        results = json.loads(result_manifest.read_text())
        groups.append((directory / 'results', results['artifact_sha256']))
    reporting_manifest = directory / 'reporting' / 'REPORTING_PROVENANCE.json'
    if reporting_manifest.is_file():
        reporting = json.loads(reporting_manifest.read_text())
        groups.append((directory / 'reporting', reporting['artifact_sha256']))
    for audit_name in ('human_audit_01', 'human_audit_02'):
        audit_manifest = directory / audit_name / 'PROVENANCE.json'
        if audit_manifest.is_file():
            audit = json.loads(audit_manifest.read_text())
            groups.append((directory / audit_name, audit['artifact_sha256']))
    followup = directory / 'blind_step20_followup'
    followup_manifest = followup / 'SCIENTIFIC_PROVENANCE.json'
    if followup_manifest.is_file():
        followup_doc = json.loads(followup_manifest.read_text())
        groups.append((followup / 'code', followup_doc['scientific_code_sha256']))
        for subdir, name in [('results', 'RESULTS_PROVENANCE.json'),
                             ('reporting', 'REPORTING_PROVENANCE.json')]:
            manifest = followup / subdir / name
            if manifest.is_file():
                doc = json.loads(manifest.read_text())
                groups.append((followup / subdir, doc['artifact_sha256']))
    for root, records in groups:
        for name, expected in records.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                errors.append(name + ': missing or invalid path')
            elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                errors.append(name + ': content differs from recorded provenance')
            checked += 1
    print(json.dumps({'checked': checked, 'errors': errors, 'model_calls': 0}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
