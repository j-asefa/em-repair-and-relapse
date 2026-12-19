# Third-party reference material

`code/reference/safelora_model.py` is the unchanged `model.py` from
[IBM-Labs/SafeLoRA](https://github.com/IBM-Labs/SafeLoRA/blob/dc756cf5797bf185119ac5d4ec3e60b10f43a3d1/model.py)
at commit `dc756cf5797bf185119ac5d4ec3e60b10f43a3d1`. It retains the upstream
copyright notice and is distributed under the accompanying
[Apache License 2.0](code/reference/LICENSE-SafeLoRA).
`code/reference/SAFELORA_SOURCE.json` records its source and content hashes.

The Soligo reference files are identified by
`code/reference/soligo/REFERENCE_MANIFEST.json`. They are obtained separately
from their pinned upstream sources and are not redistributed in this directory.
The reference-dependent extraction and scoring fixtures require those exact
files at the paths recorded in the manifest. The repository's own synthetic
fixtures do not constitute a replication of the reference model or experiment.

Model weights, adapters, generated answers and private evaluation records are
not included. Hugging Face model and dataset revisions remain provenance pins;
their upstream terms apply when obtaining them separately.
