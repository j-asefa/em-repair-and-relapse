import pytest
from recovery_contract import require_source_packages


def test_recovery_package_comparison_retains_compute_versions(tmp_path):
    p=tmp_path/'freeze.txt'
    p.write_text('torch==pinned\nhuggingface_hub==pinned\nnvidia_cublas_cu13==pinned\nos-helper==old\n')
    env={'gated_runtime':{'packages':{'torch':'pinned','huggingface-hub':'pinned',
         'nvidia-cublas-cu13':'pinned','scipy':None}},'host_provenance':{'driver':'other'}}
    require_source_packages(env,p)
    env['gated_runtime']['packages']['nvidia-cublas-cu13']='changed'
    with pytest.raises(ValueError,match='package mismatch'):require_source_packages(env,p)
    del env['gated_runtime']['packages']['nvidia-cublas-cu13']
    with pytest.raises(ValueError,match='dependency missing'):require_source_packages(env,p)
