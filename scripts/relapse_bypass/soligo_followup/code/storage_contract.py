"""Pre-rental storage checks only; not a rental launcher or watcher."""
from pathlib import Path
import shutil

RESERVE=4*1024**3
OUTPUT_ALLOWANCE=200*1024**2
FILE_UPPER=560_000_000


def remaining_requirement(remaining_checkpoint_files):
    if not 0 <= remaining_checkpoint_files <= 22:raise ValueError('Unexpected remaining checkpoint count')
    return remaining_checkpoint_files*FILE_UPPER+FILE_UPPER+OUTPUT_ALLOWANCE+RESERVE


def preflight(root,stage_root,remaining_checkpoint_files):
    root=Path(root);stage_root=Path(stage_root)
    if root.stat().st_dev != stage_root.stat().st_dev:
        raise RuntimeError('Different devices: hardlink staging unavailable')
    need=remaining_requirement(remaining_checkpoint_files);free=shutil.disk_usage(root).free
    if free<need:raise RuntimeError(f'Insufficient disk: need {need} bytes, available {free}')
    return {'required_bytes':need,'available_bytes':free,'same_device':True,'reserve_bytes':RESERVE}


def verify_staged_inodes(expectations,staged_root):
    """Expectations record canonical source dev/inode/size BEFORE reel stages them.

    All paths read here stay inside the staged bundle. Run through reel's documented
    local --smoke check, never as a node bootstrap or alternate rental workflow.
    """
    root=Path(staged_root).resolve()
    for rel,expected in expectations.items():
        p=(root/rel).resolve()
        if not p.is_relative_to(root):raise ValueError('Staged path escapes bundle')
        st=p.stat()
        if st.st_size!=expected['size']:raise RuntimeError('Staged size mismatch')
        if (st.st_dev,st.st_ino)!=(expected['device'],expected['inode']) or st.st_nlink<2:
            raise RuntimeError('Staging copied a checkpoint; copy fallback is prohibited')
    return {'verified_hardlinks':len(expectations)}
