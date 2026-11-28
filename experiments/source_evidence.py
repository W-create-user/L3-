"""Record actual working source, including uncommitted repair files."""
import hashlib
from pathlib import Path
import subprocess


def source_evidence(root):
    root = Path(root)
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root)
    files = git('ls-files', '--cached', '--others', '--exclude-standard', '-z').decode().split('\0')
    hashes = {}
    for name in sorted(set(filter(None, files))):
        path = root / name
        if path.is_file() and path.suffix in {'.py', '.json', '.txt', '.html', '.yml', '.yaml', '.patch'}:
            if not name.startswith(('evidence/', 'outputs/')):
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'commit': git('rev-parse', 'HEAD').decode().strip(),
            'worktree_status': git('status', '--porcelain').decode().splitlines(),
            'source_sha256': hashes}
