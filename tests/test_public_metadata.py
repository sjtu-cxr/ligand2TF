"""Check public file names, model metadata and result checksums."""

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_public_metadata_names():
    version_tag = re.compile(r"(?<![a-z0-9])v[0-9]{2,}(?![a-z0-9])", re.I)
    for name in ('configs/model.json', 'benchmarks/manifest.json',
                 'src/dstar_workflow.py', 'ligand2tf.py', 'README.md'):
        assert not version_tag.search((ROOT / name).read_text()), name
    candidates = (ROOT / 'benchmarks/candidates.tsv').read_text()
    assert not re.search(r'internal_v[0-9]+', candidates, re.I)
    protocol = json.loads((ROOT / 'configs/model.json').read_text())
    assert protocol['schema'] == 'ligand2tf-model-1'


def test_analysis_results_manifest():
    folder = ROOT / 'analysis_results'
    files = json.loads((folder / 'manifest.json').read_text())['output_sha256']
    for name, digest in files.items():
        assert not re.search(r'(?<![0-9])20[0-9]{6}(?![0-9])', name), name
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
