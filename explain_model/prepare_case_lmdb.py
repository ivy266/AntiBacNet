#!/usr/bin/env python3
"""Build a four-molecule Uni-Mol regression LMDB from case_data.csv.

Coordinates use the same generator as predict_task/data_process.py:
ten seeded 3D conformers plus one 2D conformer per molecule.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
sys.path.insert(0, str(PROJECT_ROOT / 'predict_task'))

import lmdb
import numpy as np
import rdkit
from rdkit import Chem
from data_process import inner_smi2coords

CASE_IDS = ('M01', 'M04', 'M24', 'M27')
SUBSET = 'Preddata'
TASK_NAME = 'data_AMR_reg'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_cases(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if [row.get('molecule_id') for row in rows] != list(CASE_IDS):
        raise ValueError(f'Expected case IDs in order: {CASE_IDS}')
    seen = set()
    for row in rows:
        smi = row.get('smiles', '')
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES for {row['molecule_id']}")
        identity = Chem.MolToSmiles(mol, isomericSmiles=True)
        if identity in seen:
            raise ValueError('Duplicate case molecule: ' + row['molecule_id'])
        seen.add(identity)
    return rows


def build(input_csv: Path, out_dir: Path, dict_source: Path, overwrite: bool) -> Path:
    rows = read_cases(input_csv)
    if not dict_source.is_file():
        raise FileNotFoundError(dict_source)
    dictionary = dict_source.read_bytes()
    dict_target = out_dir / 'dict.txt'
    lmdb_path = out_dir / TASK_NAME / f'{SUBSET}.lmdb'
    manifest_path = out_dir / 'case_lmdb_manifest.json'
    if lmdb_path.exists() and not overwrite:
        raise FileExistsError(f'{lmdb_path} exists; use --overwrite to regenerate')
    if dict_target.exists() and dict_target.read_bytes() != dictionary:
        raise ValueError('Existing dict.txt differs from the regression model dictionary')

    records = []
    for row in rows:
        payload = inner_smi2coords((row['smiles'], -1))
        record = pickle.loads(payload)
        if record['smi'] != row['smiles'] or len(record['coordinates']) != 11:
            raise ValueError('Conformer generation failed for ' + row['molecule_id'])
        for coords in record['coordinates']:
            if (coords.shape != (len(record['atoms']), 3)
                    or coords.dtype != np.float32 or not np.isfinite(coords).all()):
                raise ValueError('Invalid coordinates for ' + row['molecule_id'])
        records.append(payload)
        print(f"{row['molecule_id']}: {len(record['atoms'])} atoms, 11 coordinate sets", flush=True)

    lmdb_path.parent.mkdir(parents=True, exist_ok=True)
    if not dict_target.exists():
        dict_target.write_bytes(dictionary)
    temporary = lmdb_path.with_suffix('.lmdb.tmp')
    if temporary.exists():
        temporary.unlink()
    try:
        env = lmdb.open(str(temporary), subdir=False, map_size=1 << 30, lock=False)
        try:
            with env.begin(write=True) as transaction:
                for index, payload in enumerate(records):
                    transaction.put(str(index).encode('ascii'), payload)
        finally:
            env.close()
        temporary.replace(lmdb_path)
    finally:
        temporary.unlink(missing_ok=True)

    manifest = {
        'source_csv': str(input_csv.resolve()),
        'source_csv_sha256': sha256(input_csv),
        'generator': str(Path(__file__).resolve()),
        'generator_sha256': sha256(Path(__file__)),
        'rdkit_version': rdkit.__version__,
        'dictionary_sha256': sha256(dict_target),
        'subset': SUBSET,
        'task_name': TASK_NAME,
        'molecule_ids': list(CASE_IDS),
        'conformers_per_molecule': 11,
        'lmdb_sha256': sha256(lmdb_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {len(records)} molecules: {lmdb_path}', flush=True)
    return lmdb_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-csv', type=Path, default=HERE / 'case_data' / 'case_data.csv')
    parser.add_argument('--out-dir', type=Path,
                        default=HERE / 'case_data' / 'Process_data' / 'reg')
    parser.add_argument('--dict-source', type=Path,
                        default=PROJECT_ROOT / 'data' / 'reg' / 'dict.txt')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    build(args.input_csv, args.out_dir, args.dict_source, args.overwrite)


if __name__ == '__main__':
    main()
