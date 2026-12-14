#!/usr/bin/env python3
"""Explain the selected CORE0012 cases, preserving their source molecule IDs.

Default: five seeds, all 11 conformers, zero-embedding signed IG of negative log2(MIC).
No Captum. The molecule_id column preserves M01, M04, M24, and M27.
Final files are grouped under out-dir/<CSV stem>/; checkpoints are removed on success.
Each molecule is explained independently; no MMP pair comparisons are generated.
"""
from __future__ import annotations
import argparse
import copy
import csv
import json
import math
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
import numpy as np
import torch
from compute_mmp_ig import canonical, run, sha256, source_snapshot, write_csv, write_json


def reuse_archive(source_path, input_csv, rows, destination, prefix, *, skip_plots=False):
    """Select previously computed IG only when every case matches the source archive."""
    source_path = source_path.resolve()
    bundle = json.loads(source_path.read_text())
    source_manifest = bundle['manifest']
    if (source_manifest['status'] != 'complete'
            or source_manifest['arguments']['target'] != 'negative_log2mic'):
        raise ValueError('Source archive is not a completed regression IG analysis')
    by_id = {m['molecule_id']: m for m in bundle['molecules']}
    if len(by_id) != len(bundle['molecules']):
        raise ValueError('Source archive has duplicate molecule IDs')
    selected = []
    for row in rows:
        identity = row['molecule_id']
        if identity not in by_id:
            raise ValueError(f'{identity} is absent from source archive')
        item = by_id[identity]
        checks = (
            item['core'] == row['core'],
            item['requested_smiles'] == row['smiles'],
            math.isclose(item['true_mic_um'], float(row['mic_um']), rel_tol=0, abs_tol=1e-8),
            math.isclose(item['true_log2mic'], float(row['log2mic']), rel_tol=0, abs_tol=1e-8),
            math.isclose(item['input_predicted_log2mic'], float(row['predict_log2(MIC)']),
                         rel_tol=0, abs_tol=1e-8),
            item['all_passed'],
        )
        if not all(checks):
            raise ValueError(f'{identity} differs from source archive or failed IG quality checks')
        selected.append(copy.deepcopy(item))
    source_dir = source_path.parent
    source_prefix = source_path.name.removesuffix('_ig.json')
    selected_ids = {row['molecule_id'] for row in rows}
    manifest = copy.deepcopy(source_manifest)
    manifest['derived_from_archive'] = str(source_path)
    manifest['derived_from_archive_sha256'] = sha256(source_path)
    manifest['selection_input_file'] = str(input_csv.resolve())
    manifest['selection_input_sha256'] = sha256(input_csv)
    manifest['selection_script_sha256'] = sha256(Path(__file__))
    manifest['selected_molecule_ids'] = [row['molecule_id'] for row in rows]
    manifest['molecule_count'] = len(selected)
    manifest['max_prediction_abs_difference'] = max(
        abs(-m['target_mean'] - m['input_predicted_log2mic']) for m in selected)
    validation = {
        'molecules': len(selected),
        'seed_conformer_samples': sum(len(m['samples']) for m in selected),
        'all_passed': all(m['all_passed'] for m in selected),
        'maximum_prediction_difference': manifest['max_prediction_abs_difference'],
        'unimol_source_unchanged': manifest['unimol_source_unchanged'],
    }
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / f'{prefix}_ig.json').exists():
        raise FileExistsError(f'{prefix} already computed: {destination}')
    with tempfile.TemporaryDirectory(prefix=f'.{prefix}.stage_', dir=destination) as temp:
        stage = Path(temp)
        archive = stage / f'{prefix}_ig.json'
        write_json(archive, {'schema_version': bundle['schema_version'],
                             'manifest': manifest, 'molecules': selected,
                             'figures': {'numerical_validation': validation}})
        for suffix in ('.csv', '_atom_scores.csv'):
            source_csv = source_dir / f'{source_prefix}{suffix}'
            with source_csv.open(encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                output_rows = [r for r in reader if r['molecule_id'] in selected_ids]
            if suffix == '.csv' and len(output_rows) != len(rows):
                raise ValueError('Source summary does not contain all selected molecules')
            with (stage / f'{prefix}{suffix}').open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(output_rows)
        if not skip_plots:
            from plot_core_ig import plot_results
            plot_results(archive, stage)
        products = list(stage.iterdir())
        conflicts = [p.name for p in products if (destination / p.name).exists()]
        if conflicts:
            raise FileExistsError('Refuse to overwrite existing results: ' + ', '.join(conflicts))
        for product in sorted(products, key=lambda p: p == archive):
            product.replace(destination / product.name)
    print('Reused validated IG archive:', source_path, flush=True)
    print('Results:', destination / f'{prefix}_ig.json', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-csv', type=Path, default=HERE / 'case_data' / 'case_data.csv')
    parser.add_argument('--out-dir', type=Path, default=HERE / 'case_data' / 'explain',
                        help='Output root; results are saved in <out-dir>/<CSV stem>/')
    parser.add_argument('--core-id', default='CORE0012', help='Source core identifier')
    parser.add_argument('--reuse-archive', type=Path,
                        help='Reuse a completed IG archive after exact input and quality checks')
    parser.add_argument('--repo-root', type=Path, default=HERE.parent,
                        help='AntiBacNet project containing the reg checkpoints (default: public_code/AntiBacNet)')
    parser.add_argument('--data-path', type=Path,
                        default=HERE / 'case_data' / 'Process_data' / 'reg',
                        help='Uni-Mol data root created by prepare_case_lmdb.py')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 1998, 2023, 2024, 2025])
    parser.add_argument('--conformer-ids', type=int, nargs='+')
    parser.add_argument('--molecule-ids', nargs='+', help='Optional subset such as M01; default all')
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--max-steps', type=int, default=1024)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--integration-batch-size', type=int, default=16)
    parser.add_argument('--skip-plots', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Resume the hidden work directory using identical inputs and settings')
    opt = parser.parse_args()
    if opt.steps < 2 or opt.max_steps < 2 * opt.steps or opt.threads < 1 or opt.integration_batch_size < 1:
        parser.error('Need steps >= 2, max-steps >= 2*steps and threads >= 1')
    if len(set(opt.seeds)) != len(opt.seeds):
        parser.error('Seeds must be unique')
    if opt.conformer_ids is not None and (min(opt.conformer_ids) < 0 or len(set(opt.conformer_ids)) != len(opt.conformer_ids)):
        parser.error('Conformer IDs must be unique and nonnegative')
    with opt.input_csv.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    required = {'molecule_id', 'core', 'smiles', 'mic_um', 'log2mic', 'predict_log2(MIC)'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('Input must contain molecule_id, core, smiles, mic_um, log2mic, predict_log2(MIC)')
    if len({r['core'] for r in rows}) != 1 or len({canonical(r['smiles']) for r in rows}) != len(rows):
        raise ValueError('Need one core and unique molecules')
    identities = [r['molecule_id'].strip() for r in rows]
    if any(not re.fullmatch(r'M\d+', identity) for identity in identities) or len(set(identities)) != len(rows):
        raise ValueError('Need unique molecule_id values such as M01, M04, M24, M27')
    molecules = []
    for i, r in enumerate(rows, 1):
        identity = identities[i - 1]
        vals = [float(r[k]) for k in ['mic_um', 'log2mic', 'predict_log2(MIC)']]
        if not all(math.isfinite(v) for v in vals) or vals[0] <= 0 or abs(math.log2(vals[0])-vals[1]) > 1e-6:
            raise ValueError('Invalid MIC or log2 MIC: ' + identity)
        molecules.append({'molecule_id': identity, 'core_id': opt.core_id,
                          'source_row': i, 'subset': 'Preddata', 'requested_smiles': r['smiles'],
                          'core': r['core'], 'true_mic_um': vals[0], 'true_log2mic': vals[1],
                          'input_predicted_log2mic': vals[2], 'expected_changed': None})
    if opt.molecule_ids:
        if set(opt.molecule_ids) - {m['molecule_id'] for m in molecules}:
            raise ValueError('Unknown molecule ID')
        molecules = [m for m in molecules if m['molecule_id'] in opt.molecule_ids]
    prefix = opt.input_csv.stem
    destination = opt.out_dir.resolve() / prefix
    if opt.reuse_archive:
        selected_rows = [r for r in rows if r['molecule_id'] in {m['molecule_id'] for m in molecules}]
        return reuse_archive(opt.reuse_archive, opt.input_csv, selected_rows, destination, prefix,
                             skip_plots=opt.skip_plots)
    data_path = opt.data_path.resolve()
    lmdb_path = data_path / 'data_AMR_reg' / 'Preddata.lmdb'
    dict_path = data_path / 'dict.txt'
    data_manifest_path = data_path / 'case_lmdb_manifest.json'
    if not all(path.is_file() for path in (lmdb_path, dict_path, data_manifest_path)):
        raise FileNotFoundError('Case LMDB is missing; run prepare_case_lmdb.py first')
    data_manifest = json.loads(data_manifest_path.read_text())
    lmdb_hash = sha256(lmdb_path)
    dict_hash = sha256(dict_path)
    if (data_manifest.get('source_csv_sha256') != sha256(opt.input_csv)
            or data_manifest.get('molecule_ids') != identities
            or data_manifest.get('lmdb_sha256') != lmdb_hash
            or data_manifest.get('dictionary_sha256') != dict_hash):
        raise ValueError('Case CSV, LMDB or dictionary changed; regenerate with prepare_case_lmdb.py')
    destination.mkdir(parents=True, exist_ok=True)
    out = destination / f'.{prefix}.work'
    if (destination / f'{prefix}_ig.json').exists():
        raise FileExistsError(f'{prefix} already computed; use plot_core_ig.py to redraw, or a new --out-dir')
    if out.exists() and not opt.resume:
        raise FileExistsError(f'Interrupted work exists: {out}; use --resume')
    out.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(repo_root=opt.repo_root.resolve(), data_path=data_path,
        out_dir=out, task='reg', target='negative_log2mic', seeds=opt.seeds,
        subset='Preddata', conformer_ids=opt.conformer_ids,
        baseline='zero', steps=opt.steps, max_steps=opt.max_steps, atol=0.01, rtol=0.01,
        score_rtol=0.05, prediction_atol=1e-5, device=opt.device, threads=opt.threads,
        integration_batch_size=opt.integration_batch_size)
    manifest = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'arguments': {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        'input_file': str(opt.input_csv.resolve()), 'input_sha256': sha256(opt.input_csv),
        'data_lmdb_sha256': lmdb_hash, 'data_dictionary_sha256': dict_hash,
        'script_sha256': sha256(Path(__file__)), 'engine_sha256': sha256(HERE/'compute_mmp_ig.py'),
        'python': sys.version,
        'torch': torch.__version__, 'dtype': 'float32 model and float64 quadrature accumulation',
        'baseline_scope': 'zero embedding at all heavy atoms; zero bias touching heavy atoms; special tokens fixed',
        'pair_allocation': 'real-real: half each; real-special: all to real',
        'target_sign': 'positive IG = contribution toward lower predicted MIC relative to zero-embedding baseline',
        'averaging': 'equal conformer average within seed, then equal seed average',
        'source_before': source_snapshot(args.repo_root)}
    resume_molecules = None
    if opt.resume:
        previous = json.loads((out/'run_manifest.json').read_text())
        if (previous['arguments'] != manifest['arguments']
                or previous['input_sha256'] != manifest['input_sha256']
                or previous.get('data_lmdb_sha256') != lmdb_hash
                or previous.get('data_dictionary_sha256') != dict_hash):
            raise ValueError('Resume requires identical arguments and input CSV')
        # Plotting changes may be resumed; inputs, numerical engine, model
        # weights and computation settings must still match.
        if previous.get('engine_sha256') != manifest['engine_sha256']:
            raise ValueError('Resume numerical engine differs')
        for model in previous.get('checkpoints', []):
            if sha256(Path(model['file'])) != model['sha256']:
                raise ValueError('Resume model checkpoint differs: ' + model['file'])
        checkpoint = out/'molecules_partial.json'
        if not checkpoint.exists():
            checkpoint = out/'molecules.json'
        resume_molecules = json.loads(checkpoint.read_text())
        manifest['resume_history'] = previous.get('resume_history', []) + [{
            'started_utc':previous['started_utc'], 'script_sha256':previous['script_sha256'],
            'engine_sha256':previous['engine_sha256'],
            'reused_passed_samples':sum(s['passed'] for m in resume_molecules for s in m['samples'])}]
    write_json(out/'run_manifest.json', manifest)
    print(f"Explaining {len(molecules)} molecules from {opt.input_csv.name}; "
          f"seeds={opt.seeds}; output={destination}", flush=True)
    try:
        if args.device.startswith('cuda'):
            torch.cuda.set_device(args.device)
        passed = run(args, manifest, molecule_inputs=molecules, resume_molecules=resume_molecules)
        data = json.loads((out/'molecules.json').read_text())
        summary = []
        for m in data:
            seed_rows = []
            for seed in args.seeds:
                sample = [s for s in m['samples'] if s['seed']==seed]
                seed_rows.append({'molecule_id':m['molecule_id'], 'seed':seed,
                    'predict_log2(MIC)':float(np.mean([s['predicted_log2mic'] for s in sample])),
                    'core_ig':float(np.mean([np.asarray(s['total'])[m['core_query_to_atom']].sum() for s in sample])),
                    'variable_ig':float(np.mean([np.asarray(s['total'])[m['changed_atom_indices']].sum() for s in sample]))})
            m['seed_summaries'] = seed_rows
            error = abs(-m['target_mean']-m['input_predicted_log2mic'])
            summary.append({'molecule_id':m['molecule_id'], 'core':m['core'], 'smiles':m['requested_smiles'],
                'mic_um':m['true_mic_um'], 'log2mic':m['true_log2mic'],
                'predict_log2(MIC)':-m['target_mean'], 'source_predict_log2(MIC)':m['input_predicted_log2mic'],
                'prediction_abs_difference':error, 'reference_negative_log2mic':m['reference_mean'],
                'ig_sum':float(sum(m['total_mean'])),
                'core_ig':float(np.asarray(m['total_mean'])[m['core_query_to_atom']].sum()),
                'variable_ig':float(np.asarray(m['total_mean'])[m['changed_atom_indices']].sum()),
                'n_seed_conformers':len(m['samples']), 'all_passed':m['all_passed']})
        write_json(out/'molecules.json', data)
        write_csv(out/'molecule_summary.csv', summary)
        manifest['source_prediction_comparison'] = (
            'Historical source predictions are reported for comparison; '
            'regenerated coordinates may produce different predictions')
        manifest['max_prediction_abs_difference'] = max(r['prediction_abs_difference'] for r in summary)
        manifest['status'] = 'complete' if passed else 'quality_failed'
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        raise
    finally:
        manifest['source_after'] = source_snapshot(args.repo_root)
        manifest['unimol_source_unchanged'] = manifest['source_before']==manifest['source_after']
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(out/'run_manifest.json', manifest)
    if not manifest['unimol_source_unchanged']:
        raise RuntimeError('Original Uni-Mol source changed')
    if not passed:
        print('IG quality failed: inspect quality.csv; no final plots exported')
        return 2
    # One archive contains metadata, all seed/conformer samples and drawing geometry.
    # It replaces separate manifests, quality tables and seed summaries.
    archive = out / f'{prefix}_ig.json'
    bundle = {'schema_version': 1, 'manifest': manifest, 'molecules': data}
    write_json(archive, bundle)
    write_csv(out / f'{prefix}.csv', summary)
    shutil.copyfile(out/'atom_scores.csv', out/f'{prefix}_atom_scores.csv')
    if not opt.skip_plots:
        from plot_core_ig import plot_results
        plot_results(archive, out)
    products = [p for p in out.iterdir() if p.name == f'{prefix}.csv' or p.name.startswith(prefix+'_')]
    conflicts = [p.name for p in products if (destination/p.name).exists()]
    if conflicts:
        raise FileExistsError('Refuse to overwrite existing results: ' + ', '.join(conflicts))
    # Publish the archive last: its presence marks a complete result.
    for product in sorted(products, key=lambda p: p == archive):
        product.replace(destination/product.name)
    shutil.rmtree(out)
    print('Results:', destination / f'{prefix}_ig.json')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
