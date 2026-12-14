#!/usr/bin/env python3
"""
Virtual-screening prediction (classification, MC-Dropout uncertainty):
run inference on the pre-built Preddata LMDB under Process_data/cls with the
models of all seeds in Antibacnet_cls. Each model runs MC-Dropout
(--mc-T 10) for its own prediction and uncertainty; results are averaged
across seeds.

Usage:
    cd predict_task
    python predict_cls_uc.py --gpu 0
    python predict_cls_uc.py --gpu 0 --seeds 1234 2024

Output:
    Process_data/cls/results_uc/Preddata_VS_result_uc.csv
    columns: smiles, cls_predict_mean, cls_predict_var, mc_dropout_mean[, prob_{seed}..., mc_dropout_{seed}...]
"""
import argparse
import os
import subprocess
import sys
from functools import reduce
from pathlib import Path

import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent.resolve()
INFER_SCRIPT = str(SCRIPT_DIR / '..' / 'unimol' / 'infer_uc.py')   # uncertainty (MC-Dropout) version
UNIMOL_DIR   = str(SCRIPT_DIR / '..' / 'unimol')
PROJECT_ROOT = SCRIPT_DIR / '..' / 'Antibacnet_cls'

DATASETS = {
    'Preddata': SCRIPT_DIR / 'Process_data' / 'cls',
}

SEEDS_DEFAULT = [1234, 1998, 2023, 2024, 2025]

# Inference params (match training)
TASK_NAME  = 'data_AMR'
CLS_HEAD   = 'data_AMR'
LOSS_FUNC  = 'unimol_infer_VS'
TASK_NUM   = 2
DICT_NAME  = 'dict.txt'
CONF_SIZE  = 11
ONLY_POLAR = 0
BATCH_SIZE = 128
VS_SUBSET  = 'Preddata'
DROPOUT    = 0.1   # keep dropout for MC-Dropout
MC_T       = 10    # MC-Dropout samples


# ── Inference ──────────────────────────────────────────────────────────────────────

def run_infer(data_path: str, results_path: str, weight_path: str, gpu: str) -> None:
    cmd = [
        sys.executable, INFER_SCRIPT,
        '--user-dir', UNIMOL_DIR,
        data_path,
        '--task-name', TASK_NAME,
        '--valid-subset', VS_SUBSET,
        '--results-path', results_path,
        '--num-workers', '8',
        '--ddp-backend=c10d',
        '--batch-size', str(BATCH_SIZE),
        '--task', 'mol_finetune',
        '--loss', LOSS_FUNC,
        '--arch', 'unimol_base',
        '--classification-head-name', CLS_HEAD,
        '--num-classes', str(TASK_NUM),
        '--pooler-dropout', str(DROPOUT),   # keep dropout for MC-Dropout
        '--dict-name', DICT_NAME,
        '--conf-size', str(CONF_SIZE),
        '--only-polar', str(ONLY_POLAR),
        '--path', weight_path,
        '--fp16', '--fp16-init-scale', '4', '--fp16-scale-window', '256',
        '--log-interval', '50', '--log-format', 'simple',
        '--classification',        # infer_uc.py classification flag
        '--mc-dropout',            # enable MC-Dropout
        '--mc-T', str(MC_T),       # T samples per model
    ]
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    subprocess.run(cmd, check=True, env=env)


# ── Parse pkl ──────────────────────────────────────────────────────────────────

def _to_float(x):
    """Coerce tensor / numpy scalar / python float to float."""
    return x.cpu().item() if hasattr(x, 'cpu') else float(x)


def parse_pkl(pkl_path: str) -> pd.DataFrame:
    """
    Parse the infer_uc.py pkl; per molecule (per conformer):
      - predict_prob   : predicted probability of class 1
      - mc_dropout_unc : MC-Dropout uncertainty (variance of class 1)
    Averaged over conformers.
    """
    rows = []
    for batch in pd.read_pickle(pkl_path):
        for i in range(batch['bsz']):
            rows.append({
                'smiles':        batch['smi_name'][i],
                'predict_prob':  _to_float(batch['prob'][i][1]),
                'mc_dropout_unc': _to_float(batch['mc_dropout_uncertainty'][i]),
            })
    df = pd.DataFrame(rows)
    # average over conformers (11 per molecule)
    return df.groupby('smiles')[['predict_prob', 'mc_dropout_unc']].mean().reset_index()


# ── Per-dataset pipeline ──────────────────────────────────────────────────────────────

def predict_dataset(name: str, data_dir: Path, seeds: list, gpu: str) -> None:
    print(f'\n{"="*60}')
    print(f'Dataset: {name}  |  data_dir: {data_dir}')
    print(f'{"="*60}')

    results_root = data_dir / 'results_uc'

    all_dfs = []
    for seed in seeds:
        weight_path = PROJECT_ROOT / f'AMR_project_{seed}' / 'AMR_result_save' / 'checkpoint_best.pt'
        if not weight_path.exists():
            print(f'[SKIP] weight not found: {weight_path}')
            continue

        seed_dir = results_root / f'seed_{seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        print(f'\n── seed={seed} ──')
        run_infer(str(data_dir), str(seed_dir), str(weight_path), gpu)

        pkl = seed_dir / f'AMR_result_save_{VS_SUBSET}.out.pkl'
        if pkl.exists():
            df = parse_pkl(str(pkl)).rename(columns={
                'predict_prob':   f'prob_{seed}',
                'mc_dropout_unc': f'mc_dropout_{seed}',
            })
            all_dfs.append(df)
        else:
            print(f'  [WARN] pkl not found: {pkl}')

    if not all_dfs:
        raise RuntimeError(f'{name}: no valid inference results')

    # merge results across seeds
    merged = reduce(lambda a, b: pd.merge(a, b, on='smiles', how='outer'), all_dfs)
    prob_cols = [c for c in merged.columns if c.startswith('prob_')]
    mc_cols   = [c for c in merged.columns if c.startswith('mc_dropout_')]

    # mean/var across seeds
    merged['cls_predict_mean'] = merged[prob_cols].mean(axis=1)
    merged['cls_predict_var']  = merged[prob_cols].var(axis=1, ddof=1).fillna(0.0)
    merged['mc_dropout_mean']  = merged[mc_cols].mean(axis=1)   # mean MC-Dropout uncertainty across seeds

    # sort by mean desc, then var asc (confident actives first)
    merged = merged.sort_values(
        ['cls_predict_mean', 'cls_predict_var'], ascending=[False, True]
    ).reset_index(drop=True)

    cols_order = (
        ['smiles', 'cls_predict_mean', 'cls_predict_var', 'mc_dropout_mean']
        + prob_cols
        + mc_cols
    )
    merged = merged[cols_order]

    results_root.mkdir(parents=True, exist_ok=True)
    out_csv = results_root / f'{name}_VS_result_uc.csv'
    merged.to_csv(out_csv, index=False)
    print(f'\nSaved {len(merged)} molecules → {out_csv}')
    print(merged.head(10).to_string(index=False))


# ── Entry point ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='VS classification inference (MC-Dropout uncertainty) on Preddata'
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS_DEFAULT,
                        help='model seeds to use (default: 1234 1998 2023 2024 2025)')
    parser.add_argument('--gpu',   default='0', help='CUDA_VISIBLE_DEVICES (default: 0)')
    parser.add_argument('--datasets', nargs='+', default=['Preddata'],
                        choices=['Preddata'], help='datasets to predict (default: Preddata)')
    args = parser.parse_args()

    for name in args.datasets:
        data_dir = DATASETS[name]
        if not data_dir.exists():
            raise FileNotFoundError(f'data dir not found: {data_dir}')
        predict_dataset(name, data_dir, args.seeds, args.gpu)

    print('\nAll done.')


if __name__ == '__main__':
    main()


# Example:
# nohup python predict_cls_uc.py --gpu 0 > predict_cls_uc.log 2>&1 &


# Note: uncertainty is stored in the pkl (key: mc_dropout_uncertainty) and saved
# to the CSV columns mc_dropout_mean / mc_dropout_{seed}. The pkl also keeps all
# T raw MC samples (mc_preds_proba/mc_preds), i.e. more detail than the CSV.
