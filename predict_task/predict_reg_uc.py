#!/usr/bin/env python3
"""
Virtual-screening prediction (regression, MC-Dropout uncertainty):
run inference on the pre-built Preddata LMDB under Process_data/reg with the
models of all seeds in Antibacnet_reg. Each model runs MC-Dropout
(--mc-T 10) for its own prediction and uncertainty; results are averaged
across seeds.

Usage:
    cd predict_task
    python predict_reg_uc.py --gpu 0
    python predict_reg_uc.py --gpu 0 --seeds 1234 2024

Output:
    Process_data/reg/results_uc/Preddata_VS_result_reg_uc.csv
    columns: smiles, reg_predict_mean, reg_predict_var, mc_dropout_mean, MIC_mean[, pred_{seed}..., mc_dropout_{seed}...]
    reg_predict_mean/reg_predict_var are log2(MIC); MIC_mean = 2^reg_predict_mean
"""
import argparse
import os
import subprocess
import sys
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent.resolve()
INFER_SCRIPT = str(SCRIPT_DIR / '..' / 'unimol' / 'infer_uc.py')   # uncertainty (MC-Dropout) version
UNIMOL_DIR   = str(SCRIPT_DIR / '..' / 'unimol')
PROJECT_ROOT = SCRIPT_DIR / '..' / 'Antibacnet_reg'

DATASETS = {
    'Preddata': SCRIPT_DIR / 'Process_data' / 'reg',
}

SEEDS_DEFAULT = [1234, 1998, 2023, 2024, 2025]

# Inference params (match training)
TASK_NAME  = 'data_AMR_reg'
REG_HEAD   = 'data_AMR_reg'
LOSS_FUNC  = 'unimol_infer_VS_reg'
TASK_NUM   = 1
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
        '--classification-head-name', REG_HEAD,
        '--num-classes', str(TASK_NUM),
        '--pooler-dropout', str(DROPOUT),   # keep dropout for MC-Dropout
        '--dict-name', DICT_NAME,
        '--conf-size', str(CONF_SIZE),
        '--only-polar', str(ONLY_POLAR),
        '--path', weight_path,
        '--fp16', '--fp16-init-scale', '4', '--fp16-scale-window', '256',
        '--log-interval', '50', '--log-format', 'simple',
        # regression: no --classification flag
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
    Parse the infer_uc.py (regression) pkl; per molecule (per conformer):
      - predict_value  : predicted log2(MIC)
      - mc_dropout_unc : MC-Dropout uncertainty, shape (1,) -> scalar
    Averaged over conformers.
    """
    rows = []
    for batch in pd.read_pickle(pkl_path):
        for i in range(batch['bsz']):
            val = batch['predict'][i].cpu().tolist()
            val = val[0] if isinstance(val, list) and len(val) == 1 else float(val)
            # regression uncertainty has shape (1,); squeeze to scalar
            mc_val = batch['mc_dropout_uncertainty'][i]
            if hasattr(mc_val, 'squeeze'):
                mc_val = mc_val.squeeze(-1)
            rows.append({
                'smiles':        batch['smi_name'][i],
                'predict_value': val,
                'mc_dropout_unc': _to_float(mc_val),
            })
    df = pd.DataFrame(rows)
    # average over conformers (11 per molecule)
    return df.groupby('smiles')[['predict_value', 'mc_dropout_unc']].mean().reset_index()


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
                'predict_value':  f'pred_{seed}',
                'mc_dropout_unc': f'mc_dropout_{seed}',
            })
            all_dfs.append(df)
        else:
            print(f'  [WARN] pkl not found: {pkl}')

    if not all_dfs:
        raise RuntimeError(f'{name}: no valid inference results')

    # merge results across seeds
    merged = reduce(lambda a, b: pd.merge(a, b, on='smiles', how='outer'), all_dfs)
    pred_cols = [c for c in merged.columns if c.startswith('pred_')]
    mc_cols   = [c for c in merged.columns if c.startswith('mc_dropout_')]

    # mean/var across seeds
    merged['reg_predict_mean'] = merged[pred_cols].mean(axis=1)
    merged['reg_predict_var']  = merged[pred_cols].var(axis=1, ddof=1).fillna(0.0)
    merged['mc_dropout_mean']  = merged[mc_cols].mean(axis=1)   # mean MC-Dropout uncertainty across seeds
    # back-transform to MIC (ug/mL); model predicts log2(MIC)
    merged['MIC_mean'] = np.power(2.0, merged['reg_predict_mean'])

    # sort by mean asc (low MIC = high activity), then var asc
    merged = merged.sort_values(
        ['reg_predict_mean', 'reg_predict_var'], ascending=[True, True]
    ).reset_index(drop=True)

    cols_order = (
        ['smiles', 'reg_predict_mean', 'reg_predict_var', 'mc_dropout_mean', 'MIC_mean']
        + pred_cols
        + mc_cols
    )
    merged = merged[cols_order]

    results_root.mkdir(parents=True, exist_ok=True)
    out_csv = results_root / f'{name}_VS_result_reg_uc.csv'
    merged.to_csv(out_csv, index=False)
    print(f'\nSaved {len(merged)} molecules → {out_csv}')
    print(merged.head(10).to_string(index=False))


# ── Entry point ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='VS regression inference (MC-Dropout uncertainty) on Preddata'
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
# nohup python predict_reg_uc.py --gpu 0 > predict_reg_uc.log 2>&1 &
