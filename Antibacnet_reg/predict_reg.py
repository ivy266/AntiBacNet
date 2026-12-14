#!/usr/bin/env python3
"""
Run test inference for the regression models of all seeds and compute evaluation metrics.
Usage:
    cd Antibacnet_reg
    python predict_reg.py
    # or specify GPU / seeds:
    python predict_reg.py --gpu 1 --seeds 42 1234

Data path:      ../data/reg (shared, does not vary with seed)
Models/results: Antibacnet_reg/AMR_project_{seed}/
"""
import argparse
import json
import os
import subprocess
from collections import defaultdict
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

# ──────────────────────────────────────────────────────────────────────────────
# Path configuration
# ──────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent.resolve()
INFER_SCRIPT = str(SCRIPT_DIR / '..' / 'unimol' / 'infer.py')
UNIMOL_DIR   = str(SCRIPT_DIR / '..' / 'unimol')

DATA_PATH    = str(SCRIPT_DIR / '..' / 'data' / 'reg')            # shared data directory
PROJECT_ROOT = SCRIPT_DIR                                         # AMR_project_{seed} lives next to this script
GT_ROOT      = SCRIPT_DIR / '..' / 'data' / 'scaffold_model_data' / 'reg'  # ground-truth CSV directory (contains test.csv)

SEEDS_DEFAULT = [1234, 1998, 2023, 2024, 2025]
SUBSETS       = ['test', ] # 'test', 'smi_test', 'strict_test'

TASK_NAME  = 'data_AMR_reg'
TASK_NUM   = 1
LOSS_FUNC  = 'finetune_mse'
DICT_NAME  = 'dict.txt'
CONF_SIZE  = 11
ONLY_POLAR = 0
BATCH_SIZE = 64


# ──────────────────────────────────────────────────────────────────────────────
# Result parsing
# ──────────────────────────────────────────────────────────────────────────────

def get_csv_results(predict_path: str, csv_path: str) -> pd.DataFrame:
    """Parse the pkl produced by infer.py and return a DataFrame of smiles -> mean predict_value.
    Also save the mean attention as JSON.
    """
    predict = pd.read_pickle(predict_path)
    smi_list, predict_list = [], []
    attention_dict: dict = defaultdict(list)

    for batch in predict:
        sz = batch['bsz']
        for i in range(sz):
            smi = batch['smi_name'][i]
            smi_list.append(smi)
            val = batch['predict'][i].cpu().tolist()
            val = val[0] if isinstance(val, list) and len(val) == 1 else float(val)
            predict_list.append(val)
            attention_dict[smi].append(batch['attention'][i])

    smiles_atten_dict = {
        smi: np.mean(vals, axis=0).tolist()
        for smi, vals in attention_dict.items()
    }
    atten_path = csv_path.replace('.csv', '_atten.json')
    with open(atten_path, 'w') as f:
        json.dump(smiles_atten_dict, f)

    df = pd.DataFrame({'smiles': smi_list, 'predict_value': predict_list})
    df = df.groupby('smiles')['predict_value'].mean().reset_index() # average over the 11 conformers
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation metrics
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_reg(y: np.ndarray, f: np.ndarray) -> dict:
    mask = ~np.isnan(y)
    y, f = y[mask], f[mask]

    def rmse(a, b):
        return sqrt(((a - b) ** 2).mean())

    def mae(a, b):
        return np.abs(a - b).mean()

    def sd(a, b):
        b2 = b.reshape(-1, 1)
        a2 = a.reshape(-1, 1)
        lr = LinearRegression().fit(b2, a2)
        residuals = a2 - lr.predict(b2)
        return float((((residuals) ** 2).sum() / (len(a) - 1)) ** 0.5)

    return dict(
        MSE     = float(((y - f) ** 2).mean()),
        RMSE    = float(rmse(y, f)),
        MAE     = float(mae(y, f)),
        Pearson = float(np.corrcoef(y, f)[0, 1]),
        Spearman= float(stats.spearmanr(y, f)[0]),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Inference call
# ──────────────────────────────────────────────────────────────────────────────

def run_infer(data_path: str, results_path: str, weight_path: str,
              subset: str, gpu: str) -> None:
    cmd = [
        f'CUDA_VISIBLE_DEVICES="{gpu}"',
        'python', INFER_SCRIPT,
        '--user-dir', UNIMOL_DIR,
        data_path,
        '--task-name', TASK_NAME,
        '--valid-subset', subset,
        '--results-path', results_path,
        '--num-workers', '8',
        '--ddp-backend=c10d',
        '--batch-size', str(BATCH_SIZE),
        '--task', 'mol_finetune',
        '--loss', LOSS_FUNC,
        '--arch', 'unimol_base',
        '--classification-head-name', TASK_NAME,
        '--num-classes', str(TASK_NUM),
        '--dict-name', DICT_NAME,
        '--conf-size', str(CONF_SIZE),
        '--only-polar', str(ONLY_POLAR),
        '--path', weight_path,
        '--fp16', '--fp16-init-scale', '4', '--fp16-scale-window', '256',
        '--log-interval', '50', '--log-format', 'simple',
    ]
    full_cmd = ' '.join(cmd)
    print(f'  [infer] subset={subset}')
    result = subprocess.run(full_cmd, shell=True)
    if result.returncode != 0:
        print(f'  [WARN] infer failed for subset={subset}, returncode={result.returncode}')


# ──────────────────────────────────────────────────────────────────────────────
# Full pipeline for each seed
# ──────────────────────────────────────────────────────────────────────────────

def process_seed(seed: int, gpu: str) -> None:
    print(f'\n{"#"*20} seed={seed} {"#"*20}')

    data_path    = DATA_PATH
    results_path = str(PROJECT_ROOT / f'AMR_project_{seed}' / 'AMR_infer_save')
    weight_path  = str(PROJECT_ROOT / f'AMR_project_{seed}' / 'AMR_result_save' / 'checkpoint_best.pt')

    if not Path(weight_path).exists():
        print(f'  [SKIP] weight not found: {weight_path}')
        return

    os.makedirs(results_path, exist_ok=True)

    # Step 1: run inference on each test split
    for subset in SUBSETS:
        run_infer(data_path, results_path, weight_path, subset, gpu)

    # Step 2: parse pkl -> predict_df, merge with ground-truth labels, and save CSV
    metrics_all = {}
    for subset in SUBSETS:
        pkl_name = f'AMR_result_save_{subset}.out.pkl'
        csv_name = f'AMR_result_save_{subset}.csv'
        pkl_path = os.path.join(results_path, pkl_name)
        csv_path = os.path.join(results_path, csv_name)

        if not Path(pkl_path).exists():
            print(f'  [SKIP] pkl not found: {pkl_path}')
            continue

        predict_df = get_csv_results(pkl_path, csv_path)

        # Read ground-truth labels
        gt_df = pd.read_csv(GT_ROOT / f'{subset}.csv')[['smiles', 'activity']]
        merged = pd.merge(gt_df, predict_df, on='smiles')
        merged.to_csv(csv_path, index=False)

        # Step 3: compute metrics
        m = evaluate_reg(merged['activity'].values, merged['predict_value'].values)
        metrics_all[subset] = m

    # Step 4: print summary
    label_map = {'test': 'Test      '}
    for subset, m in metrics_all.items():
        tag = label_map.get(subset, subset)
        print(
            f'  {tag} | MSE={m["MSE"]:.4f}  RMSE={m["RMSE"]:.4f}  MAE={m["MAE"]:.4f}'
            f'  Pearson={m["Pearson"]:.4f}  Spearman={m["Spearman"]:.4f}'
        )

    print(f'{"#"*20} Finished seed={seed} {"#"*20}')


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='AMR regression inference & evaluation')
    parser.add_argument('--gpu',   default='2', help='CUDA_VISIBLE_DEVICES (default: 1)')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS_DEFAULT,
                        help='seeds to run (default: 1234 1998 2023 2024 2025)')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    for seed in args.seeds:
        process_seed(seed, args.gpu)
    print('\nAll done.')


# nohup python predict_reg.py --gpu 2 > predict_reg.log 2>&1 &
