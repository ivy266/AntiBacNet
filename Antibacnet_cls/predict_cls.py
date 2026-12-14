#!/usr/bin/env python3
"""
Run test inference for the classification models of all seeds and compute evaluation metrics.
Usage:
    cd Antibacnet_cls
    python predict_cls.py
    # or specify GPU / seeds:
    python predict_cls.py --gpu 2 --seeds 42 1234

Data path:      ../data/cls (shared, does not vary with seed)
Models/results: Antibacnet_cls_v0/AMR_project_{seed}/
"""
import argparse
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, auc, balanced_accuracy_score, f1_score,
    matthews_corrcoef, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)

# ──────────────────────────────────────────────────────────────────────────────
# Path configuration
# ──────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).parent.resolve()
INFER_SCRIPT = str(SCRIPT_DIR / '..' / 'unimol' / 'infer.py')
UNIMOL_DIR   = str(SCRIPT_DIR / '..' / 'unimol')

DATA_PATH    = str(SCRIPT_DIR / '..' / 'data' / 'cls')            # shared data directory
PROJECT_ROOT = SCRIPT_DIR                                         # AMR_project_{seed} lives next to this script
GT_ROOT      = SCRIPT_DIR / '..' / 'data' / 'scaffold_model_data' / 'cls'  # ground-truth CSV directory (contains test.csv)

SEEDS_DEFAULT = [1234, 1998, 2023, 2024, 2025]
SUBSETS       = ['test', ] # 'test', 'smi_test', 'strict_test'

TASK_NAME   = 'data_AMR'
TASK_NUM    = 2
LOSS_FUNC   = 'finetune_cross_entropy'
DICT_NAME   = 'dict.txt'
CONF_SIZE   = 11
ONLY_POLAR  = 0
BATCH_SIZE  = 64


# ──────────────────────────────────────────────────────────────────────────────
# Result parsing
# ──────────────────────────────────────────────────────────────────────────────

def get_csv_results(predict_path: str, csv_path: str) -> pd.DataFrame:
    """Parse the pkl produced by infer.py and return a DataFrame of smiles -> mean predict_prob.
    Also save the mean attention as JSON.
    """
    predict = pd.read_pickle(predict_path)
    smi_list, prob_list = [], []
    attention_dict: dict = defaultdict(list)

    for batch in predict:
        sz = batch['bsz']
        for i in range(sz):
            smi = batch['smi_name'][i]
            smi_list.append(smi)
            prob_list.append(batch['prob'][i][1].cpu().tolist())  # P(active)
            attention_dict[smi].append(batch['attention'][i])

    smiles_atten_dict = {
        smi: np.mean(vals, axis=0).tolist()
        for smi, vals in attention_dict.items()
    }
    atten_path = csv_path.replace('.csv', '_atten.json')
    with open(atten_path, 'w') as f:
        json.dump(smiles_atten_dict, f)

    df = pd.DataFrame({'smiles': smi_list, 'predict_prob': prob_list})
    df = df.groupby('smiles')['predict_prob'].mean().reset_index() # average over the 11 conformers
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation metrics
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_metrics(actual, predicted, threshold: float = 0.5):
    pred_cls = (predicted >= threshold).astype(int)
    pr_p, pr_r, _ = precision_recall_curve(actual, predicted)
    return dict(
        ACC      = accuracy_score(actual, pred_cls),
        ROC_AUC  = roc_auc_score(actual, predicted),
        PR_AUC   = auc(pr_r, pr_p),
        Precision= precision_score(actual, pred_cls),
        Recall   = recall_score(actual, pred_cls),
        F1       = f1_score(actual, pred_cls),
        MCC      = matthews_corrcoef(actual, pred_cls),
        BACC     = balanced_accuracy_score(actual, pred_cls),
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
        gt_df = pd.read_csv(GT_ROOT / f'{subset}.csv')[['smiles', 'label']]
        merged = pd.merge(gt_df, predict_df, on='smiles')
        merged.to_csv(csv_path, index=False)

        # Step 3: compute metrics
        m = evaluate_metrics(merged['label'].values, merged['predict_prob'].values)
        metrics_all[subset] = m

    # Step 4: print summary
    label_map = {'test': 'Test      '}
    for subset, m in metrics_all.items():
        tag = label_map.get(subset, subset)
        print(
            f'  {tag} | ACC={m["ACC"]:.4f}  ROC-AUC={m["ROC_AUC"]:.4f}  PR-AUC={m["PR_AUC"]:.4f}'
            f'  Prec={m["Precision"]:.4f}  Rec={m["Recall"]:.4f}'
            f'  F1={m["F1"]:.4f}  MCC={m["MCC"]:.4f}  BACC={m["BACC"]:.4f}'
        )

    print(f'{"#"*20} Finished seed={seed} {"#"*20}')


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='AMR classification inference & evaluation')
    parser.add_argument('--gpu',   default='2', help='CUDA_VISIBLE_DEVICES (default: 2)')
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS_DEFAULT,
                        help='seeds to run (default: 1234 1998 2023 2024 2025)')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    for seed in args.seeds:
        process_seed(seed, args.gpu)
    print('\nAll done.')


# nohup python predict_cls.py --gpu 1 > predict_cls.log 2>&1 &