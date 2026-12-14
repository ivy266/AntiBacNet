# 🧬 AntiBacNet

> 📄 **Manuscript:** *Interpretable Gram-Negative Antibacterial Activity Prediction Using a Domain-Adaptive 3D Molecular Transformer*

AntiBacNet predicts antibacterial activity from molecular SMILES using a domain-adapted Uni-Mol encoder. The domain-pretrained checkpoint initializes two downstream tasks: binary classification (cls) and MIC regression (reg). The repository also includes screening scripts for new molecules and an Integrated Gradients (IG) case study.

<p align="center">
  <img src="figure/The%20workflow%20of%20Antibacnet.png" alt="AntiBacNet workflow" width="100%">
</p>

## ⚙️ Environment

The project has been run in the `amr` environment with Python 3.9.23 and PyTorch 2.7.1+cu126. An NVIDIA GPU with a driver compatible with the CUDA 12.6 PyTorch build is required for the documented training and inference commands. Runtime dependencies, including the explanation plotting libraries, are pinned in `requirements.txt`.

```bash
conda create -n amr python=3.9 -y
conda activate amr
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

## 📦 Download model checkpoints

Model checkpoints are distributed through the [AntiBacNet Zenodo record](https://doi.org/10.5281/zenodo.25176387) (DOI: `10.5281/zenodo.25176387`). Download the relevant ZIP archives and extract them under the repository root, preserving the directory structure shown below. The file name is `checkpoint_best.pt` in every case.

| Archive content                                                          | Destination under `AntiBacNet/`                                        | Needed for                                            |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------ | ----------------------------------------------------- |
| `antibio_pretrain_weight/checkpoint_best.pt`                           | `antibio_pretrain_weight/checkpoint_best.pt`                           | Fine-tuning cls or reg                                |
| `Antibacnet_cls/AMR_project_<seed>/AMR_result_save/checkpoint_best.pt` | `Antibacnet_cls/AMR_project_<seed>/AMR_result_save/checkpoint_best.pt` | Classification evaluation and prediction              |
| `Antibacnet_reg/AMR_project_<seed>/AMR_result_save/checkpoint_best.pt` | `Antibacnet_reg/AMR_project_<seed>/AMR_result_save/checkpoint_best.pt` | Regression evaluation, prediction, and IG explanation |

For the fine-tuned models, `<seed>` is one of `1234`, `1998`, `2023`, `2024`, or `2025`. Download the checkpoints for the tasks you intend to run. Prediction and explanation use the fine-tuned checkpoints directly; the domain-pretrained checkpoint is needed when fine-tuning your own models.

## 🧪 Domain-pretrained fine-tuning

`antibio_pretrain_weight/checkpoint_best.pt` is the antibacterial domain-pretrained encoder checkpoint. Both fine-tuning scripts load it with `--finetune-from-model`; this repository does not include a domain-pretraining script. The two tasks use the same Uni-Mol backbone and 11 coordinate sets per molecule (10 generated 3D conformers and one 2D coordinate set).

The CSV files included under `data/` are example data only, not the complete classification and regression datasets. Training and test LMDB files are not included. The complete datasets are available from the [AntiBacNet Zenodo record](https://doi.org/10.5281/zenodo.25176387) (DOI: `10.5281/zenodo.25176387`). To use the complete datasets, place the corresponding full `train.csv`, `valid.csv`, and `test.csv` splits at the paths below. Generate LMDB files from the CSVs before running the training or evaluation commands.

| Task                     | Training data                                           | Target                          | Fine-tuning script                  | Checkpoint selection   |
| ------------------------ | ------------------------------------------------------- | ------------------------------- | ----------------------------------- | ---------------------- |
| Classification (`cls`) | `data/scaffold_model_data/cls/{train,valid,test}.csv` | `label`: 1 active, 0 inactive | `Antibacnet_cls/amr_cls_train.sh` | Highest validation AUC |
| Regression (`reg`)     | `data/scaffold_model_data/reg/{train,valid,test}.csv` | `activity`: log₂(MIC in µM) | `Antibacnet_reg/amr_reg_train.sh` | Lowest validation RMSE |

The training CSVs have `smiles,label` or `smiles,activity` columns. Generate the LMDB files by running the data processors from `data/`:

```bash
(cd data && python cls_data_process.py && python reg_data_process.py)
```

These scripts generate conformations and write `train.lmdb`, `valid.lmdb`, and `test.lmdb` under `data/cls/data_AMR/` and `data/reg/data_AMR_reg/`. Fine-tune the tasks separately:

```bash
(cd Antibacnet_cls && bash amr_cls_train.sh)
(cd Antibacnet_reg && bash amr_reg_train.sh)
```

Each script trains seeds 1234, 1998, 2023, 2024, and 2025 and saves `AMR_project_<seed>/AMR_result_save/checkpoint_best.pt` in its task directory. Set `CUDA_VISIBLE_DEVICES` in each training script to the GPU available on your machine. The downloaded fine-tuned checkpoints can be used directly for inference without retraining.

To evaluate the downloaded or newly trained checkpoints on the labelled test sets:

```bash
(cd Antibacnet_cls && python predict_cls.py --gpu 0)
(cd Antibacnet_reg && python predict_reg.py --gpu 0)
```

## 🔬 Predict new molecules

Put molecules in `predict_task/data/predict_data.csv` with a `smiles` column. The preparation script standardizes and deduplicates SMILES, generates conformations, and writes separate classification and regression `Preddata.lmdb` files.

```bash
(cd predict_task && python data_process.py)
(cd predict_task && python predict_cls.py --gpu 0)
(cd predict_task && python predict_reg.py --gpu 0)
```

The prediction scripts average conformer-level results within each checkpoint, then summarize the five seed models.

| Task           | Output CSV                                                           | Main values                                                                                                            |
| -------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Classification | `predict_task/Process_data/cls/results/Preddata_VS_result.csv`     | `predict_mean`: mean active-class probability; `predict_var`: variance across seeds                                |
| Regression     | `predict_task/Process_data/reg/results/Preddata_VS_result_reg.csv` | `predict_mean`: mean log₂(MIC in µM); `MIC_mean = 2^predict_mean` in µM; `predict_var`: variance across seeds |

Optional MC-Dropout estimates use the same prepared LMDB files:

```bash
(cd predict_task && python predict_cls_uc.py --gpu 0)
(cd predict_task && python predict_reg_uc.py --gpu 0)
```

Their CSVs are written under `predict_task/Process_data/{cls,reg}/results_uc/`. Use `--seeds` with any prediction script to select specific checkpoints.

## 🔍 Explain model predictions

The `explain_model/` workflow uses `explain_model/case_data/case_data.csv` and the trained regression checkpoints to compute atom-level IG scores. A case-specific conformer LMDB is included. To recompute IG using that LMDB, choose a new output directory because the default results already exist:

```bash
(cd explain_model && python explain_core.py --device cuda:0 --out-dir case_data/explain_rerun)
```

If the case LMDB needs to be rebuilt from the CSV, run `(cd explain_model && python prepare_case_lmdb.py --overwrite)` first. `explain_core.py` calls `compute_mmp_ig.py` and generates figures automatically. For the command above, results are saved to `explain_model/case_data/explain_rerun/case_data/`, including `case_data_ig.json`, `case_data.csv`, `case_data_atom_scores.csv`, and molecule figures. `plot_core_ig.py` can redraw figures from an existing archive without recomputing IG.

The included IG results are under `explain_model/case_data/explain/case_data/`. Use another unused `--out-dir` for subsequent reruns. See [the explanation README](explain_model/README.md) for details.

## License

The AntiBacNet source code and documentation are licensed under the [MIT License](LICENSE). The bundled Uni-Mol code retains its original copyright notices and [MIT license](unimol/LICENSE). Data and model checkpoints distributed through Zenodo may have separate reuse terms; consult the Zenodo record before redistributing them.

## 📚 Reference

AntiBacNet builds on [Uni-Mol](https://openreview.net/forum?id=6K2RM6wVqKu) (Zhou et al., ICLR 2023).
