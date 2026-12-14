# AntiBacNet Case Study: Integrated Gradients

This workflow uses the SMILES in `case_data/case_data.csv`, molecular conformations, and trained regression models to calculate atom-level Integrated Gradients (IG) contributions.

## Workflow

The case LMDB and IG results are already included. To recompute IG with the existing LMDB, run this from the `explain_model` directory with a new output directory:

```bash
python explain_core.py --out-dir case_data/explain_rerun
```

To rebuild the case LMDB from `case_data/case_data.csv` first, run `python prepare_case_lmdb.py --overwrite`. This generates conformations and saves them to `case_data/Process_data/reg/data_AMR_reg/Preddata.lmdb`. `explain_core.py` loads the LMDB and trained regression models, calls `compute_mmp_ig.py` to calculate predictions and IG scores, and generates the results and molecular figures.

To redraw figures from an existing IG archive without recomputing IG, run:

```bash
python plot_core_ig.py
```

The included results are under `case_data/explain/case_data/`: `case_data_ig.json` (IG archive), `case_data.csv` (prediction summary), `case_data_atom_scores.csv` (atom-level scores), and molecular figures. The rerun command above writes the same types of files under `case_data/explain_rerun/case_data/`. Use another unused `--out-dir` for subsequent reruns.
