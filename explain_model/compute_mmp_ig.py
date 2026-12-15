#!/usr/bin/env python3
"""Numerical IG engine for molecules supplied by explain_core.py."""
from __future__ import annotations

import copy
import csv
import gc
import hashlib
import importlib
import json
import pickle
import sys
from pathlib import Path

# Prevent imports from writing bytecode into the original repository.
sys.dont_write_bytecode = True

import lmdb
import numpy as np
import torch
from rdkit import Chem

# Numerical integrated gradients and atom allocation

def joint_ig(forward, actual, baseline, steps, batch_size=1):
    """Gauss-Legendre IG for a scalar output and a tuple of continuous inputs.

    Default one node at a time; optional node batching bounds GPU memory.
    Accumulation is float64;
    the model and gradient inputs remain float32. No model parameters change.
    """
    if steps < 2:
        raise ValueError("At least two integration nodes are required")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if batch_size > 1 and any(x.shape[0] != 1 for x in actual):
        raise ValueError("Batched quadrature requires one molecule in the input")
    differences = tuple(x - b for x, b in zip(actual, baseline))
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    accumulators = [torch.zeros_like(x, dtype=torch.float64) for x in actual]
    if batch_size == 1:
        for alpha, weight in zip((nodes + 1) / 2, weights / 2):
            interpolated = tuple(
                (b + float(alpha) * d).detach().requires_grad_(True)
                for b, d in zip(baseline, differences)
            )
            output = forward(*interpolated)
            if output.numel() != 1:
                raise ValueError("IG forward must produce one scalar")
            gradients = torch.autograd.grad(output, interpolated)
            for accumulator, gradient in zip(accumulators, gradients):
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError("Non-finite IG gradient")
                accumulator.add_(gradient.double(), alpha=float(weight))
    else:
        # Independent integration nodes share a model call; there is no mixing
        # between molecules/nodes. The forward must return one scalar per node.
        alphas, weights = (nodes + 1) / 2, weights / 2
        for start in range(0, steps, batch_size):
            count = min(batch_size, steps - start)
            interpolated = []
            for b, d in zip(baseline, differences):
                alpha = torch.as_tensor(alphas[start:start+count], device=d.device,
                                        dtype=d.dtype).reshape(count, *([1]*(d.ndim-1)))
                interpolated.append((b + alpha*d).detach().requires_grad_(True))
            output = forward(*interpolated)
            if output.numel() != count:
                raise ValueError("Batched IG forward must return one scalar per node")
            gradients = torch.autograd.grad(output.sum(), interpolated)
            for accumulator, gradient in zip(accumulators, gradients):
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError("Non-finite IG gradient")
                w = torch.as_tensor(weights[start:start+count],device=gradient.device,
                                    dtype=torch.float64).reshape(count,*([1]*(gradient.ndim-1)))
                accumulator.add_((gradient.double()*w).sum(0,keepdim=True))
    return tuple(d.double() * a for d, a in zip(differences, accumulators))


def atom_scores(embedding_ig, pair_ig, atom_positions):
    """Allocate every directed pair entry exactly once to real atoms.

    Real-real entries split equally between their two endpoints (including
    diagonal entries). Real-special entries go entirely to the real atom.
    Special-special input changes must be zero by baseline construction.
    """
    positions = list(atom_positions)
    e = embedding_ig[0].sum(-1).detach().cpu().numpy()
    p = pair_ig[0].sum(0).detach().cpu().numpy()  # [heads,N,N] -> [N,N]
    special = [i for i in range(len(e)) if i not in positions]
    real = np.ix_(positions, positions)
    sub = p[real]
    pair = 0.5 * (sub.sum(0) + sub.sum(1))
    if special:
        pair += p[np.ix_(positions, special)].sum(1)
        pair += p[np.ix_(special, positions)].sum(0)
    emb = e[positions]
    unexplained = float(e[special].sum() + p[np.ix_(special, special)].sum())
    if abs(unexplained) > 1e-8:
        raise ValueError("Changed special-token features cannot be dropped")
    return emb, pair, emb + pair


def converged_ig(forward, actual, baseline, positions, steps=64, max_steps=256,
                 atol=0.01, rtol=0.01, score_rtol=0.05, batch_size=1):
    """Require completeness and agreement with the preceding quadrature size."""
    if max_steps < 2 * steps:
        raise ValueError("max_steps must be at least twice steps for convergence")
    with torch.no_grad():
        endpoint = float(forward(*actual).item())
        reference = float(forward(*baseline).item())
    delta = endpoint - reference
    previous = None
    history = []
    n = steps
    while True:
        attrs = joint_ig(forward, actual, baseline, n, batch_size=batch_size)
        emb, pair, total = atom_scores(*attrs, positions)
        attr_sum = float(sum(a.sum().item() for a in attrs))
        error = attr_sum - delta
        complete = abs(error) <= atol + rtol * abs(delta)
        # Compare both channels separately to avoid cancellation hiding change.
        channels = np.concatenate([emb, pair])
        change = None if previous is None else float(
            np.abs(channels - previous).sum() /
            max(np.abs(channels).sum(), atol, 1e-12)
        )
        stable = change is not None and change <= score_rtol
        passed = complete and stable
        history.append({"steps": n, "ig_sum": attr_sum,
                        "completeness_error": error,
                        "score_change_l1_relative": change,
                        "complete": bool(complete), "stable": bool(stable)})
        if passed or n == max_steps:
            return {"embedding": emb, "pair": pair, "total": total,
                    "endpoint": endpoint, "reference": reference,
                    "delta": delta, "ig_sum": attr_sum,
                    "completeness_error": error, "steps": n,
                    "score_change_l1_relative": change,
                    "passed": bool(passed), "history": history}
        previous = channels
        n = min(n * 2, max_steps)


def make_baseline(embedding, bias, positions, mask_embedding, kind="zero"):
    """Default to zero heavy-atom embeddings and bias touching real atoms.

    Special-token embeddings and special-special bias stay unchanged.
    The optional mask reference is retained for explicit sensitivity analyses.
    """
    e0 = embedding.clone()
    if kind == "mask":
        e0[:, positions] = mask_embedding
    elif kind == "zero":
        e0[:, positions] = 0
    else:
        raise ValueError("Unknown baseline: " + kind)
    b0 = bias.clone()
    b0[:, :, positions, :] = 0
    b0[:, :, :, positions] = 0
    return e0.detach(), b0.detach()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty result table")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_snapshot(root):
    return {str(p.relative_to(root)): sha256(p)
            for p in sorted((root / "unimol").rglob("*.py"))}


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES: " + smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def core_mapping(mol, core, expected_changed=None):
    """Use supplied MMP core, not an independently inferred maximum subgraph."""
    query = Chem.MolFromSmiles(core)
    if query is None:
        raise ValueError("Invalid core SMILES: " + core)
    # Match attachment atoms as heavy-atom wildcards BEFORE deleting them.
    # Deletion first removes a stereocentre's neighbour and can invalidate an
    # otherwise correct chiral match. Strip wildcard indices only from the hit.
    core_indices = [a.GetIdx() for a in query.GetAtoms() if a.GetAtomicNum() != 0]
    match_query = Chem.RWMol(query)
    for atom in query.GetAtoms():
        if atom.GetAtomicNum() == 0:
            match_query.ReplaceAtom(atom.GetIdx(), Chem.AtomFromSmarts('[!#1]'))
    full_matches = mol.GetSubstructMatches(match_query.GetMol(), useChirality=True,
                                           uniquify=False, maxMatches=10000)
    matches = sorted({tuple(hit[i] for i in core_indices) for hit in full_matches})
    editable = Chem.RWMol(query)
    for idx in reversed(range(query.GetNumAtoms())):
        atom = query.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() == 0:
            # Cap a terminal single-bond attachment with H before removing it.
            # Direct deletion leaves substituted pyrrolic n without its [nH]
            # and can make the drawing template impossible to kekulize.
            # Matching above still uses the original core with its attachment;
            # RemoveHs preserves the relative order of all retained heavy atoms.
            if atom.GetDegree() == 1 and atom.GetBonds()[0].GetBondType() == Chem.BondType.SINGLE:
                editable.ReplaceAtom(idx, Chem.Atom(1))
            else:
                editable.RemoveAtom(idx)
    query = Chem.RemoveHs(editable.GetMol())
    if not query.GetNumAtoms():
        raise ValueError("MMP core is empty after removing attachment dummies")
    if not matches:
        raise ValueError("Supplied MMP core does not match stored molecule")
    atom_sets = {frozenset(hit) for hit in matches}
    if len(atom_sets) != 1:
        raise ValueError("Core has multiple locations; supply an unambiguous core")
    hit = list(matches[0])
    changed = sorted(set(range(mol.GetNumAtoms())) - set(hit))
    if expected_changed is not None and len(changed) != expected_changed:
        raise ValueError("Changed-fragment count disagrees with source MMP table")
    return {"core_query_smiles": Chem.MolToSmiles(query),
            "core_query_mol_block": Chem.MolToMolBlock(query),
            "core_query_to_atom": hit, "changed_atom_indices": changed,
            "equivalent_core_match_count": len(matches)}


def find_records(lmdb_path, smiles_list):
    """Match the lexicographic cursor order used by unicore.data.LMDBDataset."""
    wanted = {canonical(s) for s in smiles_list}
    found = {}
    env = lmdb.open(str(lmdb_path), subdir=False, readonly=True, lock=False,
                    readahead=False, meminit=False)
    try:
        with env.begin() as transaction:
            for dataset_index, (key, value) in enumerate(transaction.cursor()):
                if not key.isdigit():
                    raise ValueError("Expected original numeric LMDB keys")
                record = pickle.loads(value)
                identity = canonical(record["smi"])
                if identity in wanted:
                    if identity in found:
                        raise ValueError("Ambiguous duplicate SMILES in LMDB")
                    found[identity] = (dataset_index, record)
    finally:
        env.close()
    missing = wanted - set(found)
    if missing:
        raise ValueError("Requested molecules absent from " + str(lmdb_path)
                         + ": " + "; ".join(sorted(missing)))
    return found


def stored_heavy_mol(record):
    mol = record.get("mol")
    if mol is None:
        mol = Chem.AddHs(Chem.MolFromSmiles(record["smi"]))
    else:
        mol = Chem.Mol(mol)
    # RemoveHs adjusts stereo tags when explicit H disappears. Deleting H with
    # RWMol alone can invert chiral SMILES even though heavy atom order is fixed.
    params = Chem.RemoveHsParameters()
    params.removeIsotopes = True
    params.removeDefiningBondStereo = True
    heavy = Chem.RemoveHs(mol, params)
    symbols = [symbol for symbol in record["atoms"] if symbol != "H"]
    if symbols != [atom.GetSymbol() for atom in heavy.GetAtoms()]:
        raise ValueError("Stored mol and LMDB atom ordering disagree")
    if canonical(record["smi"]) != Chem.MolToSmiles(heavy, isomericSmiles=True):
        raise ValueError("Stored mol and SMILES chemical identities disagree")
    return heavy


class ExplainForward:
    def __init__(self, model, task, head, target):
        self.model, self.task, self.head, self.target = model, task, head, target
        self.padding_mask = None

    def raw(self, embedding, bias):
        batch, heads, n, _ = bias.shape
        # The original encoder updates its bias in place; clone each invocation.
        padding_mask = self.padding_mask
        if padding_mask is not None and padding_mask.shape[0] != batch:
            padding_mask = padding_mask.expand(batch, -1)
        features = self.model.encoder(
            embedding, padding_mask=padding_mask,
            attn_mask=bias.reshape(batch * heads, n, n).clone())[0]
        return self.model.classification_heads[self.head](features)

    def score(self, raw):
        if self.target == "negative_log2mic":
            return -(raw[:, 0] * self.task.std + self.task.mean)
        if self.target == "active_probability":
            return raw.softmax(-1)[:, 1]
        return raw[:, 1] - raw[:, 0]

    def __call__(self, embedding, bias):
        return self.score(self.raw(embedding, bias)).squeeze(0)


def load_model(root, checkpoint, task_kind, device, data_path):
    from unicore import options, tasks
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    task_name = "data_AMR_reg" if task_kind == "reg" else "data_AMR"
    if state.get("args") is not None:
        config = copy.deepcopy(state["args"])
    else:
        # Released checkpoints retain only state["model"]. Reconstruct the
        # training architecture and data settings with the same Uni-Mol parser
        # used by infer.py; strict state loading below checks their compatibility.
        if set(state) != {"model"}:
            raise ValueError("Checkpoint has no architecture args and is not model-only")
        seed_dir = checkpoint.parent.parent.name
        if not seed_dir.startswith("AMR_project_") or not seed_dir.removeprefix("AMR_project_").isdigit():
            raise ValueError("Cannot recover model seed from checkpoint directory")
        seed = int(seed_dir.removeprefix("AMR_project_"))
        parser = options.get_validation_parser()
        options.add_model_args(parser)
        config = options.parse_args_and_arch(parser, input_args=[
            str(data_path), "--task", "mol_finetune",
            "--loss", "finetune_mse" if task_kind == "reg" else "finetune_cross_entropy",
            "--arch", "unimol_base", "--task-name", task_name,
            "--classification-head-name", task_name,
            "--num-classes", "1" if task_kind == "reg" else "2",
            "--dict-name", "dict.txt", "--conf-size", "11", "--only-polar", "0",
            "--pooler-dropout", "0.1", "--seed", str(seed),
            "--batch-size", "64" if task_kind == "reg" else "32",
        ])
    if config.task_name != task_name or config.num_classes != (1 if task_kind == "reg" else 2):
        raise ValueError("Checkpoint task does not match --task")
    if config.only_polar != 0:
        raise ValueError("This heavy-atom workflow requires only_polar=0")
    config.data = str(data_path)
    config.mode = "train"  # original forward returns prediction, not representation
    config.fp16 = False
    config.bf16 = False
    config.no_shuffle = True
    task = tasks.setup_task(config)
    model = task.build_model(config)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.float().to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, task, config


def run(args, manifest, molecule_inputs, resume_molecules=None):
    """Compute IG for unique molecules supplied by the case driver."""
    root, out, data_path = args.repo_root, args.out_dir, args.data_path
    sys.path[:0] = [str(root / "unimol"), str(root)]
    import unimol
    if Path(unimol.__file__).resolve().parent != root / "unimol":
        raise RuntimeError("Imported Uni-Mol does not belong to --repo-root")
    softmax_module = importlib.import_module("unicore.modules.softmax_dropout")
    previous_fused = softmax_module.HAS_SOFTMAX
    softmax_module.HAS_SOFTMAX = False
    manifest["fused_softmax_originally_available"] = bool(previous_fused)
    manifest["fused_softmax_used"] = False
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    molecules = copy.deepcopy(molecule_inputs)
    if not molecules or len({m["molecule_id"] for m in molecules}) != len(molecules):
        raise ValueError("Molecule inputs must have unique molecule_id values")
    records = {}
    task_name = "data_AMR_reg" if args.task == "reg" else "data_AMR"
    for subset in sorted({m["subset"] for m in molecules}):
        path = data_path / task_name / (subset + ".lmdb")
        if not path.is_file():
            raise FileNotFoundError(path)
        records[subset] = find_records(path, [m["requested_smiles"] for m in molecules if m["subset"] == subset])
    for item in molecules:
        raw_idx, record = records[item["subset"]][canonical(item["requested_smiles"])]
        mol = stored_heavy_mol(record)
        item.update(core_mapping(mol, item["core"], item["expected_changed"]))
        item.update({"lmdb_index": raw_idx, "smiles": record["smi"],
                     "mol_block": Chem.MolToMolBlock(mol),
                     "atom_symbols": [atom.GetSymbol() for atom in mol.GetAtoms()],
                     "samples": []})
    if resume_molecules is not None:
        saved = {m["molecule_id"]: m for m in resume_molecules}
        if set(saved) != {m["molecule_id"] for m in molecules}:
            raise ValueError("Resume molecule IDs differ")
        for item in molecules:
            prior = saved[item["molecule_id"]]
            for key in ("requested_smiles", "core", "lmdb_index", "atom_symbols", "core_query_to_atom"):
                if prior[key] != item[key]:
                    raise ValueError("Resume atom mapping or input differs: " + key)
            item["samples"] = [r for r in prior["samples"] if r["passed"]]
            keys = [(r["seed"], r["conformer_id"]) for r in item["samples"]]
            if len(set(keys)) != len(keys):
                raise ValueError("Duplicate resume sample keys")
    manifest["molecule_count"] = len(molecules)
    try:
        for seed in args.seeds:
            checkpoint = root / ("Antibacnet_" + args.task) / ("AMR_project_" + str(seed)) / "AMR_result_save/checkpoint_best.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            model, task, config = load_model(root, checkpoint, args.task, args.device, data_path)
            manifest.setdefault("checkpoints", []).append({"seed": seed, "sha256": sha256(checkpoint), "file": str(checkpoint)})
            conf_size = config.conf_size
            conf_ids = args.conformer_ids if args.conformer_ids is not None else list(range(conf_size))
            if any(c >= conf_size for c in conf_ids):
                raise ValueError("Conformer ID exceeds checkpoint conf_size")
            manifest["conformer_ids"] = conf_ids
            manifest["conf_size"] = conf_size
            manifest["normalization"] = ({"mean": task.mean, "std": task.std} if args.task == "reg" else None)
            for subset in records:
                task.load_dataset(subset)
            forward = ExplainForward(model, task, config.classification_head_name, args.target)
            for item in molecules:
                n_atoms = len(item["atom_symbols"])
                if config.max_atoms and n_atoms > config.max_atoms:
                    raise ValueError("Molecule would be cropped; atom mapping would be unsafe")
                record = records[item["subset"]][canonical(item["requested_smiles"])][1]
                if len(record["coordinates"]) != conf_size:
                    raise ValueError("LMDB conformer count differs from checkpoint config")
                for conf_id in conf_ids:
                    if any(r["seed"] == seed and r["conformer_id"] == conf_id for r in item["samples"]):
                        continue
                    dataset = task.dataset(item["subset"])
                    sample = dataset.collater([dataset[item["lmdb_index"] * conf_size + conf_id]])
                    net = {k: v.to(args.device) for k, v in sample["net_input"].items()}
                    tokens = net["src_tokens"]
                    expected_tokens = [task.dictionary.index(s) for s in item["atom_symbols"]]
                    expected_sequence = [task.dictionary.bos()] + expected_tokens + [task.dictionary.eos()]
                    expected_sequence += [task.dictionary.pad()] * (tokens.shape[1] - len(expected_sequence))
                    if canonical(sample["smi_name"][0]) != canonical(item["smiles"]) or tokens[0].tolist() != expected_sequence:
                        raise ValueError("Model input atom order does not match drawing molecule")
                    padding_mask = tokens.eq(task.dictionary.pad())
                    forward.padding_mask = padding_mask if padding_mask.any() else None
                    positions = list(range(1, n_atoms + 1))
                    with torch.no_grad():
                        original_raw = model(**net, features_only=True,
                                             classification_head_name=config.classification_head_name)[0]
                        embedding = model.embed_tokens(tokens).detach()
                        bias = model.gbf_proj(model.gbf(net["src_distance"], net["src_edge_type"]))
                        bias = bias.permute(0, 3, 1, 2).contiguous().detach()
                        wrapped_raw = forward.raw(embedding, bias)
                        raw_error = float((original_raw - wrapped_raw).abs().max().item())
                        if raw_error > args.prediction_atol:
                            raise ValueError("Original/wrapper prediction mismatch: " + str(raw_error))
                        mask_embedding = model.embed_tokens.weight[task.mask_idx].detach()
                    baseline = make_baseline(embedding, bias, positions, mask_embedding, args.baseline)
                    result = converged_ig(forward, (embedding, bias), baseline, positions,
                                          args.steps, args.max_steps, args.atol, args.rtol, args.score_rtol,
                                          batch_size=getattr(args, "integration_batch_size", 1))
                    for key in ("embedding", "pair", "total"):
                        result[key] = result[key].tolist()
                    result.update({"seed": seed, "conformer_id": conf_id,
                                   "original_wrapper_raw_max_error": raw_error,
                                   "predicted_log2mic": -result["endpoint"] if args.task == "reg" else None,
                                   "predicted_active_probability": float(wrapped_raw.softmax(-1)[0, 1].item()) if args.task == "cls" else None})
                    item["samples"].append(result)
                    print(f"{item['molecule_id']} seed={seed} conformer={conf_id} "
                          f"steps={result['steps']} error={result['completeness_error']:.4g} "
                          f"passed={result['passed']}", flush=True)
                    write_json(out / "molecules_partial.json", molecules)
            del forward, model, task, config
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        softmax_module.HAS_SOFTMAX = previous_fused
    atom_rows, quality_rows, summary_rows = [], [], []
    for item in molecules:
        identity = {"molecule_id": item["molecule_id"]}
        samples = item["samples"]
        totals = np.asarray([r["total"] for r in samples])
        mean = totals.mean(0)
        item["total_mean"] = mean.tolist()
        item["total_sample_sd"] = totals.std(0, ddof=1).tolist() if len(samples) > 1 else [0.0] * len(mean)
        seed_means = np.asarray([np.mean([r["total"] for r in samples if r["seed"] == seed], axis=0) for seed in args.seeds])
        item["total_seed_sd"] = seed_means.std(0, ddof=1).tolist() if len(args.seeds) > 1 else [0.0] * len(mean)
        item["seed_sign_agreement"] = (np.sign(seed_means) == np.sign(mean)).mean(0).tolist()
        item["embedding_mean"] = np.mean([r["embedding"] for r in samples], axis=0).tolist()
        item["pair_mean"] = np.mean([r["pair"] for r in samples], axis=0).tolist()
        item["target_mean"] = float(np.mean([r["endpoint"] for r in samples]))
        item["reference_mean"] = float(np.mean([r["reference"] for r in samples]))
        item["all_passed"] = all(r["passed"] for r in samples)
        log2mic = -item["target_mean"] if args.task == "reg" else None
        item["predicted_mic_um"] = 2.0 ** log2mic if log2mic is not None else None
        item["predicted_active_probability"] = float(np.mean([r["predicted_active_probability"] for r in samples])) if args.task == "cls" else None
        changed = set(item["changed_atom_indices"])
        for idx, symbol in enumerate(item["atom_symbols"]):
            atom_rows.append({**identity, "atom_index": idx,
                              "element": symbol, "changed_fragment": idx in changed,
                              "embedding_ig": item["embedding_mean"][idx], "pair_bias_ig": item["pair_mean"][idx],
                              "total_ig": mean[idx], "seed_sd": item["total_seed_sd"][idx],
                              "sample_sd": item["total_sample_sd"][idx], "seed_sign_agreement": item["seed_sign_agreement"][idx]})
        for sample in samples:
            quality_rows.append({**identity, **{k: sample[k] for k in ["seed", "conformer_id", "steps", "endpoint", "reference", "ig_sum", "completeness_error", "score_change_l1_relative", "original_wrapper_raw_max_error", "passed"]}})
        summary_rows.append({**identity, "subset": item["subset"],
                             "true_mic_um": item["true_mic_um"], "predicted_mic_um": item["predicted_mic_um"],
                             "predicted_active_probability": item["predicted_active_probability"],
                             "target_mean": item["target_mean"], "reference_mean": item["reference_mean"],
                             "changed_fragment_ig": float(mean[sorted(changed)].sum()),
                             "core_ig": float(mean[item["core_query_to_atom"]].sum()),
                             "all_passed": item["all_passed"]})
    write_json(out / "molecules.json", molecules)
    write_csv(out / "atom_scores.csv", atom_rows)
    write_csv(out / "quality.csv", quality_rows)
    write_csv(out / "molecule_summary.csv", summary_rows)
    # Final JSON and tables now contain every saved sample, even if QC failed.
    (out / "molecules_partial.json").unlink(missing_ok=True)
    return all(item["all_passed"] for item in molecules)
