
import os
import pickle
import shutil
import lmdb
import pandas as pd
import numpy as np
from rdkit import Chem
from tqdm import tqdm
from rdkit.Chem import AllChem
from rdkit.Chem import MolStandardize
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
import warnings
warnings.filterwarnings(action='ignore')
from multiprocessing import Pool


# ──────────────────────────────────────────────────────────────────────────────
# SMILES standardization (desalting + charge neutralization + canonicalization)
# ──────────────────────────────────────────────────────────────────────────────

def _InitialiseNeutralisationReactions():
    """Build the reaction set used to neutralize common charged groups."""
    patts = (
        # Imidazoles
        ('[n+;H]', 'n'),
        # Amines
        ('[N+;!H0]', 'N'),
        # Carboxylic acids and alcohols
        ('[$([O-]);!$([O-][#7])]', 'O'),
        # Thiols
        ('[S-;X1]', 'S'),
        # Sulfonamides
        ('[$([N-;X2]S(=O)=O)]', 'N'),
        # Enamines
        ('[$([N-;X2][C,N]=C)]', 'N'),
        # Tetrazoles
        ('[n-]', '[nH]'),
        # Sulfoxides
        ('[$([S-]=O)]', 'S'),
        # Amides
        ('[$([N-]C=O)]', 'N'),
    )
    return [(Chem.MolFromSmarts(x), Chem.MolFromSmiles(y, False)) for x, y in patts]


_reactions = None


def NeutraliseCharges(smiles, reactions=None):
    """Apply the neutralization reactions to convert charged atoms to neutral form."""
    global _reactions
    if reactions is None:
        if _reactions is None:
            _reactions = _InitialiseNeutralisationReactions()
        reactions = _reactions
    mol = Chem.MolFromSmiles(smiles)
    replaced = False
    for reactant, product in reactions:
        while mol.HasSubstructMatch(reactant):
            replaced = True
            rms = AllChem.ReplaceSubstructs(mol, reactant, product)
            mol = rms[0]
    if replaced:
        return (Chem.MolToSmiles(mol, True), True)
    else:
        return (smiles, False)


def canonicalize_smiles(smiles):
    """Desalt (keep the largest fragment), neutralize charges, and canonicalize.
    Returns '' if the SMILES cannot be parsed.
    """
    if len(smiles) == 0:
        return ''
    mol = Chem.MolFromSmiles(smiles)
    # Desalting: keep only the largest fragment, e.g. CN(C)C.Cl -> CN(C)C
    lfc = MolStandardize.rdMolStandardize.LargestFragmentChooser()
    if mol is not None:
        mol2 = lfc.choose(mol)
        smi2 = Chem.MolToSmiles(mol2, isomericSmiles=True)
        smi, _ = NeutraliseCharges(smi2)
        return smi
    else:
        return ''


def run(line):
    """Canonicalize one SMILES string; returns '' for invalid input."""
    smi = str(line).rstrip('\n').split(',')[0]
    smi = canonicalize_smiles(smi)
    m = Chem.MolFromSmiles(smi)
    if smi == '' or m is None:
        return ''
    return smi


def smi2_2Dcoords(smi):
    mol = Chem.MolFromSmiles(smi)
    mol = AllChem.AddHs(mol)
    AllChem.Compute2DCoords(mol)
    coordinates = mol.GetConformer().GetPositions().astype(np.float32)
    len(mol.GetAtoms()) == len(coordinates), "2D coordinates shape is not align with {}".format(smi)
    return coordinates


def smi2_3Dcoords(smi,cnt):
    mol = Chem.MolFromSmiles(smi)
    mol = AllChem.AddHs(mol)
    coordinate_list=[]
    for seed in range(cnt):
        try:
            res = AllChem.EmbedMolecule(mol, randomSeed=seed)  # will random generate conformer with seed equal to -1. else fixed random seed.
            if res == 0: # res==0 means 3D embedding succeeded
                try:
                    AllChem.MMFFOptimizeMolecule(mol)       # some conformer can not use MMFF optimize
                    coordinates = mol.GetConformer().GetPositions()
                except:
                    print("Failed to generate 3D, replace with 2D")
                    coordinates = smi2_2Dcoords(smi)            
                    
            elif res == -1: # res==-1 means 3D embedding failed
                mol_tmp = Chem.MolFromSmiles(smi)
                AllChem.EmbedMolecule(mol_tmp, maxAttempts=5000, randomSeed=seed)
                mol_tmp = AllChem.AddHs(mol_tmp, addCoords=True)
                try:
                    AllChem.MMFFOptimizeMolecule(mol_tmp)       # some conformer can not use MMFF optimize
                    coordinates = mol_tmp.GetConformer().GetPositions()
                except:
                    print("Failed to generate 3D, replace with 2D")
                    coordinates = smi2_2Dcoords(smi) 
        except:
            print("Failed to generate 3D, replace with 2D")
            coordinates = smi2_2Dcoords(smi) 

        assert len(mol.GetAtoms()) == len(coordinates), "3D coordinates shape is not align with {}".format(smi)
        coordinate_list.append(coordinates.astype(np.float32))
    return coordinate_list


def inner_smi2coords(content):
    smi = content[0]
    target = content[1:]
    cnt = 10 # conformer num,all==11, 10 3d + 1 2d

    mol = Chem.MolFromSmiles(smi)
    if len(mol.GetAtoms()) > 400:
        coordinate_list =  [smi2_2Dcoords(smi)] * (cnt+1)
        print("atom num >400,use 2D coords",smi)
    else:
        coordinate_list = smi2_3Dcoords(smi,cnt)
        coordinate_list.append(smi2_2Dcoords(smi).astype(np.float32))
    mol = AllChem.AddHs(mol)
    atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]  # after add H 
    return pickle.dumps({'atoms': atoms, # with hydrogens
    'coordinates': coordinate_list, # with hydrogens
    'mol':mol,'smi': smi, 'target': target}, protocol=-1)


def smi2coords(content):
    try:
        return inner_smi2coords(content)
    except:
        print("failed smiles: {}".format(content[0]))
        return None




# ──────────────────────────────────────────────────────────────────────────────
# Path configuration (relative to this script)
# ──────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_CSV = os.path.join(SCRIPT_DIR, 'data', 'predict_data.csv')       # raw SMILES to predict
CAN_CSV   = os.path.join(SCRIPT_DIR, 'data', 'predict_data_can.csv')   # canonicalized output (*_can)

# Uni-Mol data_path layout:  {out_dir}/{task_name}/{subset}.lmdb  +  {out_dir}/dict.txt
SUBSET        = 'Preddata'                                             # dataset name -> Preddata.lmdb
OUT_CLS       = os.path.join(SCRIPT_DIR, 'Process_data', 'cls')
OUT_REG       = os.path.join(SCRIPT_DIR, 'Process_data', 'reg')
TASK_NAME_CLS = 'data_AMR'
TASK_NAME_REG = 'data_AMR_reg'
REF_DICT_CLS  = os.path.join(SCRIPT_DIR, '..', 'data', 'cls', 'dict.txt')
REF_DICT_REG  = os.path.join(SCRIPT_DIR, '..', 'data', 'reg', 'dict.txt')


def canonicalize_csv(inpath, can_path):
    """Step 1: canonicalize SMILES into a `can_smiles` column, drop duplicates,
    and save to a *_can.csv file.
    """
    df = pd.read_csv(inpath)
    src_col = 'smiles' if 'smiles' in df.columns else 'canonical_smiles'
    df['can_smiles'] = df[src_col].astype(str).apply(run)
    n_before = len(df)
    df = df[df['can_smiles'] != ''].drop_duplicates(
        subset=['can_smiles']).reset_index(drop=True)
    df.to_csv(can_path, index=False)
    print(f"SMILES canonicalized & deduplicated: {n_before} -> {len(df)}  ->  {can_path}")
    return df


def write_lmdb(can_path, out_targets, nthreads=16):
    """Step 2: read the *_can.csv, sample 3D conformers, and write {SUBSET}.lmdb
    to each (out_dir, task_name, ref_dict) target.
    """
    df = pd.read_csv(can_path)
    smiles_list = df['can_smiles'].dropna().tolist()
    print(f"Total compounds: {len(smiles_list)}")

    # Placeholder label -1 (ignored during inference)
    content_list = [(smi, -1) for smi in smiles_list]

    # Generate 3D conformers once, reused for both cls and reg
    print("Generating 3D conformers ...")
    with Pool(nthreads) as pool:
        results = list(tqdm(pool.imap(smi2coords, content_list), total=len(content_list)))
    valid_results = [r for r in results if r is not None]
    print(f"Valid compounds: {len(valid_results)} / {len(smiles_list)}")

    for out_dir, task_name, ref_dict in out_targets:
        # Copy dict.txt to data_path root (required by Uni-Mol)
        os.makedirs(out_dir, exist_ok=True)
        dict_dst = os.path.join(out_dir, 'dict.txt')
        if not os.path.exists(dict_dst):
            shutil.copy(ref_dict, dict_dst)
            print(f'Copied dict.txt -> {dict_dst}')

        # Create task_name subfolder and write {SUBSET}.lmdb
        lmdb_dir = os.path.join(out_dir, task_name)
        os.makedirs(lmdb_dir, exist_ok=True)
        output_name = os.path.join(lmdb_dir, f'{SUBSET}.lmdb')
        try:
            os.remove(output_name)
        except FileNotFoundError:
            pass

        env_new = lmdb.open(
            output_name,
            subdir=False,
            readonly=False,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=1,
            map_size=int(100e9),
        )
        txn_write = env_new.begin(write=True)
        for i, result in enumerate(valid_results):
            txn_write.put(f'{i}'.encode("ascii"), result)
        txn_write.commit()
        env_new.close()
        print(f'{SUBSET}.lmdb ({task_name}) written: {len(valid_results)} entries -> {output_name}')


if __name__ == '__main__':
    # Step 1: canonicalize -> predict_data_can.csv
    canonicalize_csv(INPUT_CSV, CAN_CSV)
    # Step 2: build conformers -> Preddata.lmdb under cls and reg
    write_lmdb(CAN_CSV, [
        (OUT_CLS, TASK_NAME_CLS, REF_DICT_CLS),
        (OUT_REG, TASK_NAME_REG, REF_DICT_REG),
    ], nthreads=32)

# nohup python data_process.py > data_process.log 2>&1 &
