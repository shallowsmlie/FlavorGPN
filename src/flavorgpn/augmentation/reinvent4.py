import sys
import torch

from src.flavorgpn.paths import REINVENT4_DIR, REINVENT4_MOL2MOL_PRIOR


if str(REINVENT4_DIR) not in sys.path:
    sys.path.insert(0, str(REINVENT4_DIR))

from reinvent.runmodes import create_adapter
from reinvent.runmodes.samplers.mol2mol import Mol2MolSampler
from reinvent.models.model_factory.sample_batch import SampleBatch
from reinvent.runmodes.samplers.params import DATALOADER_BATCHSIZE
from rdkit import Chem
from rdkit.Chem import AllChem


def generate_mol2mol_variants(smiles, model_file=REINVENT4_MOL2MOL_PRIOR, num_smiles=1, device=None):
    """
    Generate molecular variants using the Mol2Mol model from REINVENT.

    Args:
        smiles (list): List of input SMILES strings to generate variants from.
        model_file (str): Path to the prior model file (e.g., mol2mol_high_similarity.prior).
        num_smiles (int, optional): Number of SMILES to generate per input. Defaults to 5.
        device (torch.device, optional): Device to run on (e.g., 'cpu' or 'cuda'). Defaults to None (auto-detect).

    Returns:
        list of tuples: Each tuple contains (SMILES, State, NLL, Tanimoto) for generated variants.
                       - SMILES (str): Generated SMILES string.
                       - State (SmilesState): Validity state (VALID, INVALID, DUPLICATE).
                       - NLL (float): Negative log likelihood of the generated SMILES.
                       - Tanimoto (float): Tanimoto similarity to the input SMILES.

    Raises:
        FileNotFoundError: If the model file is not accessible.
        RuntimeError: If model loading or sampling fails.
    """
    # Set device
    if device is None:
        device = torch.device("cpu")

    try:
        # Load model
        adapter, _, model_type = create_adapter(str(model_file), "inference", device)

        # Initialize sampler
        sampler = Mol2MolSampler(
            model=adapter,
            batch_size=num_smiles,
            sample_strategy="multinomial",
            isomeric=False,
            randomize_smiles=False,
            unique_sequences=True
        )

        # Sample
        sampled_batch = sampler.sample(smiles)

        # Post-process for uniqueness
        unique_smilies = []
        seen_mols = set()
        for smi in sampled_batch.smilies:
            mol = Chem.MolFromSmiles(smi)
            if mol and Chem.MolToSmiles(mol) not in seen_mols:
                seen_mols.add(Chem.MolToSmiles(mol))
                unique_smilies.append(smi)

        sampled_batch.smilies = unique_smilies
        tanimoto_scores = sampler.calculate_tanimoto(smiles * len(unique_smilies), unique_smilies)

        # Prepare output
        results = []
        for smi, state, nll, tan in zip(sampled_batch.smilies, sampled_batch.states, sampled_batch.nlls.tolist(),
                                        tanimoto_scores):
            results.append((smi, state, nll, tan))

        return results

    except Exception as e:
        print(f"Error during Mol2Mol generation: {str(e)}")
        raise


# Example usage (uncomment to test)
if __name__ == "__main__":
    input_smiles = ["C(CCC(=O)O)CC(=O)O"]
    model_file = REINVENT4_MOL2MOL_PRIOR
    variants = generate_mol2mol_variants(input_smiles, model_file, num_smiles=5)
    for i, (smi, state, nll, tan) in enumerate(variants):
        print(f"Var {i}: SMILES={smi}, State={state}, NLL={nll:.2f}, Tanimoto={tan:.4f}")
