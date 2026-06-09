import torch
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
import networkx as nx
from torch_geometric.data import Data
from copy import deepcopy
import random
import time


def calculate_valence_degree(atom):
    z_v = atom.GetTotalValence()
    h = atom.GetTotalNumHs()
    z = atom.GetAtomicNum()
    if z <= 10:
        delta_v = z_v - h
    else:
        delta_v = (z_v - h) / (z - z_v) if (z - z_v) != 0 else 0
    return delta_v


def create_molecular_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"Error in create_molecular_graph: Invalid SMILES: {smiles}")
        return None, None, smiles

    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
        Chem.RemoveStereochemistry(mol)
    except Exception as e:
        print(f"Error in create_molecular_graph: Kekulize failed: {str(e)} for SMILES: {smiles}")
        return None, None, smiles

    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            print(f"Error in create_molecular_graph: Aromatic bonds remain after Kekulize for SMILES: {smiles}")
            return None, None, smiles

    G = nx.Graph()
    for atom in mol.GetAtoms():
        G.add_node(atom.GetIdx(), element=atom.GetSymbol(), num_h=atom.GetTotalNumHs(),
                   atomic_num=atom.GetAtomicNum(), delta_v=calculate_valence_degree(atom))

    for bond in mol.GetBonds():
        bond_type = bond.GetBondTypeAsDouble()
        G.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), weight=bond_type)

    return mol, G, None


def check_mask_condition(G, v_i, v_j, v_k, v_l, omega_1, omega_2):
    if abs(omega_1 - omega_2) > 0.5:
        return False, "Edge weight difference too large"

    h_j = G.nodes[v_j]['num_h']
    h_l = G.nodes[v_l]['num_h']
    if h_j < omega_2 - 1 or h_l < omega_1 - 1:
        return False, "Insufficient hydrogen atoms"

    return True, "Valid"


def perform_edge_swap(G, v_i, v_j, v_k, v_l, omega_1, omega_2):
    G_new = deepcopy(G)
    if G_new.has_edge(v_i, v_j):
        G_new.remove_edge(v_i, v_j)
    if G_new.has_edge(v_k, v_l):
        G_new.remove_edge(v_k, v_l)

    G_new.add_edge(v_i, v_l, weight=omega_1)
    G_new.add_edge(v_k, v_j, weight=omega_2)

    for v in [v_j, v_l]:
        degree = sum(G_new.edges[v, u]['weight'] for u in G_new.neighbors(v))
        max_valence = {'C': 4, 'N': 3, 'O': 2}.get(G_new.nodes[v]['element'], 4)
        new_h = max(0, max_valence - int(degree))
        if degree + new_h > max_valence:
           # print( f"Warning: Adjusted valence exceeds limit for {G_new.nodes[v]['element']} at node {v}, degree={degree}, num_h={new_h}")
            return G
        G_new.nodes[v]['num_h'] = new_h

    return G_new


def graph_to_molecule(G, orig_mol):
    if G is None:
        return Chem.MolToSmiles(orig_mol, canonical=True,
                                kekuleSmiles=True), "Invalid graph from edge swap"

    mol = Chem.RWMol()
    atom_map = {}

    for node in G.nodes:
        atom = Chem.Atom(G.nodes[node]['atomic_num'])
        num_h = int(G.nodes[node]['num_h'])
        degree = sum(G.edges[node, u]['weight'] for u in G.neighbors(node))
        max_valence = {'C': 4, 'N': 3, 'O': 2}.get(G.nodes[node]['element'], 4)
        if degree + num_h > max_valence:
            return Chem.MolToSmiles(orig_mol, canonical=True,
                                    kekuleSmiles=True), f"Invalid valence for {G.nodes[node]['element']} at node {node}, degree={degree}, num_h={num_h}"
        atom.SetNumExplicitHs(num_h)
        atom_map[node] = mol.AddAtom(atom)

    bond_types = {
        1.0: Chem.BondType.SINGLE,
        2.0: Chem.BondType.DOUBLE,
        3.0: Chem.BondType.TRIPLE
    }

    for edge in G.edges:
        i, j = edge
        weight = G.edges[edge]['weight']
        if weight in bond_types:
            mol.AddBond(atom_map[i], atom_map[j], bond_types[weight])

    try:
        Chem.SanitizeMol(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        return Chem.MolToSmiles(mol, canonical=True, kekuleSmiles=True), None
    except Exception as e:
        return Chem.MolToSmiles(orig_mol, canonical=True,
                                kekuleSmiles=True), f"Sanitize failed: {str(e)}"


def two_k_connectivity_augmentation(smiles, alpha=0.15):
    mol, G, error = create_molecular_graph(smiles)
    if mol is None or G is None:
        print(f"Error in create_molecular_graph: {error}")
        return smiles

    num_edges = G.number_of_edges()
    target_swaps = int(alpha * num_edges)
    swap = 0
    max_tries = num_edges ** 2  # 保持原始尝试次数
    tries = 0

    # 优化4: 优先选择非环键
    ring_info = Chem.GetSSSR(mol)
    non_ring_edges = [(u, v) for u, v in G.edges if not mol.GetBondBetweenAtoms(u, v).IsInRing()]

    while swap < target_swaps and tries < max_tries:
        tries += 1
        nodes = list(G.nodes)
        random.shuffle(nodes)

        for v_j in nodes:
            delta_v_j = G.nodes[v_j]['delta_v']
            edges_j = []
            for v_i in G.neighbors(v_j):
                try:
                    weight = G.edges[v_i, v_j]['weight']
                    # 优先非环键
                    if (v_i, v_j) in non_ring_edges or (v_j, v_i) in non_ring_edges:
                        edges_j.insert(0, (v_i, weight))  # 优先放入
                    else:
                        edges_j.append((v_i, weight))
                except KeyError:
                    print(f"KeyError: Edge ({v_i}, {v_j}) missing 'weight'")
                    continue
            if not edges_j:
                continue

            for v_l in nodes:
                if v_l == v_j:
                    continue
                delta_v_l = G.nodes[v_l]['delta_v']
                if abs(delta_v_j - delta_v_l) > 1e-6:
                    continue

                edges_l = []
                for v_k in G.neighbors(v_l):
                    try:
                        weight = G.edges[v_k, v_l]['weight']
                        if (v_k, v_l) in non_ring_edges or (v_l, v_k) in non_ring_edges:
                            edges_l.insert(0, (v_k, weight))
                        else:
                            edges_l.append((v_k, weight))
                    except KeyError:
                        print(f"KeyError: Edge ({v_k}, {v_l}) missing 'weight'")
                        continue
                if not edges_l:
                    continue

                random.shuffle(edges_j)
                random.shuffle(edges_l)

                for edge_j in edges_j:
                    for edge_l in edges_l:
                        v_i, omega_1 = edge_j
                        v_k, omega_2 = edge_l
                        if v_i == v_l or v_k == v_j or G.has_edge(v_i, v_l) or G.has_edge(v_k, v_j):
                            continue

                        valid, reason = check_mask_condition(G, v_i, v_j, v_k, v_l, omega_1, omega_2)
                        if not valid:
                            # print(f"Mask condition failed: {reason}")
                            continue

                        G_new = perform_edge_swap(G, v_i, v_j, v_k, v_l, omega_1, omega_2)
                        new_smiles, error = graph_to_molecule(G_new, mol)
                        if new_smiles:
                            G = G_new
                            swap += 1
                            print(f"Swap successful: {swap}/{target_swaps}")
                            break
                    else:
                        continue
                    break
                else:
                    continue
                break
            else:
                continue
            break

    if swap == 0:
        #print("No swaps performed")
        return Chem.MolToSmiles(mol, canonical=True, kekuleSmiles=True)
    return new_smiles

