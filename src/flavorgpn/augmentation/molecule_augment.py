from rdkit import Chem
from rdkit.Chem import AllChem
import random
from rdkit import RDLogger

# 关闭所有 RDKit 日志
#RDLogger.DisableLog('rdApp.*')
# 定义常见风味相关的官能团和结构（SMART 模式）
flavor_groups = {
    # 基础官能团
    "aldehyde": Chem.MolFromSmarts("[CX3H1](=O)[#6]"),          # -CHO，醛类（如香草醛，香甜）
    "ester": Chem.MolFromSmarts("[CX3](=O)[OX2H0]"),            # -COO-，酯类（如乙酸乙酯，果香）
    "alcohol": Chem.MolFromSmarts("[OX2H1]"),                   # -OH，醇类（如薄荷醇，清凉）
    "phenol": Chem.MolFromSmarts("c[OH1]"),                     # 芳香环上的 -OH，酚类（如丁香酚，辛辣）
    "ketone": Chem.MolFromSmarts("[CX3](=O)[CX4]"),             # -C(=O)-，酮类（如丙酮，果香）
    "ether": Chem.MolFromSmarts("[CX4][OX2H0][CX4]"),           # -C-O-C-，醚类（如茴香醚，甜香）
    "thiol": Chem.MolFromSmarts("[SX2H1]"),                     # -SH，硫醇类（如洋葱味，刺激）
    "sulfide": Chem.MolFromSmarts("[SX2][CX4]"),                # -S-，硫醚类（如大蒜味，辛辣）
    "carboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),  # -COOH，羧酸类（如醋酸，酸味）
    "amine": Chem.MolFromSmarts("[NX3H2,NX3H1]"),               # -NH2 或 -NH-，胺类（如鱼腥味）
    "lactone": Chem.MolFromSmarts("[CX3](=O)[OX2H0]@[#6]"),     # 环酯（如γ-丁内酯，奶香）
    "aromatic_ring": Chem.MolFromSmarts("c1ccccc1"),            # 苯环，芳香族（如肉桂醛，辛香）
    "alkene": Chem.MolFromSmarts("[CX2]=[CX2]"),                # C=C，烯烃（如柠檬烯，柑橘味）
    "furan": Chem.MolFromSmarts("o1cccc1"),                     # 呋喃环（如焦糖味，甜香）
    "thiophene": Chem.MolFromSmarts("s1cccc1"),                 # 噻吩环（如烤香，坚果味）

    # 扩展官能团
    "acetal": Chem.MolFromSmarts("[CX4]([OX2H0])([OX2H0])[#6]"),  # -C(OR)(OR)-，缩醛（如水果糖香）
    "nitrile": Chem.MolFromSmarts("[CX2]#N"),                     # -C≡N，腈类（如杏仁味，苦香）
    "isothiocyanate": Chem.MolFromSmarts("[NX2]=C=[SX1]"),        # -N=C=S，异硫氰酸酯（如芥末味，辛辣）
    "terpene": Chem.MolFromSmarts("[C]=C(C)C"),                   # 萜烯结构（如蒎烯，松香）
    "pyrazine": Chem.MolFromSmarts("c1cnccn1"),                   # 吡嗪环（如烤坚果、咖啡味）
    "pyridine": Chem.MolFromSmarts("c1ccncc1"),                   # 吡啶环（如苦味、烤香）
    "oxime": Chem.MolFromSmarts("[CX3]=[NX2OH]"),                 # -C=NOH，肟类（如清新花香）
    "anhydride": Chem.MolFromSmarts("[CX3](=O)[OX2H0][CX3](=O)"), # 酸酐（如酸甜味）
    "amide": Chem.MolFromSmarts("[CX3](=O)[NX3H2,NX3H1]"),        # -CONH2 或 -CONH-，酰胺（如奶油味）
    "sulfoxide": Chem.MolFromSmarts("[SX3](=O)[CX4]"),            # -S(=O)-，亚砜（如大蒜或奶香）
    "sulfone": Chem.MolFromSmarts("[SX4](=O)(=O)[CX4]"),          # -SO2-，砜类（如温和硫味）
    "epoxide": Chem.MolFromSmarts("[CX3]1[OX2H0][CX3]1"),         # 环氧结构（如甜香或果香）
    "peroxide": Chem.MolFromSmarts("[OX2H0][OX2H0]"),             # -O-O-，过氧化物（如氧化味）
    "quinone": Chem.MolFromSmarts("c1cc(=O)cc(=O)c1"),            # 醌类（如苦味或焦香）
    "acetylenic": Chem.MolFromSmarts("[CX2]#[CX2]"),              # -C≡C-，炔烃（如辛辣或木香）
    "cyclopentanone": Chem.MolFromSmarts("C1CCC(=O)C1"),          # 环戊酮（如甜果香）
    "indole": Chem.MolFromSmarts("c1cc2c(c(c1))NC=C2"),           # 吲哚环（如花香或动物味）

    # 更多杂环和特定结构
    "pyrrole": Chem.MolFromSmarts("c1cc[nH]c1"),                  # 吡咯环（如烤香或甜味）
    "thiazole": Chem.MolFromSmarts("c1nsc(c1)"),                  # 噻唑环（如爆米花或坚果味）
    "oxazole": Chem.MolFromSmarts("c1oc(cn1)"),                   # 噁唑环（如甜香或坚果味）
    "imidazol": Chem.MolFromSmarts("c1cnc[nH]1"),                 # 咪唑环（如苦味或肉香）
    "pyrimidine": Chem.MolFromSmarts("c1ncncc1"),                 # 嘧啶环（如苦味或烤香）
    "benzofuran": Chem.MolFromSmarts("c1cc2c(c(c1))oc(c2)"),      # 苯并呋喃（如甜香或木香）
    "coumarin": Chem.MolFromSmarts("c1cc2c(c(c(c1)O))oc(c(c2))=O"), # 香豆素（如香草甜味）
    "isoprene": Chem.MolFromSmarts("C=C(C)C=C"),                  # 异戊二烯单元（如橡胶或果香）
    "menthol": Chem.MolFromSmarts("[CX4]1CC[C@@H](C(C)C)[C@@H](O)C1"), # 薄荷醇结构（如清凉味）
    "cinnamyl": Chem.MolFromSmarts("c1ccccc1C=C"),                # 肉桂基（如辛香或甜味）

    # 含硫和含氮复合结构
    "disulfide": Chem.MolFromSmarts("[SX2][SX2]"),                # -S-S-，二硫化物（如大蒜或洋葱味）
    "thiolester": Chem.MolFromSmarts("[CX3](=O)[SX2]"),           # -C(=O)-S-，硫酯（如果香或奶香）
    "urea": Chem.MolFromSmarts("[NX3H2][CX3](=O)[NX3H2]"),        # -NH-C(=O)-NH-，脲类（如甜味）
    "carbamate": Chem.MolFromSmarts("[NX3H1][CX3](=O)[OX2H0]"),   # -NH-C(=O)-O-，氨基甲酸酯（如甜味）
    "nitroso": Chem.MolFromSmarts("[NX2]=O"),                     # -N=O，亚硝基（如肉香或烟熏味）
    "nitro": Chem.MolFromSmarts("[NX3+](=O)[O-]"),                # -NO2，硝基（如苦味或爆炸味）

    # 其他风味相关结构
    "vinyl": Chem.MolFromSmarts("[CX3]=[CX3]"),                   # -CH=CH-，乙烯基（如清新或果香）
    "propenyl": Chem.MolFromSmarts("C=C-C"),                      # -CH=CH-CH3，丙烯基（如辛香）
    "allyl": Chem.MolFromSmarts("C=CC"),                          # -CH2-CH=CH2，烯丙基（如蒜味或辛辣）
    "benzyl": Chem.MolFromSmarts("c1ccccc1C"),                    # 苄基（如杏仁或花香）
    "anisole": Chem.MolFromSmarts("c1ccccc1OC"),                  # 苯甲醚（如甜香或茴香味）
    "cyclohexanone": Chem.MolFromSmarts("C1CCCCC(=O)1"),          # 环己酮（如薄荷或果香）
    "gamma_lactone": Chem.MolFromSmarts("O1[C@H]([*])CC[C@H]1C(=O)"), # γ-内酯（如奶香或椰子味）
    "delta_lactone": Chem.MolFromSmarts("O1[C@H]([*])CCC[C@H]1C(=O)"), # δ-内酯（如奶油或桃香）
    "jasmonate": Chem.MolFromSmarts("[CX3](=O)O[CX4]C=C"),        # 茉莉酸酯（如花香或果香）
    "vanillin": Chem.MolFromSmarts("c1c(c(c(c(c1)OC)O)C=O)"),     # 香兰素结构（如香草甜味）
}

# 可替换的烷基基团
alkyl_groups = [
    "C",      # -CH3
    "CC",     # -C2H5
    "CCC",    # -C3H7
    "C(C)C",  # -CH(CH3)2
    "CCCC",   # -C4H9
]


def augment_molecule(smiles, num_variants):
    """
    对风味分子进行增强，保留关键官能团。
    参数:
        smiles: 输入的 SMILES 字符串
        num_variants: 希望生成的变体数量
    返回:
        增强后的 SMILES 列表
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    augmented_smiles = []

    # 检查关键官能团
    protected_atoms = set()
    for group_name, pattern in flavor_groups.items():
        if mol.HasSubstructMatch(pattern):
            matches = mol.GetSubstructMatches(pattern)
            for match in matches:
                protected_atoms.update(match)  # 保护官能团的原子

    # 方法 1: 随机化 SMILES（不改变结构）                                    #获取一半增强数据
    for _ in range(num_variants // 2):
        try:
            new_smiles = Chem.MolToSmiles(mol, doRandom=True)
            if new_smiles != smiles and Chem.MolFromSmiles(new_smiles) is not None:
                augmented_smiles.append(new_smiles)
        except:
            continue

    # 方法 2: 替换非关键烷基基团                                          #获取另一半增强数据
    if mol.HasSubstructMatch(Chem.MolFromSmarts("[CH3]")):  # 检查是否有 -CH3
        for _ in range(num_variants // 2):
            try:
                new_mol = Chem.RWMol(mol)  # 可编辑分子
                matches = new_mol.GetSubstructMatches(Chem.MolFromSmarts("[CH3]"))
                # 过滤掉受保护的原子
                valid_matches = [m for m in matches if m[0] not in protected_atoms]
                if valid_matches:
                    idx = random.choice(valid_matches)[0]  # 随机选择一个非关键 -CH3
                    # 随机选择一个新烷基替换
                    new_alkyl = random.choice(alkyl_groups)
                    alkyl_mol = Chem.MolFromSmiles(new_alkyl)
                    new_mol.ReplaceAtom(idx, alkyl_mol.GetAtomWithIdx(0))
                    new_mol = new_mol.GetMol()
                    AllChem.SanitizeMol(new_mol)  # 规范化
                    new_smiles = Chem.MolToSmiles(new_mol)
                    if new_smiles != smiles and Chem.MolFromSmiles(new_smiles) is not None:
                        augmented_smiles.append(new_smiles)
            except:
                continue

    return augmented_smiles