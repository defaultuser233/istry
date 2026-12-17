from rdkit import Chem


def canonical(smiles):
    fragments = []
    for fragment in smiles.split("."):
        if not fragment or any(character.isspace() for character in fragment):
            return None
        mol = Chem.MolFromSmiles(fragment)
        if mol is None or not mol.GetNumAtoms():
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        fragments.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    return ".".join(sorted(fragments))
