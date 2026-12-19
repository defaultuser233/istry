from rdkit import Chem
from rdkit.Chem import rdChemReactions

from chem_ai.chemistry.smiles import canonical

TEMPLATE_RULES = (
    (
        "ester_hydrolysis",
        "酯水解/酯化逆推",
        r"[C:1](=[O:2])([*:5])[O;!R:3][#6;!$(C=O):6]>>[C:1](=[O:2])([*:5])O.[O:3][#6:6]",
    ),
    (
        "amide_hydrolysis",
        "酰胺水解逆推",
        r"[C:1](=[O:2])([*:5])[N;!R;H1:3]([*:6])>>[C:1](=[O:2])([*:5])O.[N;H2:3]([*:6])",
    ),
    (
        "amide_hydrolysis",
        "酰胺水解逆推",
        r"[C:1](=[O:2])([*:5])[N;!R;H2:3]>>[C:1](=[O:2])([*:5])O.[NH3:3]",
    ),
    (
        "amide_hydrolysis",
        "酰胺水解逆推",
        r"[C:1](=[O:2])([*:5])[N;!R;H0:3]([*:6])([*:7])>>[C:1](=[O:2])([*:5])O.[N;H1:3]([*:6])([*:7])",
    ),
)

_COMPILED_RULES = tuple(
    (name, label, rdChemReactions.ReactionFromSmarts(smarts)) for name, label, smarts in TEMPLATE_RULES
)


def template_candidates(product_smiles):
    molecule = Chem.MolFromSmiles(product_smiles)
    if molecule is None:
        return []
    source = canonical(product_smiles)
    results = []
    seen = set()
    for name, label, reaction in _COMPILED_RULES:
        try:
            outcomes = reaction.RunReactants((molecule,))
        except Exception:  # noqa: BLE001 - skip a rule that fails for an unusual valence pattern
            continue
        for products in outcomes:
            fragments = []
            try:
                for product in products:
                    Chem.SanitizeMol(product)
                    fragment = canonical(Chem.MolToSmiles(product))
                    if fragment:
                        fragments.extend(fragment.split("."))
            except Exception:  # noqa: BLE001 - discard invalid template products
                continue
            fragments = [fragment for fragment in fragments if fragment]
            if len(fragments) < 2:
                continue
            target = canonical(".".join(sorted(set(fragments))))
            if not target or source in target.split(".") or target in seen:
                continue
            seen.add(target)
            results.append({"reactants": target, "rule": name, "label": label})
    return results
