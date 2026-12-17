import math

import torch
from torch import nn
from rdkit import Chem

ATOM_FEATURES = 8
BOND_FEATURES = 6
BOND_TYPES = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
)


def atom_feature(atom):
    hybridization = int(atom.GetHybridization())
    return [
        atom.GetAtomicNum() / 100.0,
        atom.GetDegree() / 4.0,
        atom.GetFormalCharge() / 4.0,
        float(atom.GetIsAromatic()),
        float(atom.GetTotalNumHs()) / 4.0,
        float(atom.IsInRing()),
        hybridization / 6.0,
        float(atom.GetNumRadicalElectrons()) / 2.0,
    ]


def bond_feature(bond):
    values = [float(bond.GetBondType() == bond_type) for bond_type in BOND_TYPES]
    values.extend([float(bond.GetIsConjugated()), float(bond.IsInRing())])
    return values


def graph_batch(smiles_list):
    atoms = []
    edges = []
    edge_attrs = []
    node_offsets = 0
    max_nodes = 0
    for smiles in smiles_list:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid graph SMILES: {smiles}")
        max_nodes = max(max_nodes, molecule.GetNumAtoms())
        for atom in molecule.GetAtoms():
            atoms.append(atom_feature(atom))
        for bond in molecule.GetBonds():
            begin = bond.GetBeginAtomIdx() + node_offsets
            end = bond.GetEndAtomIdx() + node_offsets
            feature = bond_feature(bond)
            edges.extend([[begin, end], [end, begin]])
            edge_attrs.extend([feature, feature])
        node_offsets += molecule.GetNumAtoms()
    if not atoms:
        raise ValueError("Empty graph batch")
    atom_tensor = torch.zeros((len(smiles_list), max_nodes, ATOM_FEATURES), dtype=torch.float32)
    node_mask = torch.zeros((len(smiles_list), max_nodes), dtype=torch.bool)
    offset = 0
    for batch_index, smiles in enumerate(smiles_list):
        molecule = Chem.MolFromSmiles(smiles)
        count = molecule.GetNumAtoms()
        atom_tensor[batch_index, :count] = torch.tensor(atoms[offset : offset + count], dtype=torch.float32)
        node_mask[batch_index, :count] = True
        offset += count
    edge_index = torch.tensor(edges, dtype=torch.long).T if edges else torch.empty((2, 0), dtype=torch.long)
    edge_feature = torch.tensor(edge_attrs, dtype=torch.float32) if edge_attrs else torch.empty((0, BOND_FEATURES))
    return {
        "atom_features": atom_tensor,
        "edge_index": edge_index,
        "edge_features": edge_feature,
        "node_mask": node_mask,
    }


class SmilesEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=128, layers=2, heads=4, max_length=256, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(max_length, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, ids, mask):
        positions = torch.arange(ids.size(1), device=ids.device)
        hidden = self.embedding(ids) * math.sqrt(self.embedding.embedding_dim) + self.position(positions)
        hidden = self.encoder(hidden, src_key_padding_mask=~mask)
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        return self.norm(pooled)


class MolecularGraphEncoder(nn.Module):
    def __init__(self, d_model=128, layers=2, dropout=0.1):
        super().__init__()
        self.atom_projection = nn.Linear(ATOM_FEATURES, d_model)
        self.edge_projection = nn.Linear(BOND_FEATURES, d_model)
        self.message_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * d_model, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(d_model, d_model)

    def forward(self, atom_features, edge_index, edge_features, node_mask):
        node_count = atom_features.size(0) * atom_features.size(1)
        hidden = self.atom_projection(atom_features).reshape(node_count, -1)
        edge_attr = self.edge_projection(edge_features)
        for message_layer, norm in zip(self.message_layers, self.norms):
            source, target = edge_index
            messages = message_layer(torch.cat((hidden[source], edge_attr), dim=-1)).to(hidden.dtype)
            aggregated = torch.zeros_like(hidden)
            aggregated.index_add_(0, target, messages)
            degree = hidden.new_zeros(node_count)
            degree.index_add_(0, target, hidden.new_ones(target.size(0)))
            aggregated = aggregated / degree.clamp(min=1).unsqueeze(-1)
            hidden = norm(hidden + self.dropout(torch.nn.functional.gelu(aggregated)))
        hidden = hidden.view(atom_features.size(0), atom_features.size(1), -1)
        weights = node_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        return self.readout(pooled)


class ConditionEncoder(nn.Module):
    def __init__(self, d_model=128, continuous_features=8, categorical_vocab=256, dropout=0.1):
        super().__init__()
        self.continuous = nn.Sequential(
            nn.Linear(continuous_features, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.categorical = nn.Embedding(categorical_vocab, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, continuous=None, categorical=None):
        reference = categorical if categorical is not None else continuous
        batch = reference.size(0)
        device = reference.device
        if continuous is None:
            continuous = torch.zeros((batch, self.continuous[0].in_features), device=device)
        hidden = self.continuous(continuous)
        if categorical is not None:
            hidden = hidden + self.categorical(categorical).mean(dim=1)
        return self.norm(hidden)


class SharedChemistryEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=128,
        layers=2,
        heads=4,
        max_length=256,
        dropout=0.1,
        condition_features=8,
        categorical_vocab=256,
    ):
        super().__init__()
        self.smiles = SmilesEncoder(vocab_size, d_model, layers, heads, max_length, dropout)
        self.graph = MolecularGraphEncoder(d_model, layers, dropout)
        self.condition = ConditionEncoder(d_model, condition_features, categorical_vocab, dropout)
        self.query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.query, std=0.02)
        self.fusion = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, smiles_ids, smiles_mask, graph, condition_continuous=None, condition_categorical=None):
        smiles_embedding = self.smiles(smiles_ids, smiles_mask)
        graph_embedding = self.graph(**graph)
        condition_embedding = self.condition(condition_continuous, condition_categorical)
        tokens = torch.stack((smiles_embedding, graph_embedding, condition_embedding), dim=1)
        query = self.query.expand(tokens.size(0), -1, -1)
        fused, _ = self.fusion(query, tokens, tokens)
        return self.norm(query + fused).squeeze(1)


class ProductDecoderHead(nn.Module):
    def __init__(self, vocab_size, d_model=128, layers=2, heads=4, max_target=128, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(max_target, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers)
        self.output = nn.Linear(d_model, vocab_size)
        self.scale = math.sqrt(d_model)

    def forward(self, memory, target_ids):
        positions = torch.arange(target_ids.size(1), device=target_ids.device)
        target = self.embedding(target_ids) * self.scale + self.position(positions)
        causal = torch.ones((target.size(1), target.size(1)), dtype=torch.bool, device=target.device).triu(1)
        hidden = self.decoder(target, memory.unsqueeze(1), tgt_mask=causal, tgt_is_causal=True)
        return self.output(hidden)


class ConditionHead(nn.Module):
    def __init__(self, d_model=128, label_count=16, numeric_count=2):
        super().__init__()
        self.label_logits = nn.Linear(d_model, label_count)
        self.numeric_mean = nn.Linear(d_model, numeric_count)
        self.numeric_scale = nn.Linear(d_model, numeric_count)

    def forward(self, memory):
        return {
            "label_logits": self.label_logits(memory),
            "numeric_mean": self.numeric_mean(memory),
            "numeric_log_scale": self.numeric_scale(memory).clamp(-5, 5),
        }


class YieldHead(nn.Module):
    def __init__(self, d_model=128, quantiles=3):
        super().__init__()
        self.point = nn.Linear(d_model, 1)
        self.quantiles = nn.Linear(d_model, quantiles)

    def forward(self, memory):
        return {
            "point": self.point(memory).squeeze(-1),
            "quantiles": self.quantiles(memory),
        }


class DiscoveryHead(nn.Module):
    def __init__(self, d_model=128, metrics=3):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU())
        self.scores = nn.Linear(d_model // 2, metrics)

    def forward(self, memory):
        return {"scores": self.scores(self.projection(memory))}


class SharedChemistryModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=128,
        layers=2,
        heads=4,
        max_length=256,
        max_target=128,
        dropout=0.1,
        condition_features=8,
        categorical_vocab=256,
        condition_labels=16,
        condition_numeric=2,
    ):
        super().__init__()
        self.encoder = SharedChemistryEncoder(
            vocab_size,
            d_model,
            layers,
            heads,
            max_length,
            dropout,
            condition_features,
            categorical_vocab,
        )
        self.product_head = ProductDecoderHead(vocab_size, d_model, layers, heads, max_target, dropout)
        self.condition_head = ConditionHead(d_model, condition_labels, condition_numeric)
        self.yield_head = YieldHead(d_model)
        self.discovery_head = DiscoveryHead(d_model)

    def encode(self, batch):
        return self.encoder(
            batch["smiles_ids"],
            batch["smiles_mask"],
            batch["graph"],
            batch.get("condition_continuous"),
            batch.get("condition_categorical"),
        )

    def forward(self, batch, task, **kwargs):
        memory = self.encode(batch)
        if task == "product":
            return self.product_head(memory, kwargs["target_ids"])
        if task == "condition":
            return self.condition_head(memory)
        if task == "yield":
            return self.yield_head(memory)
        if task == "discovery":
            return self.discovery_head(memory)
        raise ValueError(f"Unknown task: {task}")
