import math

import torch
from torch import nn

PAD, BOS, EOS, UNK = range(4)
SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")


class Vocabulary:
    def __init__(self, tokens):
        self.tokens = tuple(tokens)
        self.ids = {token: index for index, token in enumerate(self.tokens)}

    @classmethod
    def build(cls, rows):
        symbols = {char for row in rows for key in ("input", "product") for char in row[key]}
        return cls(SPECIAL + tuple(sorted(symbols)))

    def encode(self, smiles):
        return [BOS, *(self.ids.get(char, UNK) for char in smiles), EOS]

    def decode(self, tokens):
        if EOS not in tokens:
            return ""
        payload = tokens[1 : tokens.index(EOS)]
        return (
            "" if any(token < len(SPECIAL) for token in payload) else "".join(self.tokens[token] for token in payload)
        )


class ProductTransformer(nn.Module):
    def __init__(self, size, width, layers, heads, max_source, max_target, norm_first=False):
        super().__init__()
        self.embedding = nn.Embedding(size, width, padding_idx=PAD)
        self.source_position = nn.Embedding(max_source, width)
        self.target_position = nn.Embedding(max_target, width)
        self.transformer = nn.Transformer(
            d_model=width,
            nhead=heads,
            num_encoder_layers=layers,
            num_decoder_layers=layers,
            dim_feedforward=4 * width,
            dropout=0.1,
            batch_first=True,
            norm_first=norm_first,
        )
        self.output = nn.Linear(width, size)
        self.scale = math.sqrt(width)
        self.max_target = max_target

    def embed(self, ids, position):
        offsets = torch.arange(ids.size(1), device=ids.device)
        return self.embedding(ids) * self.scale + position(offsets)

    def encode(self, source, padding):
        return self.transformer.encoder(self.embed(source, self.source_position), src_key_padding_mask=padding)

    def decode(self, target, memory, padding):
        length = target.size(1)
        causal = torch.ones((length, length), dtype=torch.bool, device=target.device).triu(1)
        states = self.transformer.decoder(
            self.embed(target, self.target_position),
            memory,
            tgt_mask=causal,
            tgt_is_causal=True,
            memory_key_padding_mask=padding,
        )
        return self.output(states)

    def forward(self, source, target):
        padding = source.eq(PAD)
        return self.decode(target, self.encode(source, padding), padding)

    @torch.inference_mode()
    def generate(self, source):
        padding = source.eq(PAD)
        memory = self.encode(source, padding)
        target = source.new_full((source.size(0), 1), BOS)
        done = source.new_zeros(source.size(0), dtype=torch.bool)
        for _ in range(self.max_target - 1):
            logits = self.decode(target, memory, padding)[:, -1]
            logits[:, [PAD, BOS, UNK]] = -torch.inf
            next_token = logits.argmax(dim=-1).masked_fill(done, EOS)
            target = torch.cat((target, next_token.unsqueeze(1)), dim=1)
            done |= next_token.eq(EOS)
            if done.all():
                break
        return target.tolist()

    @torch.inference_mode()
    def generate_beam(self, source, beam_size=5, candidate_count=5):
        if source.size(0) != 1:
            raise ValueError("beam generation expects one source sequence")
        padding = source.eq(PAD)
        memory = self.encode(source, padding)
        beams = [([BOS], 0.0)]
        finished = []
        for _ in range(self.max_target - 1):
            expanded = []
            for tokens, score in beams:
                target = source.new_tensor([tokens])
                logits = self.decode(target, memory, padding)[:, -1]
                logits[:, [PAD, BOS, UNK]] = -torch.inf
                values, indices = torch.log_softmax(logits, dim=-1).topk(beam_size, dim=-1)
                for value, index in zip(values[0].tolist(), indices[0].tolist()):
                    candidate = tokens + [index]
                    candidate_score = score + value
                    if index == EOS:
                        finished.append((candidate, candidate_score))
                    else:
                        expanded.append((candidate, candidate_score))
            if not expanded:
                break
            beams = sorted(
                expanded,
                key=lambda item: item[1] / max(len(item[0]) ** 0.7, 1.0),
                reverse=True,
            )[:beam_size]
        candidates = finished + beams
        candidates.sort(
            key=lambda item: item[1] / max(len(item[0]) ** 0.7, 1.0),
            reverse=True,
        )
        unique = []
        seen = set()
        for tokens, _ in candidates:
            key = tuple(tokens)
            if key not in seen:
                seen.add(key)
                unique.append(tokens)
            if len(unique) >= candidate_count:
                break
        return unique
