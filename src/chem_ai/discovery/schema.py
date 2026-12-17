from dataclasses import asdict, dataclass, field


@dataclass
class CandidateRecord:
    query_index: int
    input: str
    candidate_product: str
    generator: str
    generation_status: str
    valid: bool
    constraint_passed: bool
    known_reaction_match: bool
    nearest_neighbor_similarity: float
    max_train_product_tanimoto: float
    novelty_score: float
    review_status: str = "pending"
    experiment_status: str = "not_tested"
    constraint_details: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)
