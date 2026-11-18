import json

from egra.models import Source
from egra.qa import answer_question
from egra.retrieval import _normalize

import numpy as np


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)

    def chat(self, *_args, **_kwargs):
        return json.dumps(next(self.responses))


def test_unsupported_claim_is_removed():
    source = Source("S-1", "paper.pdf", 2, "The reported accuracy was 91%.", 0.9)
    client = FakeClient(
        [
            {
                "answer": "Accuracy was 91%, and training took two hours.",
                "refused": False,
                "claims": [
                    {"text": "Accuracy was 91%.", "source_ids": ["S-1"]},
                    {"text": "Training took two hours.", "source_ids": ["S-1"]},
                ],
            },
            {
                "checks": [
                    {"claim": "Accuracy was 91%.", "supported": True, "explanation": "Explicit."},
                    {"claim": "Training took two hours.", "supported": False, "explanation": "Absent."},
                ]
            },
        ]
    )
    answer = answer_question("What were the results?", [source], client)
    assert "91%" in answer.text
    assert "two hours" not in answer.text
    assert "1 unsupported" in answer.warning


def test_weak_retrieval_refuses_without_calling_model():
    source = Source("S-1", "paper.pdf", 1, "Unrelated text", 0.01)
    answer = answer_question("Unknown?", [source], FakeClient([]))
    assert answer.refused


def test_single_positive_score_normalizes_to_one():
    assert _normalize(np.asarray([0.7], dtype=np.float32)).tolist() == [1.0]

