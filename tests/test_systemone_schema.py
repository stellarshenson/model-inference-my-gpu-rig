"""Schema checks for the documented /v1/systemone wire format (ACC-DECIDE-61-API).

Samples are the recorded responses from the live serve test of Jev-Style 2B v4 on
2026-12-10 (tmp/workflows/decision-models/api-test/requests/, report api-test.md).
jev_style 0.6.3 ships an importable request validator (jev_style.schema.parse_request)
but no response validator, so the response schema is pinned here on the recorded bytes.
"""

EPS = 1e-6


def assert_probabilities(probs, labels):
    assert set(probs) == set(labels)
    assert all(isinstance(p, (int, float)) and 0.0 <= p <= 1.0 for p in probs.values())
    assert abs(sum(probs.values()) - 1.0) <= EPS


# Recorded 2026-12-10, requests/02-noul.json: P(true) for one noul question.
NOUL = 0.8103917383325488


def test_noul_carries_a_probability_per_label():
    assert 0.0 <= NOUL <= 1.0
    # The contract exposes P(true) only; P(false) is its complement.
    assert_probabilities({"false": 1.0 - NOUL, "true": NOUL}, ("false", "true"))


# Recorded requests/03-choice.json: four options, chosen "send_invoice".
CHOICE_LABELS = ("send_invoice", "change_address", "confirm_sent", "cancel")
CHOICE_PROBS = {
    "send_invoice": 0.9107141742135477,
    "change_address": 0.06569160052988174,
    "confirm_sent": 0.02257782816456812,
    "cancel": 0.00101639709200244,
}
CHOICE = "send_invoice"
CHOICE_CONFIDENCE = 0.8809522322847303


def test_choice_schema_and_confidence():
    assert_probabilities(CHOICE_PROBS, CHOICE_LABELS)
    assert max(CHOICE_PROBS, key=CHOICE_PROBS.get) == CHOICE
    k = len(CHOICE_PROBS)
    expected = max(0.0, min(1.0, (k * max(CHOICE_PROBS.values()) - 1.0) / (k - 1.0)))
    assert abs(CHOICE_CONFIDENCE - expected) <= EPS


# Recorded requests/04-score.json: five ordered levels.
SCORE_PROBS = {
    "0": 0.04404645996773976,
    "1": 0.7219772757721764,
    "2": 0.1260545925589843,
    "3": 0.10774424235538832,
    "4": 0.0001774293457112143,
}
SCORE = 1.2980289053391547
SCORE_CONFIDENCE = 0.678231812271138
SCORE_LEGEND = {
    "0": "No function impaired; cosmetic issue only",
    "1": "One user or a nonessential function impaired, with a workaround",
    "2": "Many users blocked from a core function, no data loss",
    "3": "Core function unavailable to all users, no data loss",
    "4": "Confirmed irreversible data loss or physical harm",
}


def test_score_schema_and_expected_level():
    levels = [str(i) for i in range(5)]
    assert_probabilities(SCORE_PROBS, levels)
    assert set(SCORE_LEGEND) == set(levels)
    assert abs(SCORE - sum(i * SCORE_PROBS[str(i)] for i in range(5))) <= EPS
    assert 0.0 <= SCORE_CONFIDENCE <= 1.0


# Recorded requests/05-multi.json, 05b-arrived-alone.json, 05c-topic-alone.json:
# the same two questions asked together and one at a time.
MULTI = {
    "arrived": {"type": "noul", "noul": 0.9805898047162945},
    "topic": {
        "type": "choice",
        "choice": "delivery_status",
        "confidence": 0.996710830352622,
        "probabilities": {
            "delivery_status": 0.9978072202350814,
            "refund": 0.0009673944098744265,
            "address_change": 0.0012253853550441586,
        },
    },
}
ALONE = {
    "arrived": {"type": "noul", "noul": 0.9805898047162945},
    "topic": {
        "type": "choice",
        "choice": "delivery_status",
        "confidence": 0.996710830352622,
        "probabilities": {
            "delivery_status": 0.9978072202350814,
            "refund": 0.0009673944098744265,
            "address_change": 0.0012253853550441586,
        },
    },
}


def test_multi_question_answers_are_independent():
    assert set(MULTI) == {"arrived", "topic"}
    assert MULTI["arrived"]["type"] == "noul"
    p_true = MULTI["arrived"]["noul"]
    assert_probabilities({"false": 1.0 - p_true, "true": p_true}, ("false", "true"))
    assert_probabilities(MULTI["topic"]["probabilities"], ALONE["topic"]["probabilities"])
    # Asking the questions together must not change either answer.
    assert MULTI == ALONE
