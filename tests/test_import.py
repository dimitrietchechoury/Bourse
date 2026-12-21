from bourse_prediction.model import DEFAULT_CONFIDENCE_THRESHOLD


def test_default_confidence_threshold():
    assert DEFAULT_CONFIDENCE_THRESHOLD == 0.70
