from week3day3 import run


def test_accuracies():
    dt_acc, rf_acc = run()
    for acc in (dt_acc, rf_acc):
        assert 0.0 <= acc <= 1.0
        assert acc >= 0.85