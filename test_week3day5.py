import pandas as pd
from week3day5 import tune


def test_tune():
    X = pd.DataFrame([[0, 1], [1, 0], [0, 0], [1, 1], [2, 1], [0, 2]])
    y = pd.Series([0, 1, 0, 1, 1, 0])
    gp, gs, rp, rs = tune(X, y)
    assert "max_depth" in gp and 0 <= gs <= 1 and 0 <= rs <= 1
    print("TEST PASSED:", gp, round(gs, 3), rp, round(rs, 3))


if __name__ == "__main__":
    test_tune()