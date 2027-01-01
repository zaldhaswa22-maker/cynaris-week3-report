from week3day4 import run

def test_run():
    df = run()
    assert len(df) == 2 and set(df["Model"]) == {"SVM", "KNN"}