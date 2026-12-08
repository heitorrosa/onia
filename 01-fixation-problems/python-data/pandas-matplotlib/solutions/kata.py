"""Group a table with pandas and draw the group means (solution)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def team_means(rows):
    df = pd.DataFrame(rows, columns=["team", "score"])
    return df.groupby("team")["score"].mean().sort_index()


def bar_heights(means):
    fig, ax = plt.subplots()
    ax.bar(means.index, means.values)
    return [patch.get_height() for patch in ax.patches]


if __name__ == "__main__":
    means = team_means([("b", 2.0), ("a", 1.0), ("b", 4.0), ("a", 5.0)])
    assert list(means.index) == ["a", "b"]
    assert means.loc["a"] == 3.0 and means.loc["b"] == 3.0
    heights = bar_heights(means)
    assert len(heights) == 2
    assert heights[0] == means.iloc[0]
    print("ok")
