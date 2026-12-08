"""Group a table with pandas and draw the group means.

Compute the mean score per team (sorted by team), then draw one bar per
team with matplotlib (Agg) and return the bar heights.

Syllabus: IOAI 2027 - Python & data (pandas, matplotlib)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def team_means(rows):
    # TODO: DataFrame(rows, columns=["team", "score"]); groupby mean; sort.
    raise NotImplementedError


def bar_heights(means):
    # TODO: fig, ax = plt.subplots(); ax.bar(means.index, means.values);
    # return [patch.get_height() for patch in ax.patches].
    raise NotImplementedError


if __name__ == "__main__":
    means = team_means([("b", 2.0), ("a", 1.0), ("b", 4.0), ("a", 5.0)])
    assert list(means.index) == ["a", "b"]
    assert means.loc["a"] == 3.0 and means.loc["b"] == 3.0
    heights = bar_heights(means)
    assert len(heights) == 2
    assert heights[0] == means.iloc[0]
    print("ok")
