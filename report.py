"""Small helper to print results and save them as a markdown report."""
import os

import pandas as pd


def md_table(df, index=False, floatfmt=None):
    """DataFrame -> markdown table."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in d.astype(object).itertuples(index=False):  # object dtype keeps ints as ints
        cells = []
        for v in r:
            if pd.isna(v) if not isinstance(v, (list, tuple, dict)) else False:
                cells.append("")
            elif floatfmt and isinstance(v, float):
                cells.append(format(v, floatfmt))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


class Report:
    """Prints lines and writes them to a .md file at the end."""

    def __init__(self, path):
        """Set the output path."""
        self.path, self.lines = path, []

    def __call__(self, text=""):
        """Print and keep one line."""
        print(text)
        self.lines.append(str(text))

    def table(self, df, index=False, floatfmt=None):
        """Print and keep a table."""
        self(md_table(df, index=index, floatfmt=floatfmt))
        self()

    def save(self):
        """Write the report file."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")
