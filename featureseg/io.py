"""Reading attribution matrices.

Expected format (as written by the Integrated Gradients step): one CSV per gene,
first column = sample IDs (row index), remaining columns = bins named
'chrom-start-end' (e.g. '7-43538978-43539078'), values = signed attributions.
"""
import re
from pathlib import Path
from typing import List

import pandas as pd

DEFAULT_PATTERN = "{gene}_full_explainability_R.csv"


def read_attribution_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str).str.strip()
    if df.isna().any().any():
        raise ValueError(f"{path}: matrix contains missing values")
    return df


def gene_id_from_path(path: Path, pattern: str = DEFAULT_PATTERN) -> str:
    """Gene ID from the file name using the pattern, else the file stem."""
    regex = "^" + re.escape(pattern).replace(re.escape("{gene}"), "(?P<gene>.+)") + "$"
    m = re.match(regex, Path(path).name)
    return m.group("gene") if m else Path(path).stem


def find_matrix(gene_id: str, input_dirs: List[Path], pattern: str = DEFAULT_PATTERN) -> Path:
    """Look for <dir>/<gene>/<file> or <dir>/<file> in each directory, in order."""
    name = pattern.format(gene=gene_id)
    for d in input_dirs:
        for p in (Path(d) / gene_id / name, Path(d) / name):
            if p.exists():
                return p
    raise FileNotFoundError(f"no attribution matrix '{name}' for {gene_id} in {[str(d) for d in input_dirs]}")


def read_id_list(path: Path) -> List[str]:
    """One ID per line (first column of a TSV/CSV is used); blank lines and duplicates dropped."""
    out, seen = [], set()
    for line in open(path):
        g = re.split(r"[\t,\s]", line.strip())[0] if line.strip() else ""
        if g and g not in seen and not g.lower().startswith(("gene", "sample", "#")):
            seen.add(g)
            out.append(g)
    return out
