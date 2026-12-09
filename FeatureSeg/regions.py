"""Genomic coordinates of bins, contiguous regions and BED output."""
import re
import warnings
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.ndimage import label

_DASH = re.compile(r"^(.+?)-(\d+)-(\d+)$")     # chr1-1234500-1234600
_COLON = re.compile(r"^(.+?):(\d+)-(\d+)$")    # chr1:1234500-1234600


def parse_bins(columns) -> List[dict]:
    """Parse column names 'chrom-start-end' or 'chrom:start-end'."""
    out, failed = [], []
    for c in columns:
        s = str(c).strip()
        m = _DASH.match(s) or _COLON.match(s)
        if m:
            out.append({"chrom": m.group(1), "start": int(m.group(2)), "end": int(m.group(3))})
        else:
            out.append({"chrom": "", "start": 0, "end": 0})
            failed.append(s)
    if failed:
        warnings.warn(f"{len(failed)}/{len(out)} column names are not 'chrom-start-end' or "
                      f"'chrom:start-end' (e.g. {failed[:3]!r}); their coordinates are set to 0.")
    return out


def labels_to_regions(labels, columns, mean_posterior: Optional[pd.DataFrame] = None,
                      background=("background", "background_1", "background_2")) -> List[dict]:
    """Maximal runs of bins with the same non-background label.

    mean_posterior : optional frame (rows = bins) with a column 'posterior_<label>';
    each region then gets its mean posterior and a BED score (mean posterior x 1000).
    """
    bins = parse_bins(columns)
    lab = np.asarray(labels, dtype=object)
    regions = []
    ids, n = label(~np.isin(lab, list(background)))
    for r in range(1, n + 1):
        idx = np.where(ids == r)[0]
        run = lab[idx]
        s = 0
        for i in range(1, len(run) + 1):
            if i == len(run) or run[i] != run[s]:
                sub = idx[s:i]
                reg = {"chrom": bins[sub[0]]["chrom"], "start": bins[sub[0]]["start"],
                       "end": bins[sub[-1]]["end"], "label": run[s], "length_bins": len(sub)}
                reg["length_bp"] = reg["end"] - reg["start"]
                col = f"posterior_{run[s]}"
                if mean_posterior is not None and col in mean_posterior.columns:
                    mp = float(mean_posterior[col].to_numpy()[sub].mean())
                    reg["mean_posterior"], reg["score"] = mp, int(round(mp * 1000))
                regions.append(reg)
                s = i
    return regions


def write_bed(regions: List[dict], path: Path, track_name: str = "featureseg") -> Path:
    """BED6: chrom, start, end, state label, score (mean posterior x 1000), strand '.'."""
    with open(path, "w") as f:
        f.write(f'track name="{track_name}" description="FeatureSeg regions"\n')
        for r in regions:
            f.write(f"{r['chrom']}\t{r['start']}\t{r['end']}\t{r['label']}\t{int(r.get('score', 1000))}\t.\n")
    return path
