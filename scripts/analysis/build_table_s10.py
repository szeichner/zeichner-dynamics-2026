"""Build the ten-metabolite Table S10 from the long-format IsoCor results."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/metabolomics"
CARBONS = {"PYR": 3, "LAT": 3, "Cit": 6, "aKG": 5, "Suc": 4,
           "Fum": 4, "Mal": 4, "Asp": 4, "GLUM": 5, "NAA": 5}
# Nominal timepoints used in the publication's figures.
HOURS = {0: 0, 0.08: 2, 0.33: 8, 1: 24, 2: 72, 7: 168, 14: 336, 28: 672}
tables = []
for treatment in ("Glucose", "Xylose", "Cellulose"):
    rows = pd.read_csv(DATA / f"{treatment}Results_ForIsoCor_res.tsv", sep="\t",
                       dtype={"sample": str})
    meta = pd.read_csv(DATA / f"{treatment}Metadata.csv", dtype={"sample": str})
    rows = rows[rows.metabolite.isin(CARBONS)].merge(meta, on="sample", validate="many_to_one", how="left")
    rows["substrate"] = treatment.upper()
    rows["timepoint_hours"] = rows.timepoint.map(HOURS)
    assert rows.timepoint_hours.notna().all()
    for (_, met), series in rows.groupby(["sample", "metabolite"]):
        assert sorted(series.isotopologue) == list(range(CARBONS[met] + 1))
        f = series.isotopologue_fraction
        if f.isna().all():
            continue
        assert f.notna().all() and np.isclose(f.sum(), 1)
        label = (series.isotopologue * f).sum() / CARBONS[met]
        assert np.allclose(label, series.mean_enrichment)
        rows.loc[series.index, "fractional_13C_labeling"] = label
        rows.loc[series.index, "fraction_labeled_molecules"] = 1 - f[series.isotopologue == 0].iloc[0]
    rows["isotopologue"] = "M+" + rows.isotopologue.astype(str)
    tables.append(rows.rename(columns={"sample": "sample_id", "timepoint": "source_timepoint_days"}))
cols = ["sample_id", "substrate", "source_timepoint_days", "timepoint_hours", "replicate",
        "metabolite", "isotopologue", "corrected_area", "isotopologue_fraction",
        "fractional_13C_labeling", "fraction_labeled_molecules"]
table = pd.concat(tables, ignore_index=True)[cols]
assert not table.duplicated(["substrate", "sample_id", "metabolite", "isotopologue"]).any()
table.to_csv(ROOT / "tables/TableS10_isotopologue_fractions.tsv", sep="\t", index=False)
