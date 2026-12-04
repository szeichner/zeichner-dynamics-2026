"""Create Figure S8 and Table S3 from the distance matrix used for Figure 2."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import smacof
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[2]
data = root / "data/derived"
matrix = np.load(data / "bc_distance_matrix.npz", allow_pickle=True)
meta = pd.read_csv(data / "bc_pcoa_coords.tsv", sep="\t", dtype={"taxon_id": str}).set_index("taxon_id")
ids = matrix["sample_ids"].astype(str)
assert len(ids) == 74 and set(ids) == set(meta.index)
coords, stress = smacof(matrix["distances"], metric=False, n_components=2, random_state=42,
                        n_init=10, max_iter=1000, eps=1e-6, normalized_stress=True)
df = meta.loc[ids, ["sample_name", "treatment", "time_hours"]].copy()
df[["NMDS1", "NMDS2"]] = coords
df.to_csv(root / "tables/TableS3_NMDS_coordinates.tsv", sep="\t", index=False)
fig, ax = plt.subplots(figsize=(7.6, 5), layout="constrained")
colors = {"GLUCOSE":"#74853a","XYLOSE":"#cd873c","CELLULOSE":"#864674","basal":"#252525","control":"#898989"}
markers = dict(zip(sorted(df.time_hours.unique()), ["o","^","s","D","v","P","X","h"]))
for (treat, hour), g in df.groupby(["treatment", "time_hours"]):
    ax.scatter(g.NMDS1, g.NMDS2, s=40, marker=markers[hour], color=colors[treat], edgecolor="white", linewidth=.45)
ax.set(xlabel="NMDS1", ylabel="NMDS2", title=f"Bray–Curtis NMDS     Stress-1 = {stress:.3f}")
ax.spines[["top","right"]].set_visible(False)
names = {"CELLULOSE":"Hemicellulose","GLUCOSE":"Glucose","XYLOSE":"Xylose","basal":"Basal","control":"Control"}
legend = ax.legend([Line2D([],[],marker="o",ls="",color=c) for c in colors.values()],
                   [names[t] for t in colors],bbox_to_anchor=(1.01,1),loc="upper left",frameon=False)
ax.add_artist(legend)
ax.legend([Line2D([],[],marker=m,ls="",color="#444") for m in markers.values()],
          [f"{h:g} h" for h in markers],bbox_to_anchor=(1.01,.55),loc="upper left",frameon=False)
fig.savefig(root / "figures/supplementary/FigureS8.png", dpi=240)
print(f"Stress-1 = {stress:.6f}")
