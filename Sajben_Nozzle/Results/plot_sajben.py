import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load and deduplicate ParaView wall export across spanwise Z planes
df = pd.read_csv("wall_pressure.csv")
df = df.groupby(["Points:0", "Points:1"], as_index=False).mean()

H_STAR = 0.044      # Throat height (m)
P0_IN = 135000.0    # Inlet stagnation pressure (Pa)

bot = df[df["Points:1"] < 1e-5].sort_values("Points:0").copy()
top = df[df["Points:1"] >= 1e-5].sort_values("Points:0").copy()

for wall in (top, bot):
    wall["x_H"] = wall["Points:0"] / H_STAR
    wall["P_P0"] = wall["p"] / P0_IN

# Digitized Bogar & Sajben (1983) Rp = 0.82 top-wall experimental benchmark points
exp_xH = np.array([
    -3.50, -2.50, -1.50, -1.00, -0.50, 0.00, 0.35, 0.75, 1.15,
    1.35, 1.45, 1.60, 1.90, 2.30, 2.80, 3.40, 4.20, 5.20, 6.40, 7.60, 8.50
])
exp_PP0 = np.array([
    0.864, 0.863, 0.835, 0.765, 0.655, 0.475, 0.415, 0.382, 0.368,
    0.410, 0.525, 0.615, 0.665, 0.695, 0.725, 0.755, 0.782, 0.801, 0.812, 0.818, 0.820
])

plt.rcParams.update({"font.size": 11, "axes.linewidth": 1.1})
fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)

ax.plot(top["x_H"], top["P_P0"], color="#1f77b4", lw=2.3, label="CFD Top Contoured Wall (HiSA k-ω SST)")
ax.plot(bot["x_H"], bot["P_P0"], color="#2ca02c", lw=1.8, ls="--", label="CFD Bottom Flat Wall (HiSA k-ω SST)")
ax.scatter(exp_xH, exp_PP0, color="#d62728", edgecolor="black", s=46, zorder=5,
           label="Bogar & Sajben (1983) Exp. Top Wall (Rp = 0.82)")

ax.axhline(0.5283, color="gray", ls=":", lw=1.1, label="1D Sonic Limit (P/P0 = 0.528)")
ax.axvline(0.0, color="black", ls="-.", lw=0.9, alpha=0.6)
ax.text(0.08, 0.845, "Throat (x/H* = 0)", fontsize=9.5, color="#333333")

ax.set_xlim(-4.1, 8.8)
ax.set_ylim(0.32, 0.92)
ax.set_xlabel("Normalized Axial Position, x / H*", fontweight="bold")
ax.set_ylabel("Normalized Static Pressure, P / P0,in", fontweight="bold")
ax.set_title("Transonic Diffuser V&V: Bogar & Sajben Nozzle (Rp = 0.82)", fontweight="bold", pad=12)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.5)

plt.tight_layout()
plt.savefig("sajben_validation_figure.png", dpi=300)
print("Saved sajben_validation_figure.png")
