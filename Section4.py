'''
4. Exploratory data analysis

Exercise: repeat for training sequences, 
    compare relative box areas and aspect ratios, 
    and include verified empty frames in counts.
How might small objects and aggressive downsampling influence your architecture
choice?

'''

import configparser
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Configuration des chemins et des colonnes MOT15
ROOT = Path("MOT15/train")
COLS = [
    "frame", "pedestrian_id", "x", "y", "width",
    "height", "mark", "world_x", "world_y", "world_z"
]

# 2. Récupération automatique de toutes les séquences présentes dans ROOT
sequences = sorted([
    p for p in ROOT.iterdir()
    if p.is_dir() and (p / "gt/gt.txt").exists() and (p / "seqinfo.ini").exists()
])

if not sequences:
    raise FileNotFoundError(
        f"Aucune séquence MOT15 valide trouvée dans '{ROOT.resolve()}'. "
        "Vérifie le chemin de la variable ROOT."
    )

# 3. Calcul des statistiques par séquence et agrégation des données
all_valid = []
all_frames_counts = []
seq_stats = []

for seq in sequences:
    # Lecture des métadonnées (résolution et longueur exacte) dans seqinfo.ini
    config = configparser.ConfigParser()
    config.read(seq / "seqinfo.ini")
    img_w = int(config["Sequence"]["imWidth"])
    img_h = int(config["Sequence"]["imHeight"])
    seq_length = int(config["Sequence"]["seqLength"])

    # Lecture des annotations
    gt_path = seq / "gt/gt.txt"
    gt = pd.read_csv(gt_path, header=None, names=COLS)

    # Boîtes valides (mark == 1 et dimensions strictement positives)
    valid = gt[(gt.mark == 1) & (gt.width > 0) & (gt.height > 0)].copy()
    valid["sequence"] = seq.name
    valid["area"] = valid["width"] * valid["height"]
    valid["rel_area (%)"] = 100 * valid["area"] / (img_w * img_h)
    valid["aspect_ratio"] = valid["height"] / valid["width"]
    all_valid.append(valid)

    # Comptage sur TOUTES les images de 1 à seqLength (y compris celles avec 0 piéton)
    counts = valid.groupby("frame").size().reindex(range(1, seq_length + 1), fill_value=0)
    all_frames_counts.append(counts)

    # Statistiques globales sur la séquence
    total_boxes = len(gt[(gt.width > 0) & (gt.height > 0)])
    ignored_boxes = len(gt[(gt.mark == 0) & (gt.width > 0) & (gt.height > 0)])

    seq_stats.append({
        "sequence": seq.name,
        "resolution": f"{img_w}x{img_h}",
        "frames": seq_length,
        "valid_boxes": len(valid),
        "ignored_ratio (%)": round(100 * ignored_boxes / total_boxes, 1) if total_boxes > 0 else 0.0,
        "avg_peds_per_frame": round(counts.mean(), 1),
        "max_peds_per_frame": int(counts.max()),
    })

# 4. Affichage des tableaux récapitulatifs dans le terminal
df_stats = pd.DataFrame(seq_stats)
print("=== Statistiques par séquence MOT15 ===")
print(df_stats.to_string(index=False))

df_all = pd.concat(all_valid, ignore_index=True)
s_counts = pd.concat(all_frames_counts, ignore_index=True)

print(f"\nTotal exact d'images analysées : {len(s_counts)} (dont {(s_counts == 0).sum()} sans piéton valide)")
print(f"Total exact de boîtes valides : {len(df_all)}")

# 5. Génération des graphiques de distribution
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

# Graphique 1 : Aire relative avec vrais pourcentages sur axe logarithmique
bins_log = np.logspace(
    np.log10(df_all["rel_area (%)"].min()),
    np.log10(df_all["rel_area (%)"].max()),
    40
)
df_all["rel_area (%)"].hist(bins=bins_log, ax=axes[0], color="steelblue", edgecolor="white")
axes[0].set_xscale("log")

ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
axes[0].set_xticks(ticks)
axes[0].set_xticklabels([f"{t}%" for t in ticks])
axes[0].minorticks_off()

axes[0].set_title("Aire relative des boîtes (% de l'image)")
axes[0].set_xlabel("Proportion de l'image occupée par le piéton")
axes[0].set_ylabel("Nombre de boîtes")

# Graphique 2 : Ratio Hauteur / Largeur (filtré <= 6)
df_all[df_all["aspect_ratio"] <= 6]["aspect_ratio"].hist(
    bins=40, ax=axes[1], color="darkorange", edgecolor="white"
)
axes[1].set_title("Ratio Hauteur / Largeur")
axes[1].set_xlabel("Ratio H/L")
axes[1].set_ylabel("Nombre de boîtes")

# Graphique 3 : Nombre de piétons par image (aligné sur les entiers, incluant 0)
max_peds = int(s_counts.max())
bins_integers = np.arange(-0.5, max_peds + 1.5, 1)
s_counts.hist(bins=bins_integers, ax=axes[2], color="seagreen", edgecolor="white", rwidth=0.8)
axes[2].set_xticks(range(0, max_peds + 1))
axes[2].set_title(f"Piétons valides par image")
axes[2].set_xlabel("Piétons / image")
axes[2].set_ylabel("Nombre d'images")

plt.tight_layout()

# Sauvegarde des graphiques dans un dossier dédié
output_dir = Path("ImagesPourRapport")
output_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(output_dir / "résultat_section4.png", dpi=150)

print("Graphique sauvegardé sous : résultat_section4.png")
plt.show()