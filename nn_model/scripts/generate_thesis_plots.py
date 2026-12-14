import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

# Configurar estil acadèmic
plt.style.use(
    "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
)
fig_dir = "runs/v2_grid_thesis/plots"
os.makedirs(fig_dir, exist_ok=True)

print("=== 1. GENERANT GRÀFIC DE CONVERGÈNCIA (RUNS A-D) ===")
grid_path = "runs/v2_grid_thesis_overnight/EXP_20260520_003345_p16_lr0.003_poollast"
exp_folders = sorted(glob.glob(grid_path))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for folder in exp_folders:
    # Trobar el nom curt a partir de la carpeta (p.ex. Run A, B, C, D basat en el config)
    metrics_file = os.path.join(folder, "metrics.csv")
    config_file = os.path.join(folder, "config.json")

    if os.path.exists(metrics_file):
        df = pd.read_csv(metrics_file)
        # Reconstruir l'etiqueta de la llegenda
        folder_name = os.path.basename(folder)
        label = folder_name.split("_")[-3] + "_" + folder_name.split("_")[-1]  # p.ex: p16_poollast

        # Plot Accuracy i Loss netejats de paràmetres erronis
        ax1.plot(df["epoch"], df["val_acc"], marker="o", linestyle="-", label=f"{label} (Val)")
        ax2.plot(df["epoch"], df["val_loss"], marker="s", linestyle="--", label=f"{label} (Val)")

ax1.set_title("Evolució de l'Accuracy de Validació", fontsize=12, fontweight="bold")
ax1.set_xlabel("Època", fontsize=11)
ax1.set_ylabel("Accuracy (0.0 - 1.0)", fontsize=11)
ax1.legend(frameon=True)

ax2.set_title("Evolució de la Loss de Validació", fontsize=12, fontweight="bold")
ax2.set_xlabel("Època", fontsize=11)
ax2.set_ylabel("Loss", fontsize=11)
ax2.legend(frameon=True)

plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "convergence_curves003.png"), dpi=300)
print(f"-> Desar corbes de convergència a {fig_dir}/convergence_curves003.png")


print("\n=== 2. ANALITZANT MATRIUS DE PESOS (EXTRACCIÓ BIO-PLÀSTICA) ===")
# Agafarem com a exemple el millor model detectat (per exemple Run B o la que triïs)
best_run_path = None
for folder in exp_folders:
    best_run_path = os.path.join(folder, "best_model.pt")
    break

if best_run_path and os.path.exists(best_run_path):
    print(f"Carregant pesos sinàptics de: {best_run_path}")
    checkpoint = torch.load(best_run_path, map_location="cpu")
    state_dict = checkpoint if "state_dict" not in checkpoint else checkpoint["state_dict"]

    # Cercar les claus de connectivitat interna cortical dins de la teva CorticalColumn/Cell
    # Adaptar aquestes cadenes als noms exactes de les teves variables de Milestone 1
    w_bio_key = None
    w_inc_key = None

    for key in state_dict.keys():
        if "W_bio" in key or "w_bio" in key:
            w_bio_key = key
        if "W_inc" in key or "delta_theta" in key or "weight_inc" in key:
            w_inc_key = key

    if w_bio_key and w_inc_key:
        W_bio = state_dict[w_bio_key].float().numpy()
        W_inc = state_dict[w_inc_key].float().numpy()
        W_final = W_bio + W_inc

        # 1. Càlcul d'errors i ràtios científiques
        norm_bio = np.linalg.norm(W_bio, ord="fro")
        norm_inc = np.linalg.norm(W_inc, ord="fro")
        reconfig_ratio = (norm_inc / norm_bio) * 100

        print("\n--- METRIQUES SINÀPTIQUES DE TESI ---")
        print(f"Norma de Frobenius de la Biologia Inicial (W_bio): {norm_bio:.4f}")
        print(f"Norma de Frobenius del canvi après (Delta W): {norm_inc:.4f}")
        print(f"Índex de Reconfiguració de la Columna Cortical: {reconfig_ratio:.2f}%")

        # Verificar preservació de la màscara
        illegal_synapses = np.sum((W_bio == 0) & (W_inc != 0))
        print(
            f"Sinapsis anàtomicament impossibles creades per l'optimitzador: {illegal_synapses} (S'espera 0)"
        )

        # 2. Plot dels Heatmaps Comparats
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        sns.heatmap(W_bio, ax=axes[0], cmap="viridis", cbar=True)
        axes[0].set_title("Connectoma Biològic Inicial ($W_{bio}$)", fontsize=11, fontweight="bold")
        axes[0].set_aspect("equal")

        sns.heatmap(np.abs(W_inc), ax=axes[1], cmap="magma", cbar=True)
        axes[1].set_title(
            "Magnitud de la Plasticitat ($|\\Delta W|$)", fontsize=11, fontweight="bold"
        )
        axes[1].set_aspect("equal")

        sns.heatmap(W_final, ax=axes[2], cmap="viridis", cbar=True)
        axes[2].set_title(
            "Matriu Cortical Final Eficaç ($W_{final}$)", fontsize=11, fontweight="bold"
        )
        axes[2].set_aspect("equal")

        plt.suptitle(
            f"Anàlisi Anatòmic Laminar (Índex d'Adaptació Net: {reconfig_ratio:.2f}%)",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        plt.savefig(
            os.path.join(fig_dir, "cortical_weight_analysis003.png"), dpi=300, bbox_inches="tight"
        )
        print(f"-> Desar mapa de calor de pesos a {fig_dir}/cortical_weight_analysis003.png")
    else:
        print("\n[AVÍS] No s'han trobat les claus exactes 'W_bio' o 'W_inc' en el model.")
        print("Claus disponibles per revisar:", list(state_dict.keys())[:10])
else:
    print("\n[AVÍS] Encara no hi ha cap checkpoint de producció llista per a l'anàlisi de pesos.")
