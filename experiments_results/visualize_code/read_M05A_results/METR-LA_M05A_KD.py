import numpy as np
import matplotlib.pyplot as plt

# ====== 修改成你的檔案位置 ======
base_dir = "/home/raymond_lu/TransGTR/garage_nf/M05A/METR-LA_M05A_DistilFormer_from_METRLA"

distil = np.load(f"{base_dir}/val_distil_t.npy")
mae = np.load(f"{base_dir}/val_mae.npy")
rmse = np.load(f"{base_dir}/val_rmse.npy")
mape = np.load(f"{base_dir}/val_mape.npy")

epochs = np.arange(1, len(mae) + 1)

plt.figure(figsize=(15, 10))

# ---- Distillation Loss ----
plt.subplot(2, 2, 1)
plt.plot(epochs, distil, marker="o")
plt.title("Validation Distillation Loss (Target)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)

# ---- MAE ----
plt.subplot(2, 2, 2)
plt.plot(epochs, mae, marker="o")
plt.title("Validation MAE")
plt.xlabel("Epoch")
plt.ylabel("MAE")
plt.grid(True)

# ---- RMSE ----
plt.subplot(2, 2, 3)
plt.plot(epochs, rmse, marker="o")
plt.title("Validation RMSE")
plt.xlabel("Epoch")
plt.ylabel("RMSE")
plt.grid(True)

# ---- MAPE ----
plt.subplot(2, 2, 4)
plt.plot(epochs, mape, marker="o")
plt.title("Validation MAPE")
plt.xlabel("Epoch")
plt.ylabel("MAPE")
plt.grid(True)

plt.tight_layout()
plt.savefig("METRLA_to_M05A_KD_val_curves.png", dpi=200)
plt.show()

print("圖已輸出：METRLA_to_M05A_KD_val_curves.png")
