import numpy as np
import matplotlib.pyplot as plt
import os

# ============================
# 路徑（請自行檢查是否正確）
# ============================
TCN_DIR = "/home/raymond_lu/TransGTR/garage_nf/PEMSD7M/METR-LA_METRLA_to_PEMSD7M_TCNKD"
DISTIL_DIR = "/home/raymond_lu/TransGTR/garage_nf/PEMSD7M/METR-LA_METRLA_to_PEMSD7M_e10"

# ============================
# 讀資料
# ============================
mae_tcn = np.load(f"{TCN_DIR}/val_mae.npy")
rmse_tcn = np.load(f"{TCN_DIR}/val_rmse.npy")
mape_tcn = np.load(f"{TCN_DIR}/val_mape.npy")

mae_distil = np.load(f"{DISTIL_DIR}/val_mae.npy")
rmse_distil = np.load(f"{DISTIL_DIR}/val_rmse.npy")
mape_distil = np.load(f"{DISTIL_DIR}/val_mape.npy")

print("Loaded shapes:")
print("TCN MAE:", mae_tcn.shape, "Distil MAE:", mae_distil.shape)

epochs = np.arange(1, len(mae_distil) + 1)


# ============================
# 畫圖 function
# ============================
def plot_metric(metric_tcn, metric_distil, name):
    plt.figure(figsize=(8,5))
    plt.plot(epochs, metric_distil, marker='o', label="DistilFormer KD", linewidth=2)
    plt.plot(epochs, metric_tcn, marker='s', label="TCN KD", linewidth=2)

    plt.title(f"{name} Comparison (TCN KD vs DistilFormer KD)")
    plt.xlabel("Epoch")
    plt.ylabel(name)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()

    out_path = f"{name}_compare.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved: {out_path}")


# ============================
# 產生三張圖
# ============================
plot_metric(mae_tcn, mae_distil, "MAE")
plot_metric(rmse_tcn, rmse_distil, "RMSE")
plot_metric(mape_tcn, mape_distil, "MAPE")
