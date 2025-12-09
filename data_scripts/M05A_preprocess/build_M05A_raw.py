import os
import pandas as pd
import numpy as np
from glob import glob
from tqdm import tqdm

BASE_DIR = "data/M05A"

def read_one_day(day_folder):
    csv_files = sorted(glob(os.path.join(day_folder, "*.csv")))
    if len(csv_files) == 0:
        print(f"[WARNING] No CSV found in {day_folder}")
    frames = []

    for f in csv_files:
        # 每個檔沒有欄位名稱 → 手動指定
        df = pd.read_csv(
            f,
            header=None,   # 告訴 pandas 第一列不是欄位名
        )
        df.columns = ["TimeStamp", "GantryFrom", "GantryTo", "VehicleType", "Speed", "Volume"]

        # 建 edge id
        df["edge"] = df["GantryFrom"] + "->" + df["GantryTo"]

        # 加權平均速度 (不同車種)
        df = df.groupby(["TimeStamp", "edge"]).apply(
            lambda x: (x["Speed"] * x["Volume"]).sum() / max(x["Volume"].sum(), 1)
        ).reset_index(name="Speed")

        frames.append(df)

    if len(frames) == 0:
        return None

    df_day = pd.concat(frames, ignore_index=True)
    df_day["TimeStamp"] = pd.to_datetime(df_day["TimeStamp"])
    df_day = df_day.sort_values("TimeStamp")

    return df_day

def main():
    # 自動偵測所有 M05A_YYYYMMDD 資料夾
    all_day_folders = sorted(
        [f for f in os.listdir(BASE_DIR) if f.startswith("M05A_")]
    )

    print("Detected day folders:", all_day_folders)

    all_days_dfs = []

    for folder_name in all_day_folders:
        folder_path = os.path.join(BASE_DIR, folder_name)
        print("Reading:", folder_path)
        df = read_one_day(folder_path)

        if df is not None:
            all_days_dfs.append(df)
        else:
            print(f"[ERROR] No data found in {folder_path}, skipping.")

    if len(all_days_dfs) == 0:
        raise ValueError("No valid day data found. Check your folder structure.")

    # 合併所有天
    df_all = pd.concat(all_days_dfs, ignore_index=True)
    df_all = df_all.sort_values("TimeStamp")

    # pivot 成 (T × N)
    speed_mat = df_all.pivot(index="TimeStamp", columns="edge", values="Speed")
    speed_mat = speed_mat.fillna(0)

    # 輸出
    output_folder = BASE_DIR
    os.makedirs(output_folder, exist_ok=True)

    speed_mat.to_csv(f"{output_folder}/V_M05A.csv")
    print("Saved:", f"{output_folder}/V_M05A.csv", speed_mat.shape)

    # sensor list
    sensors = list(speed_mat.columns)
    with open(f"{output_folder}/SE_M05A.txt", "w") as f:
        for s in sensors:
            f.write(s + "\n")

    # fake distance (index distance)
    N = len(sensors)
    idx = np.arange(N).reshape(-1, 1)
    dist = np.abs(idx - idx.T)
    np.savetxt(f"{output_folder}/distance_M05A.txt", dist)

    # adjacency (KNN)
    k = 4
    adj = np.zeros((N, N))
    for i in range(N):
        nbr = np.argsort(dist[i])[1:k+1]
        adj[i, nbr] = 1

    np.savetxt(f"{output_folder}/W_M05A.csv", adj, delimiter=",")

    print("Done! Generated V_M05A.csv, SE_M05A.txt, distance_M05A.txt, W_M05A.csv")


if __name__ == "__main__":
    main()
