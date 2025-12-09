import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import torch

# import PEMSD7M standard_transform
sys.path.append(os.path.abspath(__file__ + "/../../../.."))
from generate_training_data_PEMSD7M import (
    standard_transform,
    re_standard_transform
)

def generate_data(args):
    target_channel   = args.target_channel
    future_seq_len   = args.future_seq_len
    history_seq_len  = args.history_seq_len
    add_time_of_day  = args.tod
    add_day_of_week  = args.dow
    output_dir       = args.output_dir
    data_file_path   = args.data_file_path

    df = pd.read_csv(data_file_path, index_col=[0])
    df.index = pd.to_datetime(df.index)

    data = np.expand_dims(df.values, axis=-1)
    data = data[..., target_channel]
    print("raw shape:", data.shape)

    L, N, C = data.shape
    num_samples = L - (history_seq_len + future_seq_len) + 1
    if num_samples <= 0:
        raise ValueError(f"Not enough data: L={L}, need {history_seq_len+future_seq_len}")

    # train/valid/test split
    valid_num = int(num_samples * 0.1)
    test_num  = int(num_samples * 0.2)
    train_num = num_samples - valid_num - test_num

    # sliding windows
    index_list = [(t-history_seq_len, t, t+future_seq_len)
                  for t in range(history_seq_len, num_samples + history_seq_len)]

    train_index = index_list[:train_num]
    valid_index = index_list[train_num : train_num+valid_num]
    test_index  = index_list[train_num+valid_num : train_num+valid_num+test_num]

    # normalization same as PEMS/METR-LA
    data_norm = standard_transform(
        data, output_dir, train_index, history_seq_len, future_seq_len,
    )

    feature_list = [data_norm]

    # add ToD (time of day)
    if add_time_of_day:
        tod = (
            df.index.values - df.index.values.astype("datetime64[D]")
        ) / np.timedelta64(1, "D")
        tod = tod.reshape(-1, 1, 1)
        tod = np.tile(tod, (1, N, 1))
        feature_list.append(tod)

    # add DoW (day of week)
    if add_day_of_week:
        dow = df.index.dayofweek.values.reshape(-1, 1, 1)
        dow = np.tile(dow, (1, N, 1))
        feature_list.append(dow)

    processed_data = np.concatenate(feature_list, axis=-1)

    # output file names
    out_data_name  = f"/data_in{history_seq_len}_out{future_seq_len}.pkl"
    out_index_name = f"/index_in{history_seq_len}_out{future_seq_len}.pkl"

    # === ★★★ IMPORTANT: save timestamps ★★★
    timestamps = df.index   # pandas DatetimeIndex

    with open(output_dir + out_index_name, "wb") as f:
        pickle.dump({
            "train": train_index,
            "valid": valid_index,
            "test":  test_index,
            "timestamps": timestamps,   # ★★★ 做 TSFormer 必須要有
        }, f)

    with open(output_dir + out_data_name, "wb") as f:
        pickle.dump({"processed_data": processed_data}, f)

    print(f"Saved: {out_data_name}, {out_index_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="data/M05A/")
    parser.add_argument("--data_file_path", type=str, default="data/M05A/V_M05A.csv")
    parser.add_argument("--history_seq_len", type=int, default=2016)  # MUST MATCH pure TSFormer
    parser.add_argument("--future_seq_len", type=int, default=12)
    parser.add_argument("--tod", type=bool, default=True)
    parser.add_argument("--dow", type=bool, default=True)
    parser.add_argument("--target_channel", type=list, default=[0])
    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    generate_data(args)
