import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from util import (
    TimeSeriesForecastingDataset,
    load_pkl,
    Scaler,
    masked_mae,
    masked_rmse,
    masked_mape,
)
from model import DistilTSFormer, TSFormer


# ============================================
#   TSFormer Forecaster Wrapper
# ============================================
class TSFormerForecaster(nn.Module):
    def __init__(self, backbone: nn.Module, embed_dim: int, horizon: int):
        super().__init__()
        self.backbone = backbone
        self.horizon = horizon
        self.head = nn.Linear(embed_dim, horizon)

    def forward(self, history_seq):
        """
        history_seq: [B, L, N, 1] (only speed, normalized)
        return:
            pred: [B, N, H]
        """
        hidden = self.backbone(history_seq, None)   # TSFormer in forecasting mode
        # hidden: [B, N, T_patch, D]

        last_feat = hidden[:, :, -1, :]             # last token [B, N, D]
        pred = self.head(last_feat)                 # [B, N, H]
        return pred


# ============================================
#   Train One Epoch (C=1 only, no TOD/DOW)
# ============================================
def train_one_epoch(model, loader, scaler, device, optimizer):
    model.train()
    losses = []

    for batch_i, (future_seq, history_seq) in enumerate(loader):
        future_seq = future_seq.to(device)         # [B, H, N, C]
        history_seq = history_seq.to(device)       # [B, L, N, C]

        # 只取速度 channel，並轉成 float32
        history_speed = history_seq[..., [0]].float()      # [B, L, N, 1]
        future_speed = future_seq[..., 0].permute(0, 2, 1) # [B, N, H]

        # Prediction
        pred_norm = model(history_speed)
        pred = scaler.inverse_transform(pred_norm)
        target = scaler.inverse_transform(future_speed)

        loss = masked_mae(pred, target, 0.0)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        optimizer.step()

        losses.append(loss.item())
        
        if batch_i % 50 == 0:
            print(f"[debug] batch {batch_i}/{len(loader)}, loss = {loss.item():.4f}")

    return float(np.mean(losses)) if losses else 0.0


# ============================================
#   Evaluation (C=1 only, no TOD/DOW)
# ============================================
@torch.no_grad()
def evaluate(model, loader, scaler, device):
    model.eval()

    mae_list, rmse_list, mape_list = [], [], []

    for batch_i, (future_seq, history_seq) in enumerate(loader):
        future_seq = future_seq.to(device)
        history_seq = history_seq.to(device)

        history_speed = history_seq[..., [0]].float()      # [B, L, N, 1]
        future_speed = future_seq[..., 0].permute(0, 2, 1) # [B, N, H]

        pred_norm = model(history_speed)
        pred = scaler.inverse_transform(pred_norm)
        target = scaler.inverse_transform(future_speed)

        mae_list.append(masked_mae(pred, target, 0.0).item())
        rmse_list.append(masked_rmse(pred, target, 0.0).item())
        mape_list.append(masked_mape(pred, target, 0.0).item())

    return (
        float(np.mean(mae_list)),
        float(np.mean(rmse_list)),
        float(np.mean(mape_list)),
    )


# ============================================
#   Main
# ============================================
def main(args):
    device = torch.device(args.device)

    # ===== Load Data =====
    data_file = os.path.join(
        args.data_path,
        f"data_in{args.history_seq_len}_out{args.future_seq_len}.pkl",
    )
    index_file = os.path.join(
        args.data_path,
        f"index_in{args.history_seq_len}_out{args.future_seq_len}.pkl",
    )
    scaler_file = os.path.join(
        args.data_path,
        f"scaler_in{args.history_seq_len}_out{args.future_seq_len}.pkl",
    )

    print(f"[INFO] Loading data from {data_file}")

    train_dataset = TimeSeriesForecastingDataset(data_file, index_file, mode="train")
    val_dataset   = TimeSeriesForecastingDataset(data_file, index_file, mode="valid")
    test_dataset  = TimeSeriesForecastingDataset(data_file, index_file, mode="test")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    val_loader   = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # ===== Load scaler =====
    scaler_pkl = load_pkl(scaler_file)
    scaler = Scaler(scaler_pkl["args"]["mean"], scaler_pkl["args"]["std"])

    # ===== Build TSFormer Backbone (C=1) =====
    num_token = args.num_token or (args.history_seq_len // args.patch_size)

    if args.model == "DistilFormer":
        backbone = DistilTSFormer(
            patch_size=args.patch_size,
            in_channel=1,       # ★ 單通道（重要）
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            dropout=args.dropout,
            num_token=num_token,
            mask_ratio=args.mask_ratio,
            encoder_depth=args.encoder_depth,
            decoder_depth=args.decoder_depth,
            mode="forecasting",
        )
    elif args.model == "TSFormer":
        backbone = TSFormer(
            patch_size=args.patch_size,
            in_channel=1,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            dropout=args.dropout,
            num_token=num_token,
            mask_ratio=args.mask_ratio,
            encoder_depth=args.encoder_depth,
            decoder_depth=args.decoder_depth,
            mode="forecasting",
        )
    else:
        raise ValueError("Unknown model type.")

    # ===== Load pretrained weights =====
    print(f"[INFO] Loading model weights: {args.tsformer_path}")
    sd = torch.load(args.tsformer_path, map_location=device)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    backbone.load_state_dict(sd, strict=True)
    backbone.to(device)

    # Freeze backbone to save GPU
    if args.freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False

    model = TSFormerForecaster(backbone, args.embed_dim, args.future_seq_len).to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # ===== Train =====
    best_val = float("inf")
    save_dir = os.path.join(
        "garage_forecast",
        os.path.basename(args.data_path),
        args.expid
    )
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(1, args.num_epoch + 1):
        train_loss = train_one_epoch(
            model, train_loader, scaler, device, optimizer
        )

        val_mae, val_rmse, val_mape = evaluate(
            model, val_loader, scaler, device
        )

        print(
            f"Epoch {epoch:03d} | Train MAE={train_loss:.4f} "
            f"| Val MAE={val_mae:.4f}, RMSE={val_rmse:.4f}, MAPE={val_mape:.4f}"
        )

        if val_mae < best_val:
            best_val = val_mae
            best_path = os.path.join(
                save_dir, f"best_epoch_{epoch}_{val_mae:.4f}.pth"
            )
            torch.save(model.state_dict(), best_path)
            print(f"[INFO] Saved best model to {best_path}")

    # ===== Test =====
    print(f"[INFO] Testing best model: {best_path}")
    model.load_state_dict(torch.load(best_path, map_location=device))

    test_mae, test_rmse, test_mape = evaluate(
        model, test_loader, scaler, device
    )

    print(
        f"[RESULT] Test MAE={test_mae:.4f}, RMSE={test_rmse:.4f}, MAPE={test_mape:.4f}"
    )


# ============================================
#   Argument Parser
# ============================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--data_path", type=str, default="data/M05A")
    parser.add_argument("--tsformer_path", type=str, required=True)

    parser.add_argument("--model", type=str, default="DistilFormer")
    parser.add_argument("--history_seq_len", type=int, default=2016)
    parser.add_argument("--future_seq_len", type=int, default=12)

    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--num_epoch", type=int, default=10)

    parser.add_argument("--patch_size", type=int, default=12)
    parser.add_argument("--embed_dim", type=int, default=96)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--mlp_ratio", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--mask_ratio", type=float, default=0.75)
    parser.add_argument("--encoder_depth", type=int, default=4)
    parser.add_argument("--decoder_depth", type=int, default=1)
    parser.add_argument("--num_token", type=int, default=168)
    parser.add_argument("--freeze_backbone", action="store_true")

    parser.add_argument("--expid", type=str, default="pure_tsformer_M05A")

    args = parser.parse_args()
    if args.num_token == 0:
        args.num_token = args.history_seq_len // args.patch_size

    main(args)
