import numpy as np
import pandas as pd
import pickle
import argparse
import os

def load_distance_matrix(path):
    """Load distance matrix (421×421) from your distance_M05A.txt"""
    dist = []
    with open(path, "r") as f:
        for line in f:
            row = line.strip().split()
            dist.append([float(x) for x in row])
    return np.array(dist)


def build_knn_graph(dist_mat, k=8):
    """
    Build KNN adjacency based on distance matrix.
    dist_mat: NxN matrix
    K: number of nearest neighbors
    """
    N = dist_mat.shape[0]
    adj = np.zeros((N, N))

    # For each node: find k nearest (excluding itself)
    for i in range(N):
        distances = dist_mat[i].copy()
        distances[i] = np.inf  # exclude self
        knn_indices = np.argsort(distances)[:k]  # pick k nearest

        for j in knn_indices:
            # weight = exp(-d^2 / σ^2)
            # σ: use median distance for stability
            sigma = np.median(distances[np.isfinite(distances)])
            if sigma <= 0:
                sigma = 1.0

            w = np.exp(-(distances[j] ** 2) / (sigma ** 2))
            adj[i, j] = w
            adj[j, i] = w  # make symmetric

    return adj


def save_adj_pickle(adj, output_path):
    """Save adj matrix in TransGTR format."""
    adj_mx = {
        "distance": adj,
        "adj": adj,
        "normalized_laplacian": None,
    }
    with open(output_path, "wb") as f:
        pickle.dump(adj_mx, f)
    print(f"[OK] Saved {output_path}")


def main(args):
    print("[INFO] Loading distance matrix:", args.distance_path)
    dist_mat = load_distance_matrix(args.distance_path)
    print("Distance matrix shape =", dist_mat.shape)

    print("[INFO] Building KNN graph with K =", args.k)
    adj = build_knn_graph(dist_mat, k=args.k)

    # Save CSV
    csv_path = os.path.join(args.output_dir, f"W_M05A_knn{args.k}.csv")
    np.savetxt(csv_path, adj, delimiter=",")
    print(f"[OK] Saved {csv_path}")

    # Save pickle
    pkl_path = os.path.join(args.output_dir, f"adj_M05A_knn{args.k}.pkl")
    save_adj_pickle(adj, pkl_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distance_path", type=str, default="data/M05A/distance_M05A.txt")
    parser.add_argument("--output_dir", type=str, default="data/M05A")
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    main(args)
