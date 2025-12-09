import os
import xml.etree.ElementTree as ET
import numpy as np
import pickle

BASE_DIR = "data/M05A"
SE_PATH = os.path.join(BASE_DIR, "SE_M05A.txt")
ETAG_XML_PATH = os.path.join(BASE_DIR, "ETag_0000.xml")

SIGMA = 10.0        # 跟 PEMS 一樣
THRESHOLD_KM = 80.0 # 超過這個距離就視為沒有連結

def haversine(lat1, lon1, lat2, lon2):
    """計算兩點間地表距離 (km)"""
    from math import radians, sin, cos, asin, sqrt
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2.0) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2.0) ** 2
    c = 2 * asin(sqrt(a))
    return R * c

def load_edges():
    with open(SE_PATH, "r") as f:
        edges = [line.strip() for line in f if line.strip()]
    return edges

def load_gantry_coords():
    """
    從 ETag_0000.xml 讀出所有門架的 (lat, lon)
    回傳 dict: {GantryID: (lat, lon)}
    """
    tree = ET.parse(ETAG_XML_PATH)
    root = tree.getroot()
    ns = {"t": "http://traffic.transportdata.tw/standard/traffic/schema/"}

    etags_elem = root.find("t:ETags", ns)
    gantry_coord = {}

    for et in etags_elem.findall("t:ETag", ns):
        gid = et.find("t:ETagGantryID", ns).text
        lon = float(et.find("t:PositionLon", ns).text)
        lat = float(et.find("t:PositionLat", ns).text)
        gantry_coord[gid] = (lat, lon)

    print(f"Loaded {len(gantry_coord)} gantry coords from ETag_0000.xml")
    return gantry_coord

def main():
    # 1. 讀 edge list
    edges = load_edges()
    N = len(edges)
    print(f"Total edges (graph nodes): {N}")

    # 2. 讀門架座標
    gantry_coord = load_gantry_coords()

    # 3. 每個 edge 取 (from, to) 的中點座標
    edge_coords = []
    missing = set()
    for e in edges:
        g_from, g_to = e.split("->")
        if g_from not in gantry_coord or g_to not in gantry_coord:
            missing.add(g_from if g_from not in gantry_coord else g_to)
            edge_coords.append((0.0, 0.0))  # 先給一個 dummy，之後會被 threshold 掉
        else:
            lat1, lon1 = gantry_coord[g_from]
            lat2, lon2 = gantry_coord[g_to]
            mid_lat = (lat1 + lat2) / 2.0
            mid_lon = (lon1 + lon2) / 2.0
            edge_coords.append((mid_lat, mid_lon))

    if missing:
        print("[WARNING] gantry with no coord:", sorted(missing)[:10], "...")
        print(f"Total missing gantry: {len(missing)}")

    edge_coords = np.array(edge_coords)  # (N, 2)

    # 4. 計算距離矩陣
    dist = np.zeros((N, N), dtype=float)
    for i in range(N):
        lat1, lon1 = edge_coords[i]
        for j in range(N):
            if i == j:
                continue
            lat2, lon2 = edge_coords[j]
            dist[i, j] = haversine(lat1, lon1, lat2, lon2)

    np.savetxt(os.path.join(BASE_DIR, "distance_M05A.txt"), dist, fmt="%.6f")
    print("Saved distance_M05A.txt, shape =", dist.shape)

    # 5. Gaussian kernel → weighted adjacency
    W = np.exp(- (dist ** 2) / (SIGMA ** 2))
    W[dist > THRESHOLD_KM] = 0.0
    np.fill_diagonal(W, 0.0)

    np.savetxt(os.path.join(BASE_DIR, "W_M05A.csv"), W, delimiter=",")
    print("Saved W_M05A.csv (weighted), shape =", W.shape)

    # 6. 另外存一份 adj_M05A.pkl，方便之後其他程式用
    adj_obj = {"edges": edges, "distance": dist, "W": W}
    with open(os.path.join(BASE_DIR, "adj_M05A.pkl"), "wb") as f:
        pickle.dump(adj_obj, f)
    print("Saved adj_M05A.pkl")

if __name__ == "__main__":
    main()
