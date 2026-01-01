import os
import re
import time
import glob
import json
import csv
import subprocess
from pathlib import Path
import argparse
import itertools
import pandas as pd
from sklearn.neighbors import KDTree
import pickle
import shutil
import signal
import numpy as np

# ------------------------------- CONFIG PATHS -------------------------------
DATA_FOLDER = "final_tsvs"
OUTPUT_FOLDER = "output"
KD_TREE_FILE = os.path.join(OUTPUT_FOLDER, "kdtree.pkl")
TS_JSON_FOLDER = "extract_json"
CAPTURE_FOLDER = "captures"
TIMESTAMP_FILE = "timestamps/timestamps.tsv"
LABEL_FILE = "labeled_videos.txt"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(TS_JSON_FOLDER, exist_ok=True)
os.makedirs(CAPTURE_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(TIMESTAMP_FILE), exist_ok=True)

# ------------------------------- UTILITIES -------------------------------
def sanitize_filename(text):
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)

def find_browser():
    """Auto detect Chrome or Chromium"""
    for b in ["google-chrome", "chromium", "chromium-browser"]:
        path = shutil.which(b)
        if path:
            return path
    raise FileNotFoundError("No Chrome/Chromium browser found. Install one!")

# ------------------- LABEL SUPPORT -------------------
labels = {}
if os.path.exists(LABEL_FILE):
    with open(LABEL_FILE, "r") as f:
        for line in f:
            if line.strip():
                label, url = line.strip().split(",", 1)
                labels[label] = url
else:
    print("labeled_videos.txt not found. Labels optional.")

# ------------------- KD-TREE FUNCTIONS -------------------
def get_all_tsvs(folder=DATA_FOLDER):
    tsv_files = glob.glob(f"{folder}/*_representations.tsv")
    if not tsv_files:
        return []
    print(f"[✓] Found {len(tsv_files)} TSV files for KD-Tree:")
    for f in tsv_files:
        print(f"    {f}")
    return tsv_files

def build_kdtree_from_all(tsv_folder=DATA_FOLDER, leaf_size=40):
    tsv_files = get_all_tsvs(tsv_folder)
    if not tsv_files:
        print("No TSV files found. KD-Tree will not be built.")
        return None, None, None

    dfs = []
    for tsv in tsv_files:
        df = pd.read_csv(tsv, sep='\t')
        if 'segment_sizes' in df.columns:
            df_numeric = df[['video', 'segment_sizes']].copy()
            df_numeric['segment_sizes'] = df_numeric['segment_sizes'].apply(
                lambda x: [float(i) for i in x.strip("{}").split(",")] if pd.notnull(x) else []
            )
            dfs.append(df_numeric)
    if not dfs:
        print("No numeric features found in TSVs.")
        return None, None, None

    full_df = pd.concat(dfs, ignore_index=True)
    labels_arr = full_df['video'].values
    features = list(full_df['segment_sizes'].values)
    max_len = max(len(f) for f in features)
    features_array = np.array([f + [0]*(max_len - len(f)) for f in features], dtype=float)
    kdtree = KDTree(features_array, leaf_size=leaf_size, metric='euclidean')
    print(f"[✓] KD-Tree built with {len(features_array)} samples and {features_array.shape[1]} features.")
    return kdtree, labels_arr, features_array

def save_kdtree(kdtree, labels_arr, features, output_file=KD_TREE_FILE):
    with open(output_file, 'wb') as f:
        pickle.dump({'kdtree': kdtree, 'labels': labels_arr, 'features': features}, f)
    print(f"[✓] KD-Tree saved to {output_file}")

def query_kdtree(query_vector, kdtree, labels_arr, k=5):
    n_samples = len(labels_arr)
    if n_samples == 0:
        return [], []
    k = min(k, n_samples)
    query_vector = query_vector.reshape(1, -1)
    distances, indices = kdtree.query(query_vector, k=k)
    neighbor_labels = labels_arr[indices[0]]
    return neighbor_labels, distances[0]

# ------------------- PCAP TO JSON -------------------
def pcap_to_json(label, pcap_file, start_ts, end_ts, out_dir=TS_JSON_FOLDER, playback_url=None):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        "tshark",
        "-r", pcap_file,
        "-Y", "tcp.port == 443",
        "-T", "fields",
        "-e", "frame.len"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    sizes = [int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]
    if not sizes:
        print(f"No packets found in {pcap_file}")
        return

    duration = end_ts - start_ts
    json_data = {
        "videos": [
            {
                "id": label,
                "title": label,
                "duration": int(duration),
                "playback_url": playback_url,
                "variants": [
                    {
                        "mime_type": "video/mp4",
                        "codecs": "",
                        "width": 0,
                        "height": 0,
                        "bandwidth": 0,
                        "fingerprint": {
                            "segment_sizes": sizes,
                            "segment_durations": [1] * len(sizes),
                            "timescale": 1
                        }
                    }
                ]
            }
        ]
    }

    out_file = os.path.join(out_dir, f"extract_{label}.json")
    with open(out_file, "w", encoding="utf-8") as jf:
        json.dump(json_data, jf, indent=4)
    print(f"[✓] JSON saved: {out_file}")

# ------------------- JSON TO TSV -------------------
def json_dir_to_tsv(json_dir, label):
    videos = []
    representations = []

    for f in Path(json_dir).glob(f"extract_{label}.json"):
        with f.open("r", encoding="utf-8") as jf:
            data = json.load(jf)

        for video in data["videos"]:
            videos.append((video["id"], video["title"], video["duration"], video.get("playback_url", "")))
            for variant in video.get("variants", []):
                fingerprint = variant.get("fingerprint", {})
                segment_sizes = fingerprint.get("segment_sizes", [])
                segment_durations = fingerprint.get("segment_durations", [])
                representations.append((
                    video["id"],
                    variant.get("mime_type", ""),
                    variant.get("codecs", ""),
                    variant.get("width", 0),
                    variant.get("height", 0),
                    variant.get("bandwidth", 0),
                    "{" + ",".join(map(str, segment_sizes)) + "}",
                    "{" + ",".join(f"{{{s},{len(list(g))}}}" for s, g in itertools.groupby(segment_durations)) + "}",
                    fingerprint.get("timescale", 1),
                ))

    tsv_dir = Path(DATA_FOLDER)
    tsv_dir.mkdir(exist_ok=True)
    videos_file = tsv_dir / f"{label}_videos.tsv"
    representations_file = tsv_dir / f"{label}_representations.tsv"

    with videos_file.open("w", encoding="utf-8", newline="") as vf:
        writer = csv.writer(vf, delimiter="\t")
        writer.writerow(["video","title","duration","url"])
        writer.writerows(videos)

    with representations_file.open("w", encoding="utf-8", newline="") as rf:
        writer = csv.writer(rf, delimiter="\t")
        writer.writerow([
            "video","mime_type","codecs","width","height","bandwidth",
            "segment_sizes","segment_durations","timescale"
        ])
        writer.writerows(representations)

    print(f"[✓] Final TSVs saved: {videos_file.name}, {representations_file.name}")

# ------------------- PACKET CAPTURE -------------------
def start_packet_capture(label, interface="eth0"):
    safe_label = sanitize_filename(label)
    os.makedirs(CAPTURE_FOLDER, exist_ok=True)
    pcap_file = os.path.join(CAPTURE_FOLDER, "Test.pcap")
    print(f"[+] Starting tshark on {interface} → {pcap_file}")
    proc = subprocess.Popen([
        "sudo", "tshark",
        "-i", interface,
        "-f", "port 443",
        "-w", pcap_file
    ])
    return proc, pcap_file

def stop_packet_capture(proc):
    proc.terminate()
    proc.wait()
    print("[+] Packet capture stopped")

# ------------------- VIDEO PLAYBACK -------------------
def play_video(label, url, duration, start, interface):
    tshark_proc, pcap_file = start_packet_capture(label, interface)
    chrome_path = os.getenv("CHROME_BINARY") or find_browser()
    profile = os.path.expanduser("~/.stable-chrome-profile")
    os.makedirs(profile, exist_ok=True)

    if start > 0:
        url += f"&t={start}s" if "?" in url else f"?t={start}s"

    cmd = [
        chrome_path,
        "--new-window",
        "--autoplay-policy=no-user-gesture-required",
        "--mute-audio",
        "--no-sandbox",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        f"--user-data-dir={profile}",
        url
    ]

    print(f"[+] Playing video for {duration}s → {url}")
    chrome_proc = subprocess.Popen(cmd)

    start_ts = time.time()
    time.sleep(duration)
    end_ts = time.time()

    chrome_proc.terminate()
    stop_packet_capture(tshark_proc)
    print(f"[✓] DONE | label={label}")
    return label, start_ts, end_ts, pcap_file

# ------------------- ARG PARSER -------------------
def parse_arg_triple(triple):
    parts = triple.split(",")

    label = parts[0]
    url = labels.get(label, label)

    if len(parts) == 1:
        duration = 180   # default full run
        start = 0
    elif len(parts) == 2:
        duration = int(parts[1])
        start = 0
    elif len(parts) == 3:
        duration = int(parts[1])
        start = int(parts[2])
    else:
        raise argparse.ArgumentTypeError(
            "Format: <label> OR <label>,duration OR <label>,duration,start"
        )

    return label, url, duration, start


# ------------------- MAIN -------------------
def main():
    kdtree, kd_labels, features = build_kdtree_from_all()
    parser = argparse.ArgumentParser()
    parser.add_argument("arg_triple", nargs="+", type=parse_arg_triple)
    parser.add_argument("--interface", default="eth0", help="Network interface to capture")
    args = parser.parse_args()

    interface = args.interface  # No --wifi; always explicit interface

    file_exists = os.path.exists(TIMESTAMP_FILE)
    with open(TIMESTAMP_FILE, "a") as tsf:
        if not file_exists:
            tsf.write("label\tstart_ts\tend_ts\tpcap_file\n")

        for label, url, duration, start in args.arg_triple:
            lbl, s, e, pcap = play_video(label, url, duration, start, interface)
            print(lbl ,"Test Label")
            lbl = "Test"
            tsf.write(f"{lbl}\t{s}\t{e}\t{pcap}\n")
            pcap_to_json(lbl, pcap, s, e, playback_url=url)
            json_dir_to_tsv(TS_JSON_FOLDER, lbl)

    
    if kdtree is not None:
        #(kdtree, kd_labels, features)
        query_vector = np.array(features[0])
       
        print(features[0], "Query")
        neighbors, distances = query_kdtree(query_vector, kdtree, kd_labels, k=5)
        print("Query example:")
        print("Nearest neighbor labels:", neighbors)
        print("Distances:", distances)
    else:
        print("KD-Tree skipped because no TSV files were found.")

if __name__ == "__main__":
    main()
