import pickle
import numpy as np
import os
import subprocess
import argparse
import csv
import time

# ------------------- GROUND TRUTH -------------------
ground_truth = {
    "v1.pcap": "v1",
    "v2.pcap": "v2",
    "v10.pcap": "v10"
}

# ------------------- ARG PARSER -------------------
parser = argparse.ArgumentParser()
parser.add_argument("--pcap", help="Path to PCAP file for KD-Tree query", required=True)
args = parser.parse_args()
pcap_file = args.pcap

if not os.path.exists(pcap_file):
    print("PCAP file does not exist. KD-Tree query skipped.")
    exit(1)

# ------------------- LOAD KD-TREE -------------------
KD_TREE_FILE = "output/kdtree.pkl"
if not os.path.exists(KD_TREE_FILE):
    print("KD-Tree file not found. Skipping query.")
    exit(1)

with open(KD_TREE_FILE, "rb") as f:
    data = pickle.load(f)

kdtree = data['kdtree']
labels_arr = data['labels']
features = data['features']
print(f"[✓] KD-Tree loaded with {len(features)} samples.")
print(f"[+] Using PCAP for KD-Tree query: {pcap_file}")

# ------------------- EXTRACT VIDEO PACKETS -------------------
cmd = [
    "tshark",
    "-r", pcap_file,
    "-Y", "(tcp.port==443) || (udp.port==443)",
    "-T", "fields",
    "-e", "frame.len"
]
result = subprocess.run(cmd, capture_output=True, text=True)
sizes = [int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]

if not sizes:
    print("No video packets found in PCAP. KD-Tree query skipped.")
    exit(1)

# ------------------- NORMALIZE AND DERIVE -------------------
sizes = np.array(sizes, dtype=float)
x_prime = (sizes - sizes.min()) / (sizes.max() - sizes.min() + 1e-9)
delta_x = np.diff(x_prime)

# ------------------- PREPARE QUERY VECTOR -------------------
window_size = features.shape[1]
query_vector = np.zeros(window_size)
for i in range(min(len(delta_x), window_size)):
    query_vector[i] = delta_x[i]

print("[✓] Runtime fingerprint (query vector) ready for KD-Tree")

# ------------------- QUERY KD-TREE WITH TIMING -------------------
start_time = time.time()

# 🔧 ONLY FIX: k must not exceed training samples
k = min(5, len(features))

distances, indices = kdtree.query(query_vector.reshape(1, -1), k=k)
neighbor_labels = labels_arr[indices[0]]

end_time = time.time()

identification_time = end_time - start_time
print("[✓] KD-Tree Query Result:")
print("Nearest neighbor labels:", neighbor_labels)
print("Distances:", distances[0])
print(f"Identification time: {identification_time:.6f} seconds")

# ------------------- WRITE RESULTS TO TSV -------------------
tsv_file = "runtime_results.tsv"
write_header = not os.path.exists(tsv_file)

with open(tsv_file, "a", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    if write_header:
        header = ["pcap_file"]
        header += [f"neighbor_{i+1}" for i in range(k)]
        header += [f"distance_{i+1}" for i in range(k)]
        header.append("identification_time_sec")
        writer.writerow(header)

    row = [os.path.basename(pcap_file)]
    row += neighbor_labels.tolist()
    row += [f"{d:.5f}" for d in distances[0]]
    row.append(f"{identification_time:.6f}")
    writer.writerow(row)

print(f"[✓] Results saved to {tsv_file}")

# ------------------- CALCULATE TOP-1 AND TOP-5 ACCURACY -------------------
top1_correct = 0
top5_correct = 0
total = 0

if os.path.exists(tsv_file):
    with open(tsv_file) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row_data in reader:
            total += 1

            neighbors = []
            i = 1
            while f"neighbor_{i}" in row_data:
                neighbors.append(row_data[f"neighbor_{i}"])
                i += 1

            true_label = ground_truth.get(row_data["pcap_file"], None)
            if true_label is None:
                continue

            if neighbors and neighbors[0] == true_label:
                top1_correct += 1

            if true_label in neighbors:
                top5_correct += 1

    if total > 0:
        top1_acc = top1_correct / total * 100
        top5_acc = top5_correct / total * 100
        print(f"Top-1 Accuracy: {top1_acc:.2f}%")
        print(f"Top-5 Accuracy: {top5_acc:.2f}%")
    else:
        print("No entries in TSV to calculate accuracy.")
