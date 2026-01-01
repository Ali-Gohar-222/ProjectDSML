# label_videos.py

# Read the URLs from videos.txt
with open("videos.txt", "r") as f:
    urls = [line.strip() for line in f if line.strip()]

# Assign labels
labeled_urls = {f"v{i+1}": url for i, url in enumerate(urls)}

# Print or save the mapping
for label, url in labeled_urls.items():
    print(f"{label}: {url}")

# Optionally, save to a new file
with open("labeled_videos.txt", "w") as f:
    for label, url in labeled_urls.items():
        f.write(f"{label},{url}\n")
