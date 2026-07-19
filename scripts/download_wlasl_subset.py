import json
import subprocess
import os
from tqdm import tqdm


JSON_PATH = "start_kit/WLASL_v0.3.json"
OUTPUT_DIR = "dataset/videos"
LOG_FILE = "dataset/metadata/download_log.csv"

TARGET_CLASSES = 100


os.makedirs(OUTPUT_DIR, exist_ok=True)


with open(JSON_PATH, "r") as f:
    data = json.load(f)


classes = data[:TARGET_CLASSES]

results = []


for item in tqdm(classes):

    gloss = item["gloss"]

    for instance in item["instances"]:

        video_id = instance["video_id"]
        url = instance["url"]

        output = os.path.join(
            OUTPUT_DIR,
            f"{video_id}.mp4"
        )

        if os.path.exists(output):
            results.append([
                video_id,
                gloss,
                "already_exists"
            ])
            continue


        try:

            cmd = [
                "yt-dlp",
                "-o",
                output,
                url
            ]

            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120
            )


            if os.path.exists(output):
                status = "success"
            else:
                status = "failed"


        except Exception:
            status = "error"


        results.append([
            video_id,
            gloss,
            status
        ])


with open(LOG_FILE, "w") as f:

    f.write(
        "video_id,gloss,status\n"
    )

    for row in results:
        f.write(",".join(row)+"\n")


print("Download completed")
