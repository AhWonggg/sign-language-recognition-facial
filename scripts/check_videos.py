import os
import cv2
import pandas as pd
from tqdm import tqdm


video_dir = "dataset/videos"

results = []

files = [
    f for f in os.listdir(video_dir)
    if f.endswith(".mp4")
]


for file in tqdm(files):

    path = os.path.join(video_dir, file)

    cap = cv2.VideoCapture(path)

    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    valid = frames > 0 and fps > 0

    results.append({
        "video": file,
        "frames": frames,
        "fps": fps,
        "valid": valid
    })

    cap.release()


df = pd.DataFrame(results)

df.to_csv(
    "dataset/metadata/video_quality.csv",
    index=False
)

print(df["valid"].value_counts())
print("Saved video_quality.csv")