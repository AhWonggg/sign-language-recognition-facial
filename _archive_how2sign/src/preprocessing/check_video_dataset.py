import pandas as pd
from pathlib import Path

clips = pd.read_csv(
    "data/metadata/selected_video_clips.csv"
)

video_folder = Path(
    "data/raw/videos"
)

for _, row in clips.iterrows():

    video_id = row["VIDEO_ID"]

    video_path = video_folder / f"{video_id}.mp4"

    print(video_path)