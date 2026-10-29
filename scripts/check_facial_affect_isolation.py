"""F5 check for the experimental facial-affect stage: switching it on must
not change any sign prediction. Runs every custom10 test clip through
SignPredictor twice - affect off and affect on - and compares the ranked
sign outputs exactly (labels and scores), and against the saved
pipeline_eval_test.csv of the deployed run.

It also records the affect label the FER-2013 model gives each signer clip.
That is descriptive only: the clips carry no affect labels, so nothing here
is an accuracy.

Writes outputs/fer2013/affect_isolation_check.json and
outputs/fer2013/affect_on_signer_test_clips.csv.

Usage:
    python scripts/check_facial_affect_isolation.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config, custom10, fer_labels
from src.inference import SignPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    samples = custom10.load_included()
    rows = samples[samples["split"] == "test"].reset_index(drop=True)
    if args.limit:
        rows = rows.head(args.limit)
    run_dir = config.CUSTOM10_MODELS_OUTPUT_DIR / config.CUSTOM10_DEFAULT_RUN_NAME
    saved = pd.read_csv(run_dir / "pipeline_eval_test.csv", keep_default_na=False).set_index("video_id")

    off = SignPredictor(checkpoint_path=run_dir / "checkpoint.pt", profile="custom10", facial_affect=False)
    on = SignPredictor(checkpoint_path=run_dir / "checkpoint.pt", profile="custom10", facial_affect=True)
    if on.affect_predictor is None:
        raise SystemExit(on.affect_error)

    records = []
    t0 = time.time()
    for i, row in enumerate(rows.to_dict("records")):
        path = custom10.video_path_for(row["video_id"])
        r_off = off.predict_video(path, top_k=len(off.id_to_label))
        r_on = on.predict_video(path, top_k=len(on.id_to_label))
        ranked_off = [(p.gloss, p.confidence) for p in r_off.predictions]
        ranked_on = [(p.gloss, p.confidence) for p in r_on.predictions]
        affect = r_on.facial_analysis["affect"]
        ref = saved.loc[row["video_id"]]
        records.append({
            "video_id": row["video_id"], "true": row["gloss"], "sign_top1": ranked_on[0][0],
            "sign_identical_off_vs_on": ranked_off == ranked_on,
            "matches_saved_eval": ranked_on[0][0] == ref["predicted"] and round(ranked_on[0][1], 4) == float(ref["confidence"]),
            "question_entry_unchanged": r_on.facial_analysis["question"] == r_off.facial_analysis["question"],
            "affect_status": affect["status"], "affect": affect["prediction"] or "",
            **{f"p_{n}": None if not affect.get("scores") else round(affect["scores"][n], 4) for n in fer_labels.AFFECT_LABELS},
            "frames_sampled": affect.get("frames_sampled"), "frames_with_face": affect.get("frames_with_face"),
            "affect_seconds": round(affect.get("seconds", float("nan")), 4), "sign_pipeline_seconds": round(r_on.total_seconds, 3),
        })
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(records)
    out = config.FER2013_OUTPUT_DIR
    df.to_csv(out / "affect_on_signer_test_clips.csv", index=False)
    with_label = df[df["affect"] != ""]
    summary = {
        "clips": len(df),
        "sign_outputs_identical_off_vs_on": bool(df["sign_identical_off_vs_on"].all()),
        "clips_matching_saved_pipeline_eval": int(df["matches_saved_eval"].sum()),
        "question_entry_unchanged": bool(df["question_entry_unchanged"].all()),
        "sign_top1_accuracy": round(float((df["sign_top1"] == df["true"]).mean()), 4),
        "affect_model": on.affect_predictor.model_name,
        "affect_clips_with_label": len(with_label),
        "affect_label_share_on_signer_clips": with_label["affect"].value_counts(normalize=True).round(4).to_dict(),
        "affect_label_share_by_sign": {g: grp["affect"].value_counts(normalize=True).round(3).to_dict() for g, grp in with_label.groupby("true")},
        "mean_face_frames_share": round(float((df["frames_with_face"] / df["frames_sampled"]).mean()), 4),
        "affect_seconds_median": round(float(df["affect_seconds"].median()), 4),
        "sign_pipeline_seconds_median": round(float(df["sign_pipeline_seconds"].median()), 3),
        "note": "Affect shares are descriptive: the clips have no affect labels, and the signers were prompted to sign single words.",
    }
    (out / "affect_isolation_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
