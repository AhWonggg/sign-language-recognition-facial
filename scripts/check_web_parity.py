"""Website consistency check: does the running website return exactly what
the offline pipeline returns for the same clip?

The website (app.py) and the offline evaluation share the same code
(SignPredictor, the FER-2013 AffectPredictor, src/interpretation.py), so
this check is about the web route itself: upload saving, the temporary
directory, validation, the loaded configuration, the 0.55 threshold and the
JSON response. For every custom10 test clip it

1. POSTs the file to <url>/api/predict (the same _run_prediction the page's
   /predict uses);
2. runs the offline SignPredictor with the facial-expression model on the
   same file in this process (same checkpoints, top_k and max_frames);
3. compares top-1, the ranked labels and scores, frames, hand/face rates,
   the accepted flag, the facial-expression label and scores and the
   combined interpretation; and checks top-1 + score against the saved
   pipeline_eval_test.csv and the expression against the saved
   outputs/fer2013/affect_on_signer_test_clips.csv.

It also checks /api/health's configuration against the files on disk
(checkpoint SHA-256s, mode, label order, sequence length, threshold) and
re-posts the first --repeat clips to confirm repeated requests are
identical.

Start the website first (python app.py), then:
    python scripts/check_web_parity.py [--url http://127.0.0.1:5000] [--limit N]

Writes outputs/custom10/web_parity/{parity.csv,summary.json}. Exit code 1
if anything differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import requests

from src import config, custom10, fer_labels, interpretation
from src.inference import SignPredictor

OUT_DIR = config.CUSTOM10_REPORTS_DIR / "web_parity"
SCORE_TOLERANCE = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=5, help="Clips posted a second time to check repeatability")
    parser.add_argument("--expected-threshold", type=float, default=0.55, help="Confirmed project rejection threshold")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def post(url: str, path: Path) -> tuple[dict, float]:
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        res = requests.post(f"{url}/api/predict", files={"video": (path.name, f, "video/mp4")}, timeout=300)
    seconds = time.perf_counter() - t0
    body = res.json()
    if res.status_code != 200 or not body.get("ok"):
        raise RuntimeError(f"{path.name}: HTTP {res.status_code} {body.get('error')}")
    return body, seconds


def check_configuration(health: dict, expected_threshold: float) -> dict:
    conf = health["configuration"]
    run_dir = config.CUSTOM10_MODELS_OUTPUT_DIR / config.CUSTOM10_DEFAULT_RUN_NAME
    model_config = json.loads((run_dir / "model_config.json").read_text(encoding="utf-8"))
    labels = [model_config["id_to_label"][str(i)] for i in range(len(model_config["id_to_label"]))]
    selection = json.loads(config.FACIAL_AFFECT_SELECTION_PATH.read_text(encoding="utf-8"))
    affect_ckpt = config.PROJECT_ROOT / selection["selected_checkpoint"]
    checks = {
        "sign_checkpoint_is_default_run": Path(conf["sign_model"]["checkpoint"]).parent.name == config.CUSTOM10_DEFAULT_RUN_NAME,
        "sign_checkpoint_sha256": conf["sign_model"]["sha256"] == sha256(run_dir / "checkpoint.pt"),
        "sign_mode_hand": conf["sign_model"]["mode"] == model_config["mode"] == "hand",
        "sign_target_length": conf["sign_model"]["target_length"] == int(model_config["target_length"]),
        "sign_label_order": conf["sign_model"]["labels"] == labels,
        "facial_expression_model_enabled": conf["facial_expression_model"]["enabled"] is True,
        "facial_expression_checkpoint_sha256": conf["facial_expression_model"]["sha256"] == sha256(affect_ckpt)
        == selection["selected_checkpoint_sha256"],
        "threshold": conf["min_confidence"] == expected_threshold,
    }
    return {"website": conf, "checks": checks, "all_ok": all(checks.values())}


def main() -> None:
    args = parse_args()
    health = requests.get(f"{args.url}/api/health", timeout=30).json()
    if not health.get("model_loaded"):
        raise SystemExit(f"Website model not loaded: {health.get('error')}")
    configuration = check_configuration(health, args.expected_threshold)
    conf = configuration["website"]
    top_k, max_frames, threshold = conf["top_k"], conf["max_frames"], conf["min_confidence"]

    offline = SignPredictor(facial_affect=True)
    if offline.affect_predictor is None:
        raise SystemExit(offline.affect_error)

    samples = custom10.load_included()
    rows = samples[samples["split"] == "test"].reset_index(drop=True)
    if args.limit:
        rows = rows.head(args.limit)
    run_dir = config.CUSTOM10_MODELS_OUTPUT_DIR / config.CUSTOM10_DEFAULT_RUN_NAME
    saved_sign = pd.read_csv(run_dir / "pipeline_eval_test.csv", keep_default_na=False).set_index("video_id")
    saved_affect = pd.read_csv(config.FER2013_OUTPUT_DIR / "affect_on_signer_test_clips.csv", keep_default_na=False).set_index("video_id")

    records, first_bodies = [], {}
    t_start = time.time()
    for i, row in enumerate(rows.to_dict("records")):
        vid = row["video_id"]
        path = custom10.video_path_for(vid)
        web, web_seconds = post(args.url, path)
        first_bodies[vid] = web
        ref = offline.predict_video(path, top_k=top_k, max_frames=max_frames)

        web_ranked = [(p["label"], p["confidence"]) for p in web["predictions"]]
        off_ranked = [(p.display, p.confidence) for p in ref.predictions]
        off_accepted = ref.top1.confidence >= threshold
        off_affect = ref.facial_analysis["affect"]
        web_affect = web["facial_analysis"]["affect"]
        off_interp = interpretation.combine(ref.top1.display, off_accepted, off_affect)
        score_diff = max(abs(a[1] - b[1]) for a, b in zip(web_ranked, off_ranked))
        affect_diff = (
            max(abs(web_affect["scores"][n] - off_affect["scores"][n]) for n in fer_labels.AFFECT_LABELS)
            if web_affect.get("scores") and off_affect.get("scores") else (0.0 if web_affect.get("scores") == off_affect.get("scores") else float("inf"))
        )
        s_ref, a_ref = saved_sign.loc[vid], saved_affect.loc[vid]
        records.append({
            "video_id": vid, "true": row["gloss"],
            "web_top1": web["top1_label"], "offline_top1": ref.top1.gloss,
            "top1_match": web["top1_label"] == ref.top1.gloss,
            "ranked_labels_match": [l for l, _ in web_ranked] == [l for l, _ in off_ranked],
            "max_score_diff": score_diff,
            "frames_match": web["num_frames"] == ref.num_frames,
            "detection_rates_match": web["hand_detection_rate"] == ref.hand_detection_rate and web["face_detection_rate"] == ref.face_detection_rate,
            "web_accepted": web["accepted"], "accepted_match": web["accepted"] == off_accepted,
            "web_expression": web_affect.get("prediction") or "", "offline_expression": off_affect.get("prediction") or "",
            "expression_match": web_affect.get("prediction") == off_affect.get("prediction"),
            "max_expression_score_diff": affect_diff,
            "web_interpretation": web["interpretation"]["text"] or "(no sign result)",
            "interpretation_match": web["interpretation"] == off_interp,
            "matches_saved_sign_eval": web["top1_label"] == s_ref["predicted"] and round(web["top1_confidence"], 4) == float(s_ref["confidence"]),
            "matches_saved_expression_eval": (web_affect.get("prediction") or "") == a_ref["affect"],
            "web_request_seconds": round(web_seconds, 3),
            "web_pipeline_seconds": round(web["timings"]["pipeline_seconds"], 3),
            "web_expression_seconds": round(web["timings"].get("facial_affect_seconds", float("nan")), 3),
        })
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(rows)} ({time.time() - t_start:.0f} s)", flush=True)

    repeats = []
    for vid in list(first_bodies)[: args.repeat]:
        again, _ = post(args.url, custom10.video_path_for(vid))
        first = first_bodies[vid]
        repeats.append(vid if (again["predictions"] == first["predictions"] and again["facial_analysis"]["affect"]["scores"]
                               == first["facial_analysis"]["affect"]["scores"] and again["interpretation"] == first["interpretation"]) else None)

    df = pd.DataFrame(records)
    exact_cols = ["top1_match", "ranked_labels_match", "frames_match", "detection_rates_match", "accepted_match",
                  "expression_match", "interpretation_match", "matches_saved_sign_eval", "matches_saved_expression_eval"]
    counts = {c: int(df[c].sum()) for c in exact_cols}
    scores_ok = bool((df["max_score_diff"] <= SCORE_TOLERANCE).all() and (df["max_expression_score_diff"] <= SCORE_TOLERANCE).all())
    passed = configuration["all_ok"] and all(v == len(df) for v in counts.values()) and scores_ok and all(repeats)
    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "url": args.url,
        "clips": len(df),
        "passed": passed,
        "configuration": configuration,
        "exact_match_counts": counts,
        "max_sign_score_diff": float(df["max_score_diff"].max()),
        "max_expression_score_diff": float(df["max_expression_score_diff"].max()),
        "score_tolerance": SCORE_TOLERANCE,
        "repeat_requests_identical": f"{sum(1 for r in repeats if r)}/{len(repeats)}",
        "website_results": {
            "sign_top1_accuracy_raw": round(float((df["web_top1"] == df["true"]).mean()), 4),
            "accepted": int(df["web_accepted"].sum()),
            "rejected": int((~df["web_accepted"]).sum()),
            "accuracy_on_accepted": round(float((df.loc[df["web_accepted"], "web_top1"] == df.loc[df["web_accepted"], "true"]).mean()), 4),
            "expression_label_share": df.loc[df["web_expression"] != "", "web_expression"].value_counts(normalize=True).round(4).to_dict(),
        },
        "website_timing_seconds": {
            col: {"mean": round(float(df[col].mean()), 3), "median": round(float(df[col].median()), 3), "p95": round(float(df[col].quantile(0.95)), 3)}
            for col in ("web_request_seconds", "web_pipeline_seconds", "web_expression_seconds")
        },
        "environment": {"cpu": platform.processor(), "python": platform.python_version(), "machine_shared_with_offline_reference": True},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "parity.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("clips", "passed", "exact_match_counts", "max_sign_score_diff",
                                              "max_expression_score_diff", "repeat_requests_identical")}, indent=2))
    print("configuration checks:", configuration["checks"])
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
