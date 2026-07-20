#!/bin/bash
set -e
cd "d:\School\SLR Interpret\sign-language-recognition-facial"
PY=.venv/Scripts/python.exe
REG="--class-weighted --dropout 0.4 --weight-decay 1e-3 --label-smoothing 0.1"

echo "=== Exp A: hand-only Transformer ==="
$PY scripts/train_wlasl300_single_modality.py --mode hand --run-name exp_a_hand_only_transformer $REG --augment

echo "=== Exp B: hand+pose Transformer ==="
$PY scripts/train_wlasl300_single_modality.py --mode hand_pose --run-name exp_b_hand_pose_transformer $REG --augment

echo "=== Exp C: face-only Transformer ==="
$PY scripts/train_wlasl300_single_modality.py --mode face --run-name exp_c_face_only_transformer $REG --augment

echo "=== Exp D: face+hand concat-fusion Transformer (no pose) ==="
$PY scripts/train_wlasl300_hybrid.py --architecture concat_transformer --run-name exp_d_face_hand_concat_transformer --drop-pose $REG --augment

echo "=== Exp E: face+hand+pose concat-fusion Transformer ==="
$PY scripts/train_wlasl300_hybrid.py --architecture concat_transformer --run-name exp_e_face_hand_pose_concat_transformer $REG --augment

echo "=== ALL DONE ==="
