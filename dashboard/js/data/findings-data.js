/* Tab 3 "Findings": every number the charts draw. Values were copied from the
   repo's result files (source next to each block); edit them here only.
   null = not measured / not trained -> shown as a dashed [FILL] placeholder.

   Test set for all accuracy numbers: custom 10-sign split, 126 clips from
   13 signers unseen in training. Mean +- SD over 5 training seeds (42-46). */
window.FINDINGS = {

  // ---- Sub 1: Model comparison -------------------------------------------
  // Source: outputs/custom10/analysis/summary.md (accuracy, macro-F1, params)
  //         outputs/custom10/latency/summary.md   (end-to-end ms per clip, CPU, mean of 30 clips)
  // Facial and Hand + Body Gesture timings were measured on 2026-11-05, the
  // others in October (same script, 30 clips, same laptop).
  // Body gesture = MediaPipe Pose landmarks. "Hand + Body" also uses hands.
  compare: [
    { name: "Hand",                         acc: 87.8, sd: 1.1, f1: 87.6, ms: 1395, params: 219691, inApp: true },
    { name: "Facial",                       acc: 10.3, sd: 1.7, f1: 1.9,  ms: 1928, params: 482347 },
    { name: "Hand + Facial",                acc: 90.5, sd: 2.4, f1: 90.1, ms: 2078, params: 483563 },
    { name: "Hand + Body Gesture",          acc: 86.8, sd: 1.6, f1: 86.4, ms: 2500, params: 222763 },
    { name: "Hand + Facial + Body Gesture", acc: 85.6, sd: 1.8, f1: 85.0, ms: 2926, params: 486635 },
  ],
  // Hand + Facial vs Hand: +2.7 points, Holm-corrected p = 0.18 (not significant).

  // ---- Sub 2: CPU vs GPU (training) --------------------------------------
  // Source: outputs/custom10/cnn_finetune/runs_cpu/lr0.0003_wd0.001/seed42/history.jsonl
  //         outputs/custom10/cnn_finetune/runs_cuda/lr0.0003_wd0.001/seed42/history.jsonl
  //         outputs/custom10/analysis/device_comparison.md (5-seed means)
  // Model: fine-tuned CNN (MobileNetV3-Small), same settings on both devices.
  // CPU: AMD 16-thread laptop CPU; GPU: NVIDIA L4 (cloud notebook).
  device: {
    model: "Fine-tuned CNN (MobileNetV3-Small), seed 42",
    // cumulative training + validation time after each epoch, minutes
    cpuCumulativeMinutes: [2.19,4.26,6.28,8.24,10.16,12.1,14.02,15.94,17.87,19.79,21.73,23.65,25.58,27.53,29.44,31.37,33.28,35.2,37.12,39.04,40.96,42.9,44.83,46.76,48.69,50.62,52.56,54.49,56.41,58.33,60.25,62.18,64.1,66.05,67.98,69.9,71.83,73.75,75.67,77.59,79.5,81.43,83.36,85.32,87.31,89.18,91.01,92.85,94.68,96.53,98.38,100.24,102.06,103.89],
    gpuCumulativeMinutes: [0.1,0.19,0.28,0.37,0.46,0.55,0.64,0.73,0.82,0.91,1.0,1.09,1.18,1.27,1.36,1.45,1.54,1.63,1.72,1.81,1.9,1.99,2.08,2.17,2.26,2.35,2.44,2.53,2.62,2.71,2.8,2.89,2.98,3.07,3.16,3.25,3.34,3.43,3.52,3.61,3.7,3.79,3.88,3.97,4.06,4.15,4.25,4.34,4.43,4.52,4.61,4.7,4.79,4.88,4.97,5.06],
    // mean seconds per epoch for this run, split into training and validation
    perEpoch: {
      cpu: { train: 107.98, val: 7.45 },
      gpu: { train: 5.09, val: 0.32 },
    },
    // 5-seed means, all three models (device_comparison.md)
    speedupPerEpoch: { "Transformer (hand)": 4.7, "Transformer (hand + face)": 7.6, "CNN (fine-tuned)": 20.5 },
    accuracy: { cpu: 41.7, gpu: 40.5 }, // CNN test top-1 %, difference not significant
    // Inference (using the models), website pipeline = hand-only Transformer + facial expression.
    // Source: outputs/custom10/latency_device/summary.md + dashboard_inference.json
    //         (scripts/benchmark_latency.py --split val, run 2026-11-06; summarize_latency_device.py)
    // Same 30 validation clips in every set-up (2 warm-up clips first), ms per clip, mean.
    // Cloud = one machine: 4-core AMD EPYC 7R13 + NVIDIA L4. Video decoding always on the CPU.
    // "GPU: models" = sign model + ResNet-18 on the GPU, MediaPipe on the CPU;
    // "GPU: models + MediaPipe" = MediaPipe's GPU delegate too (works on Linux only).
    // Speed-ups = median over the same clips vs Cloud CPU.
    inference: {
      clips: 30,
      configs: ["Laptop CPU", "Cloud CPU", "Cloud GPU: models", "Cloud GPU: models + MediaPipe"],
      short:   ["Laptop CPU", "Cloud CPU", "GPU: models", "GPU: all"], // chart axis labels
      stages: {
        decode:     [77, 78, 80, 79],
        landmarks:  [2535, 2788, 2789, 1401],
        sign:       [2.2, 2.1, 4.3, 2.7],
        expression: [249, 294, 186, 108], // face crop + ResNet-18
      },
      expressionModelOnly: [67.2, 103.7, 4.0, 4.0], // ResNet-18 forward pass alone
      endToEnd: [2864, 3162, 3058, 1591],
      speedupVsCloudCpu: [null, 1, 1.03, 2.05],
      signOnly: { cloudCpu: 1897, gpuAll: 791, speedup: 2.54 }, // hand pipeline without the expression step
      cnn: { cloudCpu: 225, gpu: 170, speedup: 1.33 },
    },
  },

  // ---- Sub 3: How the model works ----------------------------------------
  // Source: app.py, src/inference.py, src/facial_affect.py, outputs/fer2013/selection.json
  // (drawn as an inline SVG in js/findings.js; no numbers)

  // ---- Sub 4: CNN vs Transformer -----------------------------------------
  arch: {
    // Validation accuracy per epoch, one run each (seed 42), %
    // Source: outputs/models/custom10/seeds/hand/seed42/history.json
    //         outputs/custom10/cnn_finetune/runs_cuda/lr0.0003_wd0.001/seed42/history.jsonl
    transformerValAcc: [41.3,37.0,56.5,47.8,52.2,65.2,65.2,60.9,71.7,76.1,80.4,82.6,84.8,84.8,91.3,87.0,89.1,89.1,93.5,80.4,89.1,89.1,91.3,93.5,91.3,89.1,95.7,93.5,91.3,89.1,87.0,95.7,93.5,95.7,95.7,89.1,93.5,93.5,93.5,93.5,95.7,95.7,95.7,95.7,95.7,95.7,95.7,95.7,93.5,95.7,95.7,95.7,95.7,95.7,95.7,95.7,95.7,95.7,93.5,93.5,93.5,95.7,95.7,95.7,95.7],
    cnnValAcc: [10.9,13.0,8.7,10.9,13.0,8.7,13.0,15.2,19.6,21.7,21.7,28.3,30.4,26.1,26.1,34.8,37.0,37.0,32.6,30.4,39.1,41.3,41.3,32.6,45.7,39.1,43.5,43.5,37.0,39.1,41.3,43.5,39.1,45.7,41.3,45.7,41.3,50.0,47.8,50.0,47.8,45.7,43.5,41.3,47.8,43.5,45.7,45.7,43.5,50.0,45.7,43.5,47.8,47.8,43.5,47.8],
    // Time per clip by stage, ms, CPU, mean of 30 test clips
    // Source: outputs/custom10/latency/summary.md
    latency: [
      { name: "Transformer (hand)",          decode: 71, features: 1321, model: 3 },
      { name: "Transformer as in the app*",  decode: 71, features: 2032, model: 2 },
      { name: "CNN (fine-tuned)",            decode: 68, features: 189,  model: 2 },
    ],
    // Final test metrics, 5-seed mean, %. Source: outputs/custom10/analysis/summary.md
    metrics: {
      labels: ["Top-1 accuracy", "Top-5 accuracy", "Macro-F1"],
      transformer: [87.8, 99.4, 87.6],
      cnn: [40.5, 87.9, 39.1],
    },
    size: {
      transformer: { params: 219691, mb: 0.9 },
      cnn: { params: 1179531, mb: 4.6 },
    },
  },
};
