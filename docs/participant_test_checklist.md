# Prototype Test with an Additional Person — Checklist

Purpose: check that the record/upload → process → predict prototype works for
someone other than the developer (supervisor action, 9 October 2026). If the
test fails, record and analyse the failure; do not hide it.

**Status: not yet performed.** The results section below is an empty
template. Fill it in only from an actual session.

## A. Before the session (consent and ethics)

- [ ] Ask the supervisor whether this informal usability test needs ethics
      approval. Record the answer, with the date, here: ____________________
- [ ] The participant has read a short information sheet: what is recorded,
      that the video is processed locally and deleted after each prediction,
      that they can stop at any time, and that no video is kept.
- [ ] Written or recorded consent obtained (date: ______). No name goes in the
      results; use an ID such as P01.
- [ ] Ask whether the participant knows ASL (fluent / some / none). Write it
      down: a non-signer copying a reference video is a different test from a
      fluent signer.
- [ ] Turn off screen recording and screenshots that would show the
      participant's face, unless they have agreed to them separately.

## B. Setup

- [ ] `python app.py` starts and shows the model name; `GET /api/health` returns `model_loaded: true`.
- [ ] Note the machine (CPU, RAM), the browser and version, and the camera.
- [ ] Note the conditions: lighting (bright/normal/dim), background
      (plain/busy), distance (face and both hands in frame?), and camera
      angle (front/side).
- [ ] Prepare a reference for each of the ten signs that the participant can
      copy, e.g. a short clip from the training sources. Showing a clip on
      screen locally is fine; do not redistribute ASL Citizen clips.

## C. Procedure (about 20 minutes)

1. Explain the two input routes, *Record with your webcam* and *Upload a video file*. Give no further help.
2. For each of the ten signs (randomised order, written down), the participant records one attempt in the browser and presses *Predict recording*.
3. Repeat once under one changed condition (for example dim light, or side view).
4. Try one upload of a phone-recorded clip, if the participant agrees.
5. Error-handling probes, run by the tester: upload a `.txt` file; upload a clip longer than 15 s; press *Predict* with nothing selected.
6. Short usability questions (1–5 scale): Was it clear what to do? Was the waiting time acceptable? Was the result understandable? Was it clear that facial analysis is not available?

## D. What to record per attempt

| Attempt | Sign asked | Condition | Input route | Top-1 | Correct? | In top-5? | Confidence | Hand frames % | Pipeline s | Warning shown | Notes / failure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | | |

The page shows hand frames %, timing and warnings for every prediction. Copy
them from there or from the `/api/predict` JSON.

## E. Results (fill in only after a real session)

- Participants: ___ (IDs: ___); ASL background: ___
- Date(s) and conditions: ___
- Top-1 correct: ___ / ___; top-5: ___ / ___
- Median pipeline time: ___ s
- Error-handling probes behaved as expected: yes / no (details)
- Usability ratings: ___
- Observed failures, with a probable cause for each (e.g. hands out of frame → low hand-detection warning; side view → viewpoint not in training data; webcam codec not decodable):
- Limitations: one or two participants cannot support accuracy claims. This is a functional/usability check, not an evaluation of model accuracy, which is the 126-clip unseen-signer test set.
