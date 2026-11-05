/* Tab 1 "Learn With Me": the ten signs in grid order (row 1, then row 2)
   and the training video for each (path relative to dashboard/index.html).

   Videos: one ASL Citizen clip per word, picked at random (seed 2026) from
   the included clips of the custom 10-sign dataset (dataset/videos/), copied
   and renamed. Original file names are kept here so you can trace them.
   Set `video` to null to show a dashed placeholder instead. */
window.LEARN_WORDS = [
  // Row 1
  { word: "Stop",   video: "assets/videos/stop.mp4" },   // asl_citizen_P15_31921160795841863-STOP.mp4 (test split)
  { word: "Okay",   video: "assets/videos/okay.mp4" },   // asl_citizen_P26_3656495330857543-OK.mp4 (val)
  { word: "Wow",    video: "assets/videos/wow.mp4" },    // asl_citizen_P33_8656177699102232-WOW.mp4 (train)
  { word: "Sorry",  video: "assets/videos/sorry.mp4" },  // asl_citizen_P35_8284103400294454-SORRY.mp4 (test)
  { word: "Come",   video: "assets/videos/come.mp4" },   // asl_citizen_P40_8761272343943907-COME.mp4 (train)
  // Row 2
  { word: "No",     video: "assets/videos/no.mp4" },     // asl_citizen_P52_2688720555507844-seedNO.mp4 (train)
  { word: "Really", video: "assets/videos/really.mp4" }, // asl_citizen_P9_4730809052488725-REALLY.mp4 (test)
  { word: "Fine",   video: "assets/videos/fine.mp4" },   // asl_citizen_P18_12191689555814977-FINE.mp4 (test)
  { word: "Go",     video: "assets/videos/go.mp4" },     // asl_citizen_P6_19195912453679753-GO.mp4 (test)
  { word: "What",   video: "assets/videos/what.mp4" },   // asl_citizen_P30_8907945228853642-WHAT 2.mp4 (train)
];
