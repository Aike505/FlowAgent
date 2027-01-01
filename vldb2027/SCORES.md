## parrot (1393 tasks, %)

Method | EA | PV
--- | --- | ---
FlowAgent | 74.73 | 90.52
w/o Semantic Effects | 71.36 | 88.51
w/o Selective Observation | 71.86 | 84.92
w/o Backward Guidance | 74.23 | 90.31
Text-to-Pandas | 48.82 | 79.90
Text-to-Pipeline | 63.60 | 73.58
Pipeline-Agent | 51.18 | 66.55

## dabench (257 tasks, %)

Method | ABQ | PASQ | UASQ
--- | --- | --- | ---
FlowAgent | 46.30 | 50.21 | 49.78
w/o Semantic Effects | 43.97 | 49.01 | 49.34
w/o Selective Observation | 43.97 | 47.49 | 48.46
w/o Backward Guidance | 43.58 | 47.50 | 46.71
Text-to-Pandas | 14.01 | 15.84 | 21.93
Text-to-Pipeline | 20.23 | 22.05 | 17.54
Pipeline-Agent | 21.40 | 22.76 | 17.98
Direct Code | 77.04 | 80.03 | 79.82
InfiAgent (adapted) | 64.59 | 66.28 | 63.16

## statqa (1163 tasks, %)

Method | columns | methods | joint
--- | --- | --- | ---
FlowAgent | 92.09 | 45.14 | 44.28
w/o Both | 87.70 | 38.69 | 37.58
w/o Statistical Observations | 87.45 | 40.93 | 40.07
w/o Statistical Knowledge | 92.26 | 39.29 | 38.61
One-shot | 91.40 | 39.90 | 37.49
Stats-prompt | 92.95 | 43.42 | 41.62

## Table 1. Mean recorded tokens per PARROT request
Text-to-Pandas 1289
Text-to-Pipeline 1725
Pipeline-Agent 16823
FlowAgent 22422

## Table 5. Questions with early calls, early calls, final calls
FlowAgent 27 60 593
w/o Semantic Effects 184 374 304
w/o Selective Observation 0 0 619
w/o Backward Guidance 26 52 599
