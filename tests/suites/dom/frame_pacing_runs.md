# Covered release/hide pacing at a229adc0

Observed on the reference host, ten repetitions of each variant per pin. The same-task target is exactly15quanta; the other covered variants await input-side progress. Every existing assertion stays active. Following-at-hide counts use the recorded worklet-input progress emitted no later than the hide. All60runs observed a matching direct ACK. Same-task worklet repeats4and8remain red at the unchanged8000ms pre-hide-progress wait, with12following at hide. No further margin applied.

| Pin | Variant | Pass / total | Following at hide minimum | Median |
| --- | --- | --- | --- | --- |
| default | 0-worklet-covered | 10/10 | 13 | 13.0 |
| default | next-task-covered | 10/10 | 13 | 13.0 |
| default | same-task-covered | 10/10 | 13 | 14.0 |
| worklet | 0-worklet-covered | 10/10 | 13 | 13.5 |
| worklet | next-task-covered | 10/10 | 13 | 13.0 |
| worklet | same-task-covered | 8/10 | 12 | 14.0 |

| Pin | Variant | Run | Result | Following at hide | Following at stop | Lifetime, ms | ACK |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0-worklet-covered | 1 | PASS | 13 | 14 | 33.6 | True |
| default | 0-worklet-covered | 2 | PASS | 13 | 18 | 72.9 | True |
| default | 0-worklet-covered | 3 | PASS | 14 | 19 | 96.9 | True |
| default | 0-worklet-covered | 4 | PASS | 13 | 15 | 48.2 | True |
| default | 0-worklet-covered | 5 | PASS | 14 | 15 | 57.0 | True |
| default | 0-worklet-covered | 6 | PASS | 13 | 20 | 85.4 | True |
| default | 0-worklet-covered | 7 | PASS | 13 | 15 | 42.6 | True |
| default | 0-worklet-covered | 8 | PASS | 13 | 14 | 22.7 | True |
| default | 0-worklet-covered | 9 | PASS | 13 | 17 | 33.3 | True |
| default | 0-worklet-covered | 10 | PASS | 14 | 15 | 13.4 | True |
| default | next-task-covered | 1 | PASS | 14 | 15 | 61.5 | True |
| default | next-task-covered | 2 | PASS | 13 | 14 | 30.8 | True |
| default | next-task-covered | 3 | PASS | 13 | 15 | 82.4 | True |
| default | next-task-covered | 4 | PASS | 13 | 14 | 9.9 | True |
| default | next-task-covered | 5 | PASS | 13 | 14 | 32.7 | True |
| default | next-task-covered | 6 | PASS | 13 | 15 | 28.6 | True |
| default | next-task-covered | 7 | PASS | 14 | 16 | 30.9 | True |
| default | next-task-covered | 8 | PASS | 14 | 16 | 38.7 | True |
| default | next-task-covered | 9 | PASS | 13 | 15 | 14.6 | True |
| default | next-task-covered | 10 | PASS | 13 | 14 | 30.5 | True |
| default | same-task-covered | 1 | PASS | 14 | 16 | 20.4 | True |
| default | same-task-covered | 2 | PASS | 15 | 18 | 94.5 | True |
| default | same-task-covered | 3 | PASS | 14 | 16 | 63.4 | True |
| default | same-task-covered | 4 | PASS | 14 | 15 | 19.0 | True |
| default | same-task-covered | 5 | PASS | 14 | 16 | 48.0 | True |
| default | same-task-covered | 6 | PASS | 13 | 15 | 63.2 | True |
| default | same-task-covered | 7 | PASS | 14 | 15 | 20.9 | True |
| default | same-task-covered | 8 | PASS | 15 | 19 | 90.7 | True |
| default | same-task-covered | 9 | PASS | 14 | 17 | 115.3 | True |
| default | same-task-covered | 10 | PASS | 14 | 16 | 34.7 | True |
| worklet | 0-worklet-covered | 1 | PASS | 13 | 17 | 41.7 | True |
| worklet | 0-worklet-covered | 2 | PASS | 14 | 16 | 35.0 | True |
| worklet | 0-worklet-covered | 3 | PASS | 14 | 18 | 68 | True |
| worklet | 0-worklet-covered | 4 | PASS | 15 | 16 | 24.7 | True |
| worklet | 0-worklet-covered | 5 | PASS | 13 | 14 | 18.9 | True |
| worklet | 0-worklet-covered | 6 | PASS | 14 | 15 | 4.9 | True |
| worklet | 0-worklet-covered | 7 | PASS | 15 | 16 | 13.4 | True |
| worklet | 0-worklet-covered | 8 | PASS | 13 | 14 | 40.5 | True |
| worklet | 0-worklet-covered | 9 | PASS | 13 | 14 | 25.9 | True |
| worklet | 0-worklet-covered | 10 | PASS | 13 | 14 | 19.8 | True |
| worklet | next-task-covered | 1 | PASS | 13 | 14 | 15.0 | True |
| worklet | next-task-covered | 2 | PASS | 14 | 15 | 24.2 | True |
| worklet | next-task-covered | 3 | PASS | 13 | 14 | 26.7 | True |
| worklet | next-task-covered | 4 | PASS | 14 | 16 | 62.6 | True |
| worklet | next-task-covered | 5 | PASS | 14 | 16 | 16.8 | True |
| worklet | next-task-covered | 6 | PASS | 13 | 14 | 13.3 | True |
| worklet | next-task-covered | 7 | PASS | 13 | 14 | 12.2 | True |
| worklet | next-task-covered | 8 | PASS | 13 | 14 | 12.9 | True |
| worklet | next-task-covered | 9 | PASS | 13 | 14 | 11.7 | True |
| worklet | next-task-covered | 10 | PASS | 14 | 15 | 35.1 | True |
| worklet | same-task-covered | 1 | PASS | 14 | 15 | 30.1 | True |
| worklet | same-task-covered | 2 | PASS | 14 | 15 | 20.5 | True |
| worklet | same-task-covered | 3 | PASS | 14 | 15 | 39.1 | True |
| worklet | same-task-covered | 4 | RED | 12 | 13 | 38.6 | True |
| worklet | same-task-covered | 5 | PASS | 13 | 14 | 23.6 | True |
| worklet | same-task-covered | 6 | PASS | 14 | 15 | 26.9 | True |
| worklet | same-task-covered | 7 | PASS | 14 | 16 | 69.7 | True |
| worklet | same-task-covered | 8 | RED | 12 | 15 | 27.1 | True |
| worklet | same-task-covered | 9 | PASS | 14 | 15 | 15.9 | True |
| worklet | same-task-covered | 10 | PASS | 14 | 15 | 13.4 | True |
