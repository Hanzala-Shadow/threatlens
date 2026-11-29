# C.8 MLflow run and registry receipt

Private DagsHub repository: Hanzala-Shadow/threatlens. The experiment listing displayed both runs. The registered version's Details page linked the selected source run and displayed the checkpoint, evaluation, and loadable_model artifact directories.

| Record | DagsHub evidence |
| --- | --- |
| Baseline | [C8-URLBERT-Control-Baseline](https://dagshub.com/Hanzala-Shadow/threatlens/experiments#/experiment/m_88cc2f14dbc64551bad459ef9c99e773) |
| Selected | [C8-URLBERT-Mixture-High-Recall](https://dagshub.com/Hanzala-Shadow/threatlens/experiments#/experiment/m_ff88d3d885f9409b9559579650c73fb8) |
| Registered version | [ThreatLens-C8-URLBERT-Mixture v1](https://dagshub.com/Hanzala-Shadow/threatlens/models/ThreatLens-C8-URLBERT-Mixture/1) |
| Registry date | 2026-11-22 |
| Source run ID | `ff88d3d885f9409b9559579650c73fb8` |
| MLflow model URI recorded in the handoff | `runs:/ff88d3d885f9409b9559579650c73fb8/loadable_model` |

The handoff records local and remote load tests with sample prediction parity. This receipt verifies the registry linkage and visible artifacts. The load test was not repeated during receipt collection.

| Selected model metric shown in registry | URL-Phish v2 | Hannousse v3 |
| --- | ---: | ---: |
| AUC | 0.9057279959394434 | 0.8871385852261062 |
| Recall | 0.7202843445197553 | 0.7110247693054881 |
| Benign warning rate | 0.07323438812657519 | 0.1218014329580348 |
| Catches | 4,357 | 2,928 |
| Benign warnings | 6,538 | 238 |

[Passing CPU reproduction receipt](c8-aggregate-receipt.json)
