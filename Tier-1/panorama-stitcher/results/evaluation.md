| Scenario | Order recovered | Projection | Focal error | Corner error mean / max (px) | Weakest link (inliers) | Time |
|---|---|---|---|---|---|---|
| 3 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.42 / 0.44 | 715 | 1.8s |
| 3 photos, 40% overlap (scene 1) | yes | cylindrical | 0.0% | 0.95 / 1.19 | 518 | 1.7s |
| 4 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.33 / 0.43 | 752 | 2.7s |
| 4 photos, 40% overlap (scene 1) | yes | cylindrical | 0.1% | 0.71 / 1.10 | 560 | 2.7s |
| 5 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.59 / 0.76 | 667 | 4.3s |
| 5 photos, 40% overlap (scene 1) | yes | cylindrical | 0.0% | 0.27 / 0.65 | 538 | 4.5s |
| 6 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.50 / 1.14 | 630 | 5.8s |
| 6 photos, 40% overlap (scene 1) | yes | cylindrical | 0.0% | 0.70 / 0.93 | 526 | 5.8s |
| 8 photos, 40% overlap (scene 0) | yes | cylindrical | 0.0% | 0.74 / 1.71 | 592 | 10.3s |
| 8 photos, 40% overlap (scene 1) | yes | cylindrical | 0.0% | 0.60 / 1.52 | 454 | 10.3s |
| 3 photos, narrow FOV (planar) | yes | planar | 0.1% | 0.18 / 0.21 | 572 | 1.4s |
| 5 photos, 20% overlap | yes | cylindrical | 0.3% | 11.87 / 32.82 | 121 | 4.6s |
| 5 photos, 30% overlap | yes | cylindrical | 0.0% | 2.75 / 7.83 | 286 | 4.6s |
| 5 photos, 55% overlap | yes | cylindrical | 0.1% | 0.27 / 0.37 | 969 | 4.1s |
| 5 photos, ORB detector | yes | cylindrical | 0.1% | 8.92 / 12.86 | 251 | 2.0s |
| 5 photos, from-scratch RANSAC | yes | cylindrical | 0.0% | 0.61 / 0.78 | 667 | 7.2s |
| 5 photos + 1 unrelated photo | yes (+ outlier rejected) | cylindrical | 0.0% | 0.59 / 0.76 | 667 | 5.7s |

17/17 runs recovered the correct order; mean corner error 1.82 px (photos are 960x720).
