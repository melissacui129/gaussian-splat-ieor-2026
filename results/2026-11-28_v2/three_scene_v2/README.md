# Three-scene results for factorized v2 and Kerbl 3DGS

Both models trained for 7,000 iterations on LEGO, Chair and Ficus and were evaluated on 200 held-out views per scene at 400 × 400 with a white background, using a Tesla T4. The reference Kerbl model used its standard adaptive population. The factorized model used exact attention and a budget of 8,000 primitives.

| File | Contents |
| --- | --- |
| comparison.csv | Per-scene mean PSNR (dB), SSIM and LPIPS, final primitive counts, and parameter counts. Higher PSNR and SSIM and lower LPIPS indicate better agreement with the reference images. |
| matched_views.csv | The same three quality metrics for both models on each of the 600 test cameras. |
| efficiency.csv | Recorded training time, rendering speed, peak allocated training memory, and checkpoint file size for each run. |
| render_comparison.png | Reference image, Kerbl render and factorized render for the first test camera of each scene. Labels give PSNR for that camera. |
| Kerbl_and_Factorized_v2_Colab.ipynb | Colab notebook for reproducing the two-model experiment. Use a T4 GPU and run all cells. |

Kerbl rendering speed uses throughput over all test cameras after warm-up. Factorized rendering speed uses the inverse median per-view render time after excluding the first view. Training timing and peak allocation also follow each trainer’s own measurement scope. Checkpoint sizes refer to the actual PLY and PyTorch files. Timings describe these implementations.

In this run, the factorized model used 94.6–96.7% fewer splats and 37.2–61.3% fewer learned parameters across the three scenes. Kerbl achieved higher PSNR and SSIM and lower LPIPS on all 600 paired views.
