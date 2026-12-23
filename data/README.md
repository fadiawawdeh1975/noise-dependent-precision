# Data

| File | Source | Included |
|---|---|---|
| `HSTgray.jpg` | [IR Tools](https://github.com/jnagy1/IRtools), `Extra/test_data`; licence in `HSTgray_LICENSE.txt` | yes |
| `Data82.mat` | [Tomographic X-ray data of a walnut](https://doi.org/10.5281/zenodo.1254206), CC BY 4.0 | no |
| `GroundTruthReconstruction.mat` | same | no |
| `FullSizeSinograms.mat` | same; only for the detector noise in experiment 9 | no |

Download the three `.mat` files from Zenodo and put them in this folder under these names.

Reference: K. Hämäläinen, L. Harhanen, A. Kallonen, A. Kujanpää, E. Niemi and S. Siltanen, *Tomographic X-ray data of a walnut*, [arXiv:1502.04064](https://arxiv.org/abs/1502.04064).

The files `large_deblurring_images.npz` and `walnut_*.npy` in `results/` are derived from the walnut data (averaged, blurred or reconstructed images) and fall under the same CC BY 4.0 licence.
