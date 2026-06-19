# Analysis Notebooks

Step-by-step post-training analysis and visualisation for InfoDisent.
All notebooks share helpers from `utils_analysis.py`.

## Notebooks

| # | File | What it produces |
|---|------|-----------------|
| 1 | `evaluation.ipynb` | Per-model top-1 accuracy, prediction-agreement tables |
| 2 | `disentanglement_scores.ipynb` | Channel-correlation scores, heat-maps |
| 3 | `sparsity.ipynb` | Channel-sparsity violin plots, prototype extraction |
| 4 | `heatmaps_and_visualisation.ipynb` | Heatmap overlays, prototype grids, Grad-CAM comparison |

Run in order `1 → 2 → 3 → 4`.  Each notebook caches heavy results under
`examples/` so later notebooks can reload them without re-running inference.

## Shared utilities — `utils_analysis.py`

| Function | Description |
|---|---|
| `load_data(args, data_type, output_train)` | Build `ImageFolder` datasets from a training-args namespace |
| `patch_model_for_representation(model, name, output_rep)` | Monkey-patch `forward` to expose `(logits, heatmap[, rep])` |
| `generate_heatmap(model, layer, images, labels, device, draw_mode)` | Per-channel class-activation decomposition |
| `get_last_layer(model)` | Return the final `nn.Linear` classifier layer |

## Output layout

```
examples/
  predictions_<dataset>.npy
  disentanglement-<dataset>-<model>.npz
  0.95-explained_pred_<model>_<dataset>.npz
  prototypes_channels-<model>_<dataset>.npz
  figures/
    correlation_<backbone>_<dataset>.pdf
    sparsity_violins_<dataset>.pdf
  <model>_<dataset>/
    prototypes/
    class_prototypes/
```

## Requirements

```bash
pip install torch torchvision numpy pandas matplotlib seaborn \
            opencv-python tqdm Pillow
```
