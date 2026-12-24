# ArrhythmiaNet with WarpConvNet

ArrhythmiaNet trains a sparse 3D U-Net on an NVIDIA GPU to predict focal
activation times or flutter phase maps from electrograms.

## Run

VS Code uses `/home/j/Desktop/ssd/myenv/bin/python3`. From the project root,
review the settings near the top of [main.py](main.py), then run the script.

```bash
source /home/j/Desktop/ssd/myenv/bin/activate
python main.py
```

The default settings start flutter training. If a checkpoint exists, the
model loads its weights before training.

| Setting | 0 | 1 |
| --- | --- | --- |
| `train_predict_flag` | Predict | Train |
| `arrhythmia_flag` | Focal | Flutter |
| `testing_data_flag` | Simulations | Clinical groups listed in `main.py` |
| `continue_training_flag` | Start fresh | Load the best weights if available |

Each training batch contains three simulations with ten electrode variants
per simulation by default. WarpConvNet tunes GPU kernels for new input shapes.
Allow several batches to warm up before measuring training speed.

## Data and checkpoints

- Check the simulation, mesh and clinical data paths in [main.py](main.py).
  Plotting and preprocessing also use `/home/j/Documents/box/codes/common/common.py`.
- Run `python format_clinical_map.py` to prepare clinical inputs in
  `result/processed_clinical_data/`. The `processed_clinical` setting in
  `main.py` defines the fallback path if the local folder is missing.
- Each rhythm has its own `result/focal/` or `result/flutter/` directory.
  Keep `best_unet_model.pth` and `train_validation_test_file_names.txt`
  together so training and simulation prediction use the same patient split.
  Simulation predictions save input electrograms and map comparisons in
  the rhythm's `predict simulation/` subfolder. Each PNG and interactive HTML
  comparison shows ground truth, sampled electrodes, interpolation and
  prediction from left to right. Gray voxels have no value in that map.
- Each simulation or clinical prediction folder contains `prediction_log.txt`.
  Each run appends a timestamp, batch progress, sample filenames and error
  summaries. The same progress and results still print in the terminal.
- Resuming restores model weights and batch normalization statistics. Adam
  and the learning rate scheduler start fresh. Starting a new run creates
  a new split and can replace the checkpoint and loss history.

## Install in a new environment

Use Linux x86-64, Python 3.12 and an NVIDIA driver compatible with CUDA 12.4.
[requirements-warpconvnet.txt](requirements-warpconvnet.txt) installs
[WarpConvNet 1.8.2](https://github.com/NVlabs/WarpConvNet/releases/tag/v1.8.2),
PyTorch 2.5.1 and torch-scatter using the CUDA 12.4 wheels.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-warpconvnet.txt
python -m pip install numpy scipy matplotlib pandas pillow plotly "kaleido>=1"
python -m pip check
python -c "import torch, warpconvnet, torch_scatter; print(torch.__version__, torch.cuda.get_device_name(0))"
```

Select `.venv/bin/python` in VS Code if you use this environment.
Plotly PNG export requires Chrome or Chromium.

## Long training sessions

Start `tmux`, then run the activation and training commands above. Detach with
**Ctrl+B**, then **D**. Reconnect with `tmux attach -t 0`. To save the current
pane, run `tmux capture-pane -p -S - > ./terminal_note.txt`.
