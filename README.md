# HiMoBridge

PyTorch implementation of **HiMoBridge for multimodal trajectory forecasting with motion-anchored goals and residual bridges**.

[model.py](model.py) contains the motion encoder, seven anchors with three goals each, goal selection and the residual bridge decoder.

### Run a forward pass

```bash
python -m pip install torch numpy
python model.py
```

The example uses synthetic observations and random weights. It prints `Predicted paths: (2, 20, 12, 2)` for two agents, 20 forecasts per agent, 12 future steps and two coordinates.

Use `HiMoBridge().eval()` for pedestrian tracks (8 observed steps, 12 predicted) or `HiMoBridge(nba=True).eval()` for basketball (10 observed, 20 predicted). Input fields are documented in `HiMoBridge.forward`.

This release contains the model only. Datasets, trained weights and experiment scripts are excluded.

[MIT License](LICENSE)
