# Loss Landscape & Gradient Optimization Engine

Deep Learning activity — Department of Computer Science and Engineering, Sharnbasva University.

## Overview
This project visualizes a neural network's loss landscape and compares Gradient Descent (GD), Stochastic Gradient Descent (SGD), Momentum, RMSProp, and Adam using a single tanh neuron trained on synthetic regression data. It also demonstrates the effect of the learning rate and a deliberately saturated initialization that creates a training plateau.

## Files
- `loss_landscape.py`: main activity; loss surface, optimizer trajectories, convergence and learning-rate comparison.
- `training_plateau.py`: case study on escaping training plateaus.
- `requirements.txt`: Python dependencies.
- `results/`: generated plots and numerical results.

## Run locally
Install Python 3 and execute these commands from the project folder:

```bash
python -m pip install -r requirements.txt
python loss_landscape.py
python training_plateau.py
```

The main activity saves its charts and JSON results in the results folder. The case study displays four graphs and saves the combined figure there.

## Main activity results
The experiment uses 120 synthetic observations (80 training, 20 validation, 20 test) and 300 updates with a common learning rate of 0.08.

![Loss surface and optimizer trajectories](results/loss_landscape.png)

![Training loss convergence](results/convergence.png)

Adam achieved the lowest final held-out test MSE (approximately 0.000747). RMSProp reached the selected training-loss threshold of 0.01 first, at step 39.

## Case study: Escaping training plateaus
In the plateau experiment, RMSProp reaches a 10% loss reduction at step 10 and Adam at step 26. Adam achieves near-zero final training MSE after 800 updates.

![Training plateau results](results/training_plateau.png)

These are controlled synthetic experiments, not universal rankings. SGD uses one sample per update; other methods use all training observations. Equal update counts do not imply equal compute costs.
