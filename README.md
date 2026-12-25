# IPL Match Winner Prediction

## Overview

A custom-built Neural Network that predicts the probability of a chasing team winning an IPL match, ball by ball, during the second innings.

The model uses the match situation at each delivery to estimate the likelihood of either the chasing or defending team winning.

## Project Objective

- Predict match outcomes throughout the second innings.
- Estimate chasing and defending team win probabilities after each delivery.
- Analyse how prediction accuracy changes as the innings progresses.

## Dataset

The project uses two IPL datasets:

- `matches.csv` – Match details, venues, teams, toss information, and results.
- `deliveries.csv` – Ball-by-ball match information, including runs, wickets, and extras.

The datasets are merged using the match ID.

**Dataset Link:** [IPL Matches and Deliveries Dataset](https://www.kaggle.com/datasets/haroon669/ipl-matches-and-deliveries-dataset)

## Data Preprocessing & Feature Engineering

- Removed matches with no result and matches involving super overs.
- Focused on second-innings deliveries.
- Calculated cumulative score, wickets lost, runs remaining, and legal balls remaining.
- Engineered current run rate, required run rate, and run-rate difference.
- Added innings progress, wickets remaining, and toss-related features.
- Handled undefined required run rates using an additional indicator feature.
- Applied one-hot encoding to categorical features such as venue and match type.

## Model Architecture

A custom Neural Network was implemented using NumPy, without using a deep learning framework for training.

| Component | Configuration |
|---|---|
| Input layer | Engineered features |
| Hidden layer 1 | 32 neurons – ReLU |
| Hidden layer 2 | 16 neurons – ReLU |
| Output layer | 1 neuron – Sigmoid |
| Loss function | Binary Cross-Entropy + L2 Regularization |
| Optimizer | Adam |
| Learning rate | 0.001 |
| L2 regularization (λ) | 0.001 |
| Epochs | 100 |

### Custom Training Approach

Instead of using individual deliveries as batches, **each complete match is treated as one batch**.

All second-innings deliveries from a match are processed together, and one optimizer update is performed per match. Match order is shuffled in every epoch.

The network's forward propagation, backpropagation, gradient calculations, and Adam optimizer updates are implemented manually.

## Evaluation

The model is evaluated using a separate test set.

Evaluation includes:

- Overall test accuracy.
- Confusion matrix.
- Accuracy across three innings phases:
  - Powerplay: Overs 0–6
  - Middle overs: Overs 6–15
  - Death overs: Overs 15–20
- Random delivery prediction.
- Ball-by-ball prediction replay for a randomly selected test match.

The first delivery of each match is excluded in the phase-wise accuracy calculation.

## Model Saving

The trained model parameters and training configuration are saved in:

`ipl_win_prediction_model.pt`

The saved parameters can be loaded and reused for predictions without retraining the network.
