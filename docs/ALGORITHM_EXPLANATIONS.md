## How the ten classifiers work

Each classifier receives 24 selected features. The decision is positive when its score reaches its own validation threshold. The variant index in metadata selects the first (0) or second (1) setting below.

1. **Logistic Regression** transforms a weighted sum z into 1/(1+exp(−z)). It gives an additive baseline for resource and status effects. C is 0.3 or 1, with smaller values giving stronger regularization.
2. **KNN** uses a distance-weighted vote among 5 or 11 nearby events. Scaling prevents large request counts from dominating Euclidean distance. Rare patterns may lack neighbors.
3. **Decision Tree** splits measurements to reduce Gini impurity 1−Σp². Depth 4 or 7 and at least four samples per leaf limit memorization. Paths can express combinations of load and errors.
4. **Random Forest** averages 80 randomized trees on bootstrap samples using feature subsets. Depth is 6 or unlimited with at least two rows per leaf. Averaging reduces variance. It is grouped with baselines for this experiment although technically an ensemble.
5. **Bagging** averages 40 bootstrap trees using the tree settings above. A few extreme events have less influence on the final vote.
6. **AdaBoost** sequentially emphasizes misclassified events. It uses 45 trees of depth 1 or 2 with learning rate 0.55. Reweighting can focus too strongly on ambiguous labels.
7. **Stacking** fits logistic regression to three-fold out-of-fold scores from logistic regression, KNN and a tree. Each base learner has independent preprocessing. The meta-model learns which scores to trust. Variant changes the three base settings together.
8. **Voting** takes the arithmetic mean of logistic, KNN and forest positive scores. Equal weights need no meta-training. Shared mistakes remain. Variant changes the three settings together.
9. **ANN** uses 32 ReLU units, 20% dropout, 16 ReLU units and a sigmoid. ReLU computes max(0,z). Adam updates weights using gradient moments. Binary cross-entropy averages −[y log s + (1−y) log(1−s)]. Dropout masks activations during training to reduce co-adaptation.
10. **Pre-trained Autoencoder Classifier** learns a 32→16→8 encoder and 16→32→24 decoder on normal training vectors for 30 epochs. A linear output permits negative standardized values. Mean squared reconstruction error averages (x−x̂)². The saved encoder is reloaded and frozen. A 12-unit ReLU head and sigmoid learn from labeled examples. This local transfer experiment scores the classification head, not reconstruction error. The supervised selector uses both training classes before normal-only reconstruction.

Both classification networks use batches of 16, Adam, binary cross-entropy and up to 50 epochs. Early stopping restores the lowest validation loss after six epochs without improvement. No encoder fine-tuning is used.
