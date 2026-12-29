## How the ten classifiers work

Nine classifiers use 24 selected features. MobileNetV2 uses 30. The decision is positive when its score reaches its own validation threshold. The variant index in metadata selects the first (0) or second (1) setting below.

1. **Logistic Regression** transforms a weighted sum z into 1/(1+exp(−z)). It gives an additive baseline for resource and status effects. C is 0.3 or 1, with smaller values giving stronger regularization.
2. **KNN** uses a distance-weighted vote among 5 or 11 nearby events. Scaling prevents large request counts from dominating Euclidean distance. Rare patterns may lack neighbors.
3. **Decision Tree** splits measurements to reduce Gini impurity 1−Σp². Depth 4 or 7 and at least four samples per leaf limit memorization. Paths can express combinations of load and errors.
4. **Random Forest** averages 100 randomized trees on bootstrap samples using feature subsets. Depth is 6 or unlimited with at least two rows per leaf. Averaging reduces variance. It is grouped with baselines for this experiment although technically an ensemble.
5. **Bagging** averages 50 bootstrap trees using the tree settings above. A few extreme events have less influence on the final vote.
6. **Gradient Boosting** adds 80 shallow trees (depth 1 or 2, learning rate 0.1). Each new tree fits the negative gradient of binary log loss. This can capture interactions such as high traffic together with a long delay.
7. **Stacking** fits logistic regression to three-fold out-of-fold scores from logistic regression, KNN and a tree. Each base learner has independent preprocessing. The meta-model learns which scores to trust. Variant changes the three base settings together.
8. **Voting** takes the arithmetic mean of logistic, KNN and forest positive scores. Equal weights need no meta-training. Shared mistakes remain. Variant changes the three settings together.
9. **ANN** uses 32 ReLU units, 20% dropout, 16 ReLU units and a sigmoid. ReLU computes max(0,z). Adam updates weights using gradient moments. Binary cross-entropy averages −[y log s + (1−y) log(1−s)]. Dropout masks activations during training to reduce co-adaptation.
10. **MobileNetV2** uses ImageNet weights from Keras. We scale 30 selected features, append six zeros and arrange them in a 6 by 6 grid. Nearest-neighbor resizing and channel repetition produce 96 by 96 RGB inputs. We scale them to [-1,1] before the backbone. Depthwise filters process channels separately and pointwise filters mix channels. The model pools spatial features and applies a binary sigmoid. The last 100 layers are eligible for fine-tuning except batch normalization. Earlier layers remain frozen. Unlike a photo, a log has no inherent pixel neighborhoods.

Both networks use Adam, binary cross-entropy and batches of 16. The ANN uses a learning rate of 0.001 and a 50-epoch cap with patience six. MobileNetV2 uses 0.0001 and a four-epoch cap with patience two for this small CPU experiment. Both restore the best validation weights.
