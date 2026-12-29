# Viva practice

## English questions and answers

1. **What does LogSense AI predict?** Whether a structured event is normal or anomalous.

2. **Why study logs?** They connect operational behavior with clues about faults or misuse.

3. **What is machine learning?** Learning a mapping from examples instead of specifying every decision manually.

4. **Why supervised learning?** Each simulated record has a known label to compare against the prediction.

5. **What makes the task binary?** Only two outcomes, 0 and 1, are learned.

6. **Does an anomaly prove an attack?** No. A backup, software bug or traffic spike could look unusual.

7. **Where did the data come from?** A local NumPy generator produced all 500 windows.

8. **Why seed 42?** It fixes the pseudo-random sequence for repeatable experiments.

9. **Why exactly 150 anomalies?** The project fixes a 30 percent minority class to study imbalance.

10. **How are measurements related?** A common load variable influences several measurements before scenario effects.

11. **Why include normal errors?** Ordinary operations sometimes fail. An isolated error should not reveal the label.

12. **Why exclude IP addresses?** They may encourage memorizing sources instead of behavior.

13. **Why exclude anomaly type?** It directly reveals the target.

14. **What is data leakage?** Information unavailable during real prediction influences learning or evaluation.

15. **How could text leak labels?** A phrase used only for one fault could reveal the generator's choice.

16. **What is feature extraction?** Creating measurements such as night activity from a timestamp.

17. **What is feature selection?** Retaining a subset of candidate columns.

18. **How does SelectKBest work?** It keeps the 24 largest (30 for MobileNetV2) training-only ANOVA F scores.

19. **What can univariate selection miss?** Features useful only in combination may rank poorly by themselves.

20. **What does one-hot encoding do?** Creates an indicator for each known category.

21. **How is an unseen service treated?** Its service indicator block is all zeros.

22. **What does TF-IDF measure?** Word frequency adjusted for how widespread the word is across records.

23. **Why limit vocabulary?** Sparse rare terms can fit noise in a small dataset.

24. **What does StandardScaler do?** It subtracts the training mean and divides by training standard deviation.

25. **Why impute with medians?** The median resists very large observations.

26. **Why reject incomplete uploads?** Imputation could hide missing operational measurements from the user.

27. **What is an outlier?** An observation far from typical values.

28. **What is IQR?** The 75th percentile minus the 25th percentile.

29. **What is a z-score?** Distance from the mean measured in standard deviations.

30. **Why retain extreme events?** Valid extremes may be the incidents we need to detect.

31. **What does Pearson correlation show?** Strength and direction of a linear relationship.

32. **Why split before fitting?** Test information must not influence model construction.

33. **Why stratify?** To preserve class proportions in each partition.

34. **How does five-fold validation work?** Each of five subsets is scored once using models trained on the other four.

35. **What is inner validation for?** Choosing settings, decision thresholds and stopping epochs without consulting outer outcomes.

36. **What is overfitting?** Learning details that fail to generalize.

37. **What is underfitting?** Missing important patterns even in training data.

38. **What does logistic regression learn?** Weights that turn features into a linear log-odds score.

39. **How does KNN classify?** Nearby training examples vote, with closer ones weighted more.

40. **How does a decision tree work?** It asks successive feature questions that separate classes.

41. **Why use a random forest?** Randomized trees can average away individual tree errors.

42. **What is bagging?** Train on several bootstrap samples and average predictions.

43. **What is a bootstrap sample?** A sample drawn with replacement.

44. **How does Gradient Boosting differ from bagging?** Gradient Boosting fits successive corrections to the loss gradient. Bagging fits trees independently.

45. **Why use shallow learners for boosting?** Each step makes a relatively simple correction.

46. **How does stacking work?** A final logistic model learns to combine scores from base learners.

47. **Why out-of-fold stacking?** The meta-learner sees scores for examples excluded from each base fit.

48. **How does soft voting differ from stacking?** Voting averages scores without learning combination weights.

49. **What is a neural network?** A composition of weighted layers and nonlinear functions.

50. **Why ReLU?** It introduces nonlinearity by clipping negative inputs to zero.

51. **What is a sigmoid?** A smooth function mapping real inputs between zero and one.

52. **What does dropout do?** It randomly masks a fraction of units during training.

53. **What is an epoch?** One pass through the training examples.

54. **What is a batch?** Examples processed together for a gradient update.

55. **What is binary cross-entropy?** A loss that penalizes assigning low scores to positives and high scores to negatives.

56. **What does Adam do?** It adapts weight updates using moving averages of gradients and squared gradients.

57. **Why early stopping?** It restores a model from before validation loss stopped improving.

58. **Why MobileNetV2?** It is a compact image network that lets us test whether visual features help classify structured logs.

59. **How does a log become an image?** Scale 30 measurements, add six zeros, arrange a 6 by 6 grid, repeat it across three channels and resize to 96 by 96.

60. **What is a limitation of this conversion?** Neighboring measurements may be unrelated. Image filters assume spatial patterns that may not exist.

61. **What is transfer learning here?** Reusing ImageNet weights to initialize a network for a new binary task.

62. **What does freezing mean?** We keep early weights fixed while adapting later layers and a new head.

63. **Why freeze batch normalization?** Tiny batches can produce unstable estimates of channel means and variances.

64. **What is a confusion matrix?** Counts of correct and incorrect predictions for each actual class.

65. **What is a false positive?** A normal window flagged as anomalous.

66. **What is a false negative?** An anomaly that went undetected.

67. **What is precision?** TP divided by TP plus FP. It measures how many alerts are correct.

68. **What is recall?** TP divided by TP plus FN. It measures how many anomalies were detected.

69. **What is F1?** Twice precision times recall divided by their sum, with zero used when both vanish.

70. **Why avoid accuracy alone?** Always predicting normal gets 70 percent accuracy and detects no anomalies.

71. **What is ROC-AUC?** A ranking measure comparing positive and negative scores across thresholds.

72. **What is average precision?** Precision weighted by increases in recall as the threshold changes.

73. **What are FPR and FNR?** FP divided by actual negatives and FN divided by actual positives.

74. **Why report standard deviation?** To show how much results change across folds.

75. **Why break ties with recall?** It favors fewer missed anomalies at equal mean F1.

76. **Why keep a final test?** It gives a separate check after choosing the model.

77. **Why save preprocessing?** New inputs must use exactly the learned training transformations.

78. **How does deployment work?** Streamlit loads cached local models and runs Python inference on the server.

79. **How is private history separated?** Each session has its own owner key and defaults to an in-memory SQLite database.

80. **Why avoid real-world claims?** Synthetic labels and traffic frequencies may differ from real operations.

81. **What is concept drift?** The relationship between input behavior and labels changes over time.

82. **How would you improve the experiment?** Use authorized real logs and test on future periods and unseen incidents.

## Roman Urdu explanations

- **Leakage** — Agar test ka jawab training ke waqt mil jaye to result asal salahiyat se behtar nazar aa sakta hai.
- **Stratification** — Har hissay mein normal aur anomaly ka taqreeban aik jaisa tanasub rakhtay hain.
- **Cross-validation** — Data ke paanch hissay banatay hain. Har dafa aik hissa jaanch ke liye alag hota hai.
- **Overfitting** — Model misaalain yaad kar leta hai magar naye data par ghalti karta hai.
- **Underfitting** — Model itna saada hai ke training ka zaroori pattern bhi nahin seekhta.
- **Precision** — Jitnay alerts aaye un mein se kitnay waqai maslay thay?
- **Recall** — Jitnay asal maslay thay un mein se kitnay pakray gaye?
- **F1** — Precision aur recall dono ko mila kar dekhtay hain. Aik kam ho to score girta hai.
- **Threshold** — Woh hadd jahan score pohanchay to model alert deta hai.
- **Bagging aur boosting** — Bagging mein alag samples par trees bante hain. Boosting mein agla tree pehli ghaltiyon par zyada tawajjo deta hai.
- **Stacking** — Aakhri model pehlay models ke scores ko milana seekhta hai.
- **MobileNetV2** — Log ke 30 numbers ko chhoti tasveer mein badal kar model ko dete hain.
- **Transfer learning** — Pehlay tasveeron se seekhay huay weights ko log classification ke liye istemal kartay hain.
- **Freezing** — Shuru ki layers ke weights ko badalnay se roktay hain. Aakhri layers ko naye data par train kartay hain.
