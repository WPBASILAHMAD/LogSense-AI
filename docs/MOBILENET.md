# MobileNetV2 weight provenance

The project includes the [Keras MobileNetV2 ImageNet weights without the classifier](https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5) at width multiplier 1.0 and input resolution 96 × 96. The file is the original initialization for each fold. Its SHA-256 digest is `8b474d1d1d281884fdbae8a4ff671a6c8edbbb62605cfbf6c7e827424bf91739`.

The [TensorFlow MobileNetV2 documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2) describes local weight paths and ImageNet initialization. No ImageNet photos, external network captures or NSL-KDD rows were used to fit the project classifiers. The network uses pre-existing visual features. The 500 server events are synthetic.

Training reads the local H5 file. Prediction loads the final 9.keras and 9.joblib pair. All three files ship with this project. The app loads neural networks on demand and processes at most 16 events per neural inference batch.

## Why the numbers differ from the classroom example

LogSense AI predicts unusual server events, including resource saturation. The reference classifies network connections. The projects share the ten model types but differ in observations, label definitions and validation. We kept the shared five folds and F1-based selection. We used four epochs at most for MobileNetV2 on this small dataset and kept batch normalization fixed. The two comparison tables isolate changes in the decision threshold on identical out-of-fold scores.

The initial version evaluated the same test partition. Treat the new held-out metrics as descriptive comparisons. Independent validation requires a fresh dataset.
