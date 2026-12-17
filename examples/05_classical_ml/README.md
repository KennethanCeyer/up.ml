# 05: StandardScaler, PCA, KMeans & KNN Inference

Standardizes 3D feature vectors, projects them to 2D via PCA, clusters with KMeans, and classifies two unseen 3D queries with KNN.

## Core Code

```up
scaler = StandardScaler(); scaler.fit(raw)
xs = scaler.transform(raw)
pca = Pca(2); pca.fit(xs, 30)
knn = KnnClassifier(3); knn.fit(xs, ys)

# Inference on unseen 3D feature vectors
queries = [[0.2, 0.15, 0.1], [5.1, 4.9, 5.0]]
qScaled = scaler.transform(queries)
qProj = pca.transform(qScaled)
qPreds = knn.predict(qScaled)  # [0, 1]
```

## Run

```bash
up run -O3 examples/05_classical_ml/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="StandardScaler, PCA, KMeans & KNN Inference terminal recording">
</picture>

## Execution & Inference Output

Unseen [0.20, 0.15, 0.10] projects to [-1.75, -0.01] -> class 0; [5.10, 4.90, 5.00] -> class 1.

```text
eval: knn_accuracy=1.0000 f1=1.0000 kmeans_clusters=12
infer [0.20, 0.15, 0.10] -> pca=[-1.75, -0.01] pred_class=0
infer [5.10, 4.90, 5.00] -> pca=[1.71, -0.06] pred_class=1
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./pca_clusters_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./pca_clusters_light.svg">
  <img src="./pca_clusters_dark.svg" width="640" alt="StandardScaler, PCA, KMeans & KNN Inference up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
