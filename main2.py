import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# 1. Загрузка данных
CSV_PATH = "dataset.csv"
df = pd.read_csv(CSV_PATH)

# Удаляем строки с пропусками (убирает неполную последнюю строку)
df = df.dropna().reset_index(drop=True)
print("Размер данных после очистки:", df.shape)

# 2. Признаки
feature_cols = [f"feature_{i}" for i in range(1, 6)]
X = df[feature_cols].values

# 3. Масштабирование
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Подбор числа кластеров (только по Silhouette)
k_min, k_max = 2, 10
ks = list(range(k_min, k_max + 1))
silhouettes = []

for k in ks:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    silhouettes.append(silhouette_score(X_scaled, labels))

best_k = ks[int(np.argmax(silhouettes))]
print("Оптимальное число кластеров по silhouette:", best_k)

# 5. График выбора k по Silhouette
plt.figure(figsize=(8, 4))
plt.plot(ks, silhouettes, "o-")
plt.axvline(best_k, color="red", linestyle="--", label=f"best_k = {best_k}")
plt.title("Silhouette score")
plt.xlabel("Число кластеров k")
plt.ylabel("Silhouette")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("silhouette.png", dpi=150)
plt.show()

# 6. Финальная кластеризация
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
df["cluster"] = labels

print("\nКоличество объектов в кластерах:")
print(df["cluster"].value_counts().sort_index())

# 7. Визуализация кластеров через PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
centers_pca = pca.transform(kmeans.cluster_centers_)

plt.figure(figsize=(8, 6))
plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=labels,
    cmap="tab10",
    s=35,
    alpha=0.8
)

plt.title(f"KMeans: {best_k} кластера, PCA-проекция")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} дисперсии)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} дисперсии)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("clusters_pca.png", dpi=150)
plt.show()