"""Eight NumPy baselines. All scores increase with departure from the reference.
LOF and kNN use leave-one-out distances for training cutoffs, not for future queries.
"""
import math
import numpy as np
SEED = 20260909

# K-means: keep the previous center for an empty cluster. The score is
# the distance to the closest center, not the cluster label.
class KMeansDistance:
    def __init__(self, clusters: int, seed: int) -> None:
        self.clusters = clusters
        self.rng = np.random.default_rng(seed)
        self.centers = np.empty((clusters, 4))

    def fit(self, x: np.ndarray) -> None:
        chosen = self.rng.choice(len(x), self.clusters, replace=False)
        centers = x[chosen].copy()
        for _ in range(100):
            distances = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            labels = distances.argmin(axis=1)
            new_centers = np.vstack(
                [x[labels == index].mean(axis=0) if np.any(labels == index) else centers[index] for index in range(self.clusters)]
            )
            if np.allclose(centers, new_centers, atol=1e-10):
                break
            centers = new_centers
        self.centers = centers

    def score(self, x: np.ndarray) -> np.ndarray:
        return np.sqrt(((x[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2)).min(axis=1)


def isolation_c(size: int) -> float:
    # Expected remaining path length when a leaf contains several samples.
    if size <= 1:
        return 0.0
    if size == 2:
        return 1.0
    harmonic = math.log(size - 1) + 0.5772156649015329
    return 2 * harmonic - 2 * (size - 1) / size


# Isolation Forest: shorter paths imply higher scores. Normalize by the
# actual subsample size, which can be smaller than the requested size.
class IsolationForestNumpy:
    def __init__(self, trees: int = 100, sample_size: int = 128, seed: int = SEED) -> None:
        self.trees = trees
        self.sample_size = sample_size
        self.rng = np.random.default_rng(seed)
        self.forest: list[object] = []
        self.height_limit = 0

    def _build(self, x: np.ndarray, depth: int) -> object:
        if depth >= self.height_limit or len(x) <= 1:
            return ("leaf", len(x))
        ranges = np.ptp(x, axis=0)
        valid = np.flatnonzero(ranges > 0)
        if len(valid) == 0:
            return ("leaf", len(x))
        feature = int(self.rng.choice(valid))
        split = float(self.rng.uniform(x[:, feature].min(), x[:, feature].max()))
        left_mask = x[:, feature] < split
        if not np.any(left_mask) or np.all(left_mask):
            return ("leaf", len(x))
        return (
            "node",
            feature,
            split,
            self._build(x[left_mask], depth + 1),
            self._build(x[~left_mask], depth + 1),
        )

    def fit(self, x: np.ndarray) -> None:
        size = min(self.sample_size, len(x))
        self.sample_size = size
        self.height_limit = math.ceil(math.log2(size))
        self.forest = []
        for _ in range(self.trees):
            sample = x[self.rng.choice(len(x), size, replace=False)]
            self.forest.append(self._build(sample, 0))

    def _path(self, row: np.ndarray, node: object, depth: int = 0) -> float:
        if node[0] == "leaf":
            return depth + isolation_c(int(node[1]))
        _, feature, split, left, right = node
        return self._path(row, left if row[feature] < split else right, depth + 1)

    def score(self, x: np.ndarray) -> np.ndarray:
        mean_paths = np.asarray([np.mean([self._path(row, tree) for tree in self.forest]) for row in x])
        return np.power(2.0, -mean_paths / isolation_c(self.sample_size))


# LOF compares the density of the training neighbors with the query density.
# Reachability distances use each neighbor's training k-distance as a floor.
class LocalOutlierFactorNumpy:
    def __init__(self, neighbors: int = 20) -> None:
        self.neighbors = neighbors
        self.train = np.empty((0, 4))
        self.train_k_distance = np.empty(0)
        self.train_lrd = np.empty(0)

    def fit(self, x: np.ndarray) -> None:
        self.train = x.copy()
        distances = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(distances, np.inf)
        neighbor_indices = np.argpartition(distances, self.neighbors, axis=1)[:, : self.neighbors]
        neighbor_distances = np.take_along_axis(distances, neighbor_indices, axis=1)
        self.train_k_distance = neighbor_distances.max(axis=1)
        reach = np.maximum(neighbor_distances, self.train_k_distance[neighbor_indices])
        self.train_lrd = 1.0 / np.maximum(reach.mean(axis=1), 1e-12)

    def score(self, x: np.ndarray) -> np.ndarray:
        distances = np.sqrt(((x[:, None, :] - self.train[None, :, :]) ** 2).sum(axis=2))
        neighbor_indices = np.argpartition(distances, self.neighbors - 1, axis=1)[:, : self.neighbors]
        neighbor_distances = np.take_along_axis(distances, neighbor_indices, axis=1)
        reach = np.maximum(neighbor_distances, self.train_k_distance[neighbor_indices])
        query_lrd = 1.0 / np.maximum(reach.mean(axis=1), 1e-12)
        return self.train_lrd[neighbor_indices].mean(axis=1) / query_lrd


# AE: fit the tanh bottleneck and linear decoder with full-batch Adam.
# Score each record by its mean squared reconstruction error across channels.
class NumpyAutoencoder:
    def __init__(self, hidden: int = 2, epochs: int = 2500, learning_rate: float = 0.01, seed: int = SEED, dim: int = 4) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.learning_rate = learning_rate
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, 0.25, (dim, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0, 0.25, (hidden, dim))
        self.b2 = np.zeros(dim)

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        hidden = np.tanh(x @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2

    def fit(self, x: np.ndarray) -> None:
        parameters = [self.w1, self.b1, self.w2, self.b2]
        first_moments = [np.zeros_like(parameter) for parameter in parameters]
        second_moments = [np.zeros_like(parameter) for parameter in parameters]
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        for epoch in range(1, self.epochs + 1):
            hidden = np.tanh(x @ self.w1 + self.b1)
            reconstructed = hidden @ self.w2 + self.b2
            output_gradient = 2 * (reconstructed - x) / (x.shape[0] * x.shape[1])
            gradients = [
                x.T @ ((output_gradient @ self.w2.T) * (1 - hidden**2)),
                ((output_gradient @ self.w2.T) * (1 - hidden**2)).sum(axis=0),
                hidden.T @ output_gradient,
                output_gradient.sum(axis=0),
            ]
            for index, (parameter, gradient) in enumerate(zip(parameters, gradients)):
                first_moments[index] = beta1 * first_moments[index] + (1 - beta1) * gradient
                second_moments[index] = beta2 * second_moments[index] + (1 - beta2) * gradient**2
                m_hat = first_moments[index] / (1 - beta1**epoch)
                v_hat = second_moments[index] / (1 - beta2**epoch)
                parameter -= self.learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)

    def score(self, x: np.ndarray) -> np.ndarray:
        return np.mean((x - self.reconstruct(x)) ** 2, axis=1)


# PCA + MD: learn the basis and covariance on the training set. The
# quadratic form below returns the squared Mahalanobis distance.
class PCAMahalanobis:
    def __init__(self, components: int = 2) -> None:
        self.components = components
        self.center = np.empty(0)
        self.basis = np.empty((0, 0))
        self.pc_mean = np.empty(0)
        self.pc_inverse_covariance = np.empty((0, 0))

    def fit(self, values: np.ndarray) -> None:
        self.center = values.mean(axis=0)
        _, _, vt = np.linalg.svd(values - self.center, full_matrices=False)
        self.basis = vt[: self.components]
        projected = (values - self.center) @ self.basis.T
        self.pc_mean = projected.mean(axis=0)
        self.pc_inverse_covariance = np.linalg.pinv(np.cov(projected, rowvar=False))

    def score(self, values: np.ndarray) -> np.ndarray:
        projected = (values - self.center) @ self.basis.T
        centered = projected - self.pc_mean
        return np.einsum("ij,jk,ik->i", centered, self.pc_inverse_covariance, centered)


# FCM uses fuzzy membership weights to fit the centers, then scores each
# record by its distance to the closest center, as in the K-means baseline.
class FuzzyCMeans:
    def __init__(self, clusters: int = 2, fuzziness: float = 2.0, seed: int = SEED) -> None:
        self.clusters = clusters
        self.fuzziness = fuzziness
        self.rng = np.random.default_rng(seed)
        self.centers = np.empty((0, 0))

    def fit(self, values: np.ndarray) -> None:
        membership = self.rng.random((len(values), self.clusters))
        membership /= membership.sum(axis=1, keepdims=True)
        for _ in range(500):
            weights = membership**self.fuzziness
            centers = (weights.T @ values) / np.maximum(weights.sum(axis=0)[:, None], 1e-12)
            distances = np.sqrt(((values[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
            distances = np.maximum(distances, 1e-12)
            ratio = (distances[:, :, None] / distances[:, None, :]) ** (2.0 / (self.fuzziness - 1.0))
            updated = 1.0 / ratio.sum(axis=2)
            if np.max(np.abs(updated - membership)) < 1e-8:
                membership = updated
                break
            membership = updated
        self.centers = centers

    def score(self, values: np.ndarray) -> np.ndarray:
        distances = np.sqrt(((values[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2))
        return distances.min(axis=1)


def project_capped_simplex(values: np.ndarray, cap: float) -> np.ndarray:
    # Find the common shift that makes the clipped OCSVM weights sum to one.
    lower = float(np.min(values) - cap)
    upper = float(np.max(values))
    for _ in range(80):
        middle = (lower + upper) / 2.0
        projected = np.clip(values - middle, 0.0, cap)
        if projected.sum() > 1.0:
            lower = middle
        else:
            upper = middle
    projected = np.clip(values - upper, 0.0, cap)
    projected /= projected.sum()
    return projected


class OneClassSVMRBF:
    """Deterministic RBF one-class SVM dual solved by projected gradient."""

    def __init__(self, nu: float = 0.05, gamma: float = 0.25) -> None:
        self.nu = nu
        self.gamma = gamma
        self.train = np.empty((0, 0))
        self.alpha = np.empty(0)

    def kernel(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        squared = ((left[:, None, :] - right[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-self.gamma * squared)

    def fit(self, values: np.ndarray) -> None:
        self.train = values.copy()
        kernel = self.kernel(values, values)
        cap = 1.0 / (self.nu * len(values))
        alpha = np.full(len(values), 1.0 / len(values))
        lipschitz = max(float(np.linalg.eigvalsh(kernel)[-1]), 1e-12)
        step = 1.0 / lipschitz
        accelerated = alpha.copy()
        momentum = 1.0
        for _ in range(3000):
            updated = project_capped_simplex(accelerated - step * (kernel @ accelerated), cap)
            if np.max(np.abs(updated - alpha)) < 1e-10:
                alpha = updated
                break
            next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum**2)) / 2.0
            accelerated = updated + ((momentum - 1.0) / next_momentum) * (updated - alpha)
            alpha = updated
            momentum = next_momentum
        self.alpha = alpha

    def score(self, values: np.ndarray) -> np.ndarray:
        # Smaller weighted similarity means more anomalous; negate it so that
        # every method follows the common higher-score-is-more-abnormal rule.
        return -(self.kernel(values, self.train) @ self.alpha)


# kNN averages distances to the k nearest training records. Exclude a
# record from its own neighborhood only when computing training scores.
class KNNDistance:
    def __init__(self, neighbors: int = 5) -> None:
        self.neighbors = neighbors
        self.train = np.empty((0, 0))

    def fit(self, values: np.ndarray) -> None:
        self.train = values.copy()

    def score(self, values: np.ndarray) -> np.ndarray:
        distances = np.sqrt(((values[:, None, :] - self.train[None, :, :]) ** 2).sum(axis=2))
        return np.partition(distances, self.neighbors - 1, axis=1)[:, : self.neighbors].mean(axis=1)

    def training_score(self) -> np.ndarray:
        distances = np.sqrt(((self.train[:, None, :] - self.train[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(distances, np.inf)
        return np.partition(distances, self.neighbors - 1, axis=1)[:, : self.neighbors].mean(axis=1)


class LOFDistance(LocalOutlierFactorNumpy):
    def training_score(self) -> np.ndarray:
        distances = np.sqrt(((self.train[:, None, :] - self.train[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(distances, np.inf)
        neighbors = np.argpartition(distances, self.neighbors, axis=1)[:, : self.neighbors]
        neighbor_distances = np.take_along_axis(distances, neighbors, axis=1)
        reach = np.maximum(neighbor_distances, self.train_k_distance[neighbors])
        query_lrd = 1.0 / np.maximum(reach.mean(axis=1), 1e-12)
        return self.train_lrd[neighbors].mean(axis=1) / query_lrd


def forest(m,x):
 # Same individual trees, splits, path statistic and summation order as the original implementation.
 def block(xx):
  out=np.empty((len(xx),len(m.forest)));rows=np.arange(len(xx))
  def walk(node,rr,depth,j):
   if not len(rr):return
   if node[0]=='leaf':out[rr,j]=depth+isolation_c(node[1]);return
   _,c,s,l,r=node;left=xx[rr,c]<s;walk(l,rr[left],depth+1,j);walk(r,rr[~left],depth+1,j)
  for j,node in enumerate(m.forest):walk(node,rows,0,j)
  return np.power(2.,-out.mean(axis=1)/isolation_c(m.sample_size))
 return np.concatenate([block(x[i:i+8192]) for i in range(0,len(x),8192)])

def models(dim):
    """Only the autoencoder input and output widths depend on the dataset."""
    # Table 6 settings. The caller fits a fresh set of models per fold;
    # compare.py handles validation and threshold selection separately.
    return [
        ('Neural autoencoder',NumpyAutoencoder(hidden=2,epochs=2500,learning_rate=.01,seed=SEED,dim=dim)),
        ('PCA + Mahalanobis distance',PCAMahalanobis(components=2)),
        ('Fuzzy C-means',FuzzyCMeans(clusters=2,fuzziness=2.,seed=SEED)),
        ('One-class SVM',OneClassSVMRBF(nu=.05,gamma=.25)),
        ('Isolation Forest',IsolationForestNumpy(trees=100,sample_size=128,seed=SEED)),
        ('kNN distance',KNNDistance(neighbors=5)),
        ('K-means distance',KMeansDistance(clusters=3,seed=SEED)),
        ('Local Outlier Factor',LOFDistance(neighbors=20))]
