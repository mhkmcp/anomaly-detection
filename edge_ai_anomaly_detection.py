"""
Edge AI Anomaly Detection System
==================================
Dataset : UCI Human Activity Recognition (HAR) Using Smartphones
Architecture:
[Sensor Data] → [Data Loader] → [Preprocessor] → [Feature Extractor]
    ↓
[Autoencoder Model] → [Anomaly Scorer] → [Threshold Engine]
    ↓
[Activity Classifier] → [Alert Generator] → [Visualizer / Report]

Normal classes  : WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS
Anomaly classes : SITTING, STANDING, LAYING  (treated as anomalies for demo)

"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_curve, roc_curve,
    ConfusionMatrixDisplay
)
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from tensorflow.keras.optimizers import Adam

import hashlib
import math

# ─── Bloom Filter ─────────────────────────────────────────────────────────────

class BloomFilter:
    """
    Space-efficient probabilistic set membership structure for edge devices.

    Roles in this pipeline
    ----------------------
    1. Anomaly pre-screen  – index known-anomalous fingerprints from training
       data so test samples can be fast-path checked *before* running the full
       (expensive) autoencoder inference.
    2. Alert deduplication – suppress repeated (subject, activity) alerts
       during the alert-generation phase.

    Guarantees
    ----------
    - False negatives : impossible  (if item was added, check always returns True)
    - False positives : bounded by `false_positive_rate` at construction
    - Time complexity : O(k) for add / check  (k = number of hash functions)
    - Memory          : ≈ 1.44 × capacity × log₂(1/fpr) bits
    """

    def __init__(self, capacity: int = 10_000, false_positive_rate: float = 0.01):
        self.capacity            = capacity
        self.false_positive_rate = false_positive_rate
        self.size                = self._optimal_size(capacity, false_positive_rate)
        self.hash_count          = self._optimal_hash_count(self.size, capacity)
        self.bit_array           = bytearray(math.ceil(self.size / 8))
        self._count              = 0

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _optimal_size(n: int, p: float) -> int:
        """Optimal bit-array length  m = -n·ln(p) / (ln 2)²"""
        return int(-n * math.log(p) / (math.log(2) ** 2))

    @staticmethod
    def _optimal_hash_count(m: int, n: int) -> int:
        """Optimal number of hash functions  k = (m/n)·ln 2"""
        return max(1, int((m / n) * math.log(2)))

    def _get_bit(self, pos: int) -> bool:
        return bool(self.bit_array[pos // 8] & (1 << (pos % 8)))

    def _set_bit(self, pos: int):
        self.bit_array[pos // 8] |= (1 << (pos % 8))

    def _hashes(self, item: str):
        """Yield k independent bit positions for `item`."""
        for seed in range(self.hash_count):
            digest = hashlib.md5(f"{seed}:{item}".encode()).hexdigest()
            yield int(digest, 16) % self.size

    # ── Public API ────────────────────────────────────────────────────────────

    def add(self, item: str):
        """Insert `item` into the filter."""
        for pos in self._hashes(item):
            self._set_bit(pos)
        self._count += 1

    def check(self, item: str) -> bool:
        """
        Return True  → item is *probably* in the set (possible false positive).
        Return False → item is *definitely* not in the set.
        """
        return all(self._get_bit(pos) for pos in self._hashes(item))

    @staticmethod
    def fingerprint(x: np.ndarray, precision: int = 2) -> str:
        """
        Convert a feature vector to a fixed-precision hex string key.
        Quantising to `precision` decimal places makes fingerprints robust
        to floating-point noise while keeping similar samples distinct.
        """
        return np.round(x, precision).astype(np.float32).tobytes().hex()

    def stats(self) -> dict:
        """Return a dictionary of filter diagnostics."""
        filled = sum(bin(b).count("1") for b in self.bit_array)
        return {
            "capacity":             self.capacity,
            "items_added":          self._count,
            "bit_array_size_bits":  self.size,
            "hash_functions":       self.hash_count,
            "fill_ratio":           round(filled / self.size, 4),
            "memory_kb":            round(len(self.bit_array) / 1024, 3),
            "false_positive_rate":  self.false_positive_rate,
        }



warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")


# ─── Paths ───
# # ─── Paths ────────────────────────────────────────────────────────────────────
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# TRAIN_DIR = os.path.join(BASE_DIR, "train")
# TEST_DIR  = os.path.join(BASE_DIR, "test")

import os

# BASE_DIR = "/UCI HAR Dataset"
BASE_DIR = "UCI_HAR_Dataset"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR  = os.path.join(BASE_DIR, "test")


ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}

# Activities considered "normal" for the anomaly detector
NORMAL_ACTIVITIES = {1, 2, 3}   # Dynamic / locomotion
ANOMALY_ACTIVITIES = {4, 5, 6}  # Static / sedentary


# ─── 1. Data Loader ───────────────────────────────────────────────────────────

def load_dataset(split: str = "train") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load features, labels, and subject IDs for train or test split."""
    directory = TRAIN_DIR if split == "train" else TEST_DIR
    X = pd.read_csv(os.path.join(directory, f"X_{split}.txt"),
                    sep=r"\s+", header=None).values
    y = pd.read_csv(os.path.join(directory, f"y_{split}.txt"),
                    sep=r"\s+", header=None).values.ravel()
    subjects = pd.read_csv(os.path.join(directory, f"subject_{split}.txt"),
                           sep=r"\s+", header=None).values.ravel()
    return X, y, subjects


def load_inertial_signals(split: str = "train") -> np.ndarray:
    """Load raw inertial signals (9 channels × 128 time steps)."""
    directory = os.path.join(TRAIN_DIR if split == "train" else TEST_DIR,
                             "Inertial Signals")
    signal_names = [
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
        "total_acc_x", "total_acc_y", "total_acc_z",
    ]
    signals = []
    for name in signal_names:
        path = os.path.join(directory, f"{name}_{split}.txt")
        data = pd.read_csv(path, sep=r"\s+", header=None).values
        signals.append(data)          # shape: (n_samples, 128)
    # stack → (n_samples, 128, 9)
    return np.stack(signals, axis=-1)

# ─── 2. Preprocessor ──────────────────────────────────────────────────────────

class Preprocessor:
    """Fit on normal training data; transform any split."""


    def __init__(self):
        self.scaler = StandardScaler()
        self.pca    = PCA(n_components=50, random_state=42)

    def fit(self, X_normal: np.ndarray):
        X_scaled = self.scaler.fit_transform(X_normal)
        self.pca.fit(X_scaled)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(X))

    def fit_transform(self, X_normal: np.ndarray) -> np.ndarray:
        return self.fit(X_normal).transform(X_normal)

# ─── 3. Autoencoder (Edge-Lite) ───────────────────────────────────────────────

def build_autoencoder(input_dim: int, latent_dim: int = 16) -> Model:
    """
    Shallow autoencoder suited for edge deployment.
    Encoder compresses to a latent bottleneck; decoder reconstructs.
    High reconstruction error  →  anomaly signal.
    """
    # ── Encoder ──
    inp  = layers.Input(shape=(input_dim,), name="input")
    x    = layers.Dense(64, activation="relu", name="enc_1")(inp)
    x    = layers.BatchNormalization()(x)
    x    = layers.Dense(32, activation="relu", name="enc_2")(x)
    code = layers.Dense(latent_dim, activation="linear", name="latent")(x)

    # ── Decoder ──
    x   = layers.Dense(32, activation="relu", name="dec_1")(code)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dense(64, activation="relu", name="dec_2")(x)
    out = layers.Dense(input_dim, activation="linear", name="output")(x)

    model = Model(inp, out, name="EdgeAutoencoder")
    model.compile(optimizer=Adam(1e-3), loss="mse")
    return model


def compute_reconstruction_error(model: Model, X: np.ndarray) -> np.ndarray:
    """Mean squared reconstruction error per sample."""
    X_hat = model.predict(X, verbose=0)
    return np.mean(np.square(X - X_hat), axis=1)

# ─── 4. Threshold Engine ──────────────────────────────────────────────────────

def compute_threshold(errors_normal: np.ndarray, percentile: float = 95.0) -> float:
    """
    Threshold = p-th percentile of reconstruction errors on normal (train) data.
    Samples above this threshold are flagged as anomalies.
    """
    return float(np.percentile(errors_normal, percentile))


def flag_anomalies(errors: np.ndarray, threshold: float) -> np.ndarray:
    """Return binary array: 1 = anomaly, 0 = normal."""
    return (errors > threshold).astype(int)

# ─── 5. Bloom Filter Utilities ────────────────────────────────────────────────

def build_anomaly_bloom_filter(X_anomaly: np.ndarray,
                                capacity: int = None,
                                false_positive_rate: float = 0.01) -> BloomFilter:
    """
    Populate a Bloom Filter with fingerprints of known anomalous patterns
    from the training set.

    At inference time this gives an O(k) fast-path check: if the Bloom Filter
    returns False the sample is *definitely* normal and the autoencoder can be
    skipped entirely, saving compute on resource-constrained edge devices.
    """
    if capacity is None:
        capacity = max(len(X_anomaly) + 500, 1000)
    bf = BloomFilter(capacity=capacity, false_positive_rate=false_positive_rate)
    for x in X_anomaly:
        bf.add(BloomFilter.fingerprint(x))
    return bf


def bloom_prescreen(bf: BloomFilter, X: np.ndarray) -> np.ndarray:
    """
    Fast first-pass filter using the Bloom Filter.

    Returns a boolean mask — True = Bloom hit (probable anomaly).
    Samples with False are *definite* non-members; they can skip the autoencoder.

    Note: the filter was trained on quantised training anomalies. Novel anomaly
    patterns at test time may be missed (fingerprint mismatch), so the
    autoencoder remains the primary detector; this is purely a speed-up layer.
    """
    return np.array([bf.check(BloomFilter.fingerprint(x)) for x in X])

# ─── 6. Isolation Forest (Baseline Comparator) ────────────────────────────────

def train_isolation_forest(X_normal: np.ndarray) -> IsolationForest:
    clf = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    clf.fit(X_normal)
    return clf

def predict_isolation_forest(clf: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Convert IsolationForest output (-1/1) to (1/0) anomaly flags."""
    preds = clf.predict(X)           # -1 anomaly, +1 normal
    return (preds == -1).astype(int)

# ─── 7. Evaluator ─────────────────────────────────────────────────────────────

def make_binary_ground_truth(y: np.ndarray) -> np.ndarray:
    """1 = anomaly (static), 0 = normal (dynamic)."""
    return np.isin(y, list(ANOMALY_ACTIVITIES)).astype(int)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray,
             scores: np.ndarray, model_name: str):
    print(f"\n{'='*55}")
    print(f"  {model_name}")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred,
                                 target_names=["Normal", "Anomaly"]))
    auc = roc_auc_score(y_true, scores)
    print(f"  ROC-AUC : {auc:.4f}")
    return auc

# ─── 8. Visualiser ────────────────────────────────────────────────────────────

def plot_all(results: dict, output_path: str):
    """Single figure with multiple sub-panels."""
    fig = plt.figure(figsize=(20, 28))
    fig.suptitle("Edge AI Anomaly Detection System\nUCI HAR Dataset",
                 fontsize=18, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(5, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Panel 1 : Activity distribution ──────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    y_all = results["y_all"]
    labels, counts = np.unique(y_all, return_counts=True)
    colors = ["#4CAF50" if l in NORMAL_ACTIVITIES else "#F44336"
              for l in labels]
    ax1.bar([ACTIVITY_LABELS[l] for l in labels], counts, color=colors)
    ax1.set_title("Activity Distribution", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Count")
    ax1.tick_params(axis="x", rotation=35)
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(color="#4CAF50", label="Normal"),
                         Patch(color="#F44336", label="Anomaly")])

    # ── Panel 2 : Autoencoder training loss ──────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    history = results["history"]
    ax2.plot(history.history["loss"],      label="Train Loss", color="#2196F3")
    ax2.plot(history.history["val_loss"],  label="Val Loss",   color="#FF9800")
    ax2.set_title("Autoencoder Training Loss", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # ── Panel 3 : Reconstruction error distribution ───────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    errors  = results["errors_test"]
    y_bin   = results["y_bin_test"]
    thresh  = results["threshold"]
    ax3.hist(errors[y_bin == 0], bins=60, alpha=0.6, color="#4CAF50", label="Normal")
    ax3.hist(errors[y_bin == 1], bins=60, alpha=0.6, color="#F44336", label="Anomaly")
    ax3.axvline(thresh, color="black", linestyle="--", linewidth=2,
                label=f"Threshold={thresh:.4f}")
    ax3.set_title("Reconstruction Error Distribution", fontsize=12, fontweight="bold")
    ax3.set_xlabel("MSE")
    ax3.set_ylabel("Frequency")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # ── Panel 4 : ROC Curve ───────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    for name, scores, color in [
        ("Autoencoder",      results["ae_scores"],  "#2196F3"),
        ("Isolation Forest", results["if_scores"],  "#9C27B0"),
    ]:
        fpr, tpr, _ = roc_curve(y_bin, scores)
        auc = roc_auc_score(y_bin, scores)
        ax4.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)
    ax4.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax4.set_title("ROC Curve", fontsize=12, fontweight="bold")
    ax4.set_xlabel("FPR")
    ax4.set_ylabel("TPR")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # ── Panel 5 : Precision-Recall Curve ─────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    for name, scores, color in [
        ("Autoencoder",      results["ae_scores"],  "#2196F3"),
        ("Isolation Forest", results["if_scores"],  "#9C27B0"),
    ]:
        prec, rec, _ = precision_recall_curve(y_bin, scores)
        ax5.plot(rec, prec, label=name, color=color, lw=2)
    ax5.set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
    ax5.set_xlabel("Recall")
    ax5.set_ylabel("Precision")
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # ── Panel 6 : Confusion Matrix (Autoencoder) ──────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    cm = confusion_matrix(y_bin, results["ae_preds"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomaly"])
    disp.plot(ax=ax6, colorbar=False, cmap="Blues")
    ax6.set_title("Confusion Matrix – Autoencoder", fontsize=12, fontweight="bold")

    # ── Panel 7 : PCA 2D scatter (test set) ───────────────────────────────────
    ax7 = fig.add_subplot(gs[2, :2])
    pca2 = PCA(n_components=2, random_state=42)
    X_2d = pca2.fit_transform(results["X_test_raw"])
    scatter_c = ["#4CAF50" if b == 0 else "#F44336" for b in y_bin]
    ax7.scatter(X_2d[:, 0], X_2d[:, 1], c=scatter_c, alpha=0.4, s=8)
    ax7.set_title("PCA 2D – Normal vs Anomaly (Test Set)",
                  fontsize=12, fontweight="bold")
    ax7.set_xlabel("PC1")
    ax7.set_ylabel("PC2")
    from matplotlib.patches import Patch
    ax7.legend(handles=[Patch(color="#4CAF50", label="Normal"),
                         Patch(color="#F44336", label="Anomaly")])
    ax7.grid(True, alpha=0.2)

    # ── Panel 8 : Per-activity anomaly rate ───────────────────────────────────
    ax8 = fig.add_subplot(gs[2, 2])
    ae_preds = results["ae_preds"]
    y_test   = results["y_test"]
    act_rates = {}
    for act_id, act_name in ACTIVITY_LABELS.items():
        mask = (y_test == act_id)
        if mask.sum() > 0:
            act_rates[act_name] = ae_preds[mask].mean() * 100
    act_df = pd.DataFrame.from_dict(act_rates, orient="index", columns=["AnomalyRate%"])
    act_colors = ["#F44336" if i in ANOMALY_ACTIVITIES else "#4CAF50"
                  for i in ACTIVITY_LABELS.keys() if ACTIVITY_LABELS[i] in act_df.index]
    act_df["AnomalyRate%"].plot(kind="barh", ax=ax8, color=act_colors)
    ax8.set_title("Anomaly Rate per Activity", fontsize=12, fontweight="bold")
    ax8.set_xlabel("Detected as Anomaly (%)")
    ax8.grid(True, alpha=0.3, axis="x")

    # ── Panel 9 : Reconstruction error per activity (box) ─────────────────────
    ax9 = fig.add_subplot(gs[3, :])
    act_errors = [errors[y_test == act_id] for act_id in ACTIVITY_LABELS.keys()]
    bp = ax9.boxplot(act_errors,
                     labels=[ACTIVITY_LABELS[i] for i in ACTIVITY_LABELS],
                     patch_artist=True, notch=False)
    box_colors = ["#4CAF50" if i in NORMAL_ACTIVITIES else "#F44336"
                  for i in ACTIVITY_LABELS.keys()]
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax9.axhline(thresh, color="black", linestyle="--", linewidth=2,
                label=f"Threshold = {thresh:.4f}")
    ax9.set_title("Reconstruction Error per Activity",
                  fontsize=12, fontweight="bold")
    ax9.set_ylabel("MSE")
    ax9.legend()
    ax9.grid(True, alpha=0.3, axis="y")
    ax9.tick_params(axis="x", rotation=15)

    # ── Panel 10 : Bloom Filter diagnostics ───────────────────────────────────
    ax10 = fig.add_subplot(gs[4, :])
    ax10.axis("off")
    bf_stats = results.get("bloom_stats", {})
    if bf_stats:
        bloom_hits   = results["bloom_hits"]
        bloom_hit_tp = int(np.sum((bloom_hits == 1) & (y_bin == 1)))
        bloom_hit_fp = int(np.sum((bloom_hits == 1) & (y_bin == 0)))
        bloom_miss   = int(np.sum(bloom_hits == 0))

        table_data = [
            ["Capacity (indexed anomalies)", f"{bf_stats['capacity']:,}"],
            ["Items added",                  f"{bf_stats['items_added']:,}"],
            ["Hash functions (k)",           f"{bf_stats['hash_functions']}"],
            ["Bit-array size",               f"{bf_stats['bit_array_size_bits']:,} bits"],
            ["Memory footprint",             f"{bf_stats['memory_kb']:.3f} KB"],
            ["Fill ratio",                   f"{bf_stats['fill_ratio']:.1%}"],
            ["Target false-positive rate",   f"{bf_stats['false_positive_rate']:.1%}"],
            ["Test-set Bloom hits",          f"{bloom_hits.sum():,} / {len(bloom_hits):,} "
                                             f"({bloom_hits.mean()*100:.1f}%)"],
            ["  ↳ True  positives (TP)",     f"{bloom_hit_tp:,}"],
            ["  ↳ False positives (FP)",     f"{bloom_hit_fp:,}"],
            ["Definite misses (skip AE)",     f"{bloom_miss:,}"],
        ]
        table = ax10.table(
            cellText=table_data,
            colLabels=["Bloom Filter Metric", "Value"],
            cellLoc="left", loc="center",
            bbox=[0.05, 0.0, 0.9, 1.0],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#1565C0")
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#E3F2FD")
        ax10.set_title("Bloom Filter – Anomaly Pre-screen Diagnostics",
                       fontsize=12, fontweight="bold", pad=12)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Plot saved → {output_path}")

# ─── 9. Alert Generator ───────────────────────────────────────────────────────

def generate_alerts(y_test: np.ndarray, ae_preds: np.ndarray,
                    errors: np.ndarray, subjects: np.ndarray,
                    n_top: int = 10):
    """
    Print the top-N highest-error anomalous samples as edge-device alerts.
    A Bloom Filter deduplicates (subject, activity) pairs so that the same
    subject performing the same anomalous activity does not flood the log.
    """
    print(f"\n{'='*65}")
    print(f"  ALERT GENERATOR  –  Top {n_top} Anomalous Events")
    print(f"{'='*65}")
    anomaly_idx = np.where(ae_preds == 1)[0]
    if len(anomaly_idx) == 0:
        print("  No anomalies detected.")
        return

    top_idx = anomaly_idx[np.argsort(errors[anomaly_idx])[::-1][:n_top]]

    # Bloom Filter for (subject, activity) deduplication — no repeat alerts
    seen_bf = BloomFilter(capacity=1000, false_positive_rate=0.001)

    print(f"  {'#':<4} {'Sample':>8} {'Subject':>9} {'Activity':<22} "
          f"{'Error':>10}  {'Status'}")
    print(f"  {'-'*70}")
    rank = 1
    for idx in top_idx:
        act    = ACTIVITY_LABELS.get(int(y_test[idx]), "UNKNOWN")
        key    = f"subj{subjects[idx]}:{act}"
        status = "DUPLICATE – suppressed" if seen_bf.check(key) else "NEW ALERT"
        if not seen_bf.check(key):
            seen_bf.add(key)
        print(f"  {rank:<4} {idx:>8} {subjects[idx]:>9} {act:<22} "
              f"{errors[idx]:>10.5f}  {status}")
        rank += 1

# ─── 10. Edge Optimization Report ────────────────────────────────────────────

def edge_optimization_report(model: Model, bloom_filter: BloomFilter = None):
    """Summarize model size, estimate edge suitability, and report Bloom Filter stats."""
    trainable_params = sum(
        np.prod(w.shape) for w in model.trainable_weights
    )
    total_params = model.count_params()
    size_kb = total_params * 4 / 1024   # float32 bytes → KB

    print(f"\n{'='*55}")
    print("  EDGE DEPLOYMENT PROFILE")
    print(f"{'='*55}")
    print(f"  Trainable parameters : {trainable_params:,}")
    print(f"  Total parameters     : {total_params:,}")
    print(f"  Estimated size (FP32): {size_kb:.1f} KB")
    print(f"  Input dimension      : {model.input_shape[1]}")
    print(f"  Latent dimension     : {model.get_layer('latent').units}")
    print(f"  Suitable for MCU     : {'Yes ✓' if size_kb < 512 else 'Consider quantisation'}")
    print(f"  TFLite conversion    : Recommended for Cortex-M / RPi deployment")

    if bloom_filter is not None:
        s = bloom_filter.stats()
        print(f"\n  ── Bloom Filter (Anomaly Pre-screen) ──────────────────")
        print(f"  Capacity (anomaly fingerprints) : {s['capacity']:,}")
        print(f"  Items indexed                   : {s['items_added']:,}")
        print(f"  Hash functions  (k)             : {s['hash_functions']}")
        print(f"  Bit-array size                  : {s['bit_array_size_bits']:,} bits")
        print(f"  Memory footprint                : {s['memory_kb']:.3f} KB")
        print(f"  Fill ratio                      : {s['fill_ratio']:.1%}")
        print(f"  Target false-positive rate      : {s['false_positive_rate']:.1%}")
        total_mem = size_kb + s["memory_kb"]
        print(f"\n  Combined edge footprint (AE + BF): {total_mem:.1f} KB")

# ─── Main Pipeline ────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 55)
    print("  Edge AI Anomaly Detection System")
    print("  UCI Human Activity Recognition Dataset")
    print("=" * 55)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n[1/8] Loading dataset …")
    X_train, y_train, subj_train = load_dataset("train")
    X_test,  y_test,  subj_test  = load_dataset("test")
    print(f"  Train : {X_train.shape}  |  Test : {X_test.shape}")

    # ── Ground-truth binary labels ─────────────────────────────────────────────
    y_bin_train = make_binary_ground_truth(y_train)
    y_bin_test  = make_binary_ground_truth(y_test)
    print(f"  Normal (train): {(y_bin_train==0).sum()}  "
          f"| Anomaly (train): {(y_bin_train==1).sum()}")
    print(f"  Normal (test) : {(y_bin_test==0).sum()}   "
          f"| Anomaly (test) : {(y_bin_test==1).sum()}")

    # ── Preprocess ────────────────────────────────────────────────────────────
    print("\n[2/8] Preprocessing (StandardScaler + PCA-50) …")
    X_normal_train   = X_train[y_bin_train == 0]
    X_anomaly_train  = X_train[y_bin_train == 1]
    prep = Preprocessor()
    X_normal_pp  = prep.fit_transform(X_normal_train)
    X_anomaly_pp = prep.transform(X_anomaly_train)
    X_train_pp   = prep.transform(X_train)
    X_test_pp    = prep.transform(X_test)
    print(f"  Reduced dimension : {X_train_pp.shape[1]}")

    # ── Bloom Filter ──────────────────────────────────────────────────────────
    print("\n[3/8] Building Bloom Filter from training anomaly fingerprints …")
    anomaly_bf = build_anomaly_bloom_filter(X_anomaly_pp, false_positive_rate=0.01)
    bf_s = anomaly_bf.stats()
    print(f"  Indexed  : {bf_s['items_added']:,} anomaly fingerprints")
    print(f"  Memory   : {bf_s['memory_kb']:.2f} KB  |  "
          f"Hash funcs : {bf_s['hash_functions']}  |  "
          f"Fill ratio : {bf_s['fill_ratio']:.1%}")

    print("\n  Bloom Filter pre-screen on test set …")
    bloom_hits = bloom_prescreen(anomaly_bf, X_test_pp)
    definite_normal = int((~bloom_hits).sum())
    print(f"  Bloom hits      : {bloom_hits.sum():,} / {len(bloom_hits):,} "
          f"({bloom_hits.mean()*100:.1f}%  flagged as probable anomalies)")
    print(f"  Definite misses : {definite_normal:,}  "
          f"(these samples can safely skip the autoencoder on device)")

    # ── Autoencoder ───────────────────────────────────────────────────────────
    print("\n[4/8] Building & training Autoencoder …")
    ae = build_autoencoder(input_dim=X_normal_pp.shape[1], latent_dim=16)
    ae.summary()

    es    = callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                    restore_best_weights=True)
    lr_cb = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                        patience=5, verbose=0)
    history = ae.fit(
        X_normal_pp, X_normal_pp,
        epochs=100,
        batch_size=256,
        validation_split=0.15,
        callbacks=[es, lr_cb],
        verbose=1,
    )

    # ── Threshold ──────────────────────────────────────────────────────────────
    print("\n[5/8] Computing anomaly threshold …")
    errors_normal_train = compute_reconstruction_error(ae, X_normal_pp)
    threshold = compute_threshold(errors_normal_train, percentile=95.0)
    print(f"  Threshold (95th pct on normal train) : {threshold:.6f}")

    # ── Score test set ─────────────────────────────────────────────────────────
    errors_test = compute_reconstruction_error(ae, X_test_pp)
    ae_preds    = flag_anomalies(errors_test, threshold)

    # ── Isolation Forest (baseline) ───────────────────────────────────────────
    print("\n[6/8] Training Isolation Forest baseline …")
    iso = train_isolation_forest(X_normal_pp)
    if_preds  = predict_isolation_forest(iso, X_test_pp)
    if_scores = -iso.score_samples(X_test_pp)   # higher = more anomalous

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\n[7/8] Evaluating …")
    ae_auc = evaluate(y_bin_test, ae_preds, errors_test,  "Autoencoder")
    if_auc = evaluate(y_bin_test, if_preds, if_scores,    "Isolation Forest")

    # ── Alerts ────────────────────────────────────────────────────────────────
    generate_alerts(y_test, ae_preds, errors_test, subj_test, n_top=10)

    # ── Edge profile ──────────────────────────────────────────────────────────
    edge_optimization_report(ae, bloom_filter=anomaly_bf)

    # ── Visualise ─────────────────────────────────────────────────────────────
    print("\n[8/8] Generating visualisations …")
    results = {
        "y_all":        np.concatenate([y_train, y_test]),
        "y_test":       y_test,
        "y_bin_test":   y_bin_test,
        "X_test_raw":   X_test,
        "errors_test":  errors_test,
        "threshold":    threshold,
        "ae_preds":     ae_preds,
        "ae_scores":    errors_test,
        "if_scores":    if_scores,
        "history":      history,
        "bloom_hits":   bloom_hits,
        "bloom_stats":  anomaly_bf.stats(),
    }
    # out_path = os.path.join(BASE_DIR, "edge_ai_anomaly_detection_results.png")
    out_path = os.path.join("edge_ai_anomaly_detection_results.png")
    plot_all(results, output_path=out_path)

    print("\n" + "=" * 55)
    print(f"  Autoencoder ROC-AUC     : {ae_auc:.4f}")
    print(f"  Isolation Forest ROC-AUC: {if_auc:.4f}")
    print(f"  Bloom Filter memory     : {anomaly_bf.stats()['memory_kb']:.2f} KB")
    print("  Pipeline complete.")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
