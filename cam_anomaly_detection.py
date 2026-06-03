"""
Run-time Anomaly Detection for Trustworthy Edge AI
Using a CAM-Based Hardware Root of Trust
=========================================================
Dataset     : UCI Human Activity Recognition (HAR) – 561 pre-extracted features
Model       : Lightweight MLP (TensorFlow/Keras) – edge AI activity classifier
              trained on ALL 6 activities, then monitored at runtime.

Anomaly Detection System
  A. CAM-based fingerprint matching (exact + Hamming distance)
  B. Bloom-filter probabilistic lookup (hardware-friendly)
  C. Model integrity verification via block SHA-256 hashing

Runtime Feature Extraction (via Keras intermediate outputs):
  Input  → f1=mean(input),  f2=std(input)
  FC1    → f3=mean(act),    f4=sparsity (fraction of zeros after ReLU)
  FC2    → f5=max(act)
  Output → f6=top1_score,   f7=margin(top1-top2),  f8=entropy(softmax)

Binarization: each feature → 3-bit one-hot using percentile thresholds.
8 features × 3 bits = 24-bit fingerprint.

Enrollment: fingerprints from NORMAL activity inference only.
Detection: runtime fingerprint outside CAM → anomaly flag.

Anomaly scenarios:
  1. Natural distributional shift  : static activities (SITTING/STANDING/LAYING)
  2. Injected noise                : Gaussian noise, sensor fault, dist. shift
  3. Model tampering               : weight perturbation + hash mismatch
"""

import os, hashlib, math, struct, copy, warnings
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, callbacks
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATASET   = os.path.join(BASE_DIR,"UCI_HAR_Dataset")
TRAIN_DIR = os.path.join(DATASET, "train")
TEST_DIR  = os.path.join(DATASET, "test")
OUT_IMAGE = os.path.join(BASE_DIR, "cam_anomaly_detection_results.png")

ACTIVITY_LABELS = {
    1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS",
    4: "SITTING", 5: "STANDING", 6: "LAYING",
}
NORMAL_ACTIVITIES  = {1, 2, 3}   # dynamic locomotion → "trusted" behavior
ANOMALY_ACTIVITIES = {4, 5, 6}   # static postures → distributional anomaly

FEAT_NAMES = ["mean(input)", "std(input)",
              "mean(FC1)", "sparsity(FC1)", "max(FC2)",
              "top1_score", "margin", "entropy"]

# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADER
# ══════════════════════════════════════════════════════════════════════════════

def load_split(split: str):
    d = TRAIN_DIR if split == "train" else TEST_DIR
    X = pd.read_csv(os.path.join(d, f"X_{split}.txt"),
                    sep=r"\s+", header=None).values.astype(np.float32)
    y = pd.read_csv(os.path.join(d, f"y_{split}.txt"),
                    sep=r"\s+", header=None).values.ravel().astype(np.int32)
    s = pd.read_csv(os.path.join(d, f"subject_{split}.txt"),
                    sep=r"\s+", header=None).values.ravel()
    return X, y, s

# ══════════════════════════════════════════════════════════════════════════════
# 2. EDGE AI MLP (trained on ALL activities – this is the model being monitored)
# ══════════════════════════════════════════════════════════════════════════════

def build_edge_mlp(input_dim: int = 561, hidden1: int = 128,
                   hidden2: int = 64, num_classes: int = 6) -> Model:
    """3-layer MLP for activity classification. Named layers for easy hook access."""
    inp = layers.Input(shape=(input_dim,), name="input")
    h1  = layers.Dense(hidden1, name="fc1_dense")(inp)
    h1  = layers.BatchNormalization(name="fc1_bn")(h1)
    h1  = layers.Activation("relu", name="fc1_relu")(h1)
    h1  = layers.Dropout(0.3, name="fc1_drop")(h1)
    h2  = layers.Dense(hidden2, name="fc2_dense")(h1)
    h2  = layers.BatchNormalization(name="fc2_bn")(h2)
    h2  = layers.Activation("relu", name="fc2_relu")(h2)
    out = layers.Dense(num_classes, name="logits")(h2)
    return Model(inp, out, name="EdgeMLP")


def build_feature_extractor(model: Model) -> Model:
    """Multi-output model: returns (fc1_relu, fc2_relu, logits) in one pass."""
    return Model(
        inputs  = model.input,
        outputs = [model.get_layer("fc1_relu").output,
                   model.get_layer("fc2_relu").output,
                   model.get_layer("logits").output],
        name="FeatureExtractor",
    )


def train_mlp(model: Model, X: np.ndarray, y: np.ndarray,
              epochs: int = 100, batch_size: int = 256):
    model.compile(optimizer=Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    hist = model.fit(
        X, y - 1,   # 1-indexed → 0-indexed
        epochs=epochs, batch_size=batch_size,
        validation_split=0.15,
        callbacks=[
            callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                    restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                        patience=5, verbose=0),
        ],
        verbose=0,
    )
    return hist


def evaluate_mlp(model: Model, X: np.ndarray, y: np.ndarray, label: str = ""):
    logits = model.predict(X, verbose=0)
    preds  = logits.argmax(axis=1) + 1
    acc    = (preds == y).mean()
    print(f"  {label} Accuracy: {acc*100:.2f}%")
    tnames = [ACTIVITY_LABELS[k] for k in sorted(ACTIVITY_LABELS)]
    print(classification_report(y, preds, target_names=tnames, zero_division=0))
    return acc

# ══════════════════════════════════════════════════════════════════════════════
# 3. RUNTIME FEATURE EXTRACTOR (Keras intermediate outputs ≡ PyTorch hooks)
# ══════════════════════════════════════════════════════════════════════════════

class RuntimeFeatureExtractor:
    """
    Uses the multi-output FeatureExtractor model to capture activations
    from fc1_relu, fc2_relu and logits in a single forward pass.
    Computes 8 scalar monitoring features as specified in the proposal.
    """

    def __init__(self, model: Model):
        self.fe = build_feature_extractor(model)

    def extract(self, X: np.ndarray) -> np.ndarray:
        """X: (N, 561) → (N, 8) float32 feature matrix"""
        fc1, fc2, logits = self.fe.predict(X, verbose=0, batch_size=512)
        softmax  = tf.nn.softmax(logits).numpy()
        sorted_s = np.sort(softmax, axis=1)[:, ::-1]

        eps = 1e-9
        return np.stack([
            X.mean(axis=1),                                   # f1
            X.std(axis=1),                                    # f2
            fc1.mean(axis=1),                                 # f3
            (fc1 == 0).mean(axis=1),                          # f4 sparsity
            fc2.max(axis=1),                                  # f5
            sorted_s[:, 0],                                   # f6 top-1
            sorted_s[:, 0] - sorted_s[:, 1],                  # f7 margin
            -(softmax * np.log(softmax + eps)).sum(axis=1),   # f8 entropy
        ], axis=1).astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════════
# 4. FEATURE BINARIZER  (3-bit one-hot → 24-bit fingerprint)
# ══════════════════════════════════════════════════════════════════════════════

class FeatureBinarizer:
    """
    3-bit one-hot per feature using calibrated percentile thresholds.
    value < T_low  → [1,0,0]
    T_low ≤ v ≤ T_high → [0,1,0]
    value > T_high → [0,0,1]
    """

    def __init__(self, low_pct: float = 33.0, high_pct: float = 67.0):
        self.low_pct  = low_pct
        self.high_pct = high_pct
        self.t_low:  np.ndarray = None
        self.t_high: np.ndarray = None

    def fit(self, features: np.ndarray):
        self.t_low  = np.percentile(features, self.low_pct,  axis=0)
        self.t_high = np.percentile(features, self.high_pct, axis=0)
        return self

    def binarize_batch(self, features: np.ndarray) -> np.ndarray:
        """(N, 8) → (N, 24) uint8"""
        N, F = features.shape
        bits = np.zeros((N, F * 3), dtype=np.uint8)
        for i in range(F):
            lo  = features[:, i] < self.t_low[i]
            hi  = features[:, i] > self.t_high[i]
            mid = ~lo & ~hi
            bits[:, i*3+0] = lo.astype(np.uint8)
            bits[:, i*3+1] = mid.astype(np.uint8)
            bits[:, i*3+2] = hi.astype(np.uint8)
        return bits

    def fingerprint_ints(self, features: np.ndarray) -> np.ndarray:
        bits = self.binarize_batch(features)
        return np.array(
            [int("".join(map(str, row.tolist())), 2) for row in bits],
            dtype=np.int64,
        )

# ══════════════════════════════════════════════════════════════════════════════
# 5A. CAM – Content Addressable Memory
# ══════════════════════════════════════════════════════════════════════════════

def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class CAMStore:
    """
    Trusted 24-bit fingerprint store.
    Anomaly score = minimum Hamming distance to any enrolled pattern.
    Threshold: distance > H → anomaly.
    """

    def __init__(self, hamming_threshold: int = 2):
        self.threshold = hamming_threshold
        self._patterns: set = set()
        self._pat_list: List[int] = []

    def enroll(self, fingerprints: np.ndarray):
        for fp in fingerprints.tolist():
            fp_i = int(fp)
            if fp_i not in self._patterns:
                self._patterns.add(fp_i)
                self._pat_list.append(fp_i)
        print(f"  CAM enrolled {len(self._patterns):,} unique patterns "
              f"from {len(fingerprints):,} samples")

    def min_dist(self, fp: int) -> int:
        if not self._pat_list:
            return 24
        return min(hamming(fp, p) for p in self._pat_list)

    def batch_detect(self, fps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (anomaly_flags, min_distances). flag=1 → anomaly."""
        flags, dists = [], []
        for fp in fps.tolist():
            d = self.min_dist(int(fp))
            dists.append(d)
            flags.append(1 if d > self.threshold else 0)
        return (np.array(flags, dtype=np.int32),
                np.array(dists, dtype=np.int32))

# ══════════════════════════════════════════════════════════════════════════════
# 5B. BLOOM FILTER – Probabilistic lookup alternative
# ══════════════════════════════════════════════════════════════════════════════

class BloomFilter:
    """
    Space-efficient probabilistic membership test.
    Hardware-friendly: k hash computations + bit-array reads.
    False positives possible; false negatives impossible.
    """

    def __init__(self, capacity: int = 50_000, fp_rate: float = 0.001):
        m = math.ceil(-capacity * math.log(fp_rate) / (math.log(2) ** 2))
        k = max(1, round((m / capacity) * math.log(2)))
        self.m     = m
        self.k     = k
        self._bits = np.zeros(m, dtype=bool)
        print(f"  BloomFilter: m={m:,} bits ({m/8/1024:.1f} KB), k={k} hash funcs")

    def _pos(self, v: int) -> List[int]:
        return [int.from_bytes(
                    hashlib.md5(struct.pack(">QI", v, s)).digest()[:4], "big"
                ) % self.m
                for s in range(self.k)]

    def add(self, v: int):
        for p in self._pos(v):
            self._bits[p] = True

    def enroll(self, fps: np.ndarray):
        for fp in fps.tolist():
            self.add(int(fp))
        print(f"  BloomFilter enrolled {len(fps):,} fingerprints")

    def contains(self, v: int) -> bool:
        return all(self._bits[p] for p in self._pos(v))

    def batch_detect(self, fps: np.ndarray) -> np.ndarray:
        return np.array([0 if self.contains(int(fp)) else 1
                         for fp in fps.tolist()], dtype=np.int32)

# ══════════════════════════════════════════════════════════════════════════════
# 5C. MODEL INTEGRITY VERIFIER – Block SHA-256 hashing (trainable weights only)
# ══════════════════════════════════════════════════════════════════════════════

class ModelIntegrityVerifier:
    """
    Hashes only Dense kernel+bias weights (skips BatchNorm entirely).
    BN gamma/beta could change across runs; kernels and biases are stable.
    Detects weight corruption or adversarial tampering.
    """

    def __init__(self, block_size: int = 64):
        self.block_size = block_size
        # list of (idx, truncated_hashes) keyed by position for stability
        self._hashes: List[List[str]] = []
        self._layer_names: List[str]  = []

    def _hash(self, block: np.ndarray) -> str:
        return hashlib.sha256(
            block.astype(np.float32).tobytes()
        ).hexdigest()[:16]

    def _dense_weights(self, model: Model):
        """Yield (layer_name, weight_array) for Dense kernel+bias only."""
        for layer in model.layers:
            if isinstance(layer, layers.Dense):
                for w in layer.weights:
                    yield layer.name + "/" + w.name.split("/")[-1], w.numpy().ravel().astype(np.float32)

    def register(self, model: Model):
        self._hashes.clear()
        self._layer_names.clear()
        total = 0
        for name, flat in self._dense_weights(model):
            blocks = [flat[i:i+self.block_size]
                      for i in range(0, len(flat), self.block_size)]
            self._hashes.append([self._hash(b) for b in blocks])
            self._layer_names.append(name)
            total += len(blocks)
        print(f"  Integrity: {len(self._hashes)} Dense weight tensors, "
              f"{total:,} blocks (block_size={self.block_size})")

    def verify(self, model: Model) -> Tuple[bool, Dict[str, List[int]]]:
        tampered: Dict[str, List[int]] = {}
        for (name, flat), ref_hashes in zip(self._dense_weights(model), self._hashes):
            blocks = [flat[i:i+self.block_size]
                      for i in range(0, len(flat), self.block_size)]
            bad = [i for i, (b, ref)
                   in enumerate(zip(blocks, ref_hashes))
                   if self._hash(b) != ref]
            if bad:
                tampered[name] = bad
        return (len(tampered) == 0, tampered)

    def simulate_attack(self, model: Model,
                        noise_scale: float = 1.0,
                        fraction: float = 0.10) -> Model:
        """Deep-copy model and perturb a fraction of Dense weights."""
        model_c = keras.models.clone_model(model)
        model_c.set_weights(model.get_weights())
        dense_layers = [l for l in model_c.layers if isinstance(l, layers.Dense)]
        for dl in dense_layers:
            new_layer_w = []
            for w in dl.get_weights():
                flat      = w.ravel().copy()
                n_corrupt = max(1, int(len(flat) * fraction))
                idx       = np.random.choice(len(flat), n_corrupt, replace=False)
                flat[idx] += np.random.randn(n_corrupt).astype(flat.dtype) * noise_scale
                new_layer_w.append(flat.reshape(w.shape))
            dl.set_weights(new_layer_w)
        return model_c

# ══════════════════════════════════════════════════════════════════════════════
# 6. ANOMALY INJECTION SCENARIOS
# ══════════════════════════════════════════════════════════════════════════════

def inject_gaussian_noise(X: np.ndarray, scale: float = 1.0) -> np.ndarray:
    return (X + np.random.randn(*X.shape).astype(np.float32) * scale).clip(-3, 3)

def inject_sensor_fault(X: np.ndarray, fraction: float = 0.4) -> np.ndarray:
    X_f  = X.copy()
    cols = np.random.choice(X.shape[1], int(X.shape[1] * fraction), replace=False)
    X_f[:, cols] = 0.0   # stuck-at-zero fault
    return X_f

def inject_distribution_shift(X: np.ndarray, shift: float = 3.0) -> np.ndarray:
    return (X + shift).astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════════
# 7. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline():
    np.random.seed(42)
    tf.random.set_seed(42)

    print("\n" + "═"*64)
    print("  CAM-Based Hardware Root of Trust – Anomaly Detection")
    print("  UCI Human Activity Recognition Dataset  |  TensorFlow/Keras")
    print("═"*64)

    # ── Load ───────────────────────────────────────────────────────────────────
    print("\n[1/9] Loading UCI HAR dataset …")
    X_train, y_train, _ = load_split("train")
    X_test,  y_test,  _ = load_split("test")
    print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

    y_bin_train = np.isin(y_train, list(ANOMALY_ACTIVITIES)).astype(np.int32)
    y_bin_test  = np.isin(y_test,  list(ANOMALY_ACTIVITIES)).astype(np.int32)

    mask_norm_tr = (y_bin_train == 0)
    mask_norm_te = (y_bin_test  == 0)
    print(f"  Normal  train/test: {mask_norm_tr.sum():,} / {mask_norm_te.sum():,}")
    print(f"  Anomaly train/test: {(~mask_norm_tr).sum():,} / {(~mask_norm_te).sum():,}")

    # ── Preprocess ─────────────────────────────────────────────────────────────
    scaler    = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train).astype(np.float32)
    X_test_s  = scaler.transform(X_test).astype(np.float32)
    X_norm_s  = X_train_s[mask_norm_tr]
    y_norm    = y_train[mask_norm_tr]

    # ── Train MLP on ALL activities ────────────────────────────────────────────
    print("\n[2/9] Training Edge MLP on ALL 6 activities (561→128→64→6) …")
    model = build_edge_mlp(input_dim=561, hidden1=128, hidden2=64, num_classes=6)
    hist  = train_mlp(model, X_train_s, y_train, epochs=100)
    h = hist.history
    print(f"  Best val accuracy: {max(h.get('val_accuracy', [0]))*100:.1f}%")

    print("\n  === Full test-set classification ===")
    evaluate_mlp(model, X_test_s, y_test, label="Full test")

    # ── Extract runtime features  ──────────────────────────────────────────────
    print("\n[3/9] Extracting 8 runtime features per sample …")
    extr = RuntimeFeatureExtractor(model)

    feats_norm  = extr.extract(X_norm_s)      # normal TRAIN  (enrollment)
    feats_test  = extr.extract(X_test_s)      # full TEST

    print(f"\n  Feature mean ± std  (Normal train vs Anomaly test):")
    ft_anom = feats_test[y_bin_test == 1]
    ft_nrm  = feats_test[y_bin_test == 0]
    for i, name in enumerate(FEAT_NAMES):
        nv = feats_norm[:, i]
        av = ft_anom[:, i]
        print(f"  f{i+1} [{name:18s}]  "
              f"normal={nv.mean():+.3f}±{nv.std():.3f}  "
              f"anomaly={av.mean():+.3f}±{av.std():.3f}  "
              f"Δ={abs(nv.mean()-av.mean()):.3f}")

    # ── Calibrate binarizer on NORMAL TRAIN features ───────────────────────────
    print("\n[4/9] Calibrating 3-bit one-hot binarizer (33rd/67th percentile) …")
    bz = FeatureBinarizer(low_pct=33.0, high_pct=67.0)
    bz.fit(feats_norm)

    fp_norm = bz.fingerprint_ints(feats_norm)
    fp_test = bz.fingerprint_ints(feats_test)
    n_uniq  = len(set(fp_norm.tolist()))
    print(f"  Unique fingerprints enrolled: {n_uniq:,} / {len(fp_norm):,} normal train samples")

    # ── CAM + Bloom enrollment ─────────────────────────────────────────────────
    print("\n[5/9] Enrolling trusted fingerprints …")
    cam = CAMStore(hamming_threshold=0)
    cam.enroll(fp_norm)

    bloom = BloomFilter(capacity=max(100_000, n_uniq * 10), fp_rate=0.001)
    bloom.enroll(fp_norm)

    # ── Model integrity registration (BEFORE any tampering) ───────────────────
    print("\n[6/9] Registering model weight hashes …")
    verifier = ModelIntegrityVerifier(block_size=64)
    verifier.register(model)

    ok_clean, _ = verifier.verify(model)
    print(f"  Clean model integrity check   : {'PASS ✓' if ok_clean else 'FAIL ✗'}")

    model_tampered = verifier.simulate_attack(model, noise_scale=1.0, fraction=0.10)
    ok_t, tampered_t = verifier.verify(model_tampered)
    total_bad = sum(len(v) for v in tampered_t.values())
    print(f"  Tampered model integrity check: {'PASS' if ok_t else 'FAIL ✗'}")
    print(f"  Detected {len(tampered_t)} corrupted tensors, {total_bad:,} bad blocks")

    # Fingerprints from tampered model inference (same inputs, different model)
    extr_t      = RuntimeFeatureExtractor(model_tampered)
    feats_t_out = extr_t.extract(X_test_s[y_bin_test == 0])
    fp_t_out    = bz.fingerprint_ints(feats_t_out)
    f_t, d_t    = cam.batch_detect(fp_t_out)
    print(f"  Tampered model: {f_t.mean()*100:.1f}% of normal inputs produce anomalous fingerprints")

    # ── Detection on test set ──────────────────────────────────────────────────
    print("\n[7/9] Anomaly detection on test set …")
    cam_flags, cam_dists = cam.batch_detect(fp_test)
    bloom_flags          = bloom.batch_detect(fp_test)

    # Injected scenarios (applied to the full test set)
    scenarios = {
        "Gaussian Noise (σ=1.0)": inject_gaussian_noise(X_test_s, scale=1.0),
        "Sensor Fault (40% zero)": inject_sensor_fault(X_test_s, fraction=0.4),
        "Distribution Shift (+3)": inject_distribution_shift(X_test_s, shift=3.0),
    }
    injected: Dict = {}
    for name, X_inj in scenarios.items():
        fi  = extr.extract(X_inj.astype(np.float32))
        fpi = bz.fingerprint_ints(fi)
        fl, di = cam.batch_detect(fpi)
        rate = fl.mean() * 100
        injected[name] = {"flags": fl, "dists": di, "rate": rate}
        print(f"  {name:<30s}: {rate:.1f}% flagged as anomalous")

    # ── Evaluate ───────────────────────────────────────────────────────────────
    print("\n[8/9] Evaluation …")
    cam_auc = bloom_auc = 0.0
    try:
        cam_auc   = roc_auc_score(y_bin_test, cam_dists.astype(float))
        bloom_auc = roc_auc_score(y_bin_test, bloom_flags.astype(float))
        print(f"  CAM Hamming  ROC-AUC : {cam_auc:.4f}")
        print(f"  Bloom Filter ROC-AUC : {bloom_auc:.4f}")
    except Exception as e:
        print(f"  AUC note: {e}")

    print(f"\n  CAM classification report (Hamming threshold ≤ {cam.threshold}):")
    print(classification_report(y_bin_test, cam_flags,
                                 target_names=["Normal", "Anomaly"],
                                 zero_division=0))

    # ── Visualize ─────────────────────────────────────────────────────────────
    print("\n[9/9] Generating visualizations …")
    _plot(
        y_train=y_train, y_test=y_test, y_bin_test=y_bin_test,
        feats_norm=feats_norm, feats_test=feats_test,
        bz=bz, hist=hist, cam=cam,
        cam_flags=cam_flags, cam_dists=cam_dists,
        bloom_flags=bloom_flags,
        cam_auc=cam_auc, bloom_auc=bloom_auc,
        injected=injected,
        tampered_info={"tensors": len(tampered_t), "blocks": total_bad,
                       "tamper_flag_rate": f_t.mean() * 100},
        out_path=OUT_IMAGE,
    )

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "═"*64)
    print("  SYSTEM SUMMARY")
    print("═"*64)
    tp = model.count_params()
    print(f"  EdgeMLP parameters    : {tp:,} ({tp*4/1024:.1f} KB FP32)")
    print(f"  Fingerprint size      : 24 bits  (8 features × 3-bit one-hot)")
    print(f"  CAM unique patterns   : {len(cam._patterns):,}")
    print(f"  CAM Hamming threshold : {cam.threshold}")
    print(f"  Bloom filter memory   : {bloom.m/8/1024:.1f} KB  ({bloom.k} hash funcs)")
    print(f"  CAM ROC-AUC           : {cam_auc:.4f}")
    print(f"  Model integrity       : {len(verifier._hashes)} tensors registered  |  Tamper detected: {'YES ✓' if not ok_t else 'NO'}")
    print(f"  Output image          : {OUT_IMAGE}")
    print("═"*64 + "\n")

# ══════════════════════════════════════════════════════════════════════════════
# 8. VISUALIZER
# ══════════════════════════════════════════════════════════════════════════════

def _plot(**kw):
    G, R, B, P, O = "#4CAF50","#F44336","#2196F3","#9C27B0","#FF9800"
    y_bin = kw["y_bin_test"]
    y_t   = kw["y_test"]

    fig = plt.figure(figsize=(22, 30))
    fig.suptitle(
        "CAM-Based Hardware Root of Trust – Run-time Anomaly Detection\n"
        "UCI HAR Dataset  |  EdgeMLP + 24-bit Fingerprint  "
        "+  Bloom Filter  +  SHA-256 Block Hashing",
        fontsize=14, fontweight="bold", y=0.995,
    )
    gs = gridspec.GridSpec(5, 3, figure=fig, hspace=0.52, wspace=0.38)

    # ── 1: Activity distribution ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    y_all = np.concatenate([kw["y_train"], y_t])
    labs, cnts = np.unique(y_all, return_counts=True)
    ax.bar([ACTIVITY_LABELS[l] for l in labs], cnts,
           color=[G if l in NORMAL_ACTIVITIES else R for l in labs])
    ax.set_title("Activity Distribution", fontweight="bold")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(handles=[Patch(color=G,label="Normal"),Patch(color=R,label="Anomaly")],
              fontsize=8)
    ax.set_ylabel("Count"); ax.grid(True, alpha=0.3, axis="y")

    # ── 2: Training accuracy curve ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    h  = kw["hist"].history
    ax.plot(h["accuracy"],                 label="Train", color=B,  lw=2)
    ax.plot(h.get("val_accuracy", []),     label="Val",   color=O,  lw=2)
    ax.set_title("EdgeMLP Training Accuracy", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ── 3: Feature discriminability (mean, normal vs anomaly) ─────────────────
    ax = fig.add_subplot(gs[0, 2])
    fn = kw["feats_norm"]
    ft = kw["feats_test"]
    x  = np.arange(8)
    ax.bar(x-.2, fn.mean(axis=0),              width=.38, color=G, alpha=.85, label="Normal enroll")
    ax.bar(x+.2, ft[y_bin==1].mean(axis=0),   width=.38, color=R, alpha=.85, label="Anomaly test")
    ax.set_xticks(x); ax.set_xticklabels([f"f{i+1}" for i in range(8)], fontsize=9)
    ax.set_title("Feature Mean: Normal vs Anomaly", fontweight="bold")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis="y")

    # ── 4: Hamming distance histogram ─────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    d  = kw["cam_dists"]
    ax.hist(d[y_bin==0], bins=25, alpha=.65, color=G, label="Normal",  density=True)
    ax.hist(d[y_bin==1], bins=25, alpha=.65, color=R, label="Anomaly", density=True)
    ax.axvline(kw["cam"].threshold, color="k", ls="--", lw=2,
               label=f"Threshold={kw['cam'].threshold}")
    ax.set_title("CAM Hamming Distance Distribution", fontweight="bold")
    ax.set_xlabel("Min Hamming Distance to Trusted Pattern")
    ax.set_ylabel("Density"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ── 5: ROC curve ──────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    try:
        fc, tc, _ = roc_curve(y_bin, d.astype(float))
        fb, tb, _ = roc_curve(y_bin, kw["bloom_flags"].astype(float))
        ax.plot(fc, tc, color=B, lw=2, label=f"CAM Hamming (AUC={kw['cam_auc']:.3f})")
        ax.plot(fb, tb, color=P, lw=2, label=f"Bloom Filter (AUC={kw['bloom_auc']:.3f})")
    except Exception:
        ax.text(.5, .5, "Insufficient data", ha="center", va="center")
    ax.plot([0,1],[0,1],"k--",alpha=.4)
    ax.set_title("ROC Curve", fontweight="bold")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ── 6: Confusion matrix ────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    cm = confusion_matrix(y_bin, kw["cam_flags"])
    ConfusionMatrixDisplay(cm, display_labels=["Normal","Anomaly"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix – CAM (H≤{kw['cam'].threshold})", fontweight="bold")

    # ── 7: 24-bit fingerprint heatmap ─────────────────────────────────────────
    ax = fig.add_subplot(gs[2, :2])
    ns  = 50
    in_ = np.where(y_bin==0)[0][:ns]
    ia_ = np.where(y_bin==1)[0][:ns]
    bm  = kw["bz"].binarize_batch(kw["feats_test"][np.concatenate([in_,ia_])])
    im  = ax.imshow(bm, aspect="auto", cmap="RdYlGn",
                    interpolation="nearest", vmin=0, vmax=1)
    ax.axhline(ns-.5, color="white", lw=2.5, ls="--")
    ax.text(.5, ns/4,     "NORMAL",  color="k", fontsize=9, va="center",
            fontweight="bold", transform=ax.get_yaxis_transform())
    ax.text(.5, ns+ns/4,  "ANOMALY", color="k", fontsize=9, va="center",
            fontweight="bold", transform=ax.get_yaxis_transform())
    for fi in range(1, 8):
        ax.axvline(fi*3-.5, color="white", lw=.8, alpha=.6)
    ax.set_xticks([i*3+1 for i in range(8)])
    ax.set_xticklabels([f"f{i+1}" for i in range(8)], fontsize=9)
    ax.set_title("24-bit Fingerprint Heatmap  [top 50=Normal | bottom 50=Anomaly]",
                 fontweight="bold")
    ax.set_xlabel("Bit position (8 features × 3-bit one-hot)")
    ax.set_ylabel("Sample index")
    plt.colorbar(im, ax=ax, fraction=0.015, label="Bit value")

    # ── 8: Injection detection rates ──────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 2])
    ir  = kw["injected"]
    sns = list(ir.keys())
    rts = [ir[n]["rate"] for n in sns]
    bars = ax.barh(sns, rts, color=[O, P, R], alpha=.85)
    ax.set_xlim(0, 115)
    for bar, rate in zip(bars, rts):
        ax.text(bar.get_width()+1, bar.get_y()+bar.get_height()/2,
                f"{rate:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax.set_title("Injection Scenario Detection Rate", fontweight="bold")
    ax.set_xlabel("% Flagged as Anomalous")
    ax.grid(True, alpha=0.3, axis="x")

    # ── 9: Per-activity detection rate ────────────────────────────────────────
    ax = fig.add_subplot(gs[3, :2])
    cf = kw["cam_flags"]
    act_n, act_v, act_c = [], [], []
    for aid, aname in ACTIVITY_LABELS.items():
        m = (y_t == aid)
        if m.sum() > 0:
            act_n.append(aname)
            act_v.append(cf[m].mean() * 100)
            act_c.append(R if aid in ANOMALY_ACTIVITIES else G)
    ax.barh(act_n, act_v, color=act_c, alpha=.85)
    ax.axvline(50, color="k", ls="--", alpha=.5)
    ax.set_title("CAM Anomaly Rate per Activity", fontweight="bold")
    ax.set_xlabel("% Flagged as Anomalous")
    ax.legend(handles=[Patch(color=G,label="Normal activity"),
                        Patch(color=R,label="Anomaly activity")], fontsize=8)
    ax.grid(True, alpha=0.3, axis="x")

    # ── 10: Model integrity bar ────────────────────────────────────────────────
    ax = fig.add_subplot(gs[3, 2])
    ti = kw["tampered_info"]
    cats = ["Clean Model", f"Tampered\n(10% weights)"]
    vals = [0, ti["blocks"]]
    bs   = ax.bar(cats, vals, color=[G, R], alpha=.85)
    for b, v in zip(bs, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+.2,
                f"{v} blocks", ha="center", fontweight="bold", fontsize=9)
    ax.set_title("Model Integrity – SHA-256 Block Hashing", fontweight="bold")
    ax.set_ylabel("Corrupted Blocks Detected")
    ax.grid(True, alpha=0.3, axis="y")

    # ── 11: System architecture diagram ───────────────────────────────────────
    ax = fig.add_subplot(gs[4, :])
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    ax.set_title("System Architecture: CAM-Based Runtime Monitoring",
                 fontweight="bold", fontsize=12)
    boxes = [
        (0.5, 1.2, "Sensor\nInput",      B),
        (2.0, 1.2, "EdgeMLP\n(561→128→64→6)", B),
        (3.8, 1.8, "FC1 ReLU\nActivations", O),
        (3.8, 1.2, "FC2 ReLU\nActivations", O),
        (3.8, 0.6, "Output\nLogits",      O),
        (5.5, 1.2, "Feature\nExtractor\nf1–f8", P),
        (7.0, 1.2, "3-bit\nBinarizer\n24-bit FP", G),
        (8.5, 1.8, "CAM\nLookup",         G),
        (8.5, 0.6, "Bloom\nFilter",       G),
    ]
    for bx, by, bt, bc in boxes:
        ax.add_patch(matplotlib.patches.FancyBboxPatch((bx-.55, by-.38), 1.1, .76,
                     boxstyle="round,pad=0.05", facecolor=bc, alpha=.25,
                     edgecolor=bc, lw=1.5))
        ax.text(bx, by, bt, ha="center", va="center", fontsize=7.5, fontweight="bold")

    arrows = [(1.05,1.5),(2.65,1.5),(4.35,1.7),(4.35,1.5),(4.35,0.82),
              (5.05,1.5),(6.05,1.5),(7.55,1.8),(7.55,0.82)]
    for ax_pos, ay_pos in arrows:
        ax.annotate("", xy=(ax_pos+.45,ay_pos), xytext=(ax_pos,ay_pos),
                    arrowprops=dict(arrowstyle="->", color="gray", lw=1.5))

    ax.text(8.5, 2.55,  "TRUSTED?",  ha="center", fontsize=9,
            color="darkgreen", fontweight="bold")
    ax.text(8.5, 0.08, "ANOMALY\nALERT",  ha="center", fontsize=9,
            color="darkred",  fontweight="bold")

    ax.text(5.5, 0.08,
            "Integrity\nVerifier\n(SHA-256)",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            bbox=dict(boxstyle="round", fc="#FF9800", alpha=.25, ec="#FF9800"))

    plt.savefig(kw["out_path"], dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved → {kw['out_path']}")


if __name__ == "__main__":
    run_pipeline()
