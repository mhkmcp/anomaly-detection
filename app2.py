"""
CAM-Based Hardware Root of Trust — Streamlit Web Dashboard
UCI Human Activity Recognition Dataset
"""

import os
import sys
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
import streamlit as st

# ── Import from cam_anomaly_detection ─────────────────────────────────────────
_BASE = os.path.dirname(os.path.abspath(__file__))
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)

from cam_anomaly_detection import (
    load_split,
    build_edge_mlp,
    RuntimeFeatureExtractor,
    FeatureBinarizer,
    CAMStore,
    BloomFilter,
    ModelIntegrityVerifier,
    inject_gaussian_noise,
    inject_sensor_fault,
    inject_distribution_shift,
    ACTIVITY_LABELS,
    NORMAL_ACTIVITIES,
    ANOMALY_ACTIVITIES,
    FEAT_NAMES,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CAM Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state defaults ────────────────────────────────────────────────────
for k, v in {"trained": False, "batch_seed": 42}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🛡️ CAM Anomaly Detection")
st.sidebar.markdown("Hardware Root of Trust — Edge AI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Page",
    ["🏠 Home", "🚀 Train & Evaluate", "🎯 Live Demo"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** UCI HAR")
st.sidebar.markdown("**Normal:** Walking variants")
st.sidebar.markdown("**Anomaly:** Sitting / Standing / Laying")

if st.session_state.trained:
    st.sidebar.success("✅ Model trained")
else:
    st.sidebar.warning("⚠️ Model not trained yet")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("CAM-Based Hardware Root of Trust")
    st.markdown("##### Run-time Anomaly Detection for Trustworthy Edge AI")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", "UCI HAR")
    c2.metric("Total Samples", "10,299")
    c3.metric("Features", "561")
    c4.metric("Activities", "6 classes")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("### What Does This System Do?")
        st.markdown("""
Uses smartphone **Accelerometer** and **Gyroscope** sensor data to monitor
human activity and **detect abnormal behavior** using a hardware-friendly
CAM-based approach.

Three layers of protection work together:

| Component | Role |
|-----------|------|
| **EdgeMLP** | Lightweight 561→128→64→6 classifier |
| **CAM + Bloom Filter** | 24-bit fingerprint matching on 8 runtime features |
| **SHA-256 Integrity** | Detects model weight tampering |
        """)

    with col_r:
        st.markdown("### Activity Labels")
        st.markdown("""
| Label | Activity | Type |
|-------|----------|------|
| 1 | 🚶 WALKING | ✅ Normal |
| 2 | 🏃 WALKING_UPSTAIRS | ✅ Normal |
| 3 | 🏃 WALKING_DOWNSTAIRS | ✅ Normal |
| 4 | 💺 SITTING | 🔴 Anomaly |
| 5 | 🧍 STANDING | 🔴 Anomaly |
| 6 | 🛏️ LAYING | 🔴 Anomaly |
        """)

    st.markdown("---")
    st.markdown("### How the CAM System Works")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.info(
            "**Step 1 — Fingerprint**\n\n"
            "Extract **8 runtime features** from the MLP (input stats, activation "
            "stats, softmax). Binarize into a **24-bit fingerprint** using "
            "3-bit one-hot per feature."
        )
    with s2:
        st.info(
            "**Step 2 — Enroll**\n\n"
            "Store trusted fingerprints from **normal activity** inferences in a "
            "Content Addressable Memory (CAM) store and a Bloom filter."
        )
    with s3:
        st.info(
            "**Step 3 — Detect**\n\n"
            "At runtime, compare the fingerprint against CAM using Hamming distance. "
            "If distance exceeds the threshold → **anomaly flagged**."
        )

    st.markdown("---")
    st.markdown("### How to Use?")
    u1, u2, u3 = st.columns(3)
    with u1:
        st.info("**Step 1**\n\nGo to 🚀 **Train & Evaluate** and click *Train Model*.")
    with u2:
        st.info("**Step 2**\n\nReview AUC, Hamming distribution, fingerprint heatmap, and model integrity results.")
    with u3:
        st.info("**Step 3**\n\nGo to 🎯 **Live Demo** — inspect samples, paste custom sensor values, or run a batch test.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — TRAIN & EVALUATE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🚀 Train & Evaluate":
    st.title("Train & Evaluate")

    col_btn, col_msg = st.columns([1, 3])
    with col_btn:
        train_clicked = st.button("🚀 Train Model", type="primary", use_container_width=True)
    with col_msg:
        if st.session_state.trained:
            st.success("✅ Model is trained. Results shown below.")
        else:
            st.info("Click **Train Model** to start the full CAM pipeline.")

    # ── Training pipeline ─────────────────────────────────────────────────────
    if train_clicked:
        import tensorflow as tf
        from tensorflow.keras import callbacks as keras_callbacks

        prog = st.progress(0, text="Starting pipeline…")
        log  = st.empty()

        # 1. Load
        log.write("📂 Loading UCI HAR dataset…")
        X_train, y_train, _          = load_split("train")
        X_test,  y_test,  subj_test  = load_split("test")
        y_bin_train = np.isin(y_train, list(ANOMALY_ACTIVITIES)).astype(np.int32)
        y_bin_test  = np.isin(y_test,  list(ANOMALY_ACTIVITIES)).astype(np.int32)
        mask_norm   = (y_bin_train == 0)
        prog.progress(10, text="Dataset loaded")

        # 2. Preprocess
        log.write("⚙️ Preprocessing (StandardScaler)…")
        scaler    = StandardScaler().fit(X_train)
        X_train_s = scaler.transform(X_train).astype(np.float32)
        X_test_s  = scaler.transform(X_test).astype(np.float32)
        X_norm_s  = X_train_s[mask_norm]
        prog.progress(18, text="Preprocessing done")

        # 3. Train EdgeMLP
        log.write("🧠 Training EdgeMLP (561→128→64→6)…")
        model     = build_edge_mlp(input_dim=561, hidden1=128, hidden2=64, num_classes=6)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        epoch_bar = st.progress(0, text="Epoch 0 / 50")

        class _EpochProgress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                epoch_bar.progress(
                    min((epoch + 1) / 50, 1.0),
                    text=f"Epoch {epoch+1}/50 — val_acc: {logs.get('val_accuracy', 0):.4f}",
                )

        hist = model.fit(
            X_train_s, y_train - 1,
            epochs=50, batch_size=256, validation_split=0.15,
            callbacks=[
                keras_callbacks.EarlyStopping(
                    monitor="val_loss", patience=10, restore_best_weights=True),
                keras_callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=5, verbose=0),
                _EpochProgress(),
            ],
            verbose=0,
        )
        epoch_bar.empty()
        logits_test = model.predict(X_test_s, verbose=0)
        test_acc    = (logits_test.argmax(axis=1) + 1 == y_test).mean()
        prog.progress(50, text=f"EdgeMLP trained — test acc: {test_acc*100:.1f}%")

        # 4. Extract runtime features
        log.write("📊 Extracting 8 runtime monitoring features…")
        extr       = RuntimeFeatureExtractor(model)
        feats_norm = extr.extract(X_norm_s)
        feats_test = extr.extract(X_test_s)
        prog.progress(65, text="Features extracted")

        # 5. Calibrate binarizer
        log.write("🔢 Calibrating 3-bit binarizer (33rd / 67th percentile)…")
        bz      = FeatureBinarizer(low_pct=33.0, high_pct=67.0)
        bz.fit(feats_norm)
        fp_norm = bz.fingerprint_ints(feats_norm)
        fp_test = bz.fingerprint_ints(feats_test)
        n_uniq  = len(set(fp_norm.tolist()))
        prog.progress(72, text=f"Binarizer calibrated — {n_uniq:,} unique patterns")

        # 6. Enroll CAM + Bloom
        log.write("🗄️ Enrolling trusted fingerprints in CAM + Bloom Filter…")
        cam = CAMStore(hamming_threshold=0)
        cam.enroll(fp_norm)
        bloom = BloomFilter(capacity=max(100_000, n_uniq * 10), fp_rate=0.001)
        bloom.enroll(fp_norm)
        prog.progress(80, text="CAM + Bloom Filter enrolled")

        # 7. Model integrity
        log.write("🔐 Registering model integrity (SHA-256 block hashing)…")
        verifier = ModelIntegrityVerifier(block_size=64)
        verifier.register(model)
        ok_clean, _            = verifier.verify(model)
        model_tampered         = verifier.simulate_attack(model, noise_scale=1.0, fraction=0.10)
        ok_tampered, tampered_ = verifier.verify(model_tampered)
        total_bad              = sum(len(v) for v in tampered_.values())
        prog.progress(88, text="Model integrity registered")

        # 8. Detection
        log.write("🔍 Running CAM + Bloom detection on test set…")
        cam_flags,  cam_dists = cam.batch_detect(fp_test)
        bloom_flags           = bloom.batch_detect(fp_test)

        # Injection scenarios
        scenarios = {
            "Gaussian Noise (σ=1.0)":  inject_gaussian_noise(X_test_s, scale=1.0),
            "Sensor Fault (40% zero)": inject_sensor_fault(X_test_s, fraction=0.4),
            "Distribution Shift (+3)": inject_distribution_shift(X_test_s, shift=3.0),
        }
        injected = {}
        for name, X_inj in scenarios.items():
            fi  = extr.extract(X_inj.astype(np.float32))
            fpi = bz.fingerprint_ints(fi)
            fl, di = cam.batch_detect(fpi)
            injected[name] = {"flags": fl, "dists": di, "rate": fl.mean() * 100}

        try:
            cam_auc   = roc_auc_score(y_bin_test, cam_dists.astype(float))
            bloom_auc = roc_auc_score(y_bin_test, bloom_flags.astype(float))
        except Exception:
            cam_auc = bloom_auc = 0.0

        prog.progress(100, text="✅ Pipeline complete!")
        log.empty()

        st.session_state.update({
            "trained":      True,
            "model":        model,
            "extr":         extr,
            "scaler":       scaler,
            "bz":           bz,
            "cam":          cam,
            "bloom":        bloom,
            "verifier":     verifier,
            "hist":         hist,
            "X_test_raw":   X_test,
            "X_test_s":     X_test_s,
            "y_train":      y_train,
            "y_test":       y_test,
            "y_bin_test":   y_bin_test,
            "subj_test":    subj_test,
            "feats_norm":   feats_norm,
            "feats_test":   feats_test,
            "fp_test":      fp_test,
            "cam_flags":    cam_flags,
            "cam_dists":    cam_dists,
            "bloom_flags":  bloom_flags,
            "cam_auc":      cam_auc,
            "bloom_auc":    bloom_auc,
            "test_acc":     test_acc,
            "n_uniq":       n_uniq,
            "ok_clean":     ok_clean,
            "ok_tampered":  ok_tampered,
            "total_bad":    total_bad,
            "injected":     injected,
        })
        st.success("🎉 Training complete!")
        st.rerun()

    # ── Results ───────────────────────────────────────────────────────────────
    if st.session_state.trained:
        cam_auc     = st.session_state.cam_auc
        bloom_auc   = st.session_state.bloom_auc
        test_acc    = st.session_state.test_acc
        n_uniq      = st.session_state.n_uniq
        ok_clean    = st.session_state.ok_clean
        ok_tampered = st.session_state.ok_tampered
        total_bad   = st.session_state.total_bad
        cam_flags   = st.session_state.cam_flags
        bloom_flags = st.session_state.bloom_flags
        cam_dists   = st.session_state.cam_dists
        y_bin_test  = st.session_state.y_bin_test
        y_test      = st.session_state.y_test
        hist        = st.session_state.hist
        feats_norm  = st.session_state.feats_norm
        feats_test  = st.session_state.feats_test
        cam         = st.session_state.cam
        bz          = st.session_state.bz
        injected    = st.session_state.injected

        st.markdown("---")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("EdgeMLP Test Accuracy", f"{test_acc*100:.2f}%")
        m2.metric("CAM AUC",              f"{cam_auc:.4f}")
        m3.metric("Bloom Filter AUC",     f"{bloom_auc:.4f}")
        m4.metric("Unique CAM Patterns",  f"{n_uniq:,}")
        m5.metric("Anomalies (CAM)",      f"{int(cam_flags.sum()):,}")

        ic1, ic2 = st.columns(2)
        with ic1:
            if ok_clean:
                st.success("🔐 Clean model integrity: PASS ✓")
            else:
                st.error("🔐 Clean model integrity: FAIL ✗")
        with ic2:
            if not ok_tampered:
                st.success(f"🔐 Tampered model detected: {total_bad:,} corrupted blocks ✓")
            else:
                st.warning("🔐 Tampered model: Not detected")

        st.markdown("---")

        t1, t2, t3, t4, t5, t6 = st.tabs([
            "📈 Training Curve",
            "📊 Feature Discriminability",
            "📉 ROC & Hamming Dist.",
            "🔲 Confusion Matrix",
            "🧮 Fingerprint Heatmap",
            "💉 Injection Scenarios",
        ])

        # Tab 1 — Training curve
        with t1:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            h = hist.history
            ax1.plot(h["loss"],     label="Train Loss", color="#2196F3", lw=2)
            ax1.plot(h["val_loss"], label="Val Loss",   color="#FF9800", lw=2)
            ax1.set_title("EdgeMLP Loss", fontsize=13, fontweight="bold")
            ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-Entropy")
            ax1.legend(); ax1.grid(True, alpha=0.3)
            ax2.plot(h.get("accuracy",     []), label="Train Acc", color="#4CAF50", lw=2)
            ax2.plot(h.get("val_accuracy", []), label="Val Acc",   color="#F44336", lw=2)
            ax2.set_title("EdgeMLP Accuracy", fontsize=13, fontweight="bold")
            ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
            ax2.legend(); ax2.grid(True, alpha=0.3)
            st.pyplot(fig); plt.close(fig)

        # Tab 2 — Feature discriminability
        with t2:
            fig, ax = plt.subplots(figsize=(10, 4))
            x       = np.arange(8)
            ft_anom = feats_test[y_bin_test == 1]
            ax.bar(x - 0.2, feats_norm.mean(axis=0), width=0.38,
                   color="#4CAF50", alpha=0.85, label="Normal (enroll)")
            ax.bar(x + 0.2, ft_anom.mean(axis=0),    width=0.38,
                   color="#F44336", alpha=0.85, label="Anomaly (test)")
            ax.set_xticks(x)
            ax.set_xticklabels([f"f{i+1}\n{FEAT_NAMES[i]}" for i in range(8)], fontsize=8)
            ax.set_title("Runtime Feature Mean — Normal vs Anomaly",
                         fontsize=13, fontweight="bold")
            ax.set_ylabel("Mean value"); ax.legend(); ax.grid(True, alpha=0.3, axis="y")
            st.pyplot(fig); plt.close(fig)

        # Tab 3 — ROC + Hamming histogram
        with t3:
            fig, (ax_roc, ax_hd) = plt.subplots(1, 2, figsize=(13, 5))
            try:
                fc, tc, _ = roc_curve(y_bin_test, cam_dists.astype(float))
                fb, tb, _ = roc_curve(y_bin_test, bloom_flags.astype(float))
                ax_roc.plot(fc, tc, color="#2196F3", lw=2,
                            label=f"CAM Hamming (AUC={cam_auc:.3f})")
                ax_roc.plot(fb, tb, color="#9C27B0", lw=2,
                            label=f"Bloom Filter (AUC={bloom_auc:.3f})")
            except Exception:
                ax_roc.text(0.5, 0.5, "Insufficient data", ha="center")
            ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
            ax_roc.set_title("ROC Curve", fontsize=13, fontweight="bold")
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.legend(); ax_roc.grid(True, alpha=0.3)

            ax_hd.hist(cam_dists[y_bin_test == 0], bins=25, alpha=0.65,
                       color="#4CAF50", label="Normal",  density=True)
            ax_hd.hist(cam_dists[y_bin_test == 1], bins=25, alpha=0.65,
                       color="#F44336", label="Anomaly", density=True)
            ax_hd.axvline(cam.threshold, color="k", ls="--", lw=2,
                          label=f"Threshold = {cam.threshold}")
            ax_hd.set_title("CAM Hamming Distance Distribution",
                            fontsize=13, fontweight="bold")
            ax_hd.set_xlabel("Min Hamming Distance to Trusted Pattern")
            ax_hd.set_ylabel("Density")
            ax_hd.legend(); ax_hd.grid(True, alpha=0.3)
            st.pyplot(fig); plt.close(fig)

        # Tab 4 — Confusion matrices
        with t4:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, flags, name in zip(
                axes,
                [cam_flags, bloom_flags],
                ["CAM (Hamming)", "Bloom Filter"],
            ):
                cm   = confusion_matrix(y_bin_test, flags)
                disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomaly"])
                disp.plot(ax=ax, colorbar=False, cmap="Blues")
                ax.set_title(f"Confusion Matrix – {name}", fontsize=12, fontweight="bold")
            st.pyplot(fig); plt.close(fig)

        # Tab 5 — 24-bit fingerprint heatmap
        with t5:
            fig, ax = plt.subplots(figsize=(12, 5))
            ns  = 50
            in_ = np.where(y_bin_test == 0)[0][:ns]
            ia_ = np.where(y_bin_test == 1)[0][:ns]
            bm  = bz.binarize_batch(feats_test[np.concatenate([in_, ia_])])
            im  = ax.imshow(bm, aspect="auto", cmap="RdYlGn",
                            interpolation="nearest", vmin=0, vmax=1)
            ax.axhline(ns - 0.5, color="white", lw=2.5, ls="--")
            ax.text(0.5, ns / 4,    "NORMAL",  color="k", fontsize=10,
                    va="center", fontweight="bold",
                    transform=ax.get_yaxis_transform())
            ax.text(0.5, ns + ns / 4, "ANOMALY", color="k", fontsize=10,
                    va="center", fontweight="bold",
                    transform=ax.get_yaxis_transform())
            for fi in range(1, 8):
                ax.axvline(fi * 3 - 0.5, color="white", lw=0.8, alpha=0.6)
            ax.set_xticks([i * 3 + 1 for i in range(8)])
            ax.set_xticklabels([f"f{i+1}" for i in range(8)], fontsize=9)
            ax.set_title(
                "24-bit Fingerprint Heatmap  [top 50 = Normal | bottom 50 = Anomaly]",
                fontsize=13, fontweight="bold",
            )
            ax.set_xlabel("Bit position (8 features × 3-bit one-hot)")
            ax.set_ylabel("Sample index")
            plt.colorbar(im, ax=ax, fraction=0.015, label="Bit value")
            st.pyplot(fig); plt.close(fig)

        # Tab 6 — Injection scenarios
        with t6:
            st.markdown("### Anomaly Injection Scenario Detection Rates")
            st.markdown(
                "Three synthetic anomaly types applied to the entire test set. "
                "A higher percentage means the CAM system successfully flagged more samples."
            )
            fig, ax = plt.subplots(figsize=(9, 3.5))
            names = list(injected.keys())
            rates = [injected[n]["rate"] for n in names]
            bars  = ax.barh(names, rates,
                            color=["#FF9800", "#9C27B0", "#F44336"], alpha=0.85)
            ax.set_xlim(0, 115)
            for bar, rate in zip(bars, rates):
                ax.text(
                    bar.get_width() + 1,
                    bar.get_y() + bar.get_height() / 2,
                    f"{rate:.1f}%", va="center", fontsize=10, fontweight="bold",
                )
            ax.set_title("Injection Detection Rate (% Flagged as Anomalous)",
                         fontsize=12, fontweight="bold")
            ax.set_xlabel("% Flagged as Anomalous")
            ax.grid(True, alpha=0.3, axis="x")
            st.pyplot(fig); plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — LIVE DEMO
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Live Demo":
    st.title("Live CAM Anomaly Detection Demo")

    if not st.session_state.trained:
        st.warning("⚠️ Model is not trained yet. Please go to **Train & Evaluate** first.")
        st.stop()

    cam         = st.session_state.cam
    bloom       = st.session_state.bloom
    bz          = st.session_state.bz
    extr        = st.session_state.extr
    scaler      = st.session_state.scaler
    cam_flags   = st.session_state.cam_flags
    cam_dists   = st.session_state.cam_dists
    bloom_flags = st.session_state.bloom_flags
    feats_test  = st.session_state.feats_test
    fp_test     = st.session_state.fp_test
    y_test      = st.session_state.y_test
    y_bin_test  = st.session_state.y_bin_test
    subj_test   = st.session_state.subj_test
    X_test_raw  = st.session_state.X_test_raw
    n_samples   = len(y_test)

    demo_tab, custom_tab, batch_tab = st.tabs([
        "🔍 Sample Inspector",
        "✏️ Custom Input",
        "📋 Batch Demo",
    ])

    # ── Tab 1: Sample Inspector ───────────────────────────────────────────────
    with demo_tab:
        st.markdown("### Select a Test Sample")
        sample_idx  = st.slider("Sample Index", 0, n_samples - 1, 0)

        hd          = int(cam_dists[sample_idx])
        cam_pred    = int(cam_flags[sample_idx])
        bloom_pred  = int(bloom_flags[sample_idx])
        act_id      = int(y_test[sample_idx])
        act_name    = ACTIVITY_LABELS.get(act_id, "UNKNOWN")
        subject     = int(subj_test[sample_idx])
        is_anomaly  = act_id in ANOMALY_ACTIVITIES
        fp_bin      = bin(int(fp_test[sample_idx]))[2:].zfill(24)

        st.markdown("---")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Subject", f"#{subject}")
        c2.metric("Activity", act_name)
        c3.metric("Hamming Distance", str(hd),
                  delta=f"{hd - cam.threshold:+d} vs threshold",
                  delta_color="inverse")
        c4.metric("CAM Threshold", str(cam.threshold))

        st.markdown("---")
        col_cam, col_bloom, col_truth = st.columns(3)

        with col_cam:
            st.markdown("#### CAM Prediction")
            if cam_pred == 1:
                st.error("🔴 ANOMALY DETECTED")
            else:
                st.success("🟢 NORMAL")
            st.caption(f"Hamming distance: {hd}")
            st.progress(min(hd / 24, 1.0))

        with col_bloom:
            st.markdown("#### Bloom Filter")
            if bloom_pred == 1:
                st.error("🔴 NOT IN TRUSTED SET")
            else:
                st.success("🟢 IN TRUSTED SET")

        with col_truth:
            st.markdown("#### Ground Truth")
            if is_anomaly:
                st.error(f"🔴 ANOMALY — {act_name}")
            else:
                st.success(f"🟢 NORMAL — {act_name}")
            correct = (cam_pred == 1) == is_anomaly
            if correct:
                st.success("✅ CAM Prediction **CORRECT**")
            else:
                st.error("❌ CAM Prediction **WRONG**")

        fig, ax = plt.subplots(figsize=(8, 2.5))
        ax.barh(["Hamming\nDistance"], [hd],
                color="#F44336" if cam_pred == 1 else "#4CAF50", height=0.4)
        ax.axvline(cam.threshold, color="black", linestyle="--", lw=2,
                   label=f"Threshold = {cam.threshold}")
        ax.set_xlim(0, max(hd * 1.6 + 1, cam.threshold * 2 + 4))
        ax.set_title(f"Sample #{sample_idx} — Hamming Distance vs Threshold",
                     fontsize=11, fontweight="bold")
        ax.legend(loc="upper right"); ax.grid(True, alpha=0.3, axis="x")
        st.pyplot(fig); plt.close(fig)

        st.code(f"24-bit Fingerprint: {fp_bin}  (int = {int(fp_test[sample_idx])})",
                language=None)

        with st.expander("📊 Runtime Features for This Sample"):
            feat_df = pd.DataFrame({
                "Feature": FEAT_NAMES,
                "Value":   feats_test[sample_idx],
            }).set_index("Feature")
            st.bar_chart(feat_df)

    # ── Tab 2: Custom Input ───────────────────────────────────────────────────
    with custom_tab:
        st.markdown("### Get a CAM Prediction with Your Own Data")
        st.markdown(
            "Paste **561 sensor feature values** (space or comma separated) "
            "below, or load a pre-built example."
        )

        col_ex1, col_ex2, col_ex3 = st.columns(3)
        _load_normal  = col_ex1.button("📥 Load Normal Example (Walking)", use_container_width=True)
        _load_anomaly = col_ex2.button("📥 Load Anomaly Example (Laying)", use_container_width=True)
        _load_clear   = col_ex3.button("🗑️ Clear",                         use_container_width=True)

        if _load_normal:
            idx = int(np.where(np.array([int(y) for y in y_test]) == 1)[0][0])
            st.session_state["custom_prefill"] = " ".join(
                f"{v:.6f}" for v in X_test_raw[idx])
        elif _load_anomaly:
            # Find a Laying sample that the CAM system actually flags as anomaly
            laying_detected = np.where(
                (np.array([int(y) for y in y_test]) == 6) & (cam_flags == 1)
            )[0]
            if len(laying_detected) == 0:
                # Fallback: any anomaly activity detected by CAM
                laying_detected = np.where(
                    np.isin(np.array([int(y) for y in y_test]), [4, 5, 6]) & (cam_flags == 1)
                )[0]
            if len(laying_detected) == 0:
                # Last resort: first Laying sample regardless
                laying_detected = np.where(np.array([int(y) for y in y_test]) == 6)[0]
            idx = int(laying_detected[0])
            st.session_state["custom_prefill"] = " ".join(
                f"{v:.6f}" for v in X_test_raw[idx])
        elif _load_clear:
            st.session_state["custom_prefill"] = ""

        raw_input = st.text_area(
            "Sensor Feature Values (561 values)",
            value=st.session_state.get("custom_prefill", ""),
            height=160,
            placeholder="0.2886 -0.0203 -0.1329 … (561 values total)",
        )

        uploaded = st.file_uploader(
            "Or upload a .txt / .csv file (one row, space or comma separated)",
            type=["txt", "csv"],
        )
        if uploaded is not None:
            raw_input = uploaded.read().decode("utf-8").strip()

        if st.button("🔮 Predict", type="primary"):
            tokens = re.split(r"[\s,]+", raw_input.strip())
            try:
                values = [float(t) for t in tokens if t]
            except ValueError:
                st.error("❌ Invalid input — make sure all values are numbers.")
                values = []

            if len(values) == 0:
                st.warning("⚠️ No data entered. Please paste values or load an example.")
            elif len(values) != 561:
                st.error(f"❌ Expected **561** values, but got **{len(values)}**.")
            else:
                X_c      = np.array(values, dtype=np.float32).reshape(1, -1)
                X_c_s    = scaler.transform(X_c).astype(np.float32)
                feats_c  = extr.extract(X_c_s)
                fp_c     = bz.fingerprint_ints(feats_c)
                c_fl, c_di = cam.batch_detect(fp_c)
                b_fl       = bloom.batch_detect(fp_c)

                c_hd    = int(c_di[0])
                c_pred  = int(c_fl[0])
                b_pred  = int(b_fl[0])
                fp_str  = bin(int(fp_c[0]))[2:].zfill(24)

                st.markdown("---")
                st.markdown("#### Prediction Result")
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Hamming Distance", str(c_hd))
                r2.metric("Threshold", str(cam.threshold))
                r3.metric("CAM",   "ANOMALY" if c_pred else "NORMAL")
                r4.metric("Bloom", "NOT TRUSTED" if b_pred else "TRUSTED")
                st.markdown("---")

                if c_pred == 1:
                    st.error("## 🔴 ANOMALY DETECTED (CAM)")
                    st.markdown(
                        f"Hamming distance **{c_hd}** exceeds threshold **{cam.threshold}** "
                        "— fingerprint is outside the trusted set."
                    )
                else:
                    st.success("## 🟢 NORMAL (CAM)")
                    st.markdown(
                        f"Hamming distance **{c_hd}** ≤ threshold **{cam.threshold}** "
                        "— fingerprint matches a trusted pattern."
                    )

                st.code(f"24-bit Fingerprint: {fp_str}  (int = {int(fp_c[0])})", language=None)

                with st.expander("📊 Runtime Features for Your Input"):
                    feat_df = pd.DataFrame({
                        "Feature": FEAT_NAMES,
                        "Value":   feats_c[0],
                    }).set_index("Feature")
                    st.bar_chart(feat_df)

    # ── Tab 3: Batch Demo ─────────────────────────────────────────────────────
    with batch_tab:
        st.markdown("### Batch Demo — Multiple Samples at Once")

        col_n, col_btn = st.columns([2, 1])
        with col_n:
            n_show = st.slider("How many samples to show?", 5, 100, 20)
        with col_btn:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔀 Refresh Samples"):
                st.session_state.batch_seed = np.random.randint(0, 10000)

        rng     = np.random.default_rng(st.session_state.batch_seed)
        indices = rng.choice(n_samples, n_show, replace=False)

        rows = []
        for i in indices:
            act   = int(y_test[i])
            hd    = int(cam_dists[i])
            cp    = cam_flags[i]
            bp    = bloom_flags[i]
            truth = act in ANOMALY_ACTIVITIES
            rows.append({
                "Sample #":     int(i),
                "Subject":      int(subj_test[i]),
                "Activity":     ACTIVITY_LABELS.get(act, "?"),
                "Hamming Dist": hd,
                "CAM":          "🔴 Anomaly" if cp    else "🟢 Normal",
                "Bloom":        "🔴 Anomaly" if bp    else "🟢 Normal",
                "Truth":        "🔴 Anomaly" if truth else "🟢 Normal",
                "Correct":      "✅" if bool(cp) == truth else "❌",
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

        acc = (df["Correct"] == "✅").mean() * 100
        st.metric("Batch CAM Accuracy", f"{acc:.1f}%",
                  delta=f"{n_show} samples evaluated")