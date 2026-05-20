"""
Edge AI Anomaly Detection — Streamlit Web Dashboard
UCI Human Activity Recognition Dataset
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    ConfusionMatrixDisplay, precision_recall_curve,
)
from sklearn.decomposition import PCA
import streamlit as st

# ── Import core logic from UCI_HAR_Dataset module ─────────────────────────────
UCI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "UCI_HAR_Dataset")
if UCI_DIR not in sys.path:
    sys.path.insert(0, UCI_DIR)

from edge_ai_anomaly_detection import (
    load_dataset,
    Preprocessor,
    build_autoencoder,
    compute_reconstruction_error,
    compute_threshold,
    flag_anomalies,
    train_isolation_forest,
    predict_isolation_forest,
    make_binary_ground_truth,
    ACTIVITY_LABELS,
    NORMAL_ACTIVITIES,
    ANOMALY_ACTIVITIES,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Edge AI Anomaly Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state defaults ────────────────────────────────────────────────────
_defaults = {
    "trained": False,
    "batch_seed": 42,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🔍 Edge AI Anomaly Detection")
st.sidebar.markdown("CAM-Based Hardware Root of Trust")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Page",
    ["🏠 Home", "🚀 Train & Evaluate", "🎯 Live Demo"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** UCI HAR")
st.sidebar.markdown("**Normal:** Walking / Walking Upstairs / Walking Downstairs")
st.sidebar.markdown("**Anomaly:** Sitting / Standing / Laying")

if st.session_state.trained:
    st.sidebar.success("✅ Model trained")
else:
    st.sidebar.warning("⚠️ Model not trained yet")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("Edge AI Anomaly Detection System")
    st.markdown("##### Run-time Anomaly Detection for Trustworthy Edge AI Using a CAM-Based Hardware Root of Trust")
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
human activity and **detect abnormal behavior (Anomaly)**.

Two models work together:

| Model | Method |
|-------|--------|
| **Autoencoder** | Trained on normal data; flags anomaly when reconstruction error is high |
| **Isolation Forest** | Quickly isolates abnormal data points |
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
    st.markdown("### How to Use?")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.info("**Step 1**\n\nGo to the 🚀 **Train & Evaluate** page and click the *Train Model* button.")
    with s2:
        st.info("**Step 2**\n\nOnce the model is trained, view the Metrics, ROC Curve, and Confusion Matrix.")
    with s3:
        st.info("**Step 3**\n\nGo to the 🎯 **Live Demo** page and use the slider to test any sample.")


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
            st.info("Click **Train Model** to start the pipeline.")

    # ── Training pipeline ─────────────────────────────────────────────────────
    if train_clicked:
        import tensorflow as tf
        from tensorflow.keras import callbacks as keras_callbacks

        prog  = st.progress(0, text="Starting pipeline…")
        log   = st.empty()

        log.write("📂 Loading dataset…")
        X_train, y_train, subj_train = load_dataset("train")
        X_test,  y_test,  subj_test  = load_dataset("test")
        y_bin_train = make_binary_ground_truth(y_train)
        y_bin_test  = make_binary_ground_truth(y_test)
        prog.progress(10, text="Dataset loaded")

        log.write("⚙️ Preprocessing (StandardScaler + PCA-50)…")
        X_normal_train = X_train[y_bin_train == 0]
        prep           = Preprocessor()
        X_normal_pp    = prep.fit_transform(X_normal_train)
        X_test_pp      = prep.transform(X_test)
        prog.progress(20, text="Preprocessing done")

        log.write("🧠 Training Autoencoder (up to 100 epochs)…")
        ae = build_autoencoder(input_dim=X_normal_pp.shape[1], latent_dim=16)

        epoch_bar = st.progress(0, text="Epoch 0 / 100")

        class _EpochProgress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                epoch_bar.progress(
                    min((epoch + 1) / 100, 1.0),
                    text=f"Epoch {epoch + 1} / 100 — val_loss: {logs.get('val_loss', 0):.5f}",
                )

        history = ae.fit(
            X_normal_pp, X_normal_pp,
            epochs=100,
            batch_size=256,
            validation_split=0.15,
            callbacks=[
                keras_callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                keras_callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=0),
                _EpochProgress(),
            ],
            verbose=0,
        )
        epoch_bar.empty()
        prog.progress(60, text="Autoencoder trained")

        log.write("📊 Computing threshold & scoring test set…")
        errors_normal_train = compute_reconstruction_error(ae, X_normal_pp)
        threshold           = compute_threshold(errors_normal_train, percentile=95.0)
        errors_test         = compute_reconstruction_error(ae, X_test_pp)
        ae_preds            = flag_anomalies(errors_test, threshold)
        prog.progress(75, text="Threshold computed")

        log.write("🌲 Training Isolation Forest…")
        iso      = train_isolation_forest(X_normal_pp)
        if_preds = predict_isolation_forest(iso, X_test_pp)
        if_scores= -iso.score_samples(X_test_pp)
        prog.progress(95, text="Isolation Forest trained")

        # Persist to session state
        st.session_state.update({
            "trained":    True,
            "ae":         ae,
            "iso":        iso,
            "prep":       prep,
            "threshold":  threshold,
            "X_test_pp":  X_test_pp,
            "X_test_raw": X_test,
            "y_train":    y_train,
            "y_test":     y_test,
            "y_bin_test": y_bin_test,
            "subj_test":  subj_test,
            "errors_test":errors_test,
            "ae_preds":   ae_preds,
            "if_preds":   if_preds,
            "if_scores":  if_scores,
            "history":    history,
        })

        prog.progress(100, text="✅ Pipeline complete!")
        log.empty()
        st.success("🎉 Training complete!")
        st.rerun()

    # ── Results (show whenever trained) ──────────────────────────────────────
    if st.session_state.trained:
        ae          = st.session_state.ae
        threshold   = st.session_state.threshold
        errors_test = st.session_state.errors_test
        ae_preds    = st.session_state.ae_preds
        if_preds    = st.session_state.if_preds
        if_scores   = st.session_state.if_scores
        y_bin_test  = st.session_state.y_bin_test
        y_test      = st.session_state.y_test
        X_test_raw  = st.session_state.X_test_raw
        history     = st.session_state.history

        ae_auc = roc_auc_score(y_bin_test, errors_test)
        if_auc = roc_auc_score(y_bin_test, if_scores)
        n_anomalies = int(ae_preds.sum())

        st.markdown("---")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Autoencoder AUC",       f"{ae_auc:.4f}")
        m2.metric("Isolation Forest AUC",  f"{if_auc:.4f}")
        m3.metric("Anomaly Threshold",     f"{threshold:.5f}")
        m4.metric("Anomalies Detected",    f"{n_anomalies}")
        m5.metric("Test Samples",          f"{len(errors_test):,}")

        st.markdown("---")

        t1, t2, t3, t4, t5 = st.tabs([
            "📈 Training Loss",
            "📊 Error Distribution",
            "📉 ROC & PR Curves",
            "🔲 Confusion Matrix",
            "🗺️ PCA 2D",
        ])

        # Tab 1 — Training loss
        with t1:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(history.history["loss"],     label="Train Loss", color="#2196F3", lw=2)
            ax.plot(history.history["val_loss"], label="Val Loss",   color="#FF9800", lw=2)
            ax.set_title("Autoencoder Training Loss", fontsize=13, fontweight="bold")
            ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
            ax.legend(); ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

        # Tab 2 — Error distribution
        with t2:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.hist(errors_test[y_bin_test == 0], bins=60, alpha=0.65,
                    color="#4CAF50", label="Normal")
            ax.hist(errors_test[y_bin_test == 1], bins=60, alpha=0.65,
                    color="#F44336", label="Anomaly")
            ax.axvline(threshold, color="black", linestyle="--", lw=2,
                       label=f"Threshold = {threshold:.4f}")
            ax.set_title("Reconstruction Error Distribution", fontsize=13, fontweight="bold")
            ax.set_xlabel("MSE"); ax.set_ylabel("Frequency")
            ax.legend(); ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

        # Tab 3 — ROC + PR
        with t3:
            fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5))
            for name, scores, color in [
                ("Autoencoder",      errors_test, "#2196F3"),
                ("Isolation Forest", if_scores,   "#9C27B0"),
            ]:
                fpr, tpr, _ = roc_curve(y_bin_test, scores)
                auc = roc_auc_score(y_bin_test, scores)
                ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, lw=2)
                prec, rec, _ = precision_recall_curve(y_bin_test, scores)
                ax_pr.plot(rec, prec, label=name, color=color, lw=2)

            ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
            ax_roc.set_title("ROC Curve", fontsize=13, fontweight="bold")
            ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
            ax_roc.legend(); ax_roc.grid(True, alpha=0.3)

            ax_pr.set_title("Precision-Recall Curve", fontsize=13, fontweight="bold")
            ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
            ax_pr.legend(); ax_pr.grid(True, alpha=0.3)

            st.pyplot(fig)
            plt.close(fig)

        # Tab 4 — Confusion matrices
        with t4:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, preds, name in zip(axes,
                                       [ae_preds,  if_preds],
                                       ["Autoencoder", "Isolation Forest"]):
                cm   = confusion_matrix(y_bin_test, preds)
                disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomaly"])
                disp.plot(ax=ax, colorbar=False, cmap="Blues")
                ax.set_title(f"Confusion Matrix – {name}", fontsize=12, fontweight="bold")
            st.pyplot(fig)
            plt.close(fig)

        # Tab 5 — PCA scatter
        with t5:
            fig, ax = plt.subplots(figsize=(10, 6))
            pca2 = PCA(n_components=2, random_state=42)
            X_2d = pca2.fit_transform(X_test_raw)
            colors = ["#4CAF50" if b == 0 else "#F44336" for b in y_bin_test]
            ax.scatter(X_2d[:, 0], X_2d[:, 1], c=colors, alpha=0.35, s=8)
            ax.set_title("PCA 2D — Normal vs Anomaly (Test Set)",
                         fontsize=13, fontweight="bold")
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            ax.legend(handles=[
                mpatches.Patch(color="#4CAF50", label="Normal"),
                mpatches.Patch(color="#F44336", label="Anomaly"),
            ])
            ax.grid(True, alpha=0.2)
            st.pyplot(fig)
            plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — LIVE DEMO
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Live Demo":
    st.title("Live Anomaly Detection Demo")

    if not st.session_state.trained:
        st.warning("⚠️ Model is not trained yet. Please go to **Train & Evaluate** first.")
        st.stop()

    threshold    = st.session_state.threshold
    X_test_pp    = st.session_state.X_test_pp
    X_test_raw   = st.session_state.X_test_raw
    y_test       = st.session_state.y_test
    errors_test  = st.session_state.errors_test
    subj_test    = st.session_state.subj_test
    prep         = st.session_state.prep
    ae           = st.session_state.ae
    n_samples    = len(y_test)

    demo_tab, custom_tab, batch_tab = st.tabs([
        "🔍 Sample Inspector",
        "✏️ Custom Input",
        "📋 Batch Demo",
    ])

    # ── Tab 1: Single sample inspector ───────────────────────────────────────
    with demo_tab:
        st.markdown("### Select a Sample")
        sample_idx = st.slider("Sample Index", 0, n_samples - 1, 0)

        error     = float(errors_test[sample_idx])
        pred      = 1 if error > threshold else 0
        act_id    = int(y_test[sample_idx])
        act_name  = ACTIVITY_LABELS.get(act_id, "UNKNOWN")
        subject   = int(subj_test[sample_idx])
        is_true_anomaly = act_id in ANOMALY_ACTIVITIES

        st.markdown("---")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Subject", f"#{subject}")
        c2.metric("Activity", act_name)
        c3.metric("Reconstruction Error", f"{error:.5f}",
                  delta=f"{error - threshold:+.5f} vs threshold",
                  delta_color="inverse")
        c4.metric("Threshold", f"{threshold:.5f}")

        st.markdown("---")

        col_pred, col_truth = st.columns(2)

        with col_pred:
            st.markdown("#### Model Prediction")
            if pred == 1:
                st.error("🔴 ANOMALY DETECTED")
            else:
                st.success("🟢 NORMAL")
            score_pct = min(error / (threshold * 2), 1.0)
            st.caption(f"Anomaly score: {score_pct * 100:.1f}%")
            st.progress(score_pct)

        with col_truth:
            st.markdown("#### Ground Truth")
            if is_true_anomaly:
                st.error(f"🔴 ANOMALY — {act_name}")
            else:
                st.success(f"🟢 NORMAL — {act_name}")

            correct = (pred == 1) == is_true_anomaly
            if correct:
                st.success("✅ Prediction is **CORRECT**")
            else:
                st.error("❌ Prediction is **WRONG**")

        fig, ax = plt.subplots(figsize=(8, 2.5))
        bar_color = "#F44336" if pred == 1 else "#4CAF50"
        ax.barh(["Reconstruction\nError"], [error], color=bar_color, height=0.4)
        ax.axvline(threshold, color="black", linestyle="--", lw=2,
                   label=f"Threshold = {threshold:.4f}")
        ax.set_xlim(0, max(error * 1.6, threshold * 2.2))
        ax.set_title(f"Sample #{sample_idx} — Error vs Threshold",
                     fontsize=11, fontweight="bold")
        ax.legend(loc="upper right"); ax.grid(True, alpha=0.3, axis="x")
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("📊 First 15 PCA Feature Values"):
            feat_vals = X_test_pp[sample_idx, :15]
            feat_df   = pd.DataFrame({
                "PCA Component": [f"PC{i+1}" for i in range(15)],
                "Value":         feat_vals,
            }).set_index("PCA Component")
            st.bar_chart(feat_df)

    # ── Tab 2: Custom Input ───────────────────────────────────────────────────
    with custom_tab:
        st.markdown("### Get a Prediction with Your Own Data")
        st.markdown(
            "Paste **561 sensor feature values** (separated by spaces or commas) "
            "below, or load an example."
        )

        col_ex1, col_ex2, col_ex3 = st.columns(3)
        _load_normal  = col_ex1.button("📥 Load Normal Example (Walking)",      use_container_width=True)
        _load_anomaly = col_ex2.button("📥 Load Anomaly Example (Laying)",       use_container_width=True)
        _load_clear   = col_ex3.button("🗑️ Clear",                              use_container_width=True)

        # Choose which row to pre-fill from the test set
        if _load_normal:
            normal_idx = int(np.where(
                np.array([int(y) for y in y_test]) == 1   # WALKING
            )[0][0])
            st.session_state["custom_prefill"] = " ".join(
                f"{v:.6f}" for v in X_test_raw[normal_idx]
            )
        elif _load_anomaly:
            anomaly_idx = int(np.where(
                np.array([int(y) for y in y_test]) == 6   # LAYING
            )[0][0])
            st.session_state["custom_prefill"] = " ".join(
                f"{v:.6f}" for v in X_test_raw[anomaly_idx]
            )
        elif _load_clear:
            st.session_state["custom_prefill"] = ""

        prefill_val = st.session_state.get("custom_prefill", "")

        raw_input = st.text_area(
            "Sensor Feature Values (561 values)",
            value=prefill_val,
            height=160,
            placeholder="0.2886 -0.0203 -0.1329 ... (561 values total)",
        )

        # File upload alternative
        uploaded = st.file_uploader(
            "Or upload a .txt / .csv file (one row, space or comma separated)",
            type=["txt", "csv"],
        )
        if uploaded is not None:
            raw_input = uploaded.read().decode("utf-8").strip()

        run_predict = st.button("🔮 Predict", type="primary", use_container_width=False)

        if run_predict:
            # Parse input
            import re
            tokens = re.split(r"[\s,]+", raw_input.strip())
            try:
                values = [float(t) for t in tokens if t]
            except ValueError:
                st.error("❌ Invalid input — make sure all values are numbers.")
                values = []

            if len(values) == 0:
                st.warning("⚠️ No data entered. Please paste values or load an example.")
            elif len(values) != 561:
                st.error(
                    f"❌ Expected **561** feature values, but got **{len(values)}**. "
                    "Please check your input."
                )
            else:
                X_custom = np.array(values, dtype=np.float32).reshape(1, -1)
                X_custom_pp = prep.transform(X_custom)

                custom_error = float(compute_reconstruction_error(ae, X_custom_pp)[0])
                custom_pred  = 1 if custom_error > threshold else 0

                st.markdown("---")
                st.markdown("#### Prediction Result")

                r1, r2, r3 = st.columns(3)
                r1.metric("Reconstruction Error", f"{custom_error:.5f}")
                r2.metric("Threshold", f"{threshold:.5f}")
                r3.metric("Error vs Threshold", f"{custom_error - threshold:+.5f}")

                st.markdown("---")
                if custom_pred == 1:
                    st.error("## 🔴 ANOMALY DETECTED")
                    st.markdown("Model decision: Reconstruction error **exceeds** the threshold — abnormal pattern.")
                else:
                    st.success("## 🟢 NORMAL")
                    st.markdown("Model decision: Reconstruction error is **below** the threshold — normal pattern.")

                score_pct = min(custom_error / (threshold * 2), 1.0)
                st.caption(f"Anomaly score: {score_pct * 100:.1f}%")
                st.progress(score_pct)

                fig, ax = plt.subplots(figsize=(8, 2.5))
                bar_color = "#F44336" if custom_pred == 1 else "#4CAF50"
                ax.barh(["Your Input\nError"], [custom_error], color=bar_color, height=0.4)
                ax.axvline(threshold, color="black", linestyle="--", lw=2,
                           label=f"Threshold = {threshold:.4f}")
                ax.set_xlim(0, max(custom_error * 1.6, threshold * 2.2))
                ax.set_title("Custom Input — Reconstruction Error vs Threshold",
                             fontsize=11, fontweight="bold")
                ax.legend(loc="upper right"); ax.grid(True, alpha=0.3, axis="x")
                st.pyplot(fig)
                plt.close(fig)

                with st.expander("📊 First 15 PCA Components of Your Input"):
                    feat_df = pd.DataFrame({
                        "PCA Component": [f"PC{i+1}" for i in range(15)],
                        "Value":         X_custom_pp[0, :15],
                    }).set_index("PCA Component")
                    st.bar_chart(feat_df)

    # ── Tab 3: Batch demo ─────────────────────────────────────────────────────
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
            act  = int(y_test[i])
            err  = float(errors_test[i])
            pred_i = err > threshold
            truth_i = act in ANOMALY_ACTIVITIES
            rows.append({
                "Sample #":    int(i),
                "Subject":     int(subj_test[i]),
                "Activity":    ACTIVITY_LABELS.get(act, "?"),
                "Error":       round(err, 5),
                "Prediction":  "🔴 Anomaly" if pred_i  else "🟢 Normal",
                "Truth":       "🔴 Anomaly" if truth_i else "🟢 Normal",
                "Correct":     "✅" if pred_i == truth_i else "❌",
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)

        acc = (df["Correct"] == "✅").mean() * 100
        st.metric("Batch Accuracy", f"{acc:.1f}%",
                  delta=f"{n_show} samples evaluated")
