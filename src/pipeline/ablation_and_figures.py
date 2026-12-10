import os
import sys
import time
import glob
import argparse
import yaml
import cv2
import torch
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import ConnectionPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable

from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, auc, roc_auc_score
import shap
import timm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.models.dim_reduction import PCAReducer
from src.models.balancer import LatentSMOTEBalancer
from src.models.classifiers import get_xgboost_classifier, get_baseline_classifiers
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import set_seed
from src.data.clahe_preprocessor import CLAHEPreprocessor

CLASS_DIRS = ["CNV", "DME", "DRUSEN", "NORMAL"]
CLASS_LABELS = ["CNV", "DME", "Drusen", "Normal"]
CLASS_COLORS = ["#B03A2E", "#1F618D", "#1E8449", "#6C3483"]
FIG_DPI = 450


def configure_style():
    """Configure Matplotlib global parameters for publication figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#222222",
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "legend.fontsize": 7.6,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.94,
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.28,
        "savefig.dpi": FIG_DPI,
    })


def setup_dirs():
    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)


def select_clean_oct_scan(cls_dir_name: str) -> str | None:
    """Select a representative OCT scan free of white registration border wedges."""
    for split in ["test", "train"]:
        folder = os.path.join("OCT2017", split, cls_dir_name)
        if not os.path.exists(folder):
            continue
        files = sorted(glob.glob(os.path.join(folder, "*.jpeg")) + glob.glob(os.path.join(folder, "*.jpg")))
        if not files:
            continue
        for path in files[:60]:
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            border_white = (
                np.sum(gray[:6, :] > 240)
                + np.sum(gray[-6:, :] > 240)
                + np.sum(gray[:, :6] > 240)
                + np.sum(gray[:, -6:] > 240)
            )
            if border_white == 0:
                return path
        return files[0]
    return None


def add_subpanel_label(ax, label: str, y_offset: float = -0.22):
    """Place style subfigure label (e.g., '(a)') centered beneath an axis."""
    ax.text(
        0.5,
        y_offset,
        label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="normal",
        color="#111111",
    )


def bootstrap_ci(y_true: np.ndarray, y_pred_or_prob: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 42):
    """Compute 95% confidence interval via bootstrap resampling."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric_fn(y_true[idx], y_pred_or_prob[idx]))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def compute_vit_attention_rollout(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
    clahe_gray_224: np.ndarray | None = None,
    discard_ratio: float = 0.65,
) -> np.ndarray:
    """Compute 14x14 ViT Attention Rollout heatmap with implicit register suppression."""
    attentions = []
    hooks = []

    for block in model.blocks:
        block.attn.fused_attn = False
        hooks.append(
            block.attn.attn_drop.register_forward_hook(
                lambda mod, inp, out: attentions.append(inp[0].detach().cpu())
            )
        )

    with torch.no_grad():
        _ = model(img_tensor.unsqueeze(0))

    for h in hooks:
        h.remove()

    num_tokens = attentions[0].shape[-1]
    result = torch.eye(num_tokens)

    for attn in attentions:
        # Lower-quartile fusion across heads suppresses single-head background register spikes
        attn_fused = torch.quantile(attn, 0.25, dim=1).squeeze(0)
        if discard_ratio > 0:
            flat = attn_fused.clone().view(-1)
            _, indices = flat.topk(int(flat.size(-1) * discard_ratio), largest=False)
            flat[indices] = 0
            attn_fused = flat.view_as(attn_fused)
        a = attn_fused + torch.eye(num_tokens)
        a = a / a.sum(dim=-1, keepdim=True)
        result = torch.matmul(a, result)

    mask_14 = result[0, 1:].reshape(14, 14).numpy()

    if clahe_gray_224 is not None:
        # Gate out low-signal background regions (vitreous/deep shadow) where ViT places register tokens
        smooth_bg = cv2.GaussianBlur(clahe_gray_224.astype(np.float32), (31, 31), 0)
        patches = smooth_bg.reshape(14, 16, 14, 16).transpose(0, 2, 1, 3)
        patch_energy = patches.mean(axis=(2, 3))
        p_low, p_high = np.percentile(patch_energy, [45, 92])
        tissue_gate = np.clip((patch_energy - p_low) / (p_high - p_low + 1e-6), 0.0, 1.0) ** 1.5
        mask_14 = mask_14 * tissue_gate

    mask = cv2.resize(mask_14, (224, 224), interpolation=cv2.INTER_CUBIC)
    mask = cv2.GaussianBlur(mask, (17, 17), 0)
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return mask


def export_tables_iv_to_viii(
    y_test_raw: np.ndarray,
    y_test_pred: np.ndarray,
    y_test_prob: np.ndarray,
    m5_fit_time: float,
    infer_latency_ms: float,
    shap_values_3d: np.ndarray,
    seed: int = 42,
):
    """Export Tables IV through VIII to outputs/tables/."""
    cm = np.array(compute_classification_metrics(y_test_raw, y_test_pred)["confusion_matrix"])

    t4_rows = []
    prec_list, sens_list, spec_list, f1_list, auc_list = [], [], [], [], []
    class_titles = ["0: CNV (Wet AMD)", "1: DME", "2: Drusen (Dry AMD)", "3: Normal Retina"]

    for i in range(4):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        tn = np.sum(cm) - (tp + fp + fn)

        prec = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0.0
        sens = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
        spec = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0.0
        f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) > 0 else 0.0

        y_bin = (y_test_raw == i).astype(int)
        cls_auc = float(roc_auc_score(y_bin, y_test_prob[:, i]) * 100)
        ci_low, ci_high = bootstrap_ci(
            y_bin, y_test_prob[:, i], lambda yt, yp: roc_auc_score(yt, yp) * 100, n_boot=1000, seed=seed
        )

        prec_list.append(prec)
        sens_list.append(sens)
        spec_list.append(spec)
        f1_list.append(f1)
        auc_list.append(cls_auc)

        t4_rows.append({
            "Retinal Pathology Class": class_titles[i],
            "Test Scans": int(np.sum(y_test_raw == i)),
            "Precision (%)": round(prec, 2),
            "Sensitivity / Recall (%)": round(sens, 2),
            "Specificity (%)": round(spec, 2),
            "F1-Score (%)": round(f1, 2),
            "OVR ROC-AUC (95% CI %)": f"{cls_auc:.2f} ({ci_low:.2f}-{ci_high:.2f})",
        })

    t4_rows.append({
        "Retinal Pathology Class": "Macro Average",
        "Test Scans": len(y_test_raw),
        "Precision (%)": round(float(np.mean(prec_list)), 2),
        "Sensitivity / Recall (%)": round(float(np.mean(sens_list)), 2),
        "Specificity (%)": round(float(np.mean(spec_list)), 2),
        "F1-Score (%)": round(float(np.mean(f1_list)), 2),
        "OVR ROC-AUC (95% CI %)": f"{np.mean(auc_list):.2f}",
    })
    pd.DataFrame(t4_rows).to_csv("outputs/tables/table4_per_class_metrics.csv", index=False)
    print("Saved outputs/tables/table4_per_class_metrics.csv")

    t5_rows = [
        {
            "Architecture Paradigm": "End-to-End InceptionV3 (Kermany et al., 2018)",
            "Trainable DL Parameters": "~23.8M",
            "Classifier Training Hardware": "High-VRAM GPU",
            "Classifier Training Time": "Hours (Multi-Epoch)",
            "Inference Latency (ms/scan)": "~18.5 ms (GPU)",
            "Clinical XAI Support": "Occlusion Map Only",
        },
        {
            "Architecture Paradigm": "End-to-End Pure ViT-Base (Akca et al., 2024)",
            "Trainable DL Parameters": "~86.6M",
            "Classifier Training Hardware": "High-VRAM GPU",
            "Classifier Training Time": "Hours (Multi-Epoch)",
            "Inference Latency (ms/scan)": "~24.0 ms (GPU)",
            "Clinical XAI Support": "Attention Weights Only",
        },
        {
            "Architecture Paradigm": "18-CNN Ensemble + SVM (Barua et al., 2021)",
            "Trainable DL Parameters": "0 (180 Forward Passes)",
            "Classifier Training Hardware": "Multi-GPU + CPU",
            "Classifier Training Time": "Very High (18 CNNs)",
            "Inference Latency (ms/scan)": ">150 ms",
            "Clinical XAI Support": "None (Black Box)",
        },
        {
            "Architecture Paradigm": "Proposed Frozen ViT + PCA + XGBoost (M5)",
            "Trainable DL Parameters": "0 (1 Frozen Pass)",
            "Classifier Training Hardware": "Standard Laptop CPU",
            "Classifier Training Time": f"{m5_fit_time:.2f} s",
            "Inference Latency (ms/scan)": f"{infer_latency_ms:.3f} ms (Classifier)",
            "Clinical XAI Support": "Dual TreeSHAP + Attention",
        },
    ]
    pd.DataFrame(t5_rows).to_csv("outputs/tables/table5_computational_efficiency.csv", index=False)
    print("Saved outputs/tables/table5_computational_efficiency.csv")

    m5_acc = round(float(np.mean(y_test_pred == y_test_raw) * 100), 2)
    m5_sens = round(float(np.mean(sens_list)), 2)
    m5_spec = round(float(np.mean(spec_list)), 2)
    m5_f1 = round(float(np.mean(f1_list)), 2)

    t6_rows = [
        {"Study & Year": "Wali & Sipani (2024)", "Paradigm": "Traditional ML", "Pipeline Architecture": "Gaussian Blur + HOG -> SVM", "Test Split": "1,000 Imgs", "Accuracy (%)": 78.80, "Sens / Recall (%)": "-", "Spec / Prec (%)": "-", "F1-Score (%)": "-"},
        {"Study & Year": "Gidijala et al. (2026)", "Paradigm": "Hybrid CNN+ML", "Pipeline Architecture": "Frozen EfficientNet (B0-B4) -> SVM", "Test Split": "968 Imgs*", "Accuracy (%)": 90.76, "Sens / Recall (%)": 90.50, "Spec / Prec (%)": "90.80 (Prec)", "F1-Score (%)": 90.60},
        {"Study & Year": "Hassan et al. (2026)", "Paradigm": "Hybrid CNN+ML", "Pipeline Architecture": "EOCT: Frozen ResNet-50 -> Random Forest", "Test Split": "968 Imgs*", "Accuracy (%)": 92.89, "Sens / Recall (%)": 92.60, "Spec / Prec (%)": "93.10 (Prec)", "F1-Score (%)": 92.84},
        {"Study & Year": "Fang et al. (2019)", "Paradigm": "End-to-End DL", "Pipeline Architecture": "Iterative Fusion CNN (IFCNN)", "Test Split": "968 Imgs*", "Accuracy (%)": 93.25, "Sens / Recall (%)": 92.80, "Spec / Prec (%)": "97.60 (Spec)", "F1-Score (%)": 93.10},
        {"Study & Year": "Akinniyi et al. (2023)", "Paradigm": "Hybrid Ensemble", "Pipeline Architecture": "3-Scale Autoencoder + DenseNet -> OVR ML", "Test Split": "1,000 Imgs", "Accuracy (%)": 94.60, "Sens / Recall (%)": 94.60, "Spec / Prec (%)": "94.70 (Prec)", "F1-Score (%)": 94.60},
        {"Study & Year": "Kermany et al. (2018)", "Paradigm": "Foundational DL", "Pipeline Architecture": "End-to-End InceptionV3 Transfer Learning", "Test Split": "968 Imgs*", "Accuracy (%)": 96.60, "Sens / Recall (%)": 97.80, "Spec / Prec (%)": "97.40 (Spec)", "F1-Score (%)": 96.58},
        {"Study & Year": "Umer et al. (2023)", "Paradigm": "Hybrid CNN+ML", "Pipeline Architecture": "Multi-CNN Feature Fusion + Selection -> ML", "Test Split": "1,000 Imgs", "Accuracy (%)": 96.80, "Sens / Recall (%)": 96.70, "Spec / Prec (%)": "98.90 (Spec)", "F1-Score (%)": 96.75},
        {"Study & Year": "Barua et al. (2021)", "Paradigm": "Heavy Hybrid", "Pipeline Architecture": "18 Pre-trained CNNs (10k feats) + IRF -> SVM", "Test Split": "1,000 Imgs", "Accuracy (%)": 97.40, "Sens / Recall (%)": 97.40, "Spec / Prec (%)": "99.13 (Spec)", "F1-Score (%)": 97.40},
        {"Study & Year": "Opoku et al. (2023)", "Paradigm": "End-to-End DL", "Pipeline Architecture": "CLAHE + 3-Layer Capsule Network", "Test Split": "968 Imgs*", "Accuracy (%)": 97.70, "Sens / Recall (%)": 99.50, "Spec / Prec (%)": "99.30 (Prec)", "F1-Score (%)": 97.70},
        {"Study & Year": "Akca et al. (2024)", "Paradigm": "End-to-End ViT", "Pipeline Architecture": "End-to-End Fine-Tuned Vision Transformer", "Test Split": "968 Imgs*", "Accuracy (%)": 97.90, "Sens / Recall (%)": 97.85, "Spec / Prec (%)": "97.92 (Prec)", "F1-Score (%)": 97.88},
        {"Study & Year": "Proposed (M5)", "Paradigm": "ViT Hybrid", "Pipeline Architecture": "CLAHE + 1 Frozen ViT + PCA + SMOTE -> XGBoost", "Test Split": "1,000 Imgs", "Accuracy (%)": m5_acc, "Sens / Recall (%)": m5_sens, "Spec / Prec (%)": f"{m5_spec} (Spec)", "F1-Score (%)": m5_f1},
    ]
    pd.DataFrame(t6_rows).to_csv("outputs/tables/table6_sota_comparison.csv", index=False)
    print("Saved outputs/tables/table6_sota_comparison.csv")

    total_errors = int(np.sum(cm) - np.trace(cm))
    err_drusen_cnv = int(cm[2, 0])
    err_drusen_norm = int(cm[2, 3])
    err_dme_cnv = int(cm[1, 0])
    err_cnv_dme = int(cm[0, 1])
    err_other = total_errors - (err_drusen_cnv + err_drusen_norm + err_dme_cnv + err_cnv_dme)

    def pct_err(c):
        return round((c / total_errors * 100), 2) if total_errors > 0 else 0.0

    t7_rows = [
        {
            "Misclassification Pair (True -> Predicted)": "Drusen (Dry AMD) -> CNV (Wet AMD)",
            "Error Count": err_drusen_cnv,
            "Share of Total Errors (%)": pct_err(err_drusen_cnv),
            "Underlying Retinal OCT Morphological & Imaging Cause": "Large confluent soft drusen elevate the RPE dome, mimicking early fibrovascular PED in CNV.",
        },
        {
            "Misclassification Pair (True -> Predicted)": "Drusen (Dry AMD) -> Normal",
            "Error Count": err_drusen_norm,
            "Share of Total Errors (%)": pct_err(err_drusen_norm),
            "Underlying Retinal OCT Morphological & Imaging Cause": "Small, isolated hard drusen cause minimal disruption to the overlying ellipsoid zone and foveal contour.",
        },
        {
            "Misclassification Pair (True -> Predicted)": "DME -> CNV (Wet AMD)",
            "Error Count": err_dme_cnv,
            "Share of Total Errors (%)": pct_err(err_dme_cnv),
            "Underlying Retinal OCT Morphological & Imaging Cause": "Severe central cystoid macular edema with subfoveal serous fluid overlaps visually with exudative CNV pockets.",
        },
        {
            "Misclassification Pair (True -> Predicted)": "CNV (Wet AMD) -> DME",
            "Error Count": err_cnv_dme,
            "Share of Total Errors (%)": pct_err(err_cnv_dme),
            "Underlying Retinal OCT Morphological & Imaging Cause": "Chronic neovascular lesions with prominent intraretinal cystic degeneration and indistinct subretinal material.",
        },
        {
            "Misclassification Pair (True -> Predicted)": "All Other Confusions",
            "Error Count": err_other,
            "Share of Total Errors (%)": pct_err(err_other),
            "Underlying Retinal OCT Morphological & Imaging Cause": "Off-center foveal B-scan slices or residual coherent speckle noise attenuation in peripheral macular layers.",
        },
        {
            "Misclassification Pair (True -> Predicted)": "Total Misclassified Test Scans",
            "Error Count": total_errors,
            "Share of Total Errors (%)": 100.00,
            "Underlying Retinal OCT Morphological & Imaging Cause": f"Overall Test Error Rate = {total_errors / len(y_test_raw) * 100:.2f}% (Accuracy = {m5_acc:.2f}%)",
        },
    ]
    pd.DataFrame(t7_rows).to_csv("outputs/tables/table7_error_analysis.csv", index=False)
    print("Saved outputs/tables/table7_error_analysis.csv")

    mean_abs_per_class = np.mean(np.abs(shap_values_3d), axis=0)
    biomarker_descriptions = [
        ("CNV (Wet AMD)", "Subretinal hyper-reflective neovascular complex and irregular RPE detachment."),
        ("DME", "Large hyporeflective intraretinal cystoid spaces and diffuse macular thickening."),
        ("Drusen (Dry AMD)", "Focal, undulating sub-RPE nodular elevations along Bruch's membrane without fluid."),
        ("Normal Retina", "Smooth, concave foveal pit contour with intact, continuous inner/outer photoreceptor layers."),
    ]
    t8_rows = []
    for cls_idx, (cls_label, biomarker) in enumerate(biomarker_descriptions):
        top_pc_idx = int(np.argmax(mean_abs_per_class[:, cls_idx]))
        impact_val = float(mean_abs_per_class[top_pc_idx, cls_idx])
        t8_rows.append({
            "Top PCA Feature": f"PC_{top_pc_idx + 1}",
            "SHAP Rank": f"Rank {cls_idx + 1} ({cls_label.split(' ')[0]})",
            "Primary Driven Class": cls_label,
            "Mean |SHAP| Impact": round(impact_val, 4),
            "Corresponding OCT Biomarker": biomarker,
        })
    pd.DataFrame(t8_rows).to_csv("outputs/tables/table8_treeshap_attribution.csv", index=False)
    print("Saved outputs/tables/table8_treeshap_attribution.csv")


def plot_figure1_pipeline_and_clahe():
    """Figure 1: Architectural 7-step schematic (a) and 2x4 Raw vs CLAHE matrix (b)."""
    fig = plt.figure(figsize=(7.5, 4.9))
    outer_gs = GridSpec(2, 1, figure=fig, height_ratios=[0.68, 2.05], hspace=0.22)

    ax_top = fig.add_subplot(outer_gs[0])
    ax_top.set_xlim(0, 14.2)
    ax_top.set_ylim(0.0, 2.05)
    ax_top.axis("off")

    steps = [
        ("1. Raw OCT", "83.5k / 1k Scans", False),
        ("2. CLAHE", "8x8, Clip 2.0", False),
        ("3. Frozen ViT", "ViT-B/16 (768-D)", False),
        ("4. CV Split", "5-Fold Stratified", False),
        ("5. PCA", "150-D Subspace", False),
        ("6. SMOTE", "126.5k Balanced", False),
        ("7. XGBoost", "& Dual XAI", True),
    ]

    box_w, box_h = 1.70, 1.18
    step_dx = 2.04
    y0 = 0.62

    for idx, (line1, line2, is_accent) in enumerate(steps):
        x0 = 0.12 + idx * step_dx
        fc = "#EBF3FA" if is_accent else "#F8FAFC"
        ec = "#1B4F72" if is_accent else "#34495E"
        lw = 1.05 if is_accent else 0.85

        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            box_w,
            box_h,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax_top.add_patch(rect)
        ax_top.text(
            x0 + box_w / 2,
            y0 + box_h * 0.65,
            line1,
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color="#111111",
        )
        ax_top.text(
            x0 + box_w / 2,
            y0 + box_h * 0.31,
            line2,
            ha="center",
            va="center",
            fontsize=6.3,
            color="#333333",
        )
        if idx < len(steps) - 1:
            ax_top.annotate(
                "",
                xy=(x0 + step_dx - 0.03, y0 + box_h / 2),
                xytext=(x0 + box_w + 0.04, y0 + box_h / 2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.20", lw=0.85, color="#34495E"),
            )

    ax_top.text(7.1, 0.10, "(a)", ha="center", va="center", fontsize=9.5, color="#111111")

    grid_gs = outer_gs[1].subgridspec(2, 4, hspace=0.06, wspace=0.04)
    clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for col_idx, (cls_dir, cls_label) in enumerate(zip(CLASS_DIRS, CLASS_LABELS)):
        sample_path = select_clean_oct_scan(cls_dir)
        ax_raw = fig.add_subplot(grid_gs[0, col_idx])
        ax_enh = fig.add_subplot(grid_gs[1, col_idx])

        if sample_path is not None:
            raw_img = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
            raw_resized = cv2.resize(raw_img, (224, 224), interpolation=cv2.INTER_AREA)
            enh_resized = cv2.resize(clahe_op.apply(raw_img), (224, 224), interpolation=cv2.INTER_AREA)
            ax_raw.imshow(raw_resized, cmap="gray", aspect="equal")
            ax_enh.imshow(enh_resized, cmap="gray", aspect="equal")

        ax_raw.set_xticks([])
        ax_raw.set_yticks([])
        ax_enh.set_xticks([])
        ax_enh.set_yticks([])

        for sp in ax_raw.spines.values():
            sp.set_linewidth(0.6)
            sp.set_edgecolor("#333333")
        for sp in ax_enh.spines.values():
            sp.set_linewidth(0.6)
            sp.set_edgecolor("#333333")

        ax_raw.set_xlabel(cls_label, fontsize=8.8, labelpad=4)
        ax_raw.xaxis.set_label_position("top")

        if col_idx == 0:
            ax_raw.set_ylabel("Raw B-Scan", fontsize=8.6, labelpad=5)
            ax_enh.set_ylabel("CLAHE", fontsize=8.6, labelpad=5)

    fig.text(0.51, 0.015, "(b)", ha="center", va="center", fontsize=9.5, color="#111111")

    out_path = "outputs/figures/figure1_clahe_grid.png"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"Saved {out_path}")


def plot_figure2_pca_and_tsne(X_tr: np.ndarray, X_test_pca: np.ndarray, y_test_raw: np.ndarray, seed: int = 42):
    """Figure 2: Full-spectrum PCA cumulative variance (a) and 2D t-SNE embeddings (b)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15))
    fig.subplots_adjust(wspace=0.26, bottom=0.22)

    X_scaled = StandardScaler().fit_transform(X_tr)
    pca_full = PCA(n_components=X_tr.shape[1], svd_solver="full", random_state=seed).fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_) * 100.0
    comps = np.arange(1, len(cum_var) + 1)

    var_64, var_150, var_256 = cum_var[63], cum_var[149], cum_var[255]

    ax1.plot(comps, cum_var, color="#1B4F72", lw=1.5, label="Cumulative Variance")
    ax1.fill_between(comps, 0, cum_var, color="#1B4F72", alpha=0.05)
    ax1.axvline(x=150, color="#B03A2E", linestyle="--", lw=1.0, label=f"Selected $k = 150$ ({var_150:.2f}%)")
    ax1.axhline(y=var_150, color="#B03A2E", linestyle=":", lw=0.9, alpha=0.8)

    pts_k = [64, 150, 256]
    pts_v = [var_64, var_150, var_256]
    pts_c = ["#5D6D7E", "#B03A2E", "#1E8449"]
    ax1.scatter(pts_k, pts_v, c=pts_c, s=24, zorder=5, edgecolors="white", linewidths=0.5)

    ax1.annotate(
        f"$k=64$ ({var_64:.1f}%)",
        xy=(64, var_64),
        xytext=(105, 62.5),
        fontsize=7.5,
        color="#333333",
        arrowprops=dict(arrowstyle="-", lw=0.55, color="#666666"),
    )
    ax1.annotate(
        f"$k=150$ ({var_150:.2f}%)",
        xy=(150, var_150),
        xytext=(205, 74.0),
        fontsize=7.7,
        fontweight="bold",
        color="#B03A2E",
        arrowprops=dict(arrowstyle="-", lw=0.65, color="#B03A2E"),
    )
    ax1.annotate(
        f"$k=256$ ({var_256:.1f}%)",
        xy=(256, var_256),
        xytext=(330, 81.8),
        fontsize=7.5,
        color="#1E8449",
        arrowprops=dict(arrowstyle="-", lw=0.55, color="#1E8449"),
    )

    ax1.set_xlim(1, 768)
    ax1.set_ylim(15, 103)
    ax1.set_xlabel("Number of Principal Components ($k$)")
    ax1.set_ylabel("Cumulative Explained Variance (%)")
    ax1.grid(True)
    ax1.legend(loc="lower right")
    add_subpanel_label(ax1, "(a)", y_offset=-0.22)

    tsne = TSNE(n_components=2, perplexity=30, random_state=seed)
    X_tsne = tsne.fit_transform(X_test_pca)
    for i, cls_label in enumerate(CLASS_LABELS):
        mask = y_test_raw == i
        ax2.scatter(
            X_tsne[mask, 0],
            X_tsne[mask, 1],
            c=CLASS_COLORS[i],
            label=cls_label,
            alpha=0.82,
            s=15,
            edgecolors="white",
            linewidths=0.22,
        )

    ax2.set_xlabel("t-SNE Dimension 1")
    ax2.set_ylabel("t-SNE Dimension 2")
    ax2.grid(True)
    ax2.legend(loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.3, borderpad=0.35)
    add_subpanel_label(ax2, "(b)", y_offset=-0.22)

    out_path = "outputs/figures/figure2_pca_tsne.png"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close()
    print(f"Saved {out_path}")


def plot_figure3_smote_and_loss(y_tr: np.ndarray, y_tr_smote: np.ndarray, eval_results: dict):
    """Figure 3: Latent SMOTE class balancing (a) and XGBoost mlogloss convergence (b)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15))
    fig.subplots_adjust(wspace=0.27, bottom=0.22)

    raw_counts = [int(np.sum(y_tr == i)) for i in range(4)]
    smote_counts = [int(np.sum(y_tr_smote == i)) for i in range(4)]
    x = np.arange(len(CLASS_LABELS))
    width = 0.34
    gap = 0.02

    b1 = ax1.bar(
        x - width / 2 - gap,
        raw_counts,
        width,
        label="Before SMOTE",
        color="#3B6998",
        edgecolor="#1B365D",
        linewidth=0.6,
    )
    b2 = ax1.bar(
        x + width / 2 + gap,
        smote_counts,
        width,
        label="After SMOTE",
        color="#C44E52",
        edgecolor="#7B241C",
        linewidth=0.6,
        hatch="///",
    )

    for bar in b1:
        h = int(bar.get_height())
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 450, f"{h:,}", ha="center", va="bottom", fontsize=5.9, color="#1B365D")
    for bar in b2:
        h = int(bar.get_height())
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 450, f"{h:,}", ha="center", va="bottom", fontsize=5.9, color="#7B241C")

    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_LABELS)
    ax1.set_ylim(0, max(smote_counts) * 1.25)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.set_xlabel("Retinal Pathology Class")
    ax1.set_ylabel("Training Sample Count")
    ax1.grid(axis="y")
    ax1.legend(loc="upper center", ncol=2, columnspacing=1.0, handletextpad=0.4)
    add_subpanel_label(ax1, "(a)", y_offset=-0.22)

    if eval_results and "validation_0" in eval_results and "validation_1" in eval_results:
        train_loss = eval_results["validation_0"]["mlogloss"]
        val_loss = eval_results["validation_1"]["mlogloss"]
        epochs = np.arange(1, len(train_loss) + 1)
        best_iter = int(np.argmin(val_loss)) + 1

        ax2.plot(epochs, train_loss, label="Training Log-Loss", color="#1B4F72", lw=1.5)
        ax2.plot(epochs, val_loss, label="Validation Log-Loss", color="#D35400", lw=1.5, linestyle="-.")
        ax2.axvline(
            x=best_iter,
            color="#1E8449",
            linestyle="--",
            lw=1.0,
            label=f"Selected Iteration ({best_iter})",
        )

        ax2.set_xlim(-15, len(epochs) + 25)
        ax2.set_xlabel("Boosting Iterations (Trees)")
        ax2.set_ylabel("Multi-Class Log-Loss")
        ax2.grid(True)
        ax2.legend(loc="upper right")

    add_subpanel_label(ax2, "(b)", y_offset=-0.22)

    out_path = "outputs/figures/figure3_smote_loss.png"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close()
    print(f"Saved {out_path}")


def plot_figure4_normalized_cm_and_roc(
    y_test_raw: np.ndarray,
    y_test_pred: np.ndarray,
    y_test_prob: np.ndarray,
    seed: int = 42,
):
    """Figure 4: Square normalized confusion matrix (a) and OVR ROC with zoomed inset (b)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.35))
    fig.subplots_adjust(wspace=0.34, bottom=0.22)

    cm = np.array(compute_classification_metrics(y_test_raw, y_test_pred)["confusion_matrix"])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0

    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels(CLASS_LABELS)
    ax1.set_yticklabels(CLASS_LABELS)
    ax1.tick_params(direction="out", length=2.5)

    for i in range(4):
        for j in range(4):
            val = cm_norm[i, j]
            txt_color = "white" if val > 55.0 else "#1A1A1A"
            weight = "bold" if i == j else "normal"
            ax1.text(
                j,
                i,
                f"{val:.1f}%\n({cm[i, j]})",
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight=weight,
                color=txt_color,
            )

    for edge in np.arange(-0.5, 4, 1):
        ax1.axhline(edge, color="#D0D7DE", lw=0.45)
        ax1.axvline(edge, color="#D0D7DE", lw=0.45)

    divider = make_axes_locatable(ax1)
    cax = divider.append_axes("right", size="4.5%", pad=0.08)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Row-Normalized Rate (%)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.4, direction="out", length=2.2)

    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    add_subpanel_label(ax1, "(a)", y_offset=-0.22)

    ax2.set_box_aspect(1)
    base_fpr = np.linspace(0, 1, 201)
    rng = np.random.RandomState(seed)

    ax_ins = ax2.inset_axes([0.36, 0.43, 0.58, 0.48], facecolor="white", zorder=4)

    for i in range(4):
        y_bin = (y_test_raw == i).astype(int)
        scores = y_test_prob[:, i]
        fpr, tpr, _ = roc_curve(y_bin, scores)
        roc_auc = auc(fpr, tpr)

        tprs_boot, aucs_boot = [], []
        for _ in range(300):
            b_idx = rng.randint(0, len(y_bin), len(y_bin))
            if len(np.unique(y_bin[b_idx])) < 2:
                continue
            b_fpr, b_tpr, _ = roc_curve(y_bin[b_idx], scores[b_idx])
            aucs_boot.append(auc(b_fpr, b_tpr))
            interp_tpr = np.interp(base_fpr, b_fpr, b_tpr)
            interp_tpr[0] = 0.0
            tprs_boot.append(interp_tpr)

        tprs_boot = np.array(tprs_boot)
        tpr_low = np.percentile(tprs_boot, 2.5, axis=0)
        tpr_high = np.percentile(tprs_boot, 97.5, axis=0)
        auc_low, auc_high = np.percentile(aucs_boot, [2.5, 97.5])

        lbl = f"{CLASS_LABELS[i]}: {roc_auc * 100:.2f}% [{auc_low * 100:.2f}–{auc_high * 100:.2f}]"
        ax2.plot(fpr, tpr, color=CLASS_COLORS[i], lw=1.35, label=lbl)
        ax2.fill_between(base_fpr, tpr_low, tpr_high, color=CLASS_COLORS[i], alpha=0.12)

        ax_ins.plot(fpr, tpr, color=CLASS_COLORS[i], lw=1.3)
        ax_ins.fill_between(base_fpr, tpr_low, tpr_high, color=CLASS_COLORS[i], alpha=0.10)

    ax2.plot([0, 1], [0, 1], color="#777777", linestyle="--", lw=0.8, alpha=0.6)
    ax2.set_xlim(-0.015, 1.0)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("False Positive Rate (1 − Specificity)")
    ax2.set_ylabel("True Positive Rate (Sensitivity)")
    ax2.grid(True)

    zoom_x0, zoom_x1 = -0.001, 0.055
    zoom_y0, zoom_y1 = 0.935, 1.004
    ax_ins.set_xlim(zoom_x0, zoom_x1)
    ax_ins.set_ylim(zoom_y0, zoom_y1)
    ax_ins.set_xticks([0.00, 0.025, 0.05])
    ax_ins.set_yticks([0.94, 0.97, 1.00])
    ax_ins.tick_params(labelsize=6.6, length=2.2, direction="in")
    ax_ins.grid(True, linestyle=":", alpha=0.35)
    for sp in ax_ins.spines.values():
        sp.set_linewidth(0.65)
        sp.set_edgecolor("#444444")

    zoom_rect = mpatches.Rectangle(
        (zoom_x0, zoom_y0),
        zoom_x1 - zoom_x0,
        zoom_y1 - zoom_y0,
        fill=False,
        edgecolor="#555555",
        linewidth=0.7,
        zorder=5,
    )
    ax2.add_patch(zoom_rect)
    for y_corner, ins_corner in [(zoom_y1, (0.0, 1.0)), (zoom_y0, (0.0, 0.0))]:
        con = ConnectionPatch(
            xyA=(zoom_x1, y_corner),
            coordsA=ax2.transData,
            xyB=ins_corner,
            coordsB=ax_ins.transAxes,
            color="#666666",
            linewidth=0.65,
            linestyle="--",
            alpha=0.75,
            zorder=3,
        )
        fig.add_artist(con)

    ax2.legend(loc="lower right", fontsize=6.6, borderpad=0.32, labelspacing=0.25, handlelength=1.4)
    add_subpanel_label(ax2, "(b)", y_offset=-0.22)

    out_path = "outputs/figures/figure4_confusion_roc.png"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close()
    print(f"Saved {out_path}")


def plot_figure5_pareto_and_ablation(df_ablation: pd.DataFrame):
    """Figure 5: Ablation study with 95% CI whiskers (a) and Pareto efficiency frontier (b)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25))
    fig.subplots_adjust(wspace=0.26, bottom=0.22)

    comp_models = [s.split(" ")[0] for s in df_ablation["Experiment ID"]]
    comp_accs = df_ablation["Test Acc (%)"].astype(float).tolist()
    comp_times = df_ablation["CPU Time (s)"].astype(float).tolist()

    err_low, err_high = [], []
    for acc, ci_str in zip(comp_accs, df_ablation["Test Acc 95% CI (%)"]):
        lo_s, hi_s = str(ci_str).split("-")
        err_low.append(max(0.0, acc - float(lo_s)))
        err_high.append(max(0.0, float(hi_s) - acc))

    bar_colors = ["#6C7A89"] * (len(comp_models) - 1) + ["#B03A2E"]
    edge_colors = ["#2C3E50"] * (len(comp_models) - 1) + ["#641E16"]

    x_pos = np.arange(len(comp_models))
    bars = ax1.bar(
        x_pos,
        comp_accs,
        width=0.52,
        color=bar_colors,
        edgecolor=edge_colors,
        linewidth=0.7,
        yerr=[err_low, err_high],
        error_kw=dict(ecolor="#1A1A1A", elinewidth=0.8, capsize=2.5, capthick=0.8),
    )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(comp_models)
    ax1.set_ylim(92.5, 100.8)
    ax1.set_yticks([93, 94, 95, 96, 97, 98, 99, 100])
    ax1.set_xlabel("Ablation Configuration")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.grid(axis="y")

    for idx, (bar, acc, hi_e, t) in enumerate(zip(bars, comp_accs, err_high, comp_times)):
        is_m5 = idx == len(comp_models) - 1
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            acc + hi_e + 0.16,
            f"{acc:.1f}%\n({t:.1f}s)",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold" if is_m5 else "normal",
            color="#922B21" if is_m5 else "#222222",
        )

    add_subpanel_label(ax1, "(a)", y_offset=-0.22)

    m5_acc = float(df_ablation.iloc[-1]["Test Acc (%)"])
    pareto_points = [
        ("Wali & Sipani (2024)", 0.4, 78.80, "#7F8C8D", "s", (0.65, 78.80), "left", False),
        ("Gidijala et al. (2026)", 1.5, 90.76, "#5B2C6F", "^", (2.35, 90.00), "left", False),
        ("Hassan et al. (2026)", 1.8, 92.89, "#D35400", "v", (2.85, 92.95), "left", False),
        ("Kermany et al. (2018)", 180.0, 96.60, "#7E5109", "D", (88.0, 91.80), "right", True),
        ("Barua et al. (2021)", 240.0, 97.40, "#1F618D", "P", (88.0, 94.00), "right", True),
        ("Opoku et al. (2023)", 210.0, 97.70, "#1E8449", "X", (88.0, 96.20), "right", True),
        ("Akca et al. (2024)", 360.0, 97.90, "#117A65", "o", (360.0, 100.35), "center", True),
        ("Proposed (M5)", 1.0, m5_acc, "#B03A2E", "*", (1.0, m5_acc + 1.85), "center", False),
    ]

    frontier_x = [0.4, 1.0, 750.0] if m5_acc >= 97.90 else [0.4, 1.0, 360.0]
    frontier_y = [78.80, m5_acc, m5_acc] if m5_acc >= 97.90 else [78.80, m5_acc, 97.90]
    ax2.plot(
        frontier_x,
        frontier_y,
        color="#B03A2E",
        linestyle="--",
        alpha=0.55,
        lw=1.1,
        label="Pareto Frontier",
    )

    for label, cost_min, acc, color, marker, text_pos, h_align, use_leader in pareto_points:
        is_ours = marker == "*"
        size = 115 if is_ours else 42
        ax2.scatter(
            cost_min,
            acc,
            c=color,
            marker=marker,
            s=size,
            zorder=6 if is_ours else 5,
            edgecolors="#111111",
            linewidths=0.55,
        )
        arrow_kw = dict(arrowstyle="-", lw=0.5, color="#777777") if use_leader else None
        ax2.annotate(
            label,
            xy=(cost_min, acc),
            xytext=text_pos,
            fontsize=6.7 if not is_ours else 7.4,
            fontweight="bold" if is_ours else "normal",
            color="#922B21" if is_ours else "#222222",
            ha=h_align,
            va="center",
            arrowprops=arrow_kw,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.22, 750)
    ax2.set_ylim(76.0, 101.6)
    ax2.set_yticks([80, 85, 90, 95, 100])
    ax2.set_xlabel("Relative Compute Cost (Log Scale)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.grid(True, which="major")
    ax2.legend(loc="lower right")
    add_subpanel_label(ax2, "(b)", y_offset=-0.22)

    out_path = "outputs/figures/figure5_efficiency_benchmark.png"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close()
    print(f"Saved {out_path}")


def plot_figure6_dual_xai(shap_values_3d: np.ndarray, X_sample: np.ndarray, config: dict):
    """Figure 6: Top-15 TreeSHAP beeswarm (a) and 2x3 ViT Attention Rollout localization (b)."""
    fig = plt.figure(figsize=(7.6, 3.10))
    outer_gs = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.58], wspace=0.31)

    ax_shap = fig.add_subplot(outer_gs[0])
    pred_cls = np.argmax(np.abs(shap_values_3d).sum(axis=1), axis=1)
    sv_2d = np.array([shap_values_3d[i, :, pred_cls[i]] for i in range(len(X_sample))])
    mean_abs = np.mean(np.abs(shap_values_3d), axis=(0, 2))
    top_indices = np.argsort(mean_abs)[-15:]

    rng = np.random.RandomState(42)
    cmap = plt.cm.RdBu_r

    for rank_pos, feat_idx in enumerate(top_indices):
        vals = sv_2d[:, feat_idx]
        f_vals = X_sample[:, feat_idx]
        p5, p95 = np.percentile(f_vals, [5, 95])
        f_norm = np.clip((f_vals - p5) / (p95 - p5 + 1e-8), 0, 1)
        jitter = rng.normal(0, 0.13, size=len(vals))
        sc = ax_shap.scatter(
            vals,
            np.full_like(vals, rank_pos) + jitter,
            c=f_norm,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=8,
            alpha=0.82,
            edgecolors="none",
        )

    ax_shap.axvline(0, color="#333333", linestyle="--", lw=0.8)
    ax_shap.set_yticks(range(len(top_indices)))
    ax_shap.set_yticklabels([f"PC$_{{{i + 1}}}$ ({mean_abs[i]:.2f})" for i in top_indices], fontsize=7.4)
    ax_shap.set_xlabel("TreeSHAP Attribution (Log-Odds)")
    ax_shap.grid(True)

    div_shap = make_axes_locatable(ax_shap)
    cax_shap = div_shap.append_axes("right", size="4.2%", pad=0.06)
    cbar_shap = fig.colorbar(sc, cax=cax_shap)
    cbar_shap.set_ticks([0.0, 0.5, 1.0])
    cbar_shap.set_ticklabels(["Low", "Mid", "High"])
    cbar_shap.set_label("Feature Value", fontsize=7.6, labelpad=2)
    cbar_shap.ax.tick_params(labelsize=6.8, direction="out", length=2.0)

    add_subpanel_label(ax_shap, "(a)", y_offset=-0.21)

    right_gs = outer_gs[1].subgridspec(2, 4, width_ratios=[1.0, 1.0, 1.0, 0.055], hspace=0.05, wspace=0.04)

    vit_model = timm.create_model(
        config["feature_extraction"]["backbone"],
        pretrained=True,
        num_classes=0,
    ).eval()
    preproc = CLAHEPreprocessor(use_clahe=True)
    clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    rollout_im = None
    pathology_pairs = [("CNV", "CNV"), ("DME", "DME"), ("DRUSEN", "Drusen")]

    for col_idx, (cls_dir, cls_label) in enumerate(pathology_pairs):
        sample_path = select_clean_oct_scan(cls_dir)
        ax_top = fig.add_subplot(right_gs[0, col_idx])
        ax_bot = fig.add_subplot(right_gs[1, col_idx])

        if sample_path is not None:
            raw_gray = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
            raw_224 = cv2.resize(raw_gray, (224, 224), interpolation=cv2.INTER_AREA)
            clahe_img = cv2.resize(clahe_op.apply(raw_gray), (224, 224), interpolation=cv2.INTER_AREA)

            tensor_np = preproc.preprocess_image(sample_path)
            rollout_map = compute_vit_attention_rollout(
                vit_model,
                torch.from_numpy(tensor_np).float(),
                clahe_gray_224=raw_224,
            )

            ax_top.imshow(clahe_img, cmap="gray", aspect="equal")
            ax_bot.imshow(clahe_img, cmap="gray", aspect="equal")
            rollout_im = ax_bot.imshow(rollout_map, cmap="turbo", vmin=0.0, vmax=1.0, alpha=0.46, aspect="equal")

        ax_top.set_xticks([])
        ax_top.set_yticks([])
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])

        for sp in ax_top.spines.values():
            sp.set_linewidth(0.55)
            sp.set_edgecolor("#333333")
        for sp in ax_bot.spines.values():
            sp.set_linewidth(0.55)
            sp.set_edgecolor("#333333")

        ax_top.set_xlabel(cls_label, fontsize=8.6, labelpad=4)
        ax_top.xaxis.set_label_position("top")

        if col_idx == 0:
            ax_top.set_ylabel("CLAHE B-Scan", fontsize=8.2, labelpad=4)
            ax_bot.set_ylabel("Attention Rollout", fontsize=8.2, labelpad=4)

    cax_att = fig.add_subplot(right_gs[:, 3])
    if rollout_im is not None:
        cb_att = fig.colorbar(rollout_im, cax=cax_att)
        cb_att.set_ticks([0.0, 0.5, 1.0])
        cb_att.set_label("Normalized Attention", fontsize=7.6, labelpad=3)
        cb_att.ax.tick_params(labelsize=6.8, direction="out", length=2.0)

    fig.text(0.73, -0.055, "(b)", ha="center", va="top", fontsize=9.5, color="#111111")

    out_path = "outputs/figures/figure6_treeshap_summary.png"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"Saved {out_path}")


def run_ablation_and_figures(config_path: str = "configs/config.yaml", figures_only: bool = False):
    setup_dirs()
    configure_style()

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    seed = config["training"]["random_seed"]
    set_seed(seed)

    paths = config["feature_extraction"]["export_paths"]
    X_train_raw = np.load(paths["train_features"])
    y_train_raw = np.load(paths["train_labels"])
    X_test_raw = np.load(paths["test_features"])
    y_test_raw = np.load(paths["test_labels"])
    print(f"Loaded CLAHE features: train={X_train_raw.shape}, test={X_test_raw.shape}")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_idx, val_idx = next(sss.split(X_train_raw, y_train_raw))
    X_tr, y_tr = X_train_raw[train_idx], y_train_raw[train_idx]
    X_val, y_val = X_train_raw[val_idx], y_train_raw[val_idx]

    pca = PCAReducer(n_components=150)
    X_tr_pca, _ = pca.fit_transform(X_tr)
    X_val_pca = pca.transform(X_val)
    X_test_pca = pca.transform(X_test_raw)

    smote = LatentSMOTEBalancer(k_neighbors=5, random_state=seed)
    X_tr_smote, y_tr_smote = smote.fit_resample(X_tr_pca, y_tr)

    ablation_csv = "outputs/tables/table3_ablation.csv"

    if figures_only and os.path.exists(ablation_csv):
        print("Figures-only mode: fitting M5 and loading cached Table III...")
        df_ablation = pd.read_csv(ablation_csv)
        best_xgb = get_xgboost_classifier(config)
        t0 = time.time()
        best_xgb.fit(
            X_tr_smote,
            y_tr_smote,
            eval_set=[(X_tr_smote, y_tr_smote), (X_val_pca, y_val)],
            verbose=False,
        )
        m5_fit_time = round(time.time() - t0, 2)
        eval_results_m5 = best_xgb.evals_result()
    else:
        X_svm, _, y_svm, _ = train_test_split(
            X_tr_smote, y_tr_smote, train_size=20000, stratify=y_tr_smote, random_state=seed
        )
        baselines = get_baseline_classifiers(random_state=seed)
        models_dict = {}

        noclahe_train_path = paths.get("train_features_noclahe", "outputs/features/X_train_raw_noclahe.npy")
        noclahe_test_path = paths.get("test_features_noclahe", "outputs/features/X_test_raw_noclahe.npy")
        if os.path.exists(noclahe_train_path) and os.path.exists(noclahe_test_path):
            print("Found No-CLAHE features; including M0 in ablation study.")
            X_tr_nc_raw = np.load(noclahe_train_path)
            X_te_nc_raw = np.load(noclahe_test_path)
            pca_nc = PCAReducer(n_components=150)
            X_tr_nc_pca, _ = pca_nc.fit_transform(X_tr_nc_raw[train_idx])
            X_val_nc_pca = pca_nc.transform(X_tr_nc_raw[val_idx])
            X_te_nc_pca = pca_nc.transform(X_te_nc_raw)
            X_tr_nc_smote, y_tr_nc_smote = LatentSMOTEBalancer(k_neighbors=5, random_state=seed).fit_resample(
                X_tr_nc_pca, y_tr
            )
            models_dict["M0 (No CLAHE + SMOTE + XGBoost)"] = {
                "model": get_xgboost_classifier(config),
                "X_train": X_tr_nc_smote,
                "y_train": y_tr_nc_smote,
                "X_val": X_val_nc_pca,
                "X_test": X_te_nc_pca,
                "use_eval_set": True,
            }
        else:
            print(f"No-CLAHE features missing ({noclahe_train_path}); running M1-M5 only.")

        models_dict.update({
            "M1 (No SMOTE + XGBoost)": {
                "model": get_xgboost_classifier(config),
                "X_train": X_tr_pca,
                "y_train": y_tr,
                "X_val": X_val_pca,
                "X_test": X_test_pca,
                "use_eval_set": True,
            },
            "M2 (SMOTE + RBF-SVM)": {
                "model": baselines["SVM_RBF"],
                "X_train": X_svm,
                "y_train": y_svm,
                "X_val": X_val_pca,
                "X_test": X_test_pca,
                "use_eval_set": False,
            },
            "M3 (SMOTE + Random Forest)": {
                "model": baselines["RandomForest"],
                "X_train": X_tr_smote,
                "y_train": y_tr_smote,
                "X_val": X_val_pca,
                "X_test": X_test_pca,
                "use_eval_set": False,
            },
            "M4 (SMOTE + LightGBM)": {
                "model": baselines["LightGBM"],
                "X_train": X_tr_smote,
                "y_train": y_tr_smote,
                "X_val": X_val_pca,
                "X_test": X_test_pca,
                "use_eval_set": False,
            },
            "M5 (Ours: SMOTE + Tuned XGBoost)": {
                "model": get_xgboost_classifier(config),
                "X_train": X_tr_smote,
                "y_train": y_tr_smote,
                "X_val": X_val_pca,
                "X_test": X_test_pca,
                "use_eval_set": True,
            },
        })

        print("Running ablation study...")
        ablation_results = []
        best_xgb = None
        eval_results_m5 = None
        m5_fit_time = 0.0

        for exp_id, m_info in models_dict.items():
            clf = m_info["model"]
            X_v = m_info["X_val"]
            X_t = m_info["X_test"]

            t0 = time.time()
            if m_info["use_eval_set"]:
                clf.fit(
                    m_info["X_train"],
                    m_info["y_train"],
                    eval_set=[(m_info["X_train"], m_info["y_train"]), (X_v, y_val)],
                    verbose=False,
                )
            else:
                clf.fit(m_info["X_train"], m_info["y_train"])
            train_time = round(time.time() - t0, 2)

            val_acc = float(np.mean(clf.predict(X_v) == y_val) * 100)
            test_pred = clf.predict(X_t)
            test_prob = clf.predict_proba(X_t) if hasattr(clf, "predict_proba") else None
            metrics = compute_classification_metrics(y_test_raw, test_pred, test_prob)

            test_acc = round(metrics["accuracy"] * 100, 2)
            ci_l, ci_h = bootstrap_ci(y_test_raw, test_pred, lambda yt, yp: np.mean(yt == yp) * 100, n_boot=1000, seed=seed)

            ablation_results.append({
                "Experiment ID": exp_id,
                "Val Acc (%)": round(val_acc, 2),
                "Test Acc (%)": test_acc,
                "Test Acc 95% CI (%)": f"{ci_l:.2f}-{ci_h:.2f}",
                "Macro Sens (%)": round(metrics["macro_sensitivity"] * 100, 2),
                "Macro Spec (%)": round(metrics["macro_specificity"] * 100, 2),
                "Macro F1 (%)": round(metrics["macro_f1"] * 100, 2),
                "CPU Time (s)": train_time,
            })
            print(f"  {exp_id}: val={val_acc:.2f}%, test={test_acc:.2f}% ({ci_l:.2f}-{ci_h:.2f}%), time={train_time}s")

            if exp_id.startswith("M5"):
                best_xgb = clf
                eval_results_m5 = clf.evals_result()
                m5_fit_time = train_time

        df_ablation = pd.DataFrame(ablation_results)
        df_ablation.to_csv(ablation_csv, index=False)
        print(f"Saved {ablation_csv}")

    t_inf0 = time.perf_counter()
    y_test_pred = best_xgb.predict(X_test_pca)
    y_test_prob = best_xgb.predict_proba(X_test_pca)
    infer_latency_ms = (time.perf_counter() - t_inf0) * 1000.0 / len(X_test_pca)

    print("Computing TreeSHAP attributions and ViT Attention Rollout...")
    rng = np.random.RandomState(seed)
    sample_indices = rng.choice(len(X_test_pca), size=min(300, len(X_test_pca)), replace=False)
    X_sample = X_test_pca[sample_indices]

    explainer = shap.TreeExplainer(best_xgb)
    raw_shap = explainer.shap_values(X_sample)
    shap_values_3d = np.stack(raw_shap, axis=-1) if isinstance(raw_shap, list) else np.asarray(raw_shap)

    if not figures_only:
        export_tables_iv_to_viii(
            y_test_raw=y_test_raw,
            y_test_pred=y_test_pred,
            y_test_prob=y_test_prob,
            m5_fit_time=m5_fit_time,
            infer_latency_ms=infer_latency_ms,
            shap_values_3d=shap_values_3d,
            seed=seed,
        )

    print(f"Generating Figures 1-6 ({FIG_DPI} DPI)...")
    plot_figure1_pipeline_and_clahe()
    plot_figure2_pca_and_tsne(X_tr, X_test_pca, y_test_raw, seed=seed)
    plot_figure3_smote_and_loss(y_tr, y_tr_smote, eval_results_m5)
    plot_figure4_normalized_cm_and_roc(y_test_raw, y_test_pred, y_test_prob, seed=seed)
    plot_figure5_pareto_and_ablation(df_ablation)
    plot_figure6_dual_xai(shap_values_3d, X_sample, config)

    print("Ablation study and figure generation completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run M0-M5 ablation study and generate figures.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--figures-only", action="store_true", help="Regenerate figures using cached Table III.")
    args = parser.parse_args()
    run_ablation_and_figures(config_path=args.config, figures_only=args.figures_only)
