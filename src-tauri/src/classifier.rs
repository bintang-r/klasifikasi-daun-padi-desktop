use std::f64::consts::PI;
use std::io::Cursor;

use base64::Engine as _;
use image::{imageops::FilterType, ImageFormat, RgbImage};

use crate::model_types::{
    ClassCalculation, FeatureSummary, FeatureTopChannel, NaiveBayesModel, OodOutput,
    PreprocessConfig, SeverityHsvConfig, SeverityOutput,
};

/// Resize an RGB image to (w, h) using bilinear interpolation (matching PyTorch/OpenCV).
pub fn resize_rgb_bilinear(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    if img.width() == w && img.height() == h {
        img.clone()
    } else {
        image::imageops::resize(img, w, h, FilterType::Triangle)
    }
}

/// Convert resized RGB image (224x224) into NCHW float32 Vec matching ImageNet normalization.
pub fn rgb_to_nchw_f32(resized: &RgbImage, cfg: &PreprocessConfig) -> Vec<f32> {
    let w = resized.width() as usize;
    let h = resized.height() as usize;
    let hw = w * h;
    let mut out = vec![0.0f32; 3 * hw];

    let rescale = cfg.rescale as f32;
    let mean = [cfg.mean[0] as f32, cfg.mean[1] as f32, cfg.mean[2] as f32];
    let std = [cfg.std[0] as f32, cfg.std[1] as f32, cfg.std[2] as f32];

    let raw = resized.as_raw();
    for i in 0..hw {
        let base = i * 3;
        let r = raw[base] as f32 * rescale;
        let g = raw[base + 1] as f32 * rescale;
        let b = raw[base + 2] as f32 * rescale;

        out[i] = (r - mean[0]) / std[0];
        out[hw + i] = (g - mean[1]) / std[1];
        out[2 * hw + i] = (b - mean[2]) / std[2];
    }
    out
}

/// Exact RGB [0..255] -> HSV (H in [0..360], S in [0..1], V in [0..1]) matching OpenCV.
#[inline]
fn rgb_to_hsv_deg(r_u8: u8, g_u8: u8, b_u8: u8) -> (f32, f32, f32) {
    let r = r_u8 as f32 / 255.0;
    let g = g_u8 as f32 / 255.0;
    let b = b_u8 as f32 / 255.0;

    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;

    let h = if delta <= 1e-6 {
        0.0
    } else if (max - r).abs() <= 1e-6 {
        let mut deg = 60.0 * ((g - b) / delta);
        if deg < 0.0 {
            deg += 360.0;
        }
        deg
    } else if (max - g).abs() <= 1e-6 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };

    let s = if max <= 1e-6 { 0.0 } else { delta / max };
    (h, s, max)
}

/// Compute HSV lesion severity (%) + leaf_pixel_ratio + optional red-tinted lesion overlay PNG.
pub fn compute_hsv_severity(
    resized: &RgbImage,
    cfg: &SeverityHsvConfig,
    include_overlay: bool,
) -> SeverityOutput {
    let w = resized.width();
    let h = resized.height();
    let total_px = (w * h) as usize;

    let g_cfg = &cfg.healthy_green_hsv_deg;
    let yb_cfg = &cfg.lesion_yellow_brown_hsv_deg;
    let nc_cfg = &cfg.lesion_necrosis_dark_hsv_deg;
    let nc_v_max = nc_cfg.v_max.unwrap_or(0.40);

    let mut green_px: usize = 0;
    let mut lesion_px: usize = 0;
    let mut leaf_px: usize = 0;

    let mut overlay_img = if include_overlay {
        Some(resized.clone())
    } else {
        None
    };

    let raw = resized.as_raw();
    for i in 0..total_px {
        let idx = i * 3;
        let r = raw[idx];
        let g = raw[idx + 1];
        let b = raw[idx + 2];

        let (h_deg, s_norm, v_norm) = rgb_to_hsv_deg(r, g, b);

        let is_green = h_deg >= g_cfg.h_min
            && h_deg <= g_cfg.h_max
            && s_norm >= g_cfg.s_min
            && v_norm >= g_cfg.v_min;

        let is_yb = h_deg >= yb_cfg.h_min
            && h_deg < yb_cfg.h_max
            && s_norm >= yb_cfg.s_min
            && v_norm >= yb_cfg.v_min;

        let is_nc = h_deg >= nc_cfg.h_min
            && h_deg <= nc_cfg.h_max
            && s_norm >= nc_cfg.s_min
            && v_norm >= nc_cfg.v_min
            && v_norm <= nc_v_max;

        let is_lesion = is_yb || is_nc;
        let is_leaf = is_green || is_lesion;

        if is_green {
            green_px += 1;
        }
        if is_lesion {
            lesion_px += 1;
            if let Some(ref mut ov) = overlay_img {
                let ov_raw = ov.as_mut();
                ov_raw[idx] = (0.45 * r as f32 + 0.55 * 235.0) as u8;
                ov_raw[idx + 1] = (0.45 * g as f32 + 0.55 * 50.0) as u8;
                ov_raw[idx + 2] = (0.45 * b as f32 + 0.55 * 50.0) as u8;
            }
        }
        if is_leaf {
            leaf_px += 1;
        }
    }

    let leaf_pixel_ratio = leaf_px as f64 / (total_px.max(1) as f64);
    let green_pixel_ratio = green_px as f64 / (total_px.max(1) as f64);
    let severity_pct = if leaf_px > 0 {
        (lesion_px as f64 / leaf_px as f64) * 100.0
    } else {
        0.0
    };

    let level = if severity_pct < cfg.thresholds.ringan_max_pct {
        "Ringan".to_string()
    } else if severity_pct <= cfg.thresholds.sedang_max_pct {
        "Sedang".to_string()
    } else {
        "Berat".to_string()
    };

    let overlay_png_base64 = overlay_img.and_then(|ov| {
        let mut buf = Cursor::new(Vec::new());
        if ov.write_to(&mut buf, ImageFormat::Png).is_ok() {
            Some(format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
            ))
        } else {
            None
        }
    });

    SeverityOutput {
        severity_pct: (severity_pct * 100.0).round() / 100.0,
        level,
        leaf_pixels: leaf_px,
        lesion_pixels: lesion_px,
        leaf_pixel_ratio: (leaf_pixel_ratio * 100_000.0).round() / 100_000.0,
        green_pixel_ratio: (green_pixel_ratio * 100_000.0).round() / 100_000.0,
        overlay_png_base64,
    }
}

pub struct NaiveBayesInferenceResult {
    pub is_rice_leaf: bool,
    pub predicted_class: String,
    pub top_probability_pct: f64,
    pub is_healthy: bool,
    pub class_calculations: Vec<ClassCalculation>,
    pub ood: OodOutput,
    pub feature_summary: FeatureSummary,
}

/// Core 1:1 Rust implementation of StandardScaler -> PCA -> Gaussian Naive Bayes + 3-Signal OOD Gate.
pub fn classify_feature_vector(
    raw_feat: &[f64],
    model: &NaiveBayesModel,
    leaf_pixel_ratio: f64,
    ood_enabled_override: bool,
) -> NaiveBayesInferenceResult {
    let raw_dim = raw_feat.len();
    let mut f_min = f64::INFINITY;
    let mut f_max = f64::NEG_INFINITY;
    let mut f_sum = 0.0f64;
    let mut sq_sum = 0.0f64;
    let mut active_nonzero = 0usize;

    for &v in raw_feat {
        if v < f_min {
            f_min = v;
        }
        if v > f_max {
            f_max = v;
        }
        f_sum += v;
        sq_sum += v * v;
        if v > 1e-6 {
            active_nonzero += 1;
        }
    }
    let l2_norm = sq_sum.sqrt().max(1e-12);
    let f_mean = if raw_dim > 0 {
        f_sum / raw_dim as f64
    } else {
        0.0
    };

    // 16-bin activation profile across the 1280 MobileNetV2 channels for live feature visualization
    let n_bins = 16usize;
    let bin_size = (raw_dim / n_bins).max(1);
    let mut profile_bins = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let start = b * bin_size;
        let end = if b == n_bins - 1 {
            raw_dim
        } else {
            ((b + 1) * bin_size).min(raw_dim)
        };
        if start < end {
            let sum_b: f64 = raw_feat[start..end].iter().sum();
            let avg = sum_b / (end - start) as f64;
            profile_bins.push((avg * 1000.0).round() / 1000.0);
        } else {
            profile_bins.push(0.0);
        }
    }

    // Top 8 strongest MobileNetV2 channels
    let mut indexed: Vec<(usize, f64)> = raw_feat.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_channels: Vec<FeatureTopChannel> = indexed
        .into_iter()
        .take(8)
        .map(|(idx, val)| FeatureTopChannel {
            channel_idx: idx,
            value: (val * 1000.0).round() / 1000.0,
        })
        .collect();

    // 1. Cosine similarity against L2-normalized class centroids (1280-dim MobileNetV2 space)
    let n_classes = model.classes.len();
    let mut cosine_sims = vec![0.0f64; n_classes];
    if let Some(ref ood_cfg) = model.ood_detector {
        for (k, centroid) in ood_cfg.class_centroids_1280_l2.iter().enumerate() {
            if k < n_classes && centroid.len() == raw_dim {
                let mut dot = 0.0f64;
                for i in 0..raw_dim {
                    dot += (raw_feat[i] / l2_norm) * centroid[i];
                }
                cosine_sims[k] = dot;
            }
        }
    }
    let max_cosine_sim = cosine_sims
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    // 2. StandardScaler
    let mut z: Vec<f64> = if model.scaler.enabled {
        raw_feat
            .iter()
            .enumerate()
            .map(|(i, &v)| (v - model.scaler.mean[i]) / model.scaler.scale[i])
            .collect()
    } else {
        raw_feat.to_vec()
    };

    // 3. PCA projection: (z - pca.mean) @ pca.components^T
    if model.pca.enabled {
        let centered: Vec<f64> = z
            .iter()
            .enumerate()
            .map(|(i, &v)| v - model.pca.mean[i])
            .collect();
        let mut proj = Vec::with_capacity(model.pca.n_components);
        for comp in &model.pca.components {
            let mut acc = 0.0f64;
            for (c_val, &x_val) in comp.iter().zip(centered.iter()) {
                acc += c_val * x_val;
            }
            proj.push(acc);
        }
        z = proj;
    }

    let transformed_dim = z.len();

    // 4. Gaussian Naive Bayes Log-Prior, Log-Likelihood, Joint Log-Posterior, & RMS Mahalanobis
    let gnb = &model.gaussian_nb;
    let mut log_likelihoods = Vec::with_capacity(n_classes);
    let mut joint_logs = Vec::with_capacity(n_classes);
    let mut maha_rms_list = Vec::with_capacity(n_classes);

    let two_pi = 2.0 * PI;
    for k in 0..n_classes {
        let theta_k = &gnb.theta[k];
        let var_k = &gnb.var[k];
        let mut term1 = 0.0f64;
        let mut sum_sq_over_var = 0.0f64;

        for j in 0..transformed_dim {
            let v = var_k[j];
            let diff = z[j] - theta_k[j];
            term1 += (two_pi * v).ln();
            sum_sq_over_var += (diff * diff) / v;
        }
        let ll = -0.5 * term1 - 0.5 * sum_sq_over_var;
        let maha_rms = (sum_sq_over_var / (transformed_dim.max(1) as f64)).sqrt();
        let jl = gnb.class_log_prior[k] + ll;

        log_likelihoods.push(ll);
        maha_rms_list.push(maha_rms);
        joint_logs.push(jl);
    }

    // Stable Log-Sum-Exp normalization -> probabilities summing to 1.0 (100%)
    let max_jl = joint_logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = joint_logs.iter().map(|&jl| (jl - max_jl).exp()).sum();
    let log_prob_x = max_jl + sum_exp.ln();
    let probs: Vec<f64> = joint_logs
        .iter()
        .map(|&jl| (jl - log_prob_x).exp())
        .collect();

    let max_ll = log_likelihoods
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let min_maha = maha_rms_list
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    // 5. Evaluate 3-Signal OOD Detector (reject non-rice-leaf objects)
    let (ood_active, min_cos_th, min_ll_th, max_maha_th, min_leaf_th, reject_reasons) =
        if let Some(ref ood_cfg) = model.ood_detector {
            let active = ood_cfg.enabled && ood_enabled_override;
            let th = &ood_cfg.thresholds;
            let mut reasons = Vec::new();
            if active {
                if max_cosine_sim < th.min_cosine_similarity {
                    reasons.push(format!(
                        "Kemiripan fitur daun padi rendah ({:.3} < {:.3})",
                        max_cosine_sim, th.min_cosine_similarity
                    ));
                }
                if max_ll < th.min_log_likelihood {
                    reasons.push(format!(
                        "Log-Likelihood di luar distribusi daun padi ({:.1} < {:.1})",
                        max_ll, th.min_log_likelihood
                    ));
                }
                if min_maha > th.max_mahalanobis_rms {
                    reasons.push(format!(
                        "Jarak Mahalanobis terlalu jauh ({:.2} > {:.2})",
                        min_maha, th.max_mahalanobis_rms
                    ));
                }
                if leaf_pixel_ratio < th.min_leaf_pixel_ratio {
                    reasons.push(format!(
                        "Area piksel warna daun terlalu sedikit ({:.1}% < {:.1}%)",
                        leaf_pixel_ratio * 100.0,
                        th.min_leaf_pixel_ratio * 100.0
                    ));
                }
            }
            (
                active,
                th.min_cosine_similarity,
                th.min_log_likelihood,
                th.max_mahalanobis_rms,
                th.min_leaf_pixel_ratio,
                reasons,
            )
        } else {
            (false, 0.0, f64::NEG_INFINITY, f64::INFINITY, 0.0, Vec::new())
        };

    let is_rice_leaf = !ood_active || reject_reasons.is_empty();

    // 6. Build sorted class calculations (highest probability first)
    let mut class_calculations: Vec<ClassCalculation> = (0..n_classes)
        .map(|k| ClassCalculation {
            class_name: model.classes[k].clone(),
            prior: gnb.class_prior[k],
            log_prior: gnb.class_log_prior[k],
            log_likelihood: log_likelihoods[k],
            joint_log_posterior: joint_logs[k],
            mahalanobis_rms: maha_rms_list[k],
            cosine_similarity: cosine_sims[k],
            probability: probs[k],
            probability_pct: (probs[k] * 10000.0).round() / 100.0,
        })
        .collect();

    class_calculations.sort_by(|a, b| {
        b.probability
            .partial_cmp(&a.probability)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let top = &class_calculations[0];
    let predicted_class = if is_rice_leaf {
        top.class_name.clone()
    } else {
        "Bukan Daun Padi".to_string()
    };
    let is_healthy = is_rice_leaf && top.class_name.eq_ignore_ascii_case("sehat");

    NaiveBayesInferenceResult {
        is_rice_leaf,
        predicted_class,
        top_probability_pct: if is_rice_leaf { top.probability_pct } else { 0.0 },
        is_healthy,
        class_calculations,
        ood: OodOutput {
            enabled: ood_active,
            is_rice_leaf,
            max_cosine_sim,
            max_log_likelihood: max_ll,
            min_mahalanobis_rms: min_maha,
            leaf_pixel_ratio,
            min_cosine_threshold: min_cos_th,
            min_log_likelihood_threshold: min_ll_th,
            max_mahalanobis_threshold: max_maha_th,
            min_leaf_ratio_threshold: min_leaf_th,
            reject_reasons,
        },
        feature_summary: FeatureSummary {
            raw_dim,
            transformed_dim,
            min: f_min,
            max: f_max,
            mean: f_mean,
            l2_norm,
            active_nonzero,
            profile_bins,
            top_channels,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_colab_verification_sample_parity() {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("models")
            .join("naive_bayes_model.json");
        let content = std::fs::read_to_string(&model_path)
            .expect("models/naive_bayes_model.json must exist for parity test");
        let model: NaiveBayesModel =
            serde_json::from_str(&content).expect("Valid naive_bayes_model.json");

        let sample = model
            .verification_sample
            .as_ref()
            .expect("verification_sample must be present");

        let res = classify_feature_vector(
            &sample.raw_feature_1280,
            &model,
            sample.leaf_pixel_ratio,
            true,
        );

        assert_eq!(res.is_rice_leaf, sample.expected_is_rice_leaf);
        assert_eq!(res.predicted_class, sample.expected_predicted_class);
        assert!(
            (res.ood.max_cosine_sim - sample.expected_max_cosine_sim).abs() < 1e-6,
            "Cosine sim mismatch: {} vs {}",
            res.ood.max_cosine_sim,
            sample.expected_max_cosine_sim
        );
        assert!(
            (res.ood.min_mahalanobis_rms - sample.expected_min_mahalanobis_rms).abs() < 1e-6,
            "Mahalanobis RMS mismatch"
        );

        // Verify exact probability parity for every class
        for (idx, cls_name) in model.classes.iter().enumerate() {
            let calc = res
                .class_calculations
                .iter()
                .find(|c| c.class_name == *cls_name)
                .unwrap();
            assert!(
                (calc.probability - sample.expected_probabilities[idx]).abs() < 1e-6,
                "Probability mismatch for {}: {} vs {}",
                cls_name,
                calc.probability,
                sample.expected_probabilities[idx]
            );
            assert!(
                (calc.log_likelihood - sample.expected_log_likelihood[idx]).abs() < 1e-5,
                "Log-likelihood mismatch for {}",
                cls_name
            );
        }
    }
}
