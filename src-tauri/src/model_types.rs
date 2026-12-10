use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PreprocessConfig {
    pub input_width: u32,
    pub input_height: u32,
    pub color_space: String,
    pub layout: String,
    pub rescale: f64,
    pub mean: [f64; 3],
    pub std: [f64; 3],
    pub interpolation: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ScalerConfig {
    pub enabled: bool,
    #[serde(default)]
    pub mean: Vec<f64>,
    #[serde(default)]
    pub scale: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PcaConfig {
    pub enabled: bool,
    #[serde(default)]
    pub n_components: usize,
    #[serde(default)]
    pub explained_variance_ratio_sum: f64,
    #[serde(default)]
    pub mean: Vec<f64>,
    #[serde(default)]
    pub components: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GaussianNbParams {
    pub var_smoothing: f64,
    pub epsilon: f64,
    pub class_prior: Vec<f64>,
    pub class_log_prior: Vec<f64>,
    pub theta: Vec<Vec<f64>>,
    pub var: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HsvRange {
    pub h_min: f32,
    pub h_max: f32,
    pub s_min: f32,
    pub v_min: f32,
    pub v_max: Option<f32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SeverityThresholds {
    pub sehat_max_pct: f64,
    pub ringan_max_pct: f64,
    pub sedang_max_pct: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SeverityHsvConfig {
    pub description: String,
    pub healthy_green_hsv_deg: HsvRange,
    pub lesion_yellow_brown_hsv_deg: HsvRange,
    pub lesion_necrosis_dark_hsv_deg: HsvRange,
    pub thresholds: SeverityThresholds,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OodThresholds {
    pub min_cosine_similarity: f64,
    pub min_log_likelihood: f64,
    pub max_mahalanobis_rms: f64,
    pub min_leaf_pixel_ratio: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OodDetectorConfig {
    pub enabled: bool,
    pub description: String,
    pub val_percentile_used: f64,
    pub class_centroids_1280_l2: Vec<Vec<f64>>,
    pub thresholds: OodThresholds,
    pub decision_rule: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VerificationSample {
    pub source_file: String,
    pub actual_label: String,
    pub raw_feature_1280: Vec<f64>,
    pub leaf_pixel_ratio: f64,
    pub expected_is_rice_leaf: bool,
    pub expected_max_cosine_sim: f64,
    pub expected_min_mahalanobis_rms: f64,
    pub expected_log_prior: Vec<f64>,
    pub expected_log_likelihood: Vec<f64>,
    pub expected_joint_log_posterior: Vec<f64>,
    pub expected_probabilities: Vec<f64>,
    pub expected_predicted_class: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NaiveBayesModel {
    pub schema_version: String,
    pub title: String,
    pub model_name: String,
    pub skema_kelas: String,
    pub classes: Vec<String>,
    pub preprocess: PreprocessConfig,
    pub scaler: ScalerConfig,
    pub pca: PcaConfig,
    pub gaussian_nb: GaussianNbParams,
    pub severity_hsv: SeverityHsvConfig,
    pub ood_detector: Option<OodDetectorConfig>,
    pub verification_sample: Option<VerificationSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassCalculation {
    pub class_name: String,
    pub prior: f64,
    pub log_prior: f64,
    pub log_likelihood: f64,
    pub joint_log_posterior: f64,
    pub mahalanobis_rms: f64,
    pub cosine_similarity: f64,
    pub probability: f64,
    pub probability_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeverityOutput {
    pub severity_pct: f64,
    pub level: String,
    pub leaf_pixels: usize,
    pub lesion_pixels: usize,
    pub leaf_pixel_ratio: f64,
    pub green_pixel_ratio: f64,
    pub overlay_png_base64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OodOutput {
    pub enabled: bool,
    pub is_rice_leaf: bool,
    pub max_cosine_sim: f64,
    pub max_log_likelihood: f64,
    pub min_mahalanobis_rms: f64,
    pub leaf_pixel_ratio: f64,
    pub min_cosine_threshold: f64,
    pub min_log_likelihood_threshold: f64,
    pub max_mahalanobis_threshold: f64,
    pub min_leaf_ratio_threshold: f64,
    pub reject_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureTopChannel {
    pub channel_idx: usize,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureSummary {
    pub raw_dim: usize,
    pub transformed_dim: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub l2_norm: f64,
    pub active_nonzero: usize,
    #[serde(default)]
    pub profile_bins: Vec<f64>,
    #[serde(default)]
    pub top_channels: Vec<FeatureTopChannel>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimingMs {
    pub preprocess_ms: f64,
    pub mobilenet_onnx_ms: f64,
    pub naive_bayes_ms: f64,
    pub hsv_severity_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationOutput {
    pub is_rice_leaf: bool,
    pub predicted_class: String,
    pub top_probability_pct: f64,
    pub is_healthy: bool,
    pub class_calculations: Vec<ClassCalculation>,
    pub severity: SeverityOutput,
    pub ood: OodOutput,
    pub feature_summary: FeatureSummary,
    pub timing_ms: TimingMs,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatusInfo {
    pub loaded: bool,
    pub model_dir: String,
    pub model_name: String,
    pub skema_kelas: String,
    pub classes: Vec<String>,
    pub has_evaluation_report: bool,
    pub has_ood_detector: bool,
    pub input_size: [u32; 2],
    pub pca_dim: Option<usize>,
    pub runtime_backend: String,
}
