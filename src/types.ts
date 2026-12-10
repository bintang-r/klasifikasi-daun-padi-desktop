export interface ClassCalculation {
  class_name: string;
  prior: number;
  log_prior: number;
  log_likelihood: number;
  joint_log_posterior: number;
  mahalanobis_rms: number;
  cosine_similarity: number;
  probability: number;
  probability_pct: number;
}

export interface SeverityOutput {
  severity_pct: number;
  level: string;
  leaf_pixels: number;
  lesion_pixels: number;
  leaf_pixel_ratio: number;
  green_pixel_ratio: number;
  overlay_png_base64: string | null;
}

export interface OodOutput {
  enabled: boolean;
  is_rice_leaf: boolean;
  max_cosine_sim: number;
  max_log_likelihood: number;
  min_mahalanobis_rms: number;
  leaf_pixel_ratio: number;
  min_cosine_threshold: number;
  min_log_likelihood_threshold: number;
  max_mahalanobis_threshold: number;
  min_leaf_ratio_threshold: number;
  reject_reasons: string[];
}

export interface FeatureTopChannel {
  channel_idx: number;
  value: number;
}

export interface FeatureSummary {
  raw_dim: number;
  transformed_dim: number;
  min: number;
  max: number;
  mean: number;
  l2_norm: number;
  active_nonzero: number;
  profile_bins: number[];
  top_channels: FeatureTopChannel[];
}

export interface TimingMs {
  preprocess_ms: number;
  mobilenet_onnx_ms: number;
  naive_bayes_ms: number;
  hsv_severity_ms: number;
  total_ms: number;
}

export interface ClassificationOutput {
  is_rice_leaf: boolean;
  predicted_class: string;
  top_probability_pct: number;
  is_healthy: boolean;
  class_calculations: ClassCalculation[];
  severity: SeverityOutput;
  ood: OodOutput;
  feature_summary: FeatureSummary;
  timing_ms: TimingMs;
}

export interface ModelStatusInfo {
  loaded: boolean;
  model_dir: string;
  model_name: string;
  skema_kelas: string;
  classes: string[];
  has_evaluation_report: boolean;
  has_ood_detector: boolean;
  input_size: [number, number];
  pca_dim: number | null;
  runtime_backend: string;
}

export interface HistoryEntry {
  id: string;
  timestamp_unix_ms: number;
  timestamp_label: string;
  source_mode: string;
  source_name: string;
  thumbnail_data_url: string;
  result: ClassificationOutput;
}

export interface EvaluationReport {
  schema_version: string;
  generated_at_utc: string;
  title: string;
  skema_kelas: string;
  classes: string[];
  dataset_summary: {
    total_images: number;
    split_counts: {
      train: number;
      validation: number;
      test: number;
    };
    class_distribution: Record<string, number>;
    hsv_severity_by_class: Array<{
      Kelas: string;
      "Mean_Keparahan_%": number;
      "Median_Keparahan_%": number;
      "Mean_Leaf_Ratio_%": number;
    }>;
  };
  feature_extraction: {
    backbone: string;
    input_size: [number, number];
    feature_dim: number;
    device_used: string;
    extraction_seconds: number;
    onnx_max_abs_diff: number;
  };
  model_comparison: Array<{
    model: string;
    train_acc: number;
    val_acc: number;
    train_macro_f1: number;
    val_macro_f1: number;
    val_weighted_f1: number;
    overfit_gap: number;
    fit_time_s: number;
  }>;
  var_smoothing_tuning: Array<{
    var_smoothing: number;
    train_macro_f1: number;
    val_macro_f1: number;
    val_acc: number;
  }>;
  cross_validation: {
    n_folds: number;
    accuracy_mean: number;
    accuracy_std: number;
    macro_f1_mean: number;
    macro_f1_std: number;
    weighted_f1_mean: number;
    weighted_f1_std: number;
  };
  ood_detector_evaluation: {
    val_percentile_used: number;
    min_cosine_similarity: number;
    min_log_likelihood: number;
    max_mahalanobis_rms: number;
    min_leaf_pixel_ratio: number;
    id_test_acceptance_rate: number;
    synthetic_ood_rejection_rate: number;
  };
  final_test_evaluation: {
    selected_model: string;
    accuracy: number;
    accuracy_ci_95: [number, number];
    macro_precision: number;
    macro_recall: number;
    macro_f1: number;
    macro_f1_ci_95: [number, number];
    weighted_f1: number;
    macro_roc_auc: number;
    fit_seconds: number;
    test_inference_ms: number;
    per_class_metrics: Array<{
      class_name: string;
      precision: number;
      recall: number;
      f1_score: number;
      support: number;
      roc_auc: number;
    }>;
    confusion_matrix: number[][];
    confusion_matrix_normalized_pct: number[][];
    roc_curves: Record<
      string,
      {
        auc: number;
        fpr: number[];
        tpr: number[];
      }
    >;
    pca_2d_scatter: {
      explained_variance_pct: [number, number];
      points: Array<{
        x: number;
        y: number;
        label: string;
        correct: boolean;
      }>;
    };
  };
}
