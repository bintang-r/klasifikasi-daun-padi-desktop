use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use image::RgbImage;
use parking_lot::RwLock;
use serde_json::Value;
use tract_onnx::prelude::*;

use crate::classifier::{
    classify_feature_vector, compute_hsv_severity, resize_rgb_bilinear, rgb_to_nchw_f32,
};
use crate::model_types::{ClassificationOutput, ModelStatusInfo, NaiveBayesModel, TimingMs};

type OnnxPlan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

struct LoadedBundle {
    model_dir: PathBuf,
    onnx_plan: OnnxPlan,
    nb_model: NaiveBayesModel,
    evaluation_report: Option<Value>,
}

pub struct InferenceEngine {
    bundle: RwLock<Option<LoadedBundle>>,
}

impl InferenceEngine {
    pub fn new() -> Self {
        Self {
            bundle: RwLock::new(None),
        }
    }

    pub fn load_from_dir(&self, dir: &Path) -> Result<ModelStatusInfo> {
        let onnx_path = dir.join("mobilenetv2_features.onnx");
        let nb_path = dir.join("naive_bayes_model.json");
        let report_path = dir.join("evaluation_report.json");

        if !onnx_path.exists() {
            return Err(anyhow!(
                "File mobilenetv2_features.onnx tidak ditemukan di {}",
                dir.display()
            ));
        }
        if !nb_path.exists() {
            return Err(anyhow!(
                "File naive_bayes_model.json tidak ditemukan di {}",
                dir.display()
            ));
        }

        let nb_str = fs::read_to_string(&nb_path)
            .with_context(|| format!("Gagal membaca {}", nb_path.display()))?;
        let nb_model: NaiveBayesModel =
            serde_json::from_str(&nb_str).context("Format naive_bayes_model.json tidak valid")?;

        let h = nb_model.preprocess.input_height as usize;
        let w = nb_model.preprocess.input_width as usize;

        let onnx_plan = tract_onnx::onnx()
            .model_for_path(&onnx_path)
            .with_context(|| format!("Gagal memuat ONNX dari {}", onnx_path.display()))?
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, h, w)))?
            .into_optimized()?
            .into_runnable()?;

        let evaluation_report = if report_path.exists() {
            let rep_str = fs::read_to_string(&report_path).ok();
            rep_str.and_then(|s| serde_json::from_str::<Value>(&s).ok())
        } else {
            None
        };

        let loaded = LoadedBundle {
            model_dir: dir.to_path_buf(),
            onnx_plan,
            nb_model,
            evaluation_report,
        };

        *self.bundle.write() = Some(loaded);
        Ok(self.status())
    }

    pub fn import_bundle_zip(&self, zip_path: &Path, target_dir: &Path) -> Result<ModelStatusInfo> {
        let file = fs::File::open(zip_path)
            .with_context(|| format!("Gagal membuka file ZIP: {}", zip_path.display()))?;
        let mut archive = zip::ZipArchive::new(file).context("File bukan arsip ZIP yang valid")?;

        fs::create_dir_all(target_dir)?;

        let wanted = [
            "mobilenetv2_features.onnx",
            "naive_bayes_model.json",
            "evaluation_report.json",
        ];
        let mut extracted_count = 0usize;

        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            if entry.is_dir() {
                continue;
            }
            let entry_name = entry.name().replace('\\', "/");
            let base_name = entry_name.rsplit('/').next().unwrap_or("");
            if wanted.contains(&base_name) {
                let mut buf = Vec::with_capacity(entry.size() as usize);
                entry.read_to_end(&mut buf)?;
                fs::write(target_dir.join(base_name), buf)?;
                extracted_count += 1;
            }
        }

        if extracted_count < 2 {
            return Err(anyhow!(
                "Arsip ZIP tidak berisi mobilenetv2_features.onnx & naive_bayes_model.json"
            ));
        }

        self.load_from_dir(target_dir)
    }

    pub fn status(&self) -> ModelStatusInfo {
        let guard = self.bundle.read();
        if let Some(ref b) = *guard {
            ModelStatusInfo {
                loaded: true,
                model_dir: b.model_dir.display().to_string(),
                model_name: b.nb_model.model_name.clone(),
                skema_kelas: b.nb_model.skema_kelas.clone(),
                classes: b.nb_model.classes.clone(),
                has_evaluation_report: b.evaluation_report.is_some(),
                has_ood_detector: b
                    .nb_model
                    .ood_detector
                    .as_ref()
                    .map(|o| o.enabled)
                    .unwrap_or(false),
                input_size: [
                    b.nb_model.preprocess.input_width,
                    b.nb_model.preprocess.input_height,
                ],
                pca_dim: if b.nb_model.pca.enabled {
                    Some(b.nb_model.pca.n_components)
                } else {
                    None
                },
                runtime_backend: "Rust Native (tract-onnx SIMD + GaussianNB)".to_string(),
            }
        } else {
            ModelStatusInfo {
                loaded: false,
                model_dir: String::new(),
                model_name: "Belum dimuat".to_string(),
                skema_kelas: String::new(),
                classes: Vec::new(),
                has_evaluation_report: false,
                has_ood_detector: false,
                input_size: [224, 224],
                pca_dim: None,
                runtime_backend: "Rust Native (tract-onnx SIMD + GaussianNB)".to_string(),
            }
        }
    }

    pub fn evaluation_report(&self) -> Option<Value> {
        self.bundle
            .read()
            .as_ref()
            .and_then(|b| b.evaluation_report.clone())
    }

    pub fn classify_rgb_image(
        &self,
        img: &RgbImage,
        include_overlay: bool,
        ood_enabled: bool,
    ) -> Result<ClassificationOutput> {
        let t_total = Instant::now();
        let guard = self.bundle.read();
        let b = guard
            .as_ref()
            .ok_or_else(|| anyhow!("Model belum dimuat. Import rust_desktop_bundle.zip terlebih dahulu."))?;

        let w = b.nb_model.preprocess.input_width;
        let h = b.nb_model.preprocess.input_height;

        // 1. Preprocess + resize
        let t_pre = Instant::now();
        let resized = resize_rgb_bilinear(img, w, h);
        let nchw_data = rgb_to_nchw_f32(&resized, &b.nb_model.preprocess);
        let input_tensor = Tensor::from_shape(&[1, 3, h as usize, w as usize], &nchw_data)?;
        let preprocess_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        // 2. HSV Severity & Leaf Ratio
        let t_hsv = Instant::now();
        let severity = compute_hsv_severity(&resized, &b.nb_model.severity_hsv, include_overlay);
        let hsv_severity_ms = t_hsv.elapsed().as_secs_f64() * 1000.0;

        // 3. MobileNetV2 Feature Extraction (ONNX)
        let t_onnx = Instant::now();
        let outputs = b.onnx_plan.run(tvec!(input_tensor.into()))?;
        let feat_view = outputs[0].to_array_view::<f32>()?;
        let raw_feat_f64: Vec<f64> = feat_view.iter().map(|&v| v as f64).collect();
        let mobilenet_onnx_ms = t_onnx.elapsed().as_secs_f64() * 1000.0;

        // 4. Gaussian Naive Bayes + 3-Signal OOD Gate
        let t_nb = Instant::now();
        let nb_res = classify_feature_vector(
            &raw_feat_f64,
            &b.nb_model,
            severity.leaf_pixel_ratio,
            ood_enabled,
        );
        let naive_bayes_ms = t_nb.elapsed().as_secs_f64() * 1000.0;

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        Ok(ClassificationOutput {
            is_rice_leaf: nb_res.is_rice_leaf,
            predicted_class: nb_res.predicted_class,
            top_probability_pct: nb_res.top_probability_pct,
            is_healthy: nb_res.is_healthy,
            class_calculations: nb_res.class_calculations,
            severity,
            ood: nb_res.ood,
            feature_summary: nb_res.feature_summary,
            timing_ms: TimingMs {
                preprocess_ms: (preprocess_ms * 100.0).round() / 100.0,
                mobilenet_onnx_ms: (mobilenet_onnx_ms * 100.0).round() / 100.0,
                naive_bayes_ms: (naive_bayes_ms * 100.0).round() / 100.0,
                hsv_severity_ms: (hsv_severity_ms * 100.0).round() / 100.0,
                total_ms: (total_ms * 100.0).round() / 100.0,
            },
        })
    }

    pub fn classify_encoded_bytes(
        &self,
        bytes: &[u8],
        include_overlay: bool,
        ood_enabled: bool,
    ) -> Result<ClassificationOutput> {
        let dyn_img = image::load_from_memory(bytes)
            .context("Gagal mendecode berkas citra (pastikan JPG/PNG/WebP/BMP valid)")?;
        let rgb = dyn_img.to_rgb8();
        self.classify_rgb_image(&rgb, include_overlay, ood_enabled)
    }

    pub fn classify_rgba_frame(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        include_overlay: bool,
        ood_enabled: bool,
    ) -> Result<ClassificationOutput> {
        let expected = (width as usize) * (height as usize) * 4;
        if rgba.len() != expected {
            return Err(anyhow!(
                "Ukuran frame RGBA tidak cocok: {} vs ekspektasi {}",
                rgba.len(),
                expected
            ));
        }
        let mut rgb_raw = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for chunk in rgba.chunks_exact(4) {
            rgb_raw.push(chunk[0]);
            rgb_raw.push(chunk[1]);
            rgb_raw.push(chunk[2]);
        }
        let rgb = RgbImage::from_raw(width, height, rgb_raw)
            .ok_or_else(|| anyhow!("Gagal membuat buffer RGB dari frame"))?;
        self.classify_rgb_image(&rgb, include_overlay, ood_enabled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_onnx_mobilenetv2_inference_and_ood_reject_non_leaf() {
        let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("models");
        let engine = InferenceEngine::new();
        let status = engine
            .load_from_dir(&models_dir)
            .expect("Must load models/ bundle cleanly");
        assert!(status.loaded);
        assert_eq!(status.classes.len(), 6);

        // Synthetic non-rice image (solid blue sky / wall) -> MUST be rejected by OOD Gate
        let blue_wall = RgbImage::from_fn(224, 224, |_, _| image::Rgb([40, 105, 220]));
        let res = engine
            .classify_rgb_image(&blue_wall, false, true)
            .expect("Inference must succeed");

        assert_eq!(res.feature_summary.raw_dim, 1280);
        assert!(
            !res.is_rice_leaf,
            "Solid blue non-leaf image should be rejected by OOD Gate!"
        );
        assert_eq!(res.predicted_class, "Bukan Daun Padi");
        assert!(!res.ood.reject_reasons.is_empty());
    }
}
