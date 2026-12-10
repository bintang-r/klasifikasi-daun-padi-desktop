use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::model_types::ClassificationOutput;

const MAX_HISTORY_ITEMS: usize = 120;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub id: String,
    pub timestamp_unix_ms: u64,
    pub timestamp_label: String,
    pub source_mode: String,
    pub source_name: String,
    pub thumbnail_data_url: String,
    pub result: ClassificationOutput,
}

pub struct HistoryStore {
    file_path: PathBuf,
    entries: Mutex<Vec<HistoryEntry>>,
}

impl HistoryStore {
    pub fn new(base_dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(&base_dir);
        let file_path = base_dir.join("inspection_history.json");
        let loaded = if file_path.exists() {
            fs::read_to_string(&file_path)
                .ok()
                .and_then(|s| serde_json::from_str::<Vec<HistoryEntry>>(&s).ok())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        Self {
            file_path,
            entries: Mutex::new(loaded),
        }
    }

    fn persist_locked(&self, entries: &[HistoryEntry]) -> Result<()> {
        if let Some(parent) = self.file_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string(entries).context("Gagal serialisasi historis")?;
        fs::write(&self.file_path, json)
            .with_context(|| format!("Gagal menulis historis ke {}", self.file_path.display()))?;
        Ok(())
    }

    pub fn list(&self) -> Vec<HistoryEntry> {
        self.entries.lock().clone()
    }

    pub fn add(
        &self,
        source_mode: String,
        source_name: String,
        timestamp_label: String,
        thumbnail_data_url: String,
        mut result: ClassificationOutput,
    ) -> Result<HistoryEntry> {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        // Strip large base64 overlay PNG only if extremely huge, keep normal 224x224 overlay (~60KB)
        if let Some(ref ov) = result.severity.overlay_png_base64 {
            if ov.len() > 250_000 {
                result.severity.overlay_png_base64 = None;
            }
        }

        let mut guard = self.entries.lock();
        let entry = HistoryEntry {
            id: format!("h_{}_{}", now_ms, guard.len() + 1),
            timestamp_unix_ms: now_ms,
            timestamp_label,
            source_mode,
            source_name,
            thumbnail_data_url,
            result,
        };

        guard.insert(0, entry.clone());
        if guard.len() > MAX_HISTORY_ITEMS {
            guard.truncate(MAX_HISTORY_ITEMS);
        }
        self.persist_locked(&guard)?;
        Ok(entry)
    }

    pub fn delete(&self, id: &str) -> Result<Vec<HistoryEntry>> {
        let mut guard = self.entries.lock();
        guard.retain(|e| e.id != id);
        self.persist_locked(&guard)?;
        Ok(guard.clone())
    }

    pub fn clear(&self) -> Result<()> {
        let mut guard = self.entries.lock();
        guard.clear();
        self.persist_locked(&guard)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_types::{FeatureSummary, OodOutput, SeverityOutput, TimingMs};

    #[test]
    fn test_history_store_add_persist_delete() {
        let tmp = std::env::temp_dir().join("oryzalab_test_history_store");
        let _ = fs::remove_dir_all(&tmp);

        let store = HistoryStore::new(tmp.clone());
        assert!(store.list().is_empty());

        let dummy_res = ClassificationOutput {
            is_rice_leaf: true,
            predicted_class: "Tungro".to_string(),
            top_probability_pct: 82.5,
            is_healthy: false,
            class_calculations: vec![],
            severity: SeverityOutput {
                severity_pct: 32.0,
                level: "Sedang".to_string(),
                leaf_pixels: 30000,
                lesion_pixels: 9600,
                leaf_pixel_ratio: 0.6,
                green_pixel_ratio: 0.4,
                overlay_png_base64: None,
            },
            ood: OodOutput {
                enabled: true,
                is_rice_leaf: true,
                max_cosine_sim: 0.85,
                max_log_likelihood: -120.0,
                min_mahalanobis_rms: 0.9,
                leaf_pixel_ratio: 0.6,
                min_cosine_threshold: 0.65,
                min_log_likelihood_threshold: -205.0,
                max_mahalanobis_threshold: 1.4,
                min_leaf_ratio_threshold: 0.05,
                reject_reasons: vec![],
            },
            feature_summary: FeatureSummary {
                raw_dim: 1280,
                transformed_dim: 64,
                min: 0.0,
                max: 4.2,
                mean: 0.5,
                l2_norm: 22.0,
                active_nonzero: 900,
                profile_bins: vec![0.5; 16],
                top_channels: vec![],
            },
            timing_ms: TimingMs {
                preprocess_ms: 1.2,
                mobilenet_onnx_ms: 42.0,
                naive_bayes_ms: 0.1,
                hsv_severity_ms: 0.8,
                total_ms: 44.1,
            },
        };

        let added = store
            .add(
                "Foto".into(),
                "test_tungro.jpg".into(),
                "11 Des 2026, 00:30".into(),
                "data:image/jpeg;base64,AAAA".into(),
                dummy_res,
            )
            .expect("add must succeed");

        // Reload from disk to verify persistence
        let store2 = HistoryStore::new(tmp.clone());
        let list2 = store2.list();
        assert_eq!(list2.len(), 1);
        assert_eq!(list2[0].id, added.id);
        assert_eq!(list2[0].result.predicted_class, "Tungro");

        let after_del = store2.delete(&added.id).expect("delete must succeed");
        assert!(after_del.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }
}
