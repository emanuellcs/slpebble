//! Tier B within-family 10th-percentile quantile regression calibrator and operator priors.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use hashbrown::HashMap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use slpebble_construct::analyze_puzzle;
use slpebble_core::{Family, Puzzle};
use slpebble_store::Store;

use crate::bounds::{ClusterFeature, PuzzleFeatures, compute_hard_lb, extract_features};

const CALIBRATE_QUANTILE: f64 = 0.10;
const L2_REG: f64 = 1e-3;
const NUM_FEATS: usize = 6;

/// Single labeled observation row drawn from `practice_puzzles.csv` + its BKP archive.
#[derive(Clone, Debug)]
pub struct CalibrateRow {
    /// Ground-truth competition family string (`tiny`, `multiplicative`, `shared`, `independent`, `mixed`).
    pub family: String,
    /// Structural puzzle features extracted cleanly without target/marginal proportions.
    pub features: PuzzleFeatures,
    /// Certified Tier A lower bound.
    pub hard_lb: usize,
    /// Observed valid instruction count (`>= hard_lb`).
    pub observed_ops: usize,
    /// BKP discovery provenance string (`lns_cone`, `recombine`, etc.).
    pub provenance: String,
}

/// Non-negative regularized linear quantile weights trained strictly within one puzzle family.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FamilyQuantileWeights {
    /// Intercept anchored around empirical family floor.
    pub intercept: f64,
    /// Strictly non-negative weights on standardized features guaranteeing monotonicity.
    pub weights: Vec<f64>,
    /// Per-feature training means within this family.
    pub feat_mean: Vec<f64>,
    /// Per-feature training standard deviations within this family (`>= 1e-3`).
    pub feat_std: Vec<f64>,
    /// Number of practice puzzles used to train this family's model.
    pub sample_count: usize,
    /// Final in-sample regularized pinball loss on `observed_ops`.
    pub pinball_loss: f64,
}

/// Serializable Layer 4 calibration state containing within-family floor models and operator priors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationArtifact {
    /// Target quantile level (`0.10`).
    pub quantile: f64,
    /// Map `family -> quantile regression weights`, trained strictly without cross-family pooling.
    pub family_models: BTreeMap<String, FamilyQuantileWeights>,
    /// Normalized operator prior map `family -> { arm_name -> beta_prior_alpha_weight }`.
    pub operator_priors: BTreeMap<String, BTreeMap<String, f64>>,
}

/// Aggregate summary printed after calibrating `Store`.
#[derive(Clone, Debug)]
pub struct CalibrationSummary {
    /// Total puzzles calibrated (`practice + scored`).
    pub total_puzzles: usize,
    /// Practice puzzles contributing to quantile regression fits.
    pub practice_puzzles: usize,
    /// Sum of certified `hard_lb` across scored puzzles.
    pub scored_hard_lb_sum: usize,
    /// Sum of calibrated `ach_floor` across scored puzzles.
    pub scored_ach_floor_sum: f64,
    /// Fitted model artifact.
    pub artifact: CalibrationArtifact,
}

#[inline]
fn raw_feature_vec(f: &PuzzleFeatures) -> [f64; NUM_FEATS] {
    let n = f.n_req as f64;
    let mb = f.mean_bits / 60.0;
    [
        n,
        n * mb,
        f.coprime_rank as f64,
        (1.0 - f.smooth_frac).clamp(0.0, 1.0) * n,
        if f.is_tight { n } else { 0.0 },
        mb,
    ]
}

#[inline]
fn pinball_loss(y: f64, pred: f64, tau: f64) -> f64 {
    let r = y - pred;
    if r >= 0.0 { tau * r } else { (tau - 1.0) * r }
}

fn empirical_quantile(vals: &[f64], tau: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    #[allow(clippy::cast_sign_loss)]
    let pos = (tau.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[pos.min(sorted.len() - 1)]
}

/// Fits a single family's `tau`-quantile model with non-negative feature weights using
/// deterministic `AdaGrad` descent, reading ONLY rows belonging to that family.
#[must_use]
pub fn fit_family_quantile_model(
    rows: &[&CalibrateRow],
    tau: f64,
    l2_reg: f64,
) -> FamilyQuantileWeights {
    if rows.is_empty() {
        return FamilyQuantileWeights {
            intercept: 0.0,
            weights: vec![1.0, 0.25, 0.20, 0.10, 0.20, 0.50],
            feat_mean: vec![0.0; NUM_FEATS],
            feat_std: vec![1.0; NUM_FEATS],
            sample_count: 0,
            pinball_loss: 0.0,
        };
    }

    let n = rows.len() as f64;
    let feats: Vec<[f64; NUM_FEATS]> = rows.iter().map(|r| raw_feature_vec(&r.features)).collect();
    let ys: Vec<f64> = rows.iter().map(|r| r.observed_ops as f64).collect();

    // Uncentered RMS scaling preserves zero-origin proportionality so mixed sub-clusters
    // scale smoothly without inheriting large-cluster constant offsets.
    let feat_mean = vec![0.0; NUM_FEATS];
    let mut feat_std = vec![0.0; NUM_FEATS];
    for x in &feats {
        for j in 0..NUM_FEATS {
            feat_std[j] += x[j] * x[j];
        }
    }
    for s in &mut feat_std {
        let rms = (*s / n).sqrt();
        *s = if rms < 1e-6 { 1.0 } else { rms };
    }

    let std_feats: Vec<[f64; NUM_FEATS]> = feats
        .iter()
        .map(|x| {
            let mut z = [0.0; NUM_FEATS];
            for j in 0..NUM_FEATS {
                z[j] = x[j] / feat_std[j];
            }
            z
        })
        .collect();

    let ratios: Vec<f64> = feats
        .iter()
        .zip(ys.iter())
        .map(|(x, &y)| y / x[0].max(1.0))
        .collect();
    let mut intercept = 0.0f64;
    let mut weights = [0.0f64; NUM_FEATS];
    weights[0] = (empirical_quantile(&ratios, tau) * feat_std[0]).max(0.0);

    let y_scale = empirical_quantile(&ys, 0.5).max(10.0);
    let mut g_int_acc = 1.0f64;
    let mut g_w_acc = [1.0f64; NUM_FEATS];
    let lr = 0.05 * y_scale;

    for _step in 0..2_500 {
        let mut grad_int = 0.0;
        let mut grad_w = [0.0; NUM_FEATS];
        for (i, z) in std_feats.iter().enumerate() {
            let mut pred = intercept;
            for j in 0..NUM_FEATS {
                pred += weights[j] * z[j];
            }
            let r = ys[i] - pred;
            let d_pred = if r > 0.0 {
                -tau
            } else if r < 0.0 {
                1.0 - tau
            } else {
                0.0
            };
            grad_int += d_pred;
            for j in 0..NUM_FEATS {
                grad_w[j] += d_pred * z[j];
            }
        }
        grad_int /= n;
        for j in 0..NUM_FEATS {
            grad_w[j] = grad_w[j] / n + 2.0 * l2_reg * (weights[j] / y_scale);
        }

        g_int_acc += grad_int * grad_int;
        intercept = (intercept - (0.05 / g_int_acc.sqrt()) * grad_int).clamp(0.0, 4.0);

        for j in 0..NUM_FEATS {
            g_w_acc[j] += grad_w[j] * grad_w[j];
            weights[j] = (weights[j] - (lr / g_w_acc[j].sqrt()) * grad_w[j]).max(0.0);
        }
    }

    let mut loss_sum = 0.0;
    for (i, z) in std_feats.iter().enumerate() {
        let mut pred = intercept;
        for j in 0..NUM_FEATS {
            pred += weights[j] * z[j];
        }
        loss_sum += pinball_loss(ys[i], pred, tau);
    }

    FamilyQuantileWeights {
        intercept,
        weights: weights.to_vec(),
        feat_mean,
        feat_std,
        sample_count: rows.len(),
        pinball_loss: loss_sum / n,
    }
}

fn default_family_operator_prior(family: &str) -> BTreeMap<String, f64> {
    let mut m = BTreeMap::new();
    match family {
        "tiny" => {
            m.insert("construct_reseed".to_owned(), 0.90);
            m.insert("recombine".to_owned(), 0.30);
            m.insert("lns_prune".to_owned(), 0.25);
        }
        "multiplicative" => {
            m.insert("recombine".to_owned(), 0.85);
            m.insert("lns_egraph".to_owned(), 0.70);
            m.insert("lns_prune".to_owned(), 0.65);
            m.insert("lns_cone".to_owned(), 0.55);
            m.insert("memetic_burst".to_owned(), 0.60);
            m.insert("lns_hub".to_owned(), 0.45);
            m.insert("lns_window".to_owned(), 0.45);
            m.insert("construct_reseed".to_owned(), 0.35);
            m.insert("affine_scan".to_owned(), 0.25);
            m.insert("triwalk".to_owned(), 0.80);
            m.insert("triwalk_reg_aware".to_owned(), 0.60);
            m.insert("mc_split".to_owned(), 0.65);
            m.insert("deep_rebuild".to_owned(), 0.60);
        }
        "shared" => {
            m.insert("lns_hub".to_owned(), 0.85);
            m.insert("lns_cone".to_owned(), 0.80);
            m.insert("recombine".to_owned(), 0.85);
            m.insert("memetic_burst".to_owned(), 0.70);
            m.insert("lns_prune".to_owned(), 0.65);
            m.insert("lns_window".to_owned(), 0.60);
            m.insert("lns_egraph".to_owned(), 0.50);
            m.insert("affine_scan".to_owned(), 0.45);
            m.insert("construct_reseed".to_owned(), 0.30);
            m.insert("triwalk".to_owned(), 0.85);
            m.insert("triwalk_reg_aware".to_owned(), 0.85);
            m.insert("mc_split".to_owned(), 0.70);
            m.insert("deep_rebuild".to_owned(), 0.75);
        }
        "independent" => {
            m.insert("lns_cone".to_owned(), 0.90);
            m.insert("lns_prune".to_owned(), 0.85);
            m.insert("lns_window".to_owned(), 0.80);
            m.insert("affine_scan".to_owned(), 0.85);
            m.insert("lns_hub".to_owned(), 0.70);
            m.insert("recombine".to_owned(), 0.75);
            m.insert("memetic_burst".to_owned(), 0.65);
            m.insert("lns_egraph".to_owned(), 0.45);
            m.insert("construct_reseed".to_owned(), 0.35);
            m.insert("triwalk".to_owned(), 0.85);
            m.insert("triwalk_reg_aware".to_owned(), 0.90);
            m.insert("mc_split".to_owned(), 0.70);
            m.insert("deep_rebuild".to_owned(), 0.80);
        }
        _ => {
            m.insert("lns_cone".to_owned(), 0.85);
            m.insert("recombine".to_owned(), 0.85);
            m.insert("lns_prune".to_owned(), 0.75);
            m.insert("lns_window".to_owned(), 0.70);
            m.insert("lns_hub".to_owned(), 0.70);
            m.insert("memetic_burst".to_owned(), 0.70);
            m.insert("affine_scan".to_owned(), 0.60);
            m.insert("lns_egraph".to_owned(), 0.55);
            m.insert("construct_reseed".to_owned(), 0.35);
            m.insert("triwalk".to_owned(), 0.85);
            m.insert("triwalk_reg_aware".to_owned(), 0.85);
            m.insert("mc_split".to_owned(), 0.70);
            m.insert("deep_rebuild".to_owned(), 0.75);
        }
    }
    m
}

/// Trains a full within-family [`CalibrationArtifact`] strictly separating rows by `row.family`.
///
/// Mutating, duplicating, or removing rows of family `g != f` cannot alter any parameter
/// learned for family `f`.
#[must_use]
pub fn fit_within_family_artifact(rows: &[CalibrateRow], tau: f64) -> CalibrationArtifact {
    let mut grouped: BTreeMap<String, Vec<&CalibrateRow>> = BTreeMap::new();
    for fam in ["tiny", "multiplicative", "shared", "independent", "mixed"] {
        grouped.insert(fam.to_owned(), Vec::new());
    }
    for r in rows {
        grouped.entry(r.family.clone()).or_default().push(r);
    }

    let mut family_models = BTreeMap::new();
    let mut operator_priors = BTreeMap::new();

    for (fam, fam_rows) in &grouped {
        let model = fit_family_quantile_model(fam_rows, tau, L2_REG);
        family_models.insert(fam.clone(), model);

        let mut priors = default_family_operator_prior(fam);
        if !fam_rows.is_empty() {
            let keys: Vec<String> = priors.keys().cloned().collect();
            let mut prov_hits: BTreeMap<String, usize> = BTreeMap::new();
            for r in fam_rows {
                for key in &keys {
                    if r.provenance.contains(key.as_str()) {
                        *prov_hits.entry(key.clone()).or_insert(0) += 1;
                    }
                }
            }
            let total = fam_rows.len() as f64;
            for (arm_key, val) in &mut priors {
                let emp = (*prov_hits.get(arm_key).unwrap_or(&0) as f64) / total;
                *val = (*val * 0.70 + (emp * 2.0) * 0.30).clamp(0.15, 1.50);
            }
        }
        operator_priors.insert(fam.clone(), priors);
    }

    CalibrationArtifact {
        quantile: tau,
        family_models,
        operator_priors,
    }
}

fn predict_single_family(
    artifact: &CalibrationArtifact,
    fam: &str,
    features: &PuzzleFeatures,
    floor: usize,
) -> f64 {
    let lb = floor as f64;
    let Some(w) = artifact.family_models.get(fam) else {
        return lb;
    };
    if w.sample_count == 0 {
        return lb;
    }
    let raw = raw_feature_vec(features);
    let mut pred = w.intercept;
    for j in 0..NUM_FEATS.min(w.weights.len()) {
        let mean = w.feat_mean.get(j).copied().unwrap_or(0.0);
        let std = w.feat_std.get(j).copied().unwrap_or(1.0).max(1e-6);
        pred += w.weights[j].max(0.0) * ((raw[j] - mean) / std);
    }
    pred.max(lb)
}

fn cluster_to_full_features(parent: &PuzzleFeatures, c: &ClusterFeature) -> PuzzleFeatures {
    PuzzleFeatures {
        class_tag: c.kind.clone(),
        n_req: parent.n_req,
        n_start: parent.n_start,
        mean_bits: c.mean_bits,
        max_bits: parent.max_bits,
        coprime_rank: parent.coprime_rank,
        edge_density: parent.edge_density,
        smooth_frac: if c.kind == "multiplicative" {
            1.0
        } else {
            parent.smooth_frac
        },
        is_tight: parent.is_tight,
        is_tiny: c.kind == "tiny",
        clusters: Vec::new(),
    }
}

/// Predicts the Tier B achievable instruction floor for `features` clamped above `hard_lb`.
///
/// Mixed puzzles with multiple clusters compute a target-count-weighted average of full-size
/// per-cluster within-family predictions so unscaled intercept and bit-width features are not
/// multiplied by the number of fragmented sub-clusters.
#[must_use]
pub fn predict_ach_floor(
    artifact: &CalibrationArtifact,
    features: &PuzzleFeatures,
    hard_lb: usize,
) -> f64 {
    let lb = hard_lb as f64;
    if features.is_tiny || features.class_tag == "tiny" {
        return lb;
    }
    if features.class_tag == "mixed" && features.clusters.len() >= 2 {
        let total_cluster_targets: usize = features.clusters.iter().map(|c| c.count).sum();
        let denom = total_cluster_targets.max(features.n_req).max(1) as f64;
        let mut sum = 0.0;
        for c in &features.clusters {
            let frac = (c.count as f64) / denom;
            let cf = cluster_to_full_features(features, c);
            sum += frac * predict_single_family(artifact, &c.kind, &cf, features.n_req.max(1));
        }
        return sum.max(lb);
    }
    predict_single_family(artifact, &features.class_tag, features, hard_lb)
}

/// Computes certified Tier A bounds across all puzzles in `db_path`, validates strict admissibility
/// (`hard_lb <= bkp_ops`) on all solved rows, fits Tier B within-family 10th-percentile quantile
/// models over `practice_puzzles`, and persists `hard_lb`, `ach_floor`, and `fingerprint_json`.
pub fn calibrate_store(
    db_path: &Path,
    model_out: Option<&Path>,
    workers: usize,
) -> Result<CalibrationSummary> {
    let mut store =
        Store::open(db_path).with_context(|| format!("open db {}", db_path.display()))?;

    let practice = store.load_practice_puzzles()?;
    let scored = store.load_puzzles(Some(false))?;
    let bkp_rows = store.load_bkp_op_counts(None)?;
    let bkp_map: HashMap<String, (usize, String)> = bkp_rows
        .into_iter()
        .map(|(id, ops, _peak, prov)| (id, (ops, prov)))
        .collect();

    let mut all_inputs: Vec<(Puzzle, usize, Option<Family>, bool)> =
        Vec::with_capacity(practice.len() + scored.len());
    for pp in &practice {
        all_inputs.push((pp.puzzle.clone(), pp.lower_bound, Some(pp.family), true));
    }
    for (p, lb) in &scored {
        all_inputs.push((p.clone(), *lb, None, false));
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .build()
        .context("build calibrate rayon pool")?;

    let analyzed: Vec<(String, usize, Option<Family>, bool, PuzzleFeatures)> = pool.install(|| {
        all_inputs
            .into_par_iter()
            .map(|(puzzle, cur_lb, fam_opt, is_practice)| {
                let profile = analyze_puzzle(&puzzle);
                let mut features = extract_features(&puzzle, &profile);
                if let Some(fam) = fam_opt {
                    fam.as_str().clone_into(&mut features.class_tag);
                }
                let hard_lb = compute_hard_lb(&puzzle, cur_lb);
                (puzzle.id, hard_lb, fam_opt, is_practice, features)
            })
            .collect()
    });

    let mut train_rows = Vec::with_capacity(practice.len());
    for (id, hard_lb, fam_opt, is_practice, features) in &analyzed {
        if let Some((bkp_ops, prov)) = bkp_map.get(id) {
            if *hard_lb > *bkp_ops {
                bail!("inadmissible hard_lb={hard_lb} exceeds solved BKP={bkp_ops} for {id}");
            }
            if *is_practice && let Some(fam) = fam_opt {
                train_rows.push(CalibrateRow {
                    family: fam.as_str().to_owned(),
                    features: features.clone(),
                    hard_lb: *hard_lb,
                    observed_ops: *bkp_ops,
                    provenance: prov.clone(),
                });
            }
        }
    }

    let artifact = fit_within_family_artifact(&train_rows, CALIBRATE_QUANTILE);

    let mut updates = Vec::with_capacity(analyzed.len());
    let mut scored_hard_lb_sum = 0usize;
    let mut scored_ach_floor_sum = 0.0f64;

    for (id, hard_lb, _fam_opt, is_practice, features) in analyzed {
        let ach_floor = predict_ach_floor(&artifact, &features, hard_lb);
        if !is_practice {
            scored_hard_lb_sum += hard_lb;
            scored_ach_floor_sum += ach_floor;
        }
        let fp_json = serde_json::to_string(&features)?;
        updates.push((id, hard_lb, ach_floor, Some(fp_json)));
    }

    let total_puzzles = store.update_puzzle_bounds(&updates)?;
    if let Some(out_path) = model_out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&artifact)?;
        fs::write(out_path, json)?;
    }

    Ok(CalibrationSummary {
        total_puzzles,
        practice_puzzles: train_rows.len(),
        scored_hard_lb_sum,
        scored_ach_floor_sum,
        artifact,
    })
}
