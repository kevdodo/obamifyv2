#[cfg(test)]
use super::heuristic;
use super::make_new_img;
use crate::app::calculate::GpuContext;
use crate::app::calculate::ProgressMsg;
use crate::app::calculate::util::{ColorSpace, GenerationSettings, ProgressSink};
use crate::app::preset::{Preset, UnprocessedPreset};
use palette::{IntoColor, LinSrgb, Oklab, Srgb};
use std::error::Error;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use wgpu::util::DeviceExt;

const BASE_CANDIDATE_COUNT: usize = 50;
const MAX_CANDIDATE_COUNT: usize = 1_000;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    node_count: u32,
    edge_count: u32,
    epsilon: f32,
    edge_group_width: u32,
}

pub fn process<S: ProgressSink>(
    unprocessed: UnprocessedPreset,
    settings: GenerationSettings,
    tx: &mut S,
    gpu: &GpuContext,
    cancel: Arc<AtomicBool>,
) -> Result<(), Box<dyn Error>> {
    let source_img = image::ImageBuffer::from_vec(
        unprocessed.width,
        unprocessed.height,
        unprocessed.source_img.clone(),
    )
    .ok_or("invalid source image dimensions")?;
    let (source, target, target_weights) = super::util::get_images(source_img, &settings)?;
    let side = settings.sidelen as usize;
    let node_count = side * side;
    let default_candidate_count = (BASE_CANDIDATE_COUNT * side * side / (64 * 64))
        .clamp(BASE_CANDIDATE_COUNT, MAX_CANDIDATE_COUNT);
    #[cfg(test)]
    let candidate_override = std::env::var("OBAMIFY_SINKHORN_CANDIDATE_COUNT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    #[cfg(not(test))]
    let candidate_override = None;
    let candidate_count = (settings.sparse_sinkhorn_candidates != 0)
        .then_some(settings.sparse_sinkhorn_candidates)
        .or(candidate_override)
        .unwrap_or(default_candidate_count)
        .clamp(BASE_CANDIDATE_COUNT, MAX_CANDIDATE_COUNT);

    #[cfg(test)]
    let iteration_override = std::env::var("OBAMIFY_SINKHORN_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok());
    #[cfg(not(test))]
    let iteration_override = None;
    let iteration_count = iteration_override
        .unwrap_or(settings.sparse_sinkhorn_iterations)
        .clamp(1, 5_000);
    let spatial_radius = (side / 16).clamp(4, 16);
    let local_candidate_count = (2 * spatial_radius + 1).pow(2);
    // Pool limit is finalized after spatial_weight is resolved (env can override).
    if source.len() != node_count || target.len() != node_count {
        return Err(
            "sparse Sinkhorn expects square, resolution-sized source and target images".into(),
        );
    }
    if cancel.load(Ordering::Relaxed) {
        tx.send(ProgressMsg::Cancelled);
        return Ok(());
    }

    profile_log(format!(
        "building sparse candidates resolution={} nodes={node_count}",
        settings.sidelen
    ));
    let color_space = std::env::var("OBAMIFY_COLOR_SPACE")
        .ok()
        .map(|value| match value.to_ascii_lowercase().as_str() {
            "ycbcr" => ColorSpace::Ycbcr,
            "oklab" => ColorSpace::Oklab,
            _ => ColorSpace::Srgb,
        })
        .unwrap_or(settings.sparse_sinkhorn_color_space);
    profile_log(format!("matching color space: {}", color_space.label()));
    let use_target_saliency = std::env::var("OBAMIFY_TARGET_SALIENCY")
        .map(|value| !matches!(value.to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(settings.sparse_sinkhorn_target_saliency);
    let use_target_weights = std::env::var("OBAMIFY_SINKHORN_TARGET_WEIGHTS")
        .map(|value| !matches!(value.to_ascii_lowercase().as_str(), "0" | "false" | "off"))
        .unwrap_or(settings.sparse_sinkhorn_use_target_weights);
    let spatial_weight = std::env::var("OBAMIFY_SPATIAL_WEIGHT")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .unwrap_or(settings.sparse_sinkhorn_spatial_weight)
        .clamp(0.0, 0.25);
    let candidate_pool_limit = if spatial_weight > 0.0 {
        (candidate_count * 8)
            .max(512)
            .max(local_candidate_count + candidate_count)
    } else {
        (candidate_count * 8).max(512)
    };
    profile_log(format!(
        "target saliency: {}; target mask: {}; spatial weight: {spatial_weight:.2}; pool={candidate_pool_limit}",
        if use_target_saliency { "on" } else { "off" },
        if use_target_weights { "on" } else { "off" },
    ));
    let (costs, columns, row_offsets, column_offsets, column_edges, epsilon) = build_sparse_graph(
        &source,
        &target,
        side,
        candidate_count,
        candidate_pool_limit,
        spatial_radius,
        color_space,
        use_target_saliency,
        spatial_weight,
        &target_weights,
        use_target_weights,
    );
    profile_log(format!(
        "candidate graph ready edges={} K={candidate_count} epsilon={epsilon:.6}",
        costs.len(),
    ));
    tx.send(ProgressMsg::Progress(0.05));

    let probabilities = run_sinkhorn(
        gpu,
        node_count,
        &costs,
        &columns,
        &row_offsets,
        &column_offsets,
        &column_edges,
        epsilon,
        candidate_count,
        iteration_count,
        &mut |fraction| tx.send(ProgressMsg::Progress(0.05 + fraction * 0.80)),
    )?;
    if cancel.load(Ordering::Relaxed) {
        tx.send(ProgressMsg::Cancelled);
        return Ok(());
    }
    tx.send(ProgressMsg::Progress(0.85));

    let assignments = round_sparse_transport(node_count, &columns, &row_offsets, &probabilities)?;
    let data = make_new_img(&source, &assignments, settings.sidelen);
    tx.send(ProgressMsg::UpdatePreview {
        width: settings.sidelen,
        height: settings.sidelen,
        data,
    });
    tx.send(ProgressMsg::Progress(1.0));
    tx.send(ProgressMsg::Done(Preset {
        inner: UnprocessedPreset {
            name: unprocessed.name,
            width: settings.sidelen,
            height: settings.sidelen,
            source_img: source.into_iter().flat_map(|(r, g, b)| [r, g, b]).collect(),
        },
        assignments,
    }));
    Ok(())
}

fn build_sparse_graph(
    source: &[(u8, u8, u8)],
    target: &[(u8, u8, u8)],
    side: usize,
    candidate_count: usize,
    candidate_pool_limit: usize,
    spatial_radius: usize,
    color_space: ColorSpace,
    use_target_saliency: bool,
    spatial_weight: f32,
    target_weights: &[i64],
    use_target_weights: bool,
) -> (Vec<f32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, f32) {
    let n = source.len();
    let saliency = if use_target_saliency {
        target_saliency(target, side)
    } else {
        vec![1.0; n]
    };
    let mut buckets = vec![Vec::<usize>::new(); 4096];
    for (index, &rgb) in source.iter().enumerate() {
        buckets[bucket_index(rgb)].push(index);
    }

    let mut costs = Vec::with_capacity(n * candidate_count);
    let mut columns = Vec::with_capacity(n * candidate_count);
    let mut row_offsets = Vec::with_capacity(n + 1);
    let mut seen = vec![0u32; n];
    row_offsets.push(0);

    for row in 0..n {
        let mut pool = Vec::with_capacity(candidate_pool_limit);
        let marker = row as u32 + 1;
        let x = row % side;
        let y = row / side;
        let (r, g, b) = target[row];
        let center = ((r >> 4) as i32, (g >> 4) as i32, (b >> 4) as i32);

        // Local candidates help preserve structure when spatial cost is active.
        // When spatial cost is zero (fidelity mode), they mostly waste pool budget.
        if spatial_weight > 0.0 {
            for yy in y.saturating_sub(spatial_radius)..=(y + spatial_radius).min(side - 1) {
                for xx in x.saturating_sub(spatial_radius)..=(x + spatial_radius).min(side - 1) {
                    add_candidate(
                        &mut pool,
                        &mut seen,
                        yy * side + xx,
                        marker,
                        candidate_pool_limit,
                    );
                }
            }
        }

        // Collect global color candidates by walking RGB buckets in increasing color-bin
        // distance. Sample proportionally across each bucket (not a fixed 32 cap) so
        // rare source pixels (eyes/teeth highlights, dark pupils) remain reachable.
        'buckets: for radius in 0..16i32 {
            for br in (center.0 - radius).max(0)..=(center.0 + radius).min(15) {
                for bg in (center.1 - radius).max(0)..=(center.1 + radius).min(15) {
                    for bb in (center.2 - radius).max(0)..=(center.2 + radius).min(15) {
                        if (br - center.0)
                            .abs()
                            .max((bg - center.1).abs())
                            .max((bb - center.2).abs())
                            != radius
                        {
                            continue;
                        }
                        let bucket =
                            &buckets[(br as usize) * 256 + (bg as usize) * 16 + bb as usize];
                        if bucket.is_empty() {
                            continue;
                        }
                        let remaining = candidate_pool_limit.saturating_sub(pool.len());
                        if remaining == 0 {
                            break 'buckets;
                        }
                        // Take a spread-out sample from this bucket. Larger buckets get
                        // more samples, but we never hard-cap to 32 globally-relevant pixels.
                        let sample_count = bucket.len().min(remaining.max(32));
                        for sample in 0..sample_count {
                            let bucket_index = if sample_count == 1 {
                                0
                            } else {
                                sample * (bucket.len() - 1) / (sample_count - 1)
                            };
                            add_candidate(
                                &mut pool,
                                &mut seen,
                                bucket[bucket_index],
                                marker,
                                candidate_pool_limit,
                            );
                            if pool.len() >= candidate_pool_limit {
                                break 'buckets;
                            }
                        }
                    }
                }
            }
        }
        add_candidate(&mut pool, &mut seen, row, marker, candidate_pool_limit); // Keep an identity edge.

        let mut scored = pool
            .into_iter()
            .map(|col| {
                let cost = matching_cost(
                    target[row],
                    source[col],
                    saliency[row],
                    if use_target_weights {
                        target_weights[row] as f32 / 255.0
                    } else {
                        1.0
                    },
                    color_space,
                    row,
                    col,
                    side,
                    spatial_weight,
                );
                (cost, col)
            })
            .collect::<Vec<_>>();
        scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let identity_cost = matching_cost(
            target[row],
            source[row],
            saliency[row],
            if use_target_weights {
                target_weights[row] as f32 / 255.0
            } else {
                1.0
            },
            color_space,
            row,
            row,
            side,
            spatial_weight,
        );
        if scored
            .iter()
            .take(candidate_count)
            .any(|&(_, col)| col == row)
        {
            scored.truncate(candidate_count);
        } else {
            scored.truncate(candidate_count.saturating_sub(1));
            scored.push((identity_cost, row));
        }
        scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (cost, col) in scored {
            costs.push(cost);
            columns.push(col as u32);
        }
        row_offsets.push(columns.len() as u32);
    }

    // Ensure every source pixel (column) is represented in the sparse graph.
    // Row-wise selection alone can miss rare-but-important source colors (e.g. eye whites,
    // teeth highlights, pupils), which makes those pixels impossible to assign.
    // row_offsets is currently n+1 (start of each row + end).
    let mut row_offsets_full = row_offsets.clone();
    ensure_column_coverage(
        source,
        target,
        side,
        candidate_count,
        color_space,
        use_target_saliency,
        spatial_weight,
        target_weights,
        use_target_weights,
        &saliency,
        &mut costs,
        &mut columns,
        &mut row_offsets_full,
    );
    let row_offsets = row_offsets_full;

    let edge_count = columns.len();
    let mut column_lists = vec![Vec::<u32>::new(); n];
    for (edge, &col) in columns.iter().enumerate() {
        column_lists[col as usize].push(edge as u32);
    }
    let mut column_offsets = Vec::with_capacity(n + 1);
    let mut column_edges = Vec::with_capacity(edge_count);
    column_offsets.push(0);
    let mut min_col_degree = usize::MAX;
    let mut max_col_degree = 0usize;
    for edges in column_lists {
        min_col_degree = min_col_degree.min(edges.len());
        max_col_degree = max_col_degree.max(edges.len());
        column_edges.extend(edges);
        column_offsets.push(column_edges.len() as u32);
    }
    profile_log(format!(
        "column coverage min={min_col_degree} max={max_col_degree} (0 means unreachable source pixel)"
    ));
    // Normalize the joint matrix by its 90th percentile, then use one shared epsilon
    // across color spaces so the comparison keeps the Sinkhorn temperature fixed.
    let mut sorted_costs = costs.clone();
    sorted_costs.sort_unstable_by(f32::total_cmp);
    let scale = sorted_costs
        .get((sorted_costs.len() * 9 / 10).min(sorted_costs.len().saturating_sub(1)))
        .copied()
        .unwrap_or(1.0)
        .max(1.0e-6);
    for cost in &mut costs {
        *cost /= scale;
    }
    let epsilon_scale = std::env::var("OBAMIFY_SINKHORN_EPSILON_SCALE")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .unwrap_or(0.25)
        .clamp(0.05, 1.0);
    let epsilon = 0.2 * epsilon_scale;
    (
        costs,
        columns,
        row_offsets,
        column_offsets,
        column_edges,
        epsilon,
    )
}

fn matching_cost(
    a: (u8, u8, u8),
    b: (u8, u8, u8),
    saliency: f32,
    target_weight: f32,
    space: ColorSpace,
    target_index: usize,
    source_index: usize,
    side: usize,
    spatial_weight: f32,
) -> f32 {
    let rgb = |c: (u8, u8, u8)| [c.0 as f32 / 255.0, c.1 as f32 / 255.0, c.2 as f32 / 255.0];
    let (a, b) = (rgb(a), rgb(b));
    let color = match space {
        ColorSpace::Srgb => {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)) / 3.0
        }
        ColorSpace::Ycbcr => {
            let f = |c: [f32; 3]| {
                [
                    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2],
                    -0.168736 * c[0] - 0.331264 * c[1] + 0.5 * c[2],
                    0.5 * c[0] - 0.418688 * c[1] - 0.081312 * c[2],
                ]
            };
            let (x, y) = (f(a), f(b));
            ((x[0] - y[0]).powi(2) + 0.25 * (x[1] - y[1]).powi(2) + 0.25 * (x[2] - y[2]).powi(2))
                / 1.5
        }
        ColorSpace::Oklab => {
            let convert = |c: [f32; 3]| -> Oklab {
                let linear: LinSrgb = Srgb::new(c[0], c[1], c[2]).into_linear();
                linear.into_color()
            };
            let (x, y) = (convert(a), convert(b));
            ((x.l - y.l).powi(2) + (x.a - y.a).powi(2) + (x.b - y.b).powi(2)) / 3.0
        }
    };
    let side_scale = side.saturating_sub(1).max(1) as f32;
    let dx = (target_index % side) as f32 - (source_index % side) as f32;
    let dy = (target_index / side) as f32 - (source_index / side) as f32;
    let spatial = ((dx * dx + dy * dy) / (2.0 * side_scale * side_scale)).clamp(0.0, 1.0);
    color * saliency * target_weight.clamp(0.0, 1.0) + spatial_weight * spatial
}

fn target_saliency(target: &[(u8, u8, u8)], side: usize) -> Vec<f32> {
    let l: Vec<f32> = target
        .iter()
        .map(|&(r, g, b)| {
            let rgb = Srgb::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0);
            let linear: LinSrgb = rgb.into_linear();
            let lab: Oklab = linear.into_color();
            lab.l
        })
        .collect();
    let mut edge = vec![0.0; l.len()];
    for y in 0..side {
        for x in 0..side {
            let at = |xx: usize, yy: usize| l[yy * side + xx];
            let gx = at((x + 1).min(side - 1), y) - at(x.saturating_sub(1), y);
            let gy = at(x, (y + 1).min(side - 1)) - at(x, y.saturating_sub(1));
            edge[y * side + x] = (gx * gx + gy * gy).sqrt();
        }
    }
    // Spectral residual saliency from a 2D FFT. Resolution is capped at 256 in this app.
    let mut spectrum = vec![vec![(0.0f64, 0.0f64); side]; side];
    for y in 0..side {
        let row = (0..side)
            .map(|x| (l[y * side + x] as f64, 0.0))
            .collect::<Vec<_>>();
        spectrum[y] = dft(&row, false);
    }
    for x in 0..side {
        let col = (0..side).map(|y| spectrum[y][x]).collect::<Vec<_>>();
        let transformed = dft(&col, false);
        for y in 0..side {
            spectrum[y][x] = transformed[y];
        }
    }
    let logmag: Vec<Vec<f64>> = spectrum
        .iter()
        .map(|row| {
            row.iter()
                .map(|&(re, im)| (re * re + im * im).sqrt().max(1e-9).ln())
                .collect()
        })
        .collect();
    let mut residual = vec![vec![(0.0f64, 0.0f64); side]; side];
    for ky in 0..side {
        for kx in 0..side {
            let mut avg = 0.0;
            let mut count = 0.0;
            for oy in ky.saturating_sub(1)..=(ky + 1).min(side - 1) {
                for ox in kx.saturating_sub(1)..=(kx + 1).min(side - 1) {
                    avg += logmag[oy][ox];
                    count += 1.0;
                }
            }
            let amplitude = (logmag[ky][kx] - avg / count).exp();
            let (re, im) = spectrum[ky][kx];
            let phase = im.atan2(re);
            residual[ky][kx] = (amplitude * phase.cos(), amplitude * phase.sin());
        }
    }
    for x in 0..side {
        let col = (0..side).map(|y| residual[y][x]).collect::<Vec<_>>();
        let transformed = dft(&col, true);
        for y in 0..side {
            residual[y][x] = transformed[y];
        }
    }
    let mut sal = vec![0.0f32; l.len()];
    for y in 0..side {
        let row = dft(&residual[y], true);
        for x in 0..side {
            let (re, im) = row[x];
            sal[y * side + x] = (re * re + im * im).sqrt() as f32;
        }
    }
    let norm = |v: &mut [f32]| {
        let max = v.iter().copied().fold(0.0, f32::max);
        if max > 0.0 {
            for x in v {
                *x /= max;
            }
        }
    };
    norm(&mut edge);
    norm(&mut sal);
    edge.iter()
        .zip(sal)
        .map(|(&e, s)| 1.0 + 0.75 * e + 0.75 * s)
        .collect()
}

fn dft(input: &[(f64, f64)], inverse: bool) -> Vec<(f64, f64)> {
    let n = input.len();
    if !n.is_power_of_two() {
        let sign = if inverse { 1.0 } else { -1.0 };
        return (0..n)
            .map(|k| {
                let mut sum = (0.0, 0.0);
                for (j, &(a, b)) in input.iter().enumerate() {
                    let (sin, cos) =
                        (sign * std::f64::consts::TAU * (k * j) as f64 / n as f64).sin_cos();
                    sum.0 += a * cos - b * sin;
                    sum.1 += a * sin + b * cos;
                }
                if inverse {
                    (sum.0 / n as f64, sum.1 / n as f64)
                } else {
                    sum
                }
            })
            .collect();
    }
    let mut output = input.to_vec();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            output.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = (if inverse { 1.0 } else { -1.0 }) * std::f64::consts::TAU / len as f64;
        let (sin, cos) = angle.sin_cos();
        let half = len / 2;
        for base in (0..n).step_by(len) {
            let (mut wr, mut wi) = (1.0, 0.0);
            for offset in 0..half {
                let even = output[base + offset];
                let odd = output[base + offset + half];
                let rotated = (odd.0 * wr - odd.1 * wi, odd.0 * wi + odd.1 * wr);
                output[base + offset] = (even.0 + rotated.0, even.1 + rotated.1);
                output[base + offset + half] = (even.0 - rotated.0, even.1 - rotated.1);
                (wr, wi) = (wr * cos - wi * sin, wr * sin + wi * cos);
            }
        }
        len <<= 1;
    }
    if inverse {
        for value in &mut output {
            value.0 /= n as f64;
            value.1 /= n as f64;
        }
    }
    output
}

fn bucket_index((r, g, b): (u8, u8, u8)) -> usize {
    ((r >> 4) as usize) * 256 + ((g >> 4) as usize) * 16 + (b >> 4) as usize
}

fn add_candidate(
    pool: &mut Vec<usize>,
    seen: &mut [u32],
    index: usize,
    marker: u32,
    pool_limit: usize,
) {
    if pool.len() < pool_limit && seen[index] != marker {
        seen[index] = marker;
        pool.push(index);
    }
}

fn ensure_column_coverage(
    source: &[(u8, u8, u8)],
    target: &[(u8, u8, u8)],
    side: usize,
    candidate_count: usize,
    color_space: ColorSpace,
    _use_target_saliency: bool,
    spatial_weight: f32,
    target_weights: &[i64],
    use_target_weights: bool,
    saliency: &[f32],
    costs: &mut Vec<f32>,
    columns: &mut Vec<u32>,
    row_offsets: &mut [u32],
) {
    let n = source.len();
    let mut column_degree = vec![0u32; n];
    for &col in columns.iter() {
        column_degree[col as usize] += 1;
    }

    // Build target color buckets so we can find good target rows for an underrepresented
    // source pixel (reverse of row-wise candidate selection).
    let mut target_buckets = vec![Vec::<usize>::new(); 4096];
    for (index, &rgb) in target.iter().enumerate() {
        target_buckets[bucket_index(rgb)].push(index);
    }

    let mut missing: Vec<usize> = column_degree
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i))
        .collect();
    // Deterministic order; prioritize by how "extreme" the source color is (rare pixels
    // like white teeth/eyes highlights tend to be extremes) to make failures less visible.
    missing.sort_unstable_by_key(|&i| {
        let (r, g, b) = source[i];
        let luma = r as i32 + g as i32 + b as i32;
        std::cmp::Reverse(luma.max(765 - luma))
    });

    if missing.is_empty() {
        return;
    }
    profile_log(format!("adding reverse candidates for {} uncovered source pixels", missing.len()));

    // Work on per-row vectors for localized insertion/removal.
    let mut row_cols: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut row_costs: Vec<Vec<f32>> = Vec::with_capacity(n);
    for row in 0..n {
        let start = row_offsets[row] as usize;
        let end = row_offsets[row + 1] as usize;
        row_cols.push(columns[start..end].to_vec());
        row_costs.push(costs[start..end].to_vec());
    }

    let min_degree: u32 = 1;
    let max_degree: u32 = candidate_count.max(1) as u32;

    for col in missing {
        let (r, g, b) = source[col];
        let center = ((r >> 4) as i32, (g >> 4) as i32, (b >> 4) as i32);
        let mut added = 0u32;
        let mut seen_targets = vec![false; n];
        'radii: for radius in 0..16i32 {
            for br in (center.0 - radius).max(0)..=(center.0 + radius).min(15) {
                for bg in (center.1 - radius).max(0)..=(center.1 + radius).min(15) {
                    for bb in (center.2 - radius).max(0)..=(center.2 + radius).min(15) {
                        if (br - center.0)
                            .abs()
                            .max((bg - center.1).abs())
                            .max((bb - center.2).abs())
                            != radius
                        {
                            continue;
                        }
                        let bucket =
                            &target_buckets[(br as usize) * 256 + (bg as usize) * 16 + bb as usize];
                        if bucket.is_empty() {
                            continue;
                        }
                        let want = (min_degree - added) as usize;
                        let sample_count = bucket.len().min(want.max(32));
                        for sample in 0..sample_count {
                            let idx = if sample_count == 1 {
                                0
                            } else {
                                sample * (bucket.len() - 1) / (sample_count - 1)
                            };
                            let row = bucket[idx];
                            if seen_targets[row] {
                                continue;
                            }
                            seen_targets[row] = true;
                            if row_cols[row].iter().any(|&c| c as usize == col) {
                                continue;
                            }
                            let cost = matching_cost(
                                target[row],
                                source[col],
                                saliency[row],
                                if use_target_weights {
                                    target_weights[row] as f32 / 255.0
                                } else {
                                    1.0
                                },
                                color_space,
                                row,
                                col,
                                side,
                                spatial_weight,
                            );
                            // Replace the row's worst existing edge whose column is overrepresented.
                            // Keep row sizes fixed (the GPU kernel assumes fixed K per row).
                            let mut replace_idx: Option<usize> = None;
                            let mut replace_score = f32::NEG_INFINITY;
                            for (i, (&existing_col, &existing_cost)) in
                                row_cols[row].iter().zip(row_costs[row].iter()).enumerate()
                            {
                                let deg = column_degree[existing_col as usize];
                                if deg > min_degree && existing_cost > replace_score {
                                    // keep identity edge
                                    if existing_col as usize == row {
                                        continue;
                                    }
                                    replace_score = existing_cost;
                                    replace_idx = Some(i);
                                }
                            }
                            if let Some(i) = replace_idx {
                                let old_col = row_cols[row][i] as usize;
                                row_cols[row][i] = col as u32;
                                row_costs[row][i] = cost;
                                column_degree[old_col] -= 1;
                                column_degree[col] += 1;
                                added += 1;
                            }
                            if added >= min_degree || column_degree[col] >= max_degree {
                                break 'radii;
                            }
                        }
                    }
                }
            }
        }
    }

    // Repack rows back into flat arrays.
    columns.clear();
    costs.clear();
    row_offsets.fill(0);
    let mut offset = 0u32;
    for row in 0..n {
        row_offsets[row] = offset;
        columns.extend_from_slice(&row_cols[row]);
        costs.extend_from_slice(&row_costs[row]);
        offset += row_cols[row].len() as u32;
    }
    // final offset
    if let Some(last) = row_offsets.last_mut() {
        // row_offsets was sized n; we need n+1 semantics externally but we rebuild offsets in caller.
        // Keep last as start of last row; caller rebuilds column lists from flat arrays and
        // uses row_offsets passed in as mutable slice of len n+1 in old code; adjust below.
        let _ = last;
    }
    // Repack (row sizes are preserved; K is fixed).
    let mut off = 0u32;
    for row in 0..n {
        debug_assert_eq!(row_cols[row].len(), row_costs[row].len());
        row_offsets[row] = off;
        off += row_cols[row].len() as u32;
    }
    row_offsets[n] = off;
}

fn run_sinkhorn(
    gpu: &GpuContext,
    node_count: usize,
    costs: &[f32],
    columns: &[u32],
    row_offsets: &[u32],
    column_offsets: &[u32],
    column_edges: &[u32],
    epsilon: f32,
    candidate_count: usize,
    iterations: u32,
    progress: &mut dyn FnMut(f32),
) -> Result<Vec<f32>, Box<dyn Error>> {
    let device = &gpu.device;
    let iterations = iterations.clamp(1, 5_000);
    let edge_count = costs.len();
    if edge_count != node_count * candidate_count {
        return Err("sparse Sinkhorn candidate edge count does not match configured K".into());
    }
    let edge_groups = (edge_count as u32).div_ceil(64);
    let edge_group_width = edge_groups.min(65_535);
    let edge_group_height = edge_groups.div_ceil(edge_group_width);
    let params = Params {
        node_count: node_count as u32,
        edge_count: edge_count as u32,
        epsilon,
        edge_group_width,
    };
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sparse Sinkhorn parameters"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let storage = |label, data: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let costs_buffer = storage("sparse Sinkhorn costs", bytemuck::cast_slice(costs));
    let columns_buffer = storage("sparse Sinkhorn columns", bytemuck::cast_slice(columns));
    let row_offsets_buffer = storage(
        "sparse Sinkhorn row offsets",
        bytemuck::cast_slice(row_offsets),
    );
    let column_offsets_buffer = storage(
        "sparse Sinkhorn column offsets",
        bytemuck::cast_slice(column_offsets),
    );
    let column_edges_buffer = storage(
        "sparse Sinkhorn column edges",
        bytemuck::cast_slice(column_edges),
    );
    let scale_bytes = (node_count * std::mem::size_of::<f32>()) as u64;
    let row_scale = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sparse Sinkhorn row scales"),
        size: scale_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let column_scale = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sparse Sinkhorn column scales"),
        size: scale_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let probability_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sparse Sinkhorn probabilities"),
        size: (edge_count * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sparse Sinkhorn readback"),
        size: (edge_count * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sparse Sinkhorn compute shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("sparse_sinkhorn.wgsl").into()),
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sparse Sinkhorn bind group layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, false),
            storage_entry(7, false),
            storage_entry(8, false),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sparse Sinkhorn pipeline layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let make_pipeline = |label, entry_point| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let initialize = make_pipeline("initialize Sinkhorn scales", "initialize");
    let normalize_rows = make_pipeline("normalize Sinkhorn rows", "normalize_rows");
    let normalize_columns = make_pipeline("normalize Sinkhorn columns", "normalize_columns");
    let write_probabilities = make_pipeline("write Sinkhorn probabilities", "write_probabilities");
    profile_log("GPU pipelines ready; starting Sinkhorn batches".to_owned());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sparse Sinkhorn bind group"),
        layout: &bind_group_layout,
        entries: &[
            binding(0, &params_buffer),
            binding(1, &costs_buffer),
            binding(2, &columns_buffer),
            binding(3, &row_offsets_buffer),
            binding(4, &column_offsets_buffer),
            binding(5, &column_edges_buffer),
            binding(6, &row_scale),
            binding(7, &column_scale),
            binding(8, &probability_buffer),
        ],
    });

    let groups = (node_count as u32).div_ceil(64);
    const ITERATIONS_PER_BATCH: u32 = 5;
    for batch_start in (0..iterations).step_by(ITERATIONS_PER_BATCH as usize) {
        let batch_started = std::time::Instant::now();
        let batch_end = (batch_start + ITERATIONS_PER_BATCH).min(iterations);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sparse Sinkhorn encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sparse Sinkhorn passes"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            if batch_start == 0 {
                pass.set_pipeline(&initialize);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            for _ in batch_start..batch_end {
                pass.set_pipeline(&normalize_rows);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&normalize_columns);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            if batch_end == iterations {
                pass.set_pipeline(&write_probabilities);
                pass.dispatch_workgroups(edge_group_width, edge_group_height, 1);
            }
        }
        if batch_end == iterations {
            encoder.copy_buffer_to_buffer(
                &probability_buffer,
                0,
                &readback,
                0,
                (edge_count * 4) as u64,
            );
        }
        gpu.queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::Wait);
        progress(batch_end as f32 / iterations as f32);
        if std::env::var_os("OBAMIFY_PROFILE").is_some() {
            log::info!(
                "OBAMIFY_PROFILE sinkhorn iterations={batch_end}/{iterations} batch_ms={:.1}",
                batch_started.elapsed().as_secs_f64() * 1000.0,
            );
        }
    }
    let slice = readback.slice(..);
    let (map_tx, map_rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = map_tx.send(result);
    });
    let _ = device.poll(wgpu::PollType::Wait);
    map_rx
        .recv()
        .map_err(|err| format!("waiting for GPU result readback failed: {err}"))?
        .map_err(|err| format!("GPU result readback failed: {err}"))?;
    let view = slice.get_mapped_range();
    let probabilities = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    readback.unmap();
    let mut max_row_residual = 0.0f32;
    for row in 0..node_count {
        let sum = probabilities[row_offsets[row] as usize..row_offsets[row + 1] as usize]
            .iter()
            .sum::<f32>();
        max_row_residual = max_row_residual.max((sum - 1.0).abs());
    }
    let mut max_column_residual = 0.0f32;
    for col in 0..node_count {
        let start = column_offsets[col] as usize;
        let end = column_offsets[col + 1] as usize;
        let sum = column_edges[start..end]
            .iter()
            .map(|&edge| probabilities[edge as usize])
            .sum::<f32>();
        max_column_residual = max_column_residual.max((sum - 1.0).abs());
    }
    profile_log(format!(
        "marginal residual max_row={max_row_residual:.5} max_column={max_column_residual:.5}"
    ));
    Ok(probabilities)
}

fn profile_log(message: String) {
    if std::env::var_os("OBAMIFY_PROFILE").is_some() {
        #[cfg(test)]
        eprintln!("OBAMIFY_PROFILE sparse_sinkhorn {message}");
        log::info!("OBAMIFY_PROFILE sparse_sinkhorn {message}");
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn round_sparse_transport(
    node_count: usize,
    columns: &[u32],
    row_offsets: &[u32],
    probabilities: &[f32],
) -> Result<Vec<usize>, Box<dyn Error>> {
    let mut ranked = Vec::with_capacity(node_count);
    let mut confidence = Vec::with_capacity(node_count);
    for row in 0..node_count {
        let start = row_offsets[row] as usize;
        let end = row_offsets[row + 1] as usize;
        let mut edges = (start..end)
            .map(|edge| (columns[edge] as usize, probabilities[edge] as f64))
            .collect::<Vec<_>>();
        edges.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        confidence.push(edges.first().map_or(0.0, |edge| edge.1));
        ranked.push(edges);
    }
    let mut order = (0..node_count).collect::<Vec<_>>();
    order.sort_unstable_by(|&a, &b| confidence[b].total_cmp(&confidence[a]));
    let max_probability = confidence.iter().copied().fold(0.0f64, f64::max);
    let target_epsilon = (max_probability * 1.0e-2).max(1.0e-8);
    let mut auction_epsilon = (max_probability * 0.1).max(target_epsilon);
    let mut prices = vec![0.0f64; node_count];
    let max_bids = node_count.saturating_mul(500);

    loop {
        let mut owner = vec![usize::MAX; node_count];
        let mut assigned = vec![usize::MAX; node_count];
        let mut queue = std::collections::VecDeque::with_capacity(node_count);
        queue.extend(order.iter().copied());
        let mut bids = 0usize;
        while let Some(row) = queue.pop_front() {
            if bids >= max_bids {
                return Err(format!(
                    "sparse assignment auction did not converge at epsilon {auction_epsilon:.3e} after {bids} bids"
                ).into());
            }
            let mut best_col = usize::MAX;
            let mut best_value = f64::NEG_INFINITY;
            let mut second_value = f64::NEG_INFINITY;
            for &(col, probability) in &ranked[row] {
                let value = probability - prices[col];
                if value > best_value {
                    second_value = best_value;
                    best_value = value;
                    best_col = col;
                } else if value > second_value {
                    second_value = value;
                }
            }
            if best_col == usize::MAX {
                return Err("sparse candidate graph has an empty row".into());
            }
            let bid = (best_value - second_value).max(0.0) + auction_epsilon;
            prices[best_col] += bid;
            let displaced = owner[best_col];
            owner[best_col] = row;
            assigned[row] = best_col;
            bids += 1;
            if displaced != usize::MAX {
                assigned[displaced] = usize::MAX;
                queue.push_back(displaced);
            }
        }

        if auction_epsilon <= target_epsilon {
            profile_log(format!(
                "rounding auction bids={bids} epsilon={auction_epsilon:.2e}"
            ));
            return Ok(assigned);
        }
        let next_epsilon = (auction_epsilon * 0.1).max(target_epsilon);
        let price_scale = next_epsilon / auction_epsilon;
        prices.iter_mut().for_each(|price| *price *= price_scale);
        auction_epsilon = next_epsilon;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a native WGPU adapter and OBAMIFY_SINKHORN_TEST_IMAGE"]
    fn run_sparse_sinkhorn_on_image() {
        let path = std::env::var("OBAMIFY_SINKHORN_TEST_IMAGE")
            .expect("set OBAMIFY_SINKHORN_TEST_IMAGE to an image path");
        let image = image::open(path)
            .expect("failed to open test image")
            .to_rgb8();
        let source_for_preview = image.clone();
        let (width, height) = image.dimensions();
        let input = UnprocessedPreset {
            name: "sinkhorn test".to_owned(),
            width,
            height,
            source_img: image.into_raw(),
        };

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::GL),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("no WGPU adapter found");
        eprintln!(
            "test adapter: {:?}; limits: {:?}",
            adapter.get_info(),
            adapter.limits()
        );
        let limits = adapter.limits();
        assert!(
            limits.max_storage_buffers_per_shader_stage >= 8,
            "adapter exposes only {} storage buffers per shader stage",
            limits.max_storage_buffers_per_shader_stage
        );
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sparse Sinkhorn test device"),
            required_features: wgpu::Features::default(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .expect("failed to create test device");
        let gpu = GpuContext { device, queue };
        let mut settings =
            GenerationSettings::default(uuid::Uuid::new_v4(), "sinkhorn test".into());
        settings.algorithm = crate::app::calculate::util::Algorithm::SparseSinkhornGpu;
        settings.sidelen = std::env::var("OBAMIFY_SINKHORN_TEST_RESOLUTION")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(128);
        let resolution = settings.sidelen;
        let (source_pixels, target_pixels, target_weights) =
            super::super::util::get_images(source_for_preview, &settings).unwrap();
        let proximity_importance = settings.proximity_importance;
        let mut messages = Vec::new();
        process(
            input,
            settings,
            &mut |message| messages.push(message),
            &gpu,
            Arc::new(AtomicBool::new(false)),
        )
        .expect("sparse Sinkhorn failed");
        let preset = messages
            .iter()
            .find_map(|message| match message {
                ProgressMsg::Done(preset) => Some(preset),
                _ => None,
            })
            .expect("generation did not produce a preset");
        assert_eq!(
            preset.assignments.len(),
            resolution as usize * resolution as usize
        );
        let mut unique = preset.assignments.clone();
        unique.sort_unstable();
        assert!(
            unique.iter().copied().eq(0..unique.len()),
            "assignment is not one-to-one"
        );
        let total_cost = preset
            .assignments
            .iter()
            .enumerate()
            .map(|(row, &col)| {
                heuristic(
                    (
                        (row % resolution as usize) as u16,
                        (row / resolution as usize) as u16,
                    ),
                    (
                        (col % resolution as usize) as u16,
                        (col / resolution as usize) as u16,
                    ),
                    target_pixels[row],
                    source_pixels[col],
                    target_weights[row],
                    proximity_importance,
                )
            })
            .sum::<i64>();
        eprintln!("generation objective cost: {total_cost}");

        if let Ok(output_path) = std::env::var("OBAMIFY_SINKHORN_TEST_OUTPUT") {
            let pixels = make_new_img(&source_pixels, &preset.assignments, resolution);
            image::RgbImage::from_raw(resolution, resolution, pixels)
                .expect("invalid preview pixels")
                .save(output_path)
                .expect("failed to save preview image");
        }
    }
}
