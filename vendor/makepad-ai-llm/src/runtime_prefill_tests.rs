//! Small real-CUDA regression: packed recurrent sequences equal independent sequences.
use super::*;
use crate::cuda_exec::CudaExecRuntime;
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn values(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn run(sequences: usize, chunk: usize, source: &[f32]) -> Vec<Vec<f32>> {
    let hidden = 8usize;
    let sv = 32usize;
    let hk = 2usize;
    let hv = 6usize;
    let qkv = sv * (hk * 2 + hv);
    let mut ctx = Context::new(crate::InitParams {
        mem_size: 128 << 20,
        mem_buffer: None,
        no_alloc: false,
    });
    let mut ids = BTreeMap::new();
    for (name, dims, base) in [
        ("inorm", vec![hidden as i64], 1.0),
        ("qkv", vec![hidden as i64, qkv as i64], 0.03),
        ("z", vec![hidden as i64, (sv * hv) as i64], 0.04),
        ("beta", vec![hidden as i64, hv as i64], 0.02),
        ("alpha", vec![hidden as i64, hv as i64], 0.01),
        ("bias", vec![hv as i64], 0.02),
        ("a", vec![hv as i64], -0.1),
        ("conv", vec![4, qkv as i64], 0.2),
        ("norm", vec![sv as i64], 1.0),
        ("out", vec![(sv * hv) as i64, hidden as i64], 0.02),
    ] {
        let id = ctx
            .new_named_tensor(
                name,
                TensorType::F32,
                dims.len(),
                &dims,
                BufferUsage::Weights,
            )
            .unwrap();
        let count = dims.iter().product::<i64>() as usize;
        let v = (0..count)
            .map(|i| {
                if name == "inorm" || name == "norm" {
                    base
                } else {
                    base + ((i % 13) as f32 - 6.0) * 0.003
                }
            })
            .collect::<Vec<_>>();
        ctx.write_tensor_data(id, &bytes(&v)).unwrap();
        ids.insert(name.into(), id);
    }
    let spec = DeltaNetRecurrentDecodeSpec {
        block: DeltaNetRecurrentBlockSpec {
            input: ProbeInputKind::Embeddings {
                hidden_size: hidden as u32,
                input_type: TensorType::F32,
            },
            embedding_length: hidden as u32,
            input_norm_name: "inorm".into(),
            merged_input_proj_name: None,
            qkv_proj_name: "qkv".into(),
            qkv_proj_scale_name: None,
            z_proj_name: "z".into(),
            z_proj_scale_name: None,
            beta_proj_name: "beta".into(),
            beta_proj_scale_name: None,
            alpha_proj_name: "alpha".into(),
            alpha_proj_scale_name: None,
            dt_bias_name: "bias".into(),
            a_name: "a".into(),
            conv_kernel_name: "conv".into(),
            norm_name: "norm".into(),
            output_proj_name: "out".into(),
            output_proj_scale_name: None,
            key_head_dim: sv as u32,
            key_head_count: hk as u32,
            value_head_dim: sv as u32,
            value_head_count: hv as u32,
            rms_epsilon: 1e-6,
            residual: true,
        },
        cache: DeltaNetRecurrentStateSpec {
            max_sequences: sequences as u32,
            r_type: TensorType::F32,
            s_type: TensorType::F32,
        },
    };
    let input = ctx
        .new_named_tensor(
            "input",
            TensorType::F32,
            2,
            &[hidden as i64, (sequences * chunk) as i64],
            BufferUsage::Activations,
        )
        .unwrap();
    let rows = ctx
        .new_named_tensor(
            "rows",
            TensorType::I32,
            1,
            &[sequences as i64],
            BufferUsage::Activations,
        )
        .unwrap();
    mark_input(&mut ctx, input).unwrap();
    mark_input(&mut ctx, rows).unwrap();
    let built = build_delta_net_recurrent_decode_from_hidden(
        &mut ctx,
        &ids,
        &spec,
        None,
        rows,
        input,
        sequences * chunk,
        false,
        sequences,
        "probe",
    )
    .unwrap();
    let wanted = [built.result_output, built.r_cache, built.s_cache];
    let mut graph = Graph::new();
    for id in built
        .r_cache_updates
        .iter()
        .chain(&built.s_cache_updates)
        .chain(std::iter::once(&built.result_output))
    {
        graph.build_forward_expand(&ctx, *id).unwrap();
    }
    let runtime = CudaExecRuntime::new().unwrap();
    let session = runtime
        .create_raw_graph_session(&ctx, &graph, &wanted)
        .unwrap();
    let input_bytes = bytes(source);
    let row_bytes = (0..sequences as i32)
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    let rzero = vec![0; 3 * qkv * sequences * 4];
    let szero = vec![0; sv * sv * hv * sequences * 4];
    let result = session
        .execute(
            &ctx,
            &[
                (input, &input_bytes),
                (rows, &row_bytes),
                (built.r_cache, &rzero),
                (built.s_cache, &szero),
            ],
            &wanted,
        )
        .unwrap();
    wanted.iter().map(|id| values(&result[id])).collect()
}
#[test]
#[ignore = "requires a real CUDA device; run explicitly during GPU qualification"]
fn packed_recurrent_chunks_match_independent_cuda_sequences() {
    for chunk in [1, 2, 16] {
        let input = (0..8 * chunk * 2)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
            .collect::<Vec<_>>();
        let packed = run(2, chunk, &input);
        for seq in 0..2 {
            let solo = run(1, chunk, &input[seq * chunk * 8..(seq + 1) * chunk * 8]);
            for (kind, (all, one)) in packed.iter().zip(solo).enumerate() {
                let lane = &all[seq * one.len()..(seq + 1) * one.len()];
                let delta = lane
                    .iter()
                    .zip(&one)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                eprintln!("chunk={chunk} seq={seq} tensor={kind} max_abs_delta={delta}");
                assert!(
                    delta < 1e-4,
                    "chunk={chunk} seq={seq} tensor={kind} delta={delta}"
                );
            }
        }
    }
}

fn attention(sequences: usize, chunk: usize, sequence_offset: usize, capacity: usize) -> Vec<f32> {
    let d = 256usize;
    let hq = 24usize;
    let hk = 4usize;
    let keys = capacity * sequences;
    let queries = chunk * sequences;
    let mut ctx = Context::new(crate::InitParams {
        mem_size: 128 << 20,
        mem_buffer: None,
        no_alloc: false,
    });
    let q = ctx
        .new_tensor_3d(
            TensorType::F32,
            d as i64,
            queries as i64,
            hq as i64,
            BufferUsage::Activations,
        )
        .unwrap();
    let k = ctx
        .new_tensor_3d(
            TensorType::F16,
            d as i64,
            keys as i64,
            hk as i64,
            BufferUsage::Activations,
        )
        .unwrap();
    let v = ctx
        .new_tensor_3d(
            TensorType::F16,
            d as i64,
            keys as i64,
            hk as i64,
            BufferUsage::Activations,
        )
        .unwrap();
    let mask = ctx
        .new_tensor_2d(
            TensorType::F16,
            keys as i64,
            queries as i64,
            BufferUsage::Activations,
        )
        .unwrap();
    let out = ctx
        .flash_attn_ext(
            q,
            k,
            v,
            Some(mask),
            1.0 / (d as f32).sqrt(),
            0.0,
            0.0,
            BufferUsage::Activations,
        )
        .unwrap();
    let qv = (0..hq)
        .flat_map(|h| {
            (0..queries).flat_map(move |t| {
                (0..d).map(move |i| {
                    ((h * 3 + (t % chunk) * 7 + (t / chunk + sequence_offset) * 11 + i * 13) % 29)
                        as f32
                        * 0.03
                        - 0.4
                })
            })
        })
        .collect::<Vec<_>>();
    let kv = (0..hk)
        .flat_map(|h| {
            (0..keys).flat_map(move |t| {
                (0..d).map(move |i| {
                    ((h * 5 + (t % capacity) * 3 + (t / capacity + sequence_offset) * 7 + i * 2)
                        % 31) as f32
                        * 0.02
                        - 0.3
                })
            })
        })
        .collect::<Vec<_>>();
    let vv = (0..hk)
        .flat_map(|h| {
            (0..keys).flat_map(move |t| {
                (0..d).map(move |i| {
                    ((h * 7 + (t % capacity) * 11 + (t / capacity + sequence_offset) * 13 + i) % 37)
                        as f32
                        * 0.05
                        - 0.9
                })
            })
        })
        .collect::<Vec<_>>();
    let lower = (0..queries)
        .map(|t| (t / chunk * capacity) as i32)
        .collect::<Vec<_>>();
    let upper = (0..queries)
        .map(|t| (t / chunk * capacity + 5 + t % chunk) as i32)
        .collect::<Vec<_>>();
    let mb = position_causal_mask_f16_bytes_with_window(keys, &upper, Some(&lower), None).unwrap();
    let half = |a: &[f32]| {
        a.iter()
            .flat_map(|v| f32_to_f16(*v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let qb = bytes(&qv);
    let kb = half(&kv);
    let vb = half(&vv);
    let mut graph = Graph::new();
    graph.build_forward_expand(&ctx, out).unwrap();
    let runtime = CudaExecRuntime::new().unwrap();
    let session = runtime
        .create_raw_graph_session(&ctx, &graph, &[out])
        .unwrap();
    let result = session
        .execute(&ctx, &[(q, &qb), (k, &kb), (v, &vb), (mask, &mb)], &[out])
        .unwrap();
    values(&result[&out])
}
#[test]
#[ignore = "requires a real CUDA device; run explicitly during GPU qualification"]
fn packed_attention_matches_independent_cuda_sequences() {
    for (capacity, chunk) in [(256, 1), (256, 2), (256, 16), (8192, 16)] {
        let packed = attention(2, chunk, 0, capacity);
        for seq in 0..2 {
            let solo = attention(1, chunk, seq, capacity);
            let lane = &packed[seq * solo.len()..(seq + 1) * solo.len()];
            let delta = lane
                .iter()
                .zip(&solo)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("attention chunk={chunk} seq={seq} max_abs_delta={delta}");
            assert!(
                delta < 0.001,
                "attention chunk={chunk} seq={seq} delta={delta}"
            );
        }
    }
}
