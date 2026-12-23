use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use crate::{
    ggml_pad, BufferUsage, Context, InitParams, MappedRegion, TensorId, TensorType, GGML_MEM_ALIGN,
};

use makepad_ai_loader::{read_placed, Placement};

use crate::error::{LlamaError, Result};
use crate::gguf::{GgufFile, GgufTensorInfo};

#[derive(Clone, Debug)]
pub struct GgufWeightLayout {
    pub tensors: Vec<GgufTensorInfo>,
    pub total_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct LoadedGgufWeights {
    pub ctx: Context,
    pub tensor_ids: BTreeMap<String, TensorId>,
}

impl LoadedGgufWeights {
    pub fn tensor_id(&self, name: &str) -> Option<TensorId> {
        self.tensor_ids.get(name).copied()
    }

    pub fn require_tensor_id(&self, name: &str) -> Result<TensorId> {
        self.tensor_id(name)
            .ok_or_else(|| LlamaError::format(format!("missing resident tensor '{}'", name)))
    }
}

impl GgufWeightLayout {
    pub fn from_tensors(tensors: impl IntoIterator<Item = GgufTensorInfo>) -> Result<Self> {
        let mut dedup = BTreeMap::new();
        for tensor in tensors {
            dedup.entry(tensor.name.clone()).or_insert(tensor);
        }

        let tensors = dedup.into_values().collect::<Vec<_>>();
        let total_bytes = padded_total_bytes(&tensors)?;
        Ok(Self {
            tensors,
            total_bytes,
        })
    }

    pub fn allocate_context(&self) -> Result<LoadedGgufWeights> {
        self.allocate_context_with_extra(0)
    }

    pub fn allocate_context_with_extra(&self, extra_bytes: usize) -> Result<LoadedGgufWeights> {
        // Page-multiple arena: lets the Metal backend wrap it zero-copy
        // (newBufferWithBytesNoCopy needs page-aligned base + page-multiple
        // length; large mallocs are page-aligned on macOS). 16384 covers
        // both 4K and 16K page targets.
        let mem_size = ggml_pad(
            self.total_bytes
                .checked_add(extra_bytes)
                .ok_or_else(|| LlamaError::format("overflow computing gguf context size"))?,
            GGML_MEM_ALIGN,
        )
        .next_multiple_of(16384);
        let mut ctx = Context::new(InitParams {
            mem_size,
            mem_buffer: None,
            no_alloc: false,
        });
        let tensor_ids = allocate_tensor_ids(&mut ctx, &self.tensors)?;
        Ok(LoadedGgufWeights { ctx, tensor_ids })
    }

    pub fn allocate_and_load(&self, gguf: &GgufFile) -> Result<LoadedGgufWeights> {
        self.allocate_and_load_with_extra(gguf, 0)
    }

    /// Expand BF16 weights losslessly into one final F32 arena for backends without
    /// BF16 tensor support. Other tensor formats retain their original representation.
    /// The source GGUF is unchanged; preparation uses only a bounded 1 MiB read buffer.
    pub fn allocate_and_load_bf16_as_f32(&self, gguf: &GgufFile) -> Result<LoadedGgufWeights> {
        let expanded = Self::from_tensors(
            self.tensors
                .iter()
                .map(expand_bf16_descriptor)
                .collect::<Result<Vec<_>>>()?,
        )?;
        let mut loaded = expanded.allocate_context()?;
        let mut source = File::open(&gguf.path)?;
        let mut scratch = vec![0u8; 1024 * 1024];
        let mut expanded_tensors = 0usize;
        for original in &self.tensors {
            let tensor_id = loaded.require_tensor_id(&original.name)?;
            let entry = loaded
                .ctx
                .tensor(tensor_id)
                .ok_or_else(|| LlamaError::format("expanded tensor id is invalid"))?;
            let offset = entry
                .data_offset
                .ok_or_else(|| LlamaError::format("expanded tensor has no arena offset"))?;
            let destination_len = entry.nbytes();
            let source_len = usize::try_from(original.size_bytes)
                .map_err(|_| LlamaError::format("source tensor size does not fit in usize"))?;
            let file_offset = original.absolute_offset(gguf.data_offset)?;
            let file_end = file_offset
                .checked_add(original.size_bytes)
                .ok_or_else(|| LlamaError::format("source tensor range overflow"))?;
            if file_end > gguf.file_size {
                return Err(LlamaError::format("source tensor exceeds GGUF file size"));
            }
            source.seek(SeekFrom::Start(file_offset))?;
            let destination = loaded
                .ctx
                .data_at_mut(offset, destination_len)
                .map_err(LlamaError::format)?;
            if original.tensor_type == TensorType::BF16 {
                if source_len % 2 != 0 || source_len.checked_mul(2) != Some(destination_len) {
                    return Err(LlamaError::format("BF16 expansion tensor size mismatch"));
                }
                let mut read_bytes = 0usize;
                while read_bytes < source_len {
                    let count = scratch.len().min(source_len - read_bytes);
                    source.read_exact(&mut scratch[..count])?;
                    expand_bf16_bytes(
                        &scratch[..count],
                        &mut destination[read_bytes * 2..(read_bytes + count) * 2],
                    )?;
                    read_bytes += count;
                }
                expanded_tensors += 1;
            } else {
                if source_len != destination_len {
                    return Err(LlamaError::format("unconverted tensor size mismatch"));
                }
                source.read_exact(destination)?;
            }
        }
        tracing::debug!(
            target: "teamy_llm_makepad_gguf::weights",
            expanded_tensors, source_bytes = self.total_bytes, resident_bytes = expanded.total_bytes,
            "BF16 vision weights expanded losslessly to F32 for CUDA"
        );
        Ok(loaded)
    }

    pub fn allocate_and_load_with_extra(
        &self,
        gguf: &GgufFile,
        extra_bytes: usize,
    ) -> Result<LoadedGgufWeights> {
        let mut loaded = self.allocate_context_with_extra(extra_bytes)?;

        // One bulk read for the whole arena instead of a seek+read per
        // tensor: a per-tensor request stream keeps only one I/O in flight
        // and leaves most of an NVMe's bandwidth unused (measured 2.0 GB/s
        // vs 5.3 GB/s for the same 16 GB gguf).
        let mut placed = Vec::with_capacity(self.tensors.len());
        for tensor in &self.tensors {
            let tensor_id = loaded.tensor_id(&tensor.name).ok_or_else(|| {
                LlamaError::format(format!("missing loaded tensor '{}'", tensor.name))
            })?;
            let entry = loaded
                .ctx
                .tensor(tensor_id)
                .ok_or_else(|| LlamaError::format("loaded tensor id is invalid"))?;
            let dst_offset = entry.data_offset.ok_or_else(|| {
                LlamaError::format(format!("tensor '{}' has no arena offset", tensor.name))
            })?;
            let nbytes = entry.nbytes();
            let size_bytes = usize::try_from(tensor.size_bytes).map_err(|_| {
                LlamaError::format(format!(
                    "tensor '{}' size {} does not fit in usize",
                    tensor.name, tensor.size_bytes
                ))
            })?;
            if nbytes != size_bytes {
                return Err(LlamaError::format(format!(
                    "tensor '{}' size {} does not match gguf size {}",
                    tensor.name, nbytes, size_bytes
                )));
            }
            placed.push(Placement {
                file_offset: tensor.absolute_offset(gguf.data_offset)?,
                dst_offset: dst_offset as u64,
                len: tensor.size_bytes,
            });
        }

        // Single-arena contexts place tensors at plain `mem_buffer` indices;
        // the mapped two-region context never reaches this path.
        debug_assert_eq!(loaded.ctx.ro_split(), 0);
        read_placed(&gguf.path, loaded.ctx.mem_buffer_mut(), &placed)
            .map_err(LlamaError::format)?;
        Ok(loaded)
    }

    /// Mapped path: weights served straight from a read-only mmap of the
    /// gguf file (clean file-backed pages, lazy page-in) at their file
    /// offsets; caches/activations get a separate owned dirty region of
    /// `extra_bytes`. Returns None when mapping is unavailable so callers
    /// fall back EXACTLY to the owned-arena path.
    pub fn map_and_load(&self, gguf: &GgufFile, extra_bytes: usize) -> Option<LoadedGgufWeights> {
        let region = match MappedRegion::map_file(&gguf.path) {
            Ok(region) => Arc::new(region),
            Err(err) => {
                tracing::warn!(target: "teamy_llm_makepad_gguf::weights", error = %err,
                    "Weight mapping unavailable; using the owned-arena weight path");
                return None;
            }
        };

        match self.load_from_mapped_region(gguf, extra_bytes, region) {
            Ok(weights) => Some(weights),
            Err(err) => {
                tracing::warn!(target: "teamy_llm_makepad_gguf::weights", error = %err,
                    "Cannot map weight layout; using the owned-arena weight path");
                None
            }
        }
    }

    /// Reuse a caller's live immutable view, retaining its guard in the weight context.
    /// The caller must bind this view to the parsed GGUF metadata and preserve backing bytes.
    /// An explicit view mismatch is an error rather than a fallback to a reopened file.
    pub fn load_from_mapped_region(
        &self,
        gguf: &GgufFile,
        extra_bytes: usize,
        region: Arc<MappedRegion>,
    ) -> Result<LoadedGgufWeights> {
        if u64::try_from(region.len()).ok() != Some(gguf.file_size) {
            return Err(LlamaError::format(
                "mapped weight view length differs from parsed GGUF",
            ));
        }

        // Lazy page-in makes the load look instant and hands the bill to
        // whoever touches the weights first — the first forward pass —
        // where it is paid at demand-fault speed. Measured on an M3 Max:
        // faulting a cold mapping runs ~0.8 GB/s, while prefaulting the
        // same file runs ~6.3 GB/s, so the bytes cost ~7.7x more when they
        // arrive one fault at a time. `prefault` pulls that work forward
        // into the load, where it is both faster and visible.
        //
        // Opt-in until it has been A/B'd against a real generate run:
        // `MAKEPAD_LLAMA_PREFAULT=1`.
        if matches!(
            std::env::var("MAKEPAD_LLAMA_PREFAULT").as_deref(),
            Ok("1") | Ok("on")
        ) {
            let started = std::time::Instant::now();
            region.prefault();
            let seconds = started.elapsed().as_secs_f64();
            let gb = region.len() as f64 / (1u64 << 30) as f64;
            let (resident, pages) = region.residency();
            tracing::debug!(
                target: "teamy_llm_makepad_gguf::weights",
                gib = gb, seconds, gib_per_second = gb / seconds,
                resident_percent = 100.0 * resident as f64 / pages.max(1) as f64,
                "Mapped model weights prefaulted"
            );
        }

        // Same padding rule as allocate_context_with_extra: page-multiple
        // dirty arena so the Metal no-copy buffer wraps it directly.
        let dirty_size = ggml_pad(extra_bytes, GGML_MEM_ALIGN).next_multiple_of(16384);
        let mut ctx = Context::new_with_ro_region(region, dirty_size);
        let mut tensor_ids = BTreeMap::new();
        for tensor in &self.tensors {
            let id = map_tensor_at_file_offset(&mut ctx, gguf, tensor)?;
            tensor_ids.insert(tensor.name.clone(), id);
        }
        Ok(LoadedGgufWeights { ctx, tensor_ids })
    }
}

fn expand_bf16_descriptor(original: &GgufTensorInfo) -> Result<GgufTensorInfo> {
    let mut expanded = original.clone();
    if expanded.tensor_type == TensorType::BF16 {
        expanded.tensor_type = TensorType::F32;
        expanded.size_bytes = expanded
            .size_bytes
            .checked_mul(2)
            .ok_or_else(|| LlamaError::format("BF16 expansion size overflow"))?;
    }
    Ok(expanded)
}

fn expand_bf16_bytes(source: &[u8], destination: &mut [u8]) -> Result<()> {
    if source.len() % 2 != 0 || source.len().checked_mul(2) != Some(destination.len()) {
        return Err(LlamaError::format("BF16 expansion byte length mismatch"));
    }
    for (input, output) in source.chunks_exact(2).zip(destination.chunks_exact_mut(4)) {
        // BF16 is exactly the high 16 bits of IEEE F32, including infinities,
        // signed zero and NaN payloads. No rounding or F16 intermediate is used.
        let bits = u32::from(u16::from_le_bytes([input[0], input[1]])) << 16;
        output.copy_from_slice(&bits.to_ne_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod bf16_expansion_tests {
    use super::*;

    #[test]
    fn every_bf16_bit_pattern_expands_without_rounding() {
        let source: Vec<u8> = (0u16..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let mut destination = vec![0u8; source.len() * 2];
        expand_bf16_bytes(&source, &mut destination).unwrap();
        for (bits, output) in (0u16..=u16::MAX).zip(destination.chunks_exact(4)) {
            assert_eq!(
                u32::from_ne_bytes(output.try_into().unwrap()),
                u32::from(bits) << 16
            );
        }
        // BF16's range is wider than F16; expansion must preserve these finite values.
        assert_eq!(f32::from_bits(0x4780_0000), 65536.0);
        assert!(f32::from_bits(0x7f7f_0000).is_finite());
    }

    #[test]
    fn descriptors_expand_only_bf16_and_retain_shape_and_source_offset() {
        let original = GgufTensorInfo {
            name: "vision.weight".into(),
            dimensions: vec![4, 2],
            tensor_type: TensorType::BF16,
            offset: 128,
            size_bytes: 16,
        };
        let expanded = expand_bf16_descriptor(&original).unwrap();
        assert_eq!(expanded.tensor_type, TensorType::F32);
        assert_eq!(expanded.size_bytes, 32);
        assert_eq!(expanded.dimensions, original.dimensions);
        assert_eq!(expanded.offset, 128);
        let mut f16 = original;
        f16.tensor_type = TensorType::F16;
        let preserved = expand_bf16_descriptor(&f16).unwrap();
        assert_eq!(preserved.tensor_type, TensorType::F16);
        assert_eq!(preserved.size_bytes, 16);
        assert!(expand_bf16_bytes(&[0], &mut [0; 2]).is_err());
        assert!(expand_bf16_bytes(&[0; 2], &mut [0; 3]).is_err());
    }
}

fn map_tensor_at_file_offset(
    ctx: &mut Context,
    gguf: &GgufFile,
    tensor: &GgufTensorInfo,
) -> Result<TensorId> {
    let start = usize::try_from(tensor.absolute_offset(gguf.data_offset)?)
        .map_err(|_| LlamaError::format("tensor offset does not fit in usize"))?;
    let size_bytes = usize::try_from(tensor.size_bytes)
        .map_err(|_| LlamaError::format("tensor size does not fit in usize"))?;
    let end = start
        .checked_add(size_bytes)
        .ok_or_else(|| LlamaError::format("tensor byte range overflow"))?;
    let file_size = usize::try_from(gguf.file_size)
        .map_err(|_| LlamaError::format("file size does not fit in usize"))?;
    if end > file_size {
        return Err(LlamaError::format(format!(
            "tensor range [{}..{}) exceeds file size {}",
            start, end, file_size
        )));
    }
    let dims = tensor_extents_i64(tensor)?;
    let id = ctx
        .new_named_tensor_at_offset(
            tensor.name.clone(),
            tensor.tensor_type,
            dims.len(),
            &dims,
            BufferUsage::Weights,
            start,
        )
        .map_err(LlamaError::format)?;
    let nbytes = ctx
        .tensor(id)
        .ok_or_else(|| LlamaError::format("mapped tensor id is invalid"))?
        .nbytes();
    if nbytes != size_bytes {
        return Err(LlamaError::format(format!(
            "computed tensor size {} does not match gguf size {}",
            nbytes, size_bytes
        )));
    }
    Ok(id)
}

fn allocate_tensor_ids(
    ctx: &mut Context,
    tensors: &[GgufTensorInfo],
) -> Result<BTreeMap<String, TensorId>> {
    let mut tensor_ids = BTreeMap::new();
    for tensor in tensors {
        let dims = tensor_extents_i64(tensor)?;
        let id = ctx
            .new_named_tensor(
                tensor.name.clone(),
                tensor.tensor_type,
                dims.len(),
                &dims,
                BufferUsage::Weights,
            )
            .map_err(LlamaError::format)?;
        tensor_ids.insert(tensor.name.clone(), id);
    }
    Ok(tensor_ids)
}

fn padded_total_bytes(tensors: &[GgufTensorInfo]) -> Result<usize> {
    let mut total = 0usize;
    for tensor in tensors {
        total = ggml_pad(total, GGML_MEM_ALIGN);
        let size_bytes = usize::try_from(tensor.size_bytes).map_err(|_| {
            LlamaError::format(format!(
                "tensor '{}' size {} does not fit in usize",
                tensor.name, tensor.size_bytes
            ))
        })?;
        total = total.checked_add(size_bytes).ok_or_else(|| {
            LlamaError::format(format!(
                "overflow computing total bytes for tensor '{}'",
                tensor.name
            ))
        })?;
    }
    Ok(ggml_pad(total, GGML_MEM_ALIGN))
}

fn tensor_extents_i64(tensor: &GgufTensorInfo) -> Result<Vec<i64>> {
    tensor
        .dimensions
        .iter()
        .map(|&dim| {
            i64::try_from(dim).map_err(|_| {
                LlamaError::format(format!(
                    "tensor '{}' dimension {} does not fit in i64",
                    tensor.name, dim
                ))
            })
        })
        .collect()
}
