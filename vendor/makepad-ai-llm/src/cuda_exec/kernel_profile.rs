//! Opt-in CUDA event spans. Events are allocated before capture and owned by the graph.
use super::*;
unsafe extern "C" {
    fn cudaEventRecordWithFlags(event: CudaEvent, stream: cudaStream_t, flags: u32) -> CudaErr;
}
// Ordinary event records become dependency markers during stream capture.
// External records remain executable event nodes and can be timed after replay.
unsafe fn record_profile_event(event: CudaEvent, stream: cudaStream_t) -> CudaErr {
    if graph_capture_open() {
        unsafe { cudaEventRecordWithFlags(event, stream, 0x01) }
    } else {
        unsafe { cudaEventRecord(event, stream) }
    }
}

struct Timer {
    start: CudaEvent,
    end: CudaEvent,
    started: Cell<bool>,
    finished: Cell<bool>,
    category: &'static str,
    stage: &'static str,
}
impl Timer {
    fn new(category: &'static str, stage: &'static str) -> Result<Self> {
        let mut start = std::ptr::null_mut();
        let mut end = std::ptr::null_mut();
        check(
            unsafe { cudaEventCreate(&mut start) },
            "profile start event",
        )?;
        if let Err(error) = check(unsafe { cudaEventCreate(&mut end) }, "profile end event") {
            unsafe {
                cudaEventDestroy(start);
            }
            return Err(error);
        }
        Ok(Self {
            start,
            end,
            started: Cell::new(false),
            finished: Cell::new(false),
            category,
            stage,
        })
    }
    fn begin(&self, stream: cudaStream_t) -> Result<()> {
        check(
            unsafe { record_profile_event(self.start, stream) },
            "profile start record",
        )?;
        self.started.set(true);
        Ok(())
    }
    fn finish(&self, stream: cudaStream_t) -> Result<()> {
        check(
            unsafe { record_profile_event(self.end, stream) },
            "profile end record",
        )?;
        self.finished.set(true);
        Ok(())
    }
    fn elapsed(&self) -> Result<Option<f64>> {
        if !self.started.get() || !self.finished.get() {
            return Ok(None);
        }
        let mut ms = 0.0;
        check(
            unsafe { cudaEventElapsedTime(&mut ms, self.start, self.end) },
            "profile stage elapsed",
        )?;
        Ok(Some(f64::from(ms)))
    }
}
impl Drop for Timer {
    fn drop(&mut self) {
        unsafe {
            cudaEventDestroy(self.start);
            cudaEventDestroy(self.end);
        }
    }
}

pub(super) struct KernelProfiler {
    nodes: Vec<Option<Timer>>,
    quant: BTreeMap<TensorId, Vec<Timer>>,
}
impl KernelProfiler {
    pub(super) fn new(ctx: &Context, plan: &GraphPlan, head: TensorId) -> Result<Option<Self>> {
        if std::env::var_os("TEAMY_GGUF_KERNEL_PROFILE").is_none() {
            return Ok(None);
        }
        let mut nodes = Vec::with_capacity(plan.nodes.len());
        let mut quant = BTreeMap::new();
        for node in &plan.nodes {
            if matches!(node.kernel, KernelSel::Skip) {
                nodes.push(None);
                continue;
            }
            let category = if node.node_id == head {
                "output_head"
            } else {
                match node.kernel {
                    KernelSel::GemmQuant(_) => "quant_matrix",
                    KernelSel::GemmF32
                    | KernelSel::GemmF16
                    | KernelSel::MmvF32
                    | KernelSel::MmvQuant(_)
                    | KernelSel::MmvqFusedSwiglu { .. }
                    | KernelSel::MulMatBatched { .. } => "other_matrix",
                    KernelSel::FlashMma | KernelSel::FlashVec | KernelSel::RoformerAttn => {
                        "attention"
                    }
                    KernelSel::GatedDeltaNet | KernelSel::SsmConv | KernelSel::SsmConvSilu => {
                        "recurrent"
                    }
                    _ => "other",
                }
            };
            nodes.push(Some(Timer::new(category, "node")?));
            if matches!(node.kernel, KernelSel::GemmQuant(_)) {
                let t = ctx
                    .tensor(node.node_id)
                    .ok_or_else(|| LlamaError::format("profile tensor missing"))?;
                let a = ctx
                    .tensor(t.src[0].ok_or_else(|| LlamaError::format("profile weight missing"))?)
                    .ok_or_else(|| LlamaError::format("profile weight tensor missing"))?;
                let k = a.ne[0] as usize;
                let n = a.ne[1] as usize;
                let slab_rows = (GEMM_SLAB_BYTES / (k * 2)).clamp(1, n);
                let mut stages = vec![Timer::new("activation_cast", "substep")?];
                for _ in 0..n.div_ceil(slab_rows) {
                    stages.push(Timer::new("dequant", "substep")?);
                    stages.push(Timer::new("quant_gemm", "substep")?);
                }
                quant.insert(node.node_id, stages);
            }
        }
        Ok(Some(Self { nodes, quant }))
    }
    pub(super) fn begin_node(&self, index: usize, stream: cudaStream_t) -> Result<()> {
        if let Some(timer) = &self.nodes[index] {
            timer.begin(stream)?;
        }
        Ok(())
    }
    pub(super) fn end_node(&self, index: usize, stream: cudaStream_t) -> Result<()> {
        if let Some(timer) = &self.nodes[index] {
            timer.finish(stream)?;
        }
        Ok(())
    }
    pub(super) fn begin_quant(
        &self,
        id: TensorId,
        index: usize,
        stream: cudaStream_t,
    ) -> Result<()> {
        if let Some(timer) = self.quant.get(&id).and_then(|timers| timers.get(index)) {
            timer.begin(stream)?;
        }
        Ok(())
    }
    pub(super) fn end_quant(&self, id: TensorId, index: usize, stream: cudaStream_t) -> Result<()> {
        if let Some(timer) = self.quant.get(&id).and_then(|timers| timers.get(index)) {
            timer.finish(stream)?;
        }
        Ok(())
    }
    pub(super) fn report(
        &self,
        ctx: &Context,
        plan: &GraphPlan,
        tokens: usize,
        sequences: usize,
        state_only: bool,
    ) -> Result<()> {
        let mut buckets: BTreeMap<(&str, &str), (f64, usize)> = BTreeMap::new();
        let mut top = Vec::new();
        for (node, timer) in plan.nodes.iter().zip(&self.nodes) {
            if let Some(timer) = timer {
                if let Some(ms) = timer.elapsed()? {
                    let entry = buckets.entry((timer.category, timer.stage)).or_default();
                    entry.0 += ms;
                    entry.1 += 1;
                    top.push((ms, node.node_id, &node.kernel));
                }
            }
        }
        for timers in self.quant.values() {
            for timer in timers {
                if let Some(ms) = timer.elapsed()? {
                    let entry = buckets.entry((timer.category, timer.stage)).or_default();
                    entry.0 += ms;
                    entry.1 += 1;
                }
            }
        }
        for ((category, stage), (ms, calls)) in buckets {
            eprintln!("GGUF_STAGE tokens={tokens} sequences={sequences} state_only={state_only} category={category} stage={stage} calls={calls} ms={ms:.6}");
        }
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (ms, id, kernel) in top.into_iter().take(8) {
            let name = ctx.tensor(id).and_then(|t| t.name()).unwrap_or("unnamed");
            eprintln!("GGUF_TOP tokens={tokens} sequences={sequences} state_only={state_only} name={name:?} kernel={kernel:?} ms={ms:.6}");
        }
        Ok(())
    }
}
