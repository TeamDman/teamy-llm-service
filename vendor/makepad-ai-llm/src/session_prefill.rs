//! Equal-size real-token chunks across isolated resident slots. No padding is fed to scans.
use super::*;
use crate::slots::StepPlan;

fn prefill_layout(plan: &StepPlan, per_lane: usize) -> Result<HybridDecodeBatchLayout> {
    if per_lane == 0 || plan.width != plan.slots.len() {
        return Err(LlamaError::format("invalid prefill width/chunk size"));
    }
    let mut layout = plan.to_batch_layout()?;
    let n_tokens = per_lane
        .checked_mul(plan.width)
        .ok_or_else(|| LlamaError::format("prefill size overflow"))?;
    layout.positions.clear();
    layout.attention_write_indices.clear();
    layout.attention_key_lower_bounds.clear();
    layout.output_ids.clear();
    let mut rope = Vec::with_capacity(n_tokens);
    for (index, step) in plan.slots.iter().enumerate() {
        if plan.slots[..index].iter().any(|prior| {
            prior.slot == step.slot
                || prior.state_row == step.state_row
                || prior.key_lower_bound == step.key_lower_bound
        }) || step.write_row.checked_sub(step.key_lower_bound) != Some(step.position)
        {
            return Err(LlamaError::format(
                "prefill lanes must own distinct state and consistent KV rows",
            ));
        }
        let cast =
            |value| i32::try_from(value).map_err(|_| LlamaError::format("prefill row overflow"));
        for offset in 0..per_lane {
            let position = step
                .position
                .checked_add(offset)
                .ok_or_else(|| LlamaError::format("prefill position overflow"))?;
            let write = step
                .write_row
                .checked_add(offset)
                .ok_or_else(|| LlamaError::format("prefill write overflow"))?;
            layout.positions.push(cast(position)?);
            layout.attention_write_indices.push(cast(write)?);
            layout
                .attention_key_lower_bounds
                .push(cast(step.key_lower_bound)?);
            rope.push(
                i32::try_from(
                    step.rope_pos
                        .checked_add(offset as i64)
                        .ok_or_else(|| LlamaError::format("prefill rope overflow"))?,
                )
                .map_err(|_| LlamaError::format("prefill rope exceeds i32"))?,
            );
        }
        layout.output_ids.push(cast((index + 1) * per_lane - 1)?);
    }
    layout.attention_key_count = layout
        .attention_write_indices
        .iter()
        .copied()
        .max()
        .and_then(|row| usize::try_from(row).ok())
        .and_then(|row| row.checked_add(1))
        .ok_or_else(|| LlamaError::format("empty/overflowed prefill span"))?;
    layout.rope_positions = layout.rope_positions.map(|_| {
        let mut planes = Vec::with_capacity(n_tokens * MROPE_COMPONENTS);
        for _ in 0..3 {
            planes.extend_from_slice(&rope);
        }
        planes.resize(n_tokens * MROPE_COMPONENTS, 0);
        planes
    });
    if layout
        .attention_key_lower_bounds
        .iter()
        .all(|lower| *lower == 0)
    {
        layout.attention_key_lower_bounds.clear();
    }
    layout.validate()?;
    Ok(layout)
}

impl LlamaSession {
    /// One final logit row per slot, in plan order. Tokens are sequence-major,
    /// with exactly `per_lane` real tokens per slot. Callers split variable lengths
    /// into smaller common chunks; padded tokens would corrupt recurrent state.
    pub fn prefill_slots(
        &mut self,
        plan: &StepPlan,
        tokens: &[i32],
        per_lane: usize,
    ) -> Result<Vec<Vec<f32>>> {
        self.prefill_slots_with_outputs(plan, tokens, per_lane, true)
    }

    /// Skip unused intermediate outputs while retaining each lane's KV and recurrent updates.
    pub fn prefill_slots_with_outputs(
        &mut self,
        plan: &StepPlan,
        tokens: &[i32],
        per_lane: usize,
        output_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let mut layout = prefill_layout(plan, per_lane)?;
        if tokens.len() != plan.width.checked_mul(per_lane).unwrap_or(0)
            || tokens.len()
                > self
                    .config
                    .prefill_batch_size
                    .saturating_mul(self.slot_count())
            || plan.slots.iter().any(|step| {
                step.slot >= self.slot_count()
                    || step.key_lower_bound
                        != step
                            .slot
                            .checked_mul(self.max_context)
                            .unwrap_or(usize::MAX)
                    || step
                        .position
                        .checked_add(per_lane)
                        .is_none_or(|end| end > self.max_context)
            })
            || layout.attention_key_count > self.attention_arena_rows
        {
            return Err(LlamaError::format(
                "prefill batch exceeds tokens, slots or retained context",
            ));
        }
        if plan.width == 1 {
            let step = &plan.slots[0];
            return self
                .prefill_slot_chunk_at_rope_with_outputs(
                    step.slot,
                    step.key_lower_bound,
                    step.state_row,
                    step.position,
                    step.rope_pos,
                    tokens,
                    output_logits,
                )
                .map(|row| vec![row]);
        }
        self.uses_slot_api = true;
        let key_count = layout
            .attention_key_count
            .next_multiple_of(GRAPH_KEY_BUCKET)
            .min(self.attention_arena_rows);
        let params = SessionGraphParams {
            kind: if output_logits {
                SessionGraphKind::Main
            } else {
                SessionGraphKind::MainStateOnly
            },
            n_tokens: tokens.len(),
            n_outputs: plan.width,
            attention_key_base: 0,
            attention_key_count: key_count,
            n_seqs: plan.width,
        };
        self.ensure_compiled_graph(params)?;
        layout.attention_key_count = key_count;
        if let Some(mtp) = self.mtp {
            for step in &plan.slots {
                layout.hidden_write_rows.extend(std::iter::repeat_n(
                    self.carry_dump_row(&mtp, step.slot),
                    per_lane,
                ));
            }
        }
        let compiled = self
            .graphs
            .graph_for_mut(params)
            .ok_or_else(|| LlamaError::format("prefill graph missing"))?;
        if compiled.decode().input_recurrent_state_rows.is_none() {
            layout.recurrent_state_rows.clear();
        }
        if compiled.decode().input_hidden_write_rows.is_none() {
            layout.hidden_write_rows.clear();
        }
        let run = compiled.execute_logits_only_with_layout_options(
            LogitsProbeInput::TokenIds(tokens),
            &layout,
            !output_logits,
        )?;
        if !output_logits {
            return Ok(vec![Vec::new(); plan.width]);
        }
        split_run_logits(run, plan.width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slots::SlotStep;
    fn plan() -> StepPlan {
        StepPlan {
            slots: vec![
                SlotStep {
                    slot: 0,
                    write_row: 7,
                    key_lower_bound: 0,
                    position: 7,
                    rope_pos: 7,
                    state_row: 0,
                },
                SlotStep {
                    slot: 1,
                    write_row: 259,
                    key_lower_bound: 256,
                    position: 3,
                    rope_pos: 2,
                    state_row: 1,
                },
            ],
            width: 2,
            draft_depth: 0,
            attention_key_count: 260,
        }
    }
    #[test]
    fn packed_chunks_keep_positions_masks_state_and_outputs_separate() {
        let layout = prefill_layout(&plan(), 3).unwrap();
        assert_eq!(layout.positions, [7, 8, 9, 3, 4, 5]);
        assert_eq!(layout.attention_write_indices, [7, 8, 9, 259, 260, 261]);
        assert_eq!(layout.attention_key_lower_bounds, [0, 0, 0, 256, 256, 256]);
        assert_eq!(layout.recurrent_state_rows, [0, 1]);
        assert_eq!(layout.output_ids, [2, 5]);
        assert_eq!(layout.attention_key_count, 262);
        assert_eq!(
            layout.rope_positions.unwrap(),
            [7, 8, 9, 2, 3, 4, 7, 8, 9, 2, 3, 4, 7, 8, 9, 2, 3, 4, 0, 0, 0, 0, 0, 0]
        );
    }
    #[test]
    fn rejects_aliases_empty_chunks_and_overflow_before_execution() {
        assert!(prefill_layout(&plan(), 0).is_err());
        let mut p = plan();
        p.slots[1].state_row = 0;
        assert!(prefill_layout(&p, 3).is_err());
        let mut p = plan();
        p.slots[1].slot = 0;
        assert!(prefill_layout(&p, 3).is_err());
        let mut p = plan();
        p.slots[0].write_row = usize::MAX;
        assert!(prefill_layout(&p, 3).is_err());
        let mut p = plan();
        p.width = 1;
        assert!(prefill_layout(&p, 3).is_err());
    }
}
