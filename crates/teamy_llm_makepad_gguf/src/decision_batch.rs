//! Prompt microbatches preserve per-request chunks within a bounded resident activation budget.
//! Same resident model/device/cache, text-only scoring, real equal-size chunks;
//! choice counts and prompt lengths need not match. Other work uses its existing path.
use super::*;
use makepad_ai_llm::cuda_exec::MMV_MAX_COLUMNS;
use makepad_ai_llm::slots::{SlotStep, StepPlan};

fn remaining(request: &Request) -> Option<usize> {
    if request.label_ids.is_none()
        || request.image_tokens != 0
        || request.replay_offset < request.replay_until
        || request
            .parts
            .iter()
            .any(|part| !matches!(part, PreparedPart::Tokens(_)))
    {
        return None;
    }
    match request.parts.get(request.part)? {
        PreparedPart::Tokens(tokens) => tokens.len().checked_sub(request.offset).filter(|n| *n > 0),
        PreparedPart::Image { .. } => None,
    }
}
/// Only widths whose solo path uses a dequantized weight slab + cuBLAS
/// can share that slab at unchanged per-request column counts. The
/// vendored cuda_exec::real::gemm_quant disables its J=128 MMQ path
/// for packed lanes, even when each lane is itself a whole tile.
fn can_share_dequantization(width: usize) -> bool {
    const MMQ_TILE_COLUMNS: usize = 128;
    width > MMV_MAX_COLUMNS && !width.is_multiple_of(MMQ_TILE_COLUMNS)
}

fn common_chunks(candidates: &[(u64, usize)], chunk: usize) -> (Vec<u64>, usize) {
    // Preserve the solo request's chunk boundaries. Dividing its chunk by
    // live width changes the Q8_1/BF16 kernel route and therefore its logits.
    if !can_share_dequantization(chunk) {
        return (Vec::new(), 0);
    }
    let ids = candidates
        .iter()
        .filter(|(_, left)| *left >= chunk)
        .map(|(id, _)| *id)
        .collect::<Vec<_>>();
    if ids.len() < 2 {
        (Vec::new(), 0)
    } else {
        (ids, chunk)
    }
}
/// When no full chunks can run together, share the next lane's final
/// weight dequantization with peers that have exactly the same width.
/// No padding or splitting: either would change the recurrent scan.
fn matching_tails(candidates: &[(u64, usize)], next: usize, chunk: usize) -> Vec<u64> {
    if next >= chunk || !can_share_dequantization(next) {
        return Vec::new();
    }
    candidates
        .iter()
        .filter(|(_, left)| *left == next)
        .map(|(id, _)| *id)
        .collect()
}
fn idle_capacity(lengths: &[usize], current: usize) -> Option<usize> {
    if lengths.len() < 2 {
        return None;
    }
    let capacity = lengths
        .iter()
        .copied()
        .max()?
        .checked_next_multiple_of(256)?;
    (capacity >= 256 && capacity < current).then_some(capacity)
}
pub(super) fn score_report(
    request: &mut Request,
    logits: &[f32],
    capacity: usize,
) -> Result<GgufScoreReport> {
    let labels = request
        .label_ids
        .as_ref()
        .ok_or_else(|| eyre!("Scoring labels missing"))?;
    let label_logits = labels
        .iter()
        .map(|id| {
            logits
                .get(*id)
                .copied()
                .filter(|logit| logit.is_finite())
                .ok_or_else(|| eyre!("Label token {id} has no finite logit"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(GgufScoreReport {
        label_token_ids: labels.clone(),
        label_logits,
        prompt_token_count: request.prompt_ids.len(),
        prompt_token_ids: std::mem::take(&mut request.prompt_ids),
        image_token_count: request.image_tokens,
        prefill_ms: request.prefill_ms,
        context_capacity_tokens: capacity,
    })
}
impl Worker {
    pub(super) fn compact_idle_decisions(&mut self) -> Result<()> {
        if self.active.iter().any(Option::is_some) || !self.pending_preparation.is_empty() {
            return Ok(());
        }
        let lengths = self
            .waiting
            .iter()
            .map(|id| {
                let request = self.requests.get(id)?;
                remaining(request)?;
                Some(required_positions(request))
            })
            .collect::<Option<Vec<_>>>();
        if let Some(capacity) = lengths
            .as_ref()
            .and_then(|lengths| idle_capacity(lengths, self.session.max_context()))
        {
            // Only empty caches are replaced. Future longer requests use normal
            // lossless capacity admission/replay; weights and configured limits survive.
            if let Err(error) = self.reconfigure(self.session.slot_count(), capacity) {
                tracing::debug!(%error, "Idle cache compaction failed; using normal cache recovery");
            }
        }
        Ok(())
    }
    pub(super) fn prefill_decisions(&mut self, first: u64) -> Result<bool> {
        let Some(next) = remaining(&self.requests[&first]) else {
            return Ok(false);
        };
        let candidates = (0..self.active.len())
            .map(|offset| (self.prefill_cursor + offset) % self.active.len())
            .filter_map(|lane| self.active[lane])
            .filter(|id| self.requests[id].phase == Phase::Prefill)
            .filter_map(|id| remaining(&self.requests[&id]).map(|left| (id, left)))
            .collect::<Vec<_>>();
        let chunk = self.session.config().prefill_batch_size;
        let (mut ids, mut count) = common_chunks(&candidates, chunk);
        if ids.is_empty() {
            ids = matching_tails(&candidates, next, chunk);
            if ids.len() < 2 {
                return Ok(false);
            }
            count = next;
        }
        for &id in &ids {
            match self.ensure_room(id, required_positions(&self.requests[&id])) {
                Ok(false) => {}
                Ok(true) => return Ok(true),
                Err(error) => {
                    self.finish(id, Some(error), "batch-request-capacity-error");
                    return Ok(true);
                }
            }
        }
        // Stable packed lane order keeps captured attention windows reusable.
        ids.sort_by_key(|id| self.requests[id].lane);
        let mut tokens = Vec::with_capacity(ids.len() * count);
        let mut steps = Vec::with_capacity(ids.len());
        for &id in &ids {
            let request = &self.requests[&id];
            if let Err(error) = check(&request.job.options, &request.job.stop, request.started) {
                self.finish(id, Some(error), "cancelled-before-batch");
                return Ok(true);
            }
            let lane = request.lane.expect("prefill lane");
            let slot = self.table.slot(lane).expect("live slot");
            let PreparedPart::Tokens(part) = &request.parts[request.part] else {
                unreachable!("eligible text")
            };
            tokens.extend_from_slice(&part[request.offset..request.offset + count]);
            steps.push(SlotStep {
                slot: lane,
                write_row: slot.kv_base() + slot.fill(),
                key_lower_bound: slot.kv_base(),
                position: slot.fill(),
                rope_pos: slot.rope_pos_next(),
                state_row: slot.live_state_row(),
            });
        }
        let key_count = steps
            .iter()
            .map(|step| step.write_row + count)
            .max()
            .unwrap_or(0);
        let plan = StepPlan {
            width: steps.len(),
            slots: steps,
            draft_depth: 0,
            attention_key_count: key_count,
        };
        // A mixed final/intermediate batch keeps outputs for every lane.
        let output_logits = ids
            .iter()
            .any(|id| remaining(&self.requests[id]) == Some(count));
        let dispatch = self.requests[&ids[0]].job.dispatch.clone();
        let started = Instant::now();
        let result = tracing::dispatcher::with_default(&dispatch, || {
            let span = tracing::debug_span!(
                "gguf_batched_prefill",
                batch_width = ids.len(),
                tokens_per_request = count
            );
            for id in &ids {
                span.follows_from(self.requests[id].job.span.id());
            }
            span.in_scope(|| {
                self.session
                    .prefill_slots_with_outputs(&plan, &tokens, count, output_logits)
                    .map_err(makepad_error)
            })
        });
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        match result {
            Ok(rows) => {
                ensure!(
                    rows.len() == ids.len(),
                    "Batch must return one logit row per request"
                );
                self.batched_prefill_steps += 1;
                self.last_prefill_width = ids.len();
                self.max_prefill_width = self.max_prefill_width.max(ids.len());
                for (id, logits) in ids.into_iter().zip(rows) {
                    let request = self.requests.get_mut(&id).expect("batch request");
                    let lane = request.lane.expect("batch lane");
                    self.table.advance(lane, count).map_err(makepad_error)?;
                    request.offset += count;
                    request.prefill_ms += elapsed;
                    if let Err(error) = self.complete_prefill(id, logits) {
                        self.finish(id, Some(error), "batch-request-error");
                    }
                }
            }
            Err(error) => {
                for id in ids {
                    self.finish(
                        id,
                        Some(eyre!("Prompt batch failed: {error}")),
                        "batch-error",
                    );
                }
            }
        }
        Ok(true)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn variable_lengths_preserve_solo_chunks_and_retire_partial_tails() {
        assert_eq!(
            common_chunks(&[(3, 68), (4, 9), (5, 100)], 32),
            (vec![3, 5], 32)
        );
        assert_eq!(common_chunks(&[(3, 68), (4, 100)], 32), (vec![3, 4], 32));
        assert_eq!(common_chunks(&[(3, 1), (4, 100)], 32), (vec![], 0));
        assert_eq!(common_chunks(&[(3, 100)], 32), (vec![], 0));
        assert_eq!(common_chunks(&[(3, 100), (4, 100)], 1), (vec![], 0));
        assert_eq!(common_chunks(&[(3, 100), (4, 100)], 0), (vec![], 0));
    }
    #[test]
    fn full_mmq_tiles_stay_on_the_solo_path_even_with_longer_peers() {
        for width in [128, 256] {
            let lanes = [(4, width), (5, width + 1), (6, 2 * width)];
            assert_eq!(common_chunks(&lanes, width), (vec![], 0));
            assert_eq!(common_chunks(&lanes, width - 1), (vec![4, 5, 6], width - 1));
        }
    }
    #[test]
    fn only_equal_gemm_tails_share_a_pass_without_any_padding() {
        let candidates = [(4, 12), (2, 11), (7, 64), (5, 12)];
        assert_eq!(matching_tails(&candidates, 12, 64), [4, 5]);
        assert_eq!(matching_tails(&candidates, 11, 64), [2]); // no peer
        assert!(matching_tails(&candidates, 64, 64).is_empty());
        assert!(matching_tails(&candidates, 12, 9).is_empty());
        for width in [0, 1, 8, 128] {
            assert!(matching_tails(&[(1, width), (2, width)], width, 256).is_empty());
        }
        for width in [9, 12, 63] {
            assert_eq!(matching_tails(&[(1, width), (2, width)], width, 64), [1, 2]);
        }
    }
    #[test]
    fn idle_geometry_never_resizes_live_state_and_can_handle_future_growth() {
        assert_eq!(idle_capacity(&[68, 69], 8192), Some(256));
        assert_eq!(idle_capacity(&[68, 600], 8192), Some(768));
        assert_eq!(idle_capacity(&[68], 8192), None);
        assert_eq!(idle_capacity(&[1000, 68], 512), None);
        assert_eq!(idle_capacity(&[usize::MAX, 68], 8192), None);
    }
    #[test]
    fn selection_preserves_rotated_fair_order_and_accepts_late_arrivals() {
        assert_eq!(common_chunks(&[(7, 20), (3, 9), (4, 80)], 4), (vec![], 0));
        assert_eq!(common_chunks(&[(4, 80), (8, 20)], 32), (vec![], 0));
    }
    #[test]
    fn score_rows_keep_distinct_labels_and_fail_only_the_malformed_request() {
        let mut a = super::super::tests::replay_fixture(1);
        let mut b = super::super::tests::replay_fixture(2);
        a.label_ids = Some(vec![3, 0]);
        b.label_ids = Some(vec![1, 2, 0]);
        let before = a.prompt_ids.clone();
        assert!(score_report(&mut a, &[0.0, 1.0], 256).is_err());
        assert_eq!(a.prompt_ids, before);
        let report = score_report(&mut b, &[9.0, 7.0, 8.0], 256).unwrap();
        assert_eq!(report.label_token_ids, [1, 2, 0]);
        assert_eq!(report.label_logits, [7.0, 8.0, 9.0]);
        let report = score_report(&mut a, &[1.0, 2.0, 3.0, 4.0], 256).unwrap();
        assert_eq!(report.label_logits, [4.0, 1.0]);
    }
    #[test]
    fn cancellation_of_one_batch_member_does_not_cancel_its_peer() {
        let a = super::super::tests::replay_fixture(1);
        let b = super::super::tests::replay_fixture(2);
        a.job.stop.request_cancel("fixture cancelled");
        assert!(check(&a.job.options, &a.job.stop, a.started).is_err());
        assert!(check(&b.job.options, &b.job.stop, b.started).is_ok());
    }
    #[test]
    fn images_and_replay_keep_the_existing_isolated_path() {
        let mut request = super::super::tests::replay_fixture(1);
        request.label_ids = Some(vec![1, 2]);
        assert_eq!(remaining(&request), None); // image-bearing fixture
        request.parts = vec![PreparedPart::Tokens(vec![1, 2, 3])];
        request.image_tokens = 0;
        request.part = 0;
        request.offset = 0;
        request.replay_until = 0;
        assert_eq!(remaining(&request), Some(3));
        request.offset = 3;
        assert_eq!(remaining(&request), None);
        request.offset = 0;
        request.replay_until = 1;
        assert_eq!(remaining(&request), None);
    }
}
