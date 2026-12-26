//! Per-request token constraint hook (e.g. JSON / JSON Schema structured output).

/// Stateful per-request logit mask and token acceptance hook.
///
/// The engine invokes \`mask_logits\` before sampling or argmax whenever \`is_active()\`
/// is true, and invokes \`accept_token\` for every committed token (including during
/// unconstrained reasoning so the constraint can activate after \`</think>\`).
pub trait TokenConstraint: Send {
    /// Returns true when the constraint is actively masking logits.
    fn is_active(&self) -> bool;

    /// Set logits of disallowed tokens to \`f32::NEG_INFINITY\`.
    fn mask_logits(&mut self, logits: &mut [f32]);

    /// Advance internal state by one committed token ID.
    fn accept_token(&mut self, token_id: u32);
}
