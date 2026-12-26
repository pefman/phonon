//! Pushdown byte-level recognizer for `Grammar`.
//!
//! Tracks a deduplicated set of active parse stacks (threads) so deterministic
//! JSON schemas stay O(1) per byte while `anyOf`/`oneOf` and `$ref` recursion
//! are handled seamlessly.

use crate::grammar::{Atom, ByteSet, Grammar, RuleId};

/// Maximum concurrent active parse stacks (guards against pathological ambiguity).
const MAX_STACKS: usize = 64;
/// Maximum stack nesting depth (guards against unbounded recursion).
const MAX_DEPTH: usize = 128;

/// Sub-state when a frame is positioned on `Atom::JsonStringBody`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StrSub {
    /// Ready for the next JSON string character (or closing `"`).
    Normal,
    /// Just consumed `\\`, expecting escape specifier.
    Escape,
    /// Inside `\uXXXX`, expecting `rem` (1..=4) more hex digits.
    UnicodeHex(u8),
    /// Inside a multi-byte UTF-8 sequence: `rem` (1..=3) continuation bytes left;
    /// the next byte must be in `[first_lo, first_hi]`, and any subsequent bytes in `0x80..=0xBF`.
    Utf8Cont { rem: u8, first_lo: u8, first_hi: u8 },
}

/// One call frame on a parse stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Frame {
    pub rule: RuleId,
    pub alt: u16,
    pub atom: u16,
    /// Byte offset inside `Atom::Literal`.
    pub lit_pos: u16,
    /// Sub-state inside `Atom::JsonStringBody`.
    pub str_sub: StrSub,
}

/// A single parse thread (call stack, top frame is `frames.last()`).
pub type Stack = Vec<Frame>;

/// Snapshot of all active parse threads at the current byte position.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ParserState {
    /// Sorted, deduplicated list of ready stacks (each top frame is positioned on a
    /// byte-consuming atom: `Byte`, `ByteClass`, `Literal`, or `JsonStringBody`).
    pub stacks: Vec<Stack>,
    /// True if the empty stack is reachable from the current position (input so far
    /// is a complete valid sentence of the grammar).
    pub accepting: bool,
}

impl ParserState {
    /// Initial parser state at the start of `grammar.root`.
    pub fn start(grammar: &Grammar) -> Self {
        let mut out = Self {
            stacks: Vec::new(),
            accepting: false,
        };
        let root_rule = grammar.rule(grammar.root);
        for alt_idx in 0..root_rule.alts.len() {
            let stack = vec![Frame {
                rule: grammar.root,
                alt: alt_idx as u16,
                atom: 0,
                lit_pos: 0,
                str_sub: StrSub::Normal,
            }];
            expand_stack(grammar, stack, &mut out);
        }
        out.normalize();
        out
    }

    #[inline]
    pub fn is_dead(&self) -> bool {
        self.stacks.is_empty() && !self.accepting
    }

    #[inline]
    pub fn is_accepting(&self) -> bool {
        self.accepting
    }

    /// True if at least one active stack is at `Atom::JsonStringBody` in `StrSub::Normal`.
    /// When true, every valid UTF-8 token with no `"`, `\\`, or control byte < 0x20
    /// is guaranteed to keep the parser alive.
    /// If at least one active stack is in \`Atom::JsonString\` at \`StrSub::Normal\`,
    /// returns \`Some(max_chars_allowed)\` where \`None\` means unbounded and \`Some(k)\`
    /// means at least one stack can accept any plain JSON string token of up to \`k\` UTF-8 chars.
    #[inline]
    pub fn plain_string_char_budget(&self, grammar: &Grammar) -> Option<Option<u16>> {
        let mut best: Option<Option<u16>> = None;
        for s in &self.stacks {
            if let Some(f) = s.last() {
                if f.str_sub == StrSub::Normal {
                    let alt = &grammar.rule(f.rule).alts[f.alt as usize];
                    if let Some(Atom::JsonString { max_len, .. }) = alt.get(f.atom as usize) {
                        match max_len {
                            None => return Some(None),
                            Some(mx) => {
                                let rem = mx.saturating_sub(f.lit_pos);
                                if rem > 0 {
                                    best = Some(match best {
                                        Some(Some(cur)) => Some(cur.max(rem)),
                                        _ => Some(rem),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        best
    }

    /// Union of all bytes that at least one active stack can consume next.
    pub fn allowed_bytes(&self, grammar: &Grammar) -> ByteSet {
        let mut set = ByteSet::EMPTY;
        for s in &self.stacks {
            let Some(f) = s.last() else { continue };
            let alt = &grammar.rule(f.rule).alts[f.alt as usize];
            let Some(atom) = alt.get(f.atom as usize) else {
                continue;
            };
            match atom {
                Atom::Byte(b) => set.insert(*b),
                Atom::ByteClass(bs) => set.union_with(bs),
                Atom::Literal(lit) => {
                    if let Some(&b) = lit.get(f.lit_pos as usize) {
                        set.insert(b);
                    }
                }
                Atom::JsonString { max_len, .. } => {
                    let at_max = max_len.is_some_and(|mx| f.lit_pos >= mx);
                    if !at_max || f.str_sub != StrSub::Normal {
                        set.union_with(&str_sub_allowed_bytes(f.str_sub));
                    }
                }
                Atom::Rule(_) => {}
            }
        }
        set
    }

    /// Advance the parser state by one byte.
    pub fn step_byte(&self, grammar: &Grammar, b: u8) -> Self {
        let mut out = Self {
            stacks: Vec::with_capacity(self.stacks.len()),
            accepting: false,
        };
        for s in &self.stacks {
            let Some(&f) = s.last() else { continue };
            let alt = &grammar.rule(f.rule).alts[f.alt as usize];
            let Some(atom) = alt.get(f.atom as usize) else {
                continue;
            };
            match atom {
                Atom::Byte(expected) => {
                    if *expected == b {
                        let mut next = s.clone();
                        let top = next.last_mut().unwrap();
                        top.atom += 1;
                        top.lit_pos = 0;
                        top.str_sub = StrSub::Normal;
                        expand_stack(grammar, next, &mut out);
                    }
                }
                Atom::ByteClass(bs) => {
                    if bs.contains(b) {
                        let mut next = s.clone();
                        let top = next.last_mut().unwrap();
                        top.atom += 1;
                        top.lit_pos = 0;
                        top.str_sub = StrSub::Normal;
                        expand_stack(grammar, next, &mut out);
                    }
                }
                Atom::Literal(lit) => {
                    if lit.get(f.lit_pos as usize) == Some(&b) {
                        let mut next = s.clone();
                        let top = next.last_mut().unwrap();
                        if (top.lit_pos as usize) + 1 >= lit.len() {
                            top.atom += 1;
                            top.lit_pos = 0;
                            top.str_sub = StrSub::Normal;
                            expand_stack(grammar, next, &mut out);
                        } else {
                            top.lit_pos += 1;
                            out.push_ready(next);
                        }
                    }
                }
                Atom::JsonString { min_len, max_len } => {
                    let at_max = max_len.is_some_and(|mx| f.lit_pos >= mx);
                    if at_max && f.str_sub == StrSub::Normal {
                        continue;
                    }
                    if let Some(next_sub) = step_str_sub(f.str_sub, b) {
                        let mut next = s.clone();
                        let top = next.last_mut().unwrap();
                        top.str_sub = next_sub;
                        if next_sub == StrSub::Normal {
                            // Completed one JSON character!
                            if *min_len > 0 || max_len.is_some() {
                                top.lit_pos = top.lit_pos.saturating_add(1);
                            }
                            let count = top.lit_pos;
                            let can_exit = count >= *min_len;
                            let can_stay = max_len.is_none_or(|mx| count < mx);
                            if can_stay {
                                out.push_ready(next.clone());
                            }
                            if can_exit {
                                let mut exit_stack = next;
                                let etop = exit_stack.last_mut().unwrap();
                                etop.atom += 1;
                                etop.lit_pos = 0;
                                expand_stack(grammar, exit_stack, &mut out);
                            }
                        } else {
                            out.push_ready(next);
                        }
                    }
                }
                Atom::Rule(_) => {}
            }
        }
        out.normalize();
        out
    }

    /// Advance the parser state by a slice of bytes. Stops early if dead.
    pub fn step_bytes(&self, grammar: &Grammar, bytes: &[u8]) -> Self {
        let mut cur = self.clone();
        for &b in bytes {
            if cur.stacks.is_empty() {
                cur.accepting = false;
                return cur;
            }
            cur = cur.step_byte(grammar, b);
            if cur.is_dead() {
                return cur;
            }
        }
        cur
    }

    /// Convenience: check if an entire byte slice is accepted by `grammar`.
    pub fn matches_full(grammar: &Grammar, input: &[u8]) -> bool {
        let st = Self::start(grammar).step_bytes(grammar, input);
        st.is_accepting()
    }

    #[inline]
    fn push_ready(&mut self, stack: Stack) {
        if self.stacks.len() < MAX_STACKS {
            self.stacks.push(stack);
        }
    }

    fn normalize(&mut self) {
        if self.stacks.len() > 1 {
            self.stacks.sort_unstable();
            self.stacks.dedup();
            if self.stacks.len() > MAX_STACKS {
                self.stacks.truncate(MAX_STACKS);
            }
        }
    }
}

/// Epsilon-closure of a single stack into ready stacks (and `accepting`).
fn expand_stack(grammar: &Grammar, start: Stack, out: &mut ParserState) {
    let orig_len = start.len();
    let mut work: Vec<(Stack, usize)> = vec![(start, orig_len)];
    let mut expanded_steps = 0usize;

    while let Some((mut stack, eps_base)) = work.pop() {
        expanded_steps += 1;
        if expanded_steps > 2048 || out.stacks.len() >= MAX_STACKS {
            break;
        }

        // Pop completed frames.
        loop {
            let Some(&top) = stack.last() else {
                out.accepting = true;
                break;
            };
            let alt = &grammar.rule(top.rule).alts[top.alt as usize];
            if (top.atom as usize) >= alt.len() {
                stack.pop();
                if let Some(parent) = stack.last_mut() {
                    parent.atom += 1;
                    parent.lit_pos = 0;
                    parent.str_sub = StrSub::Normal;
                }
                continue;
            }
            match &alt[top.atom as usize] {
                Atom::Rule(callee) => {
                    // Guard against left-recursion or excessive depth.
                    if stack.len() >= MAX_DEPTH {
                        break;
                    }
                    let base = eps_base.min(stack.len());
                    let is_left_rec = stack[base..].iter().any(|f| f.rule == *callee);
                    if is_left_rec {
                        break;
                    }
                    let callee_rule = grammar.rule(*callee);
                    for alt_idx in (0..callee_rule.alts.len()).rev() {
                        let mut next = stack.clone();
                        next.push(Frame {
                            rule: *callee,
                            alt: alt_idx as u16,
                            atom: 0,
                            lit_pos: 0,
                            str_sub: StrSub::Normal,
                        });
                        work.push((next, base));
                    }
                    break;
                }
                Atom::Literal(lit) if lit.is_empty() => {
                    stack.last_mut().unwrap().atom += 1;
                    continue;
                }
                Atom::JsonString { min_len, max_len } => {
                    let count = top.lit_pos;
                    if top.str_sub == StrSub::Normal && count >= *min_len {
                        let mut exit_stack = stack.clone();
                        let etop = exit_stack.last_mut().unwrap();
                        etop.atom += 1;
                        etop.lit_pos = 0;
                        let base = eps_base.min(exit_stack.len());
                        work.push((exit_stack, base));
                    }
                    let can_stay =
                        top.str_sub != StrSub::Normal || max_len.is_none_or(|mx| count < mx);
                    if can_stay {
                        out.push_ready(stack);
                    }
                    break;
                }
                Atom::Byte(_) | Atom::ByteClass(_) | Atom::Literal(_) => {
                    out.push_ready(stack);
                    break;
                }
            }
        }
    }
}

/// Allowed bytes for a `StrSub` state inside `Atom::JsonStringBody`.
fn str_sub_allowed_bytes(sub: StrSub) -> ByteSet {
    match sub {
        StrSub::Normal => {
            // Valid unescaped ASCII 0x20..=0x7F excluding '"' (0x22), plus '\' (0x5C),
            // plus valid UTF-8 leading bytes 0xC2..=0xF4.
            let mut s = ByteSet::from_range(0x20, 0x7F);
            s.remove(b'"');
            // 0x5C ('\') is allowed (transitions to Escape).
            for b in 0xC2..=0xF4 {
                s.insert(b);
            }
            s
        }
        StrSub::Escape => {
            let mut s = ByteSet::EMPTY;
            for &b in b"\"\\/bfnrtu" {
                s.insert(b);
            }
            s
        }
        StrSub::UnicodeHex(_) => {
            let mut s = ByteSet::from_range(b'0', b'9');
            s.union_with(&ByteSet::from_range(b'a', b'f'));
            s.union_with(&ByteSet::from_range(b'A', b'F'));
            s
        }
        StrSub::Utf8Cont {
            first_lo, first_hi, ..
        } => ByteSet::from_range(first_lo, first_hi),
    }
}

/// Transition `StrSub` on one byte inside `Atom::JsonStringBody`.
#[inline]
fn step_str_sub(sub: StrSub, b: u8) -> Option<StrSub> {
    match sub {
        StrSub::Normal => {
            if b == b'"' || b < 0x20 {
                None
            } else if b == b'\\' {
                Some(StrSub::Escape)
            } else if b < 0x80 {
                Some(StrSub::Normal)
            } else if (0xC2..=0xDF).contains(&b) {
                Some(StrSub::Utf8Cont {
                    rem: 1,
                    first_lo: 0x80,
                    first_hi: 0xBF,
                })
            } else if b == 0xE0 {
                Some(StrSub::Utf8Cont {
                    rem: 2,
                    first_lo: 0xA0,
                    first_hi: 0xBF,
                })
            } else if (0xE1..=0xEC).contains(&b) || (0xEE..=0xEF).contains(&b) {
                Some(StrSub::Utf8Cont {
                    rem: 2,
                    first_lo: 0x80,
                    first_hi: 0xBF,
                })
            } else if b == 0xED {
                // Reject UTF-16 surrogates U+D800..U+DFFF
                Some(StrSub::Utf8Cont {
                    rem: 2,
                    first_lo: 0x80,
                    first_hi: 0x9F,
                })
            } else if b == 0xF0 {
                Some(StrSub::Utf8Cont {
                    rem: 3,
                    first_lo: 0x90,
                    first_hi: 0xBF,
                })
            } else if (0xF1..=0xF3).contains(&b) {
                Some(StrSub::Utf8Cont {
                    rem: 3,
                    first_lo: 0x80,
                    first_hi: 0xBF,
                })
            } else if b == 0xF4 {
                Some(StrSub::Utf8Cont {
                    rem: 3,
                    first_lo: 0x80,
                    first_hi: 0x8F,
                })
            } else {
                None
            }
        }
        StrSub::Escape => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Some(StrSub::Normal),
            b'u' => Some(StrSub::UnicodeHex(4)),
            _ => None,
        },
        StrSub::UnicodeHex(rem) => {
            if b.is_ascii_hexdigit() {
                if rem <= 1 {
                    Some(StrSub::Normal)
                } else {
                    Some(StrSub::UnicodeHex(rem - 1))
                }
            } else {
                None
            }
        }
        StrSub::Utf8Cont {
            rem,
            first_lo,
            first_hi,
        } => {
            if b >= first_lo && b <= first_hi {
                if rem <= 1 {
                    Some(StrSub::Normal)
                } else {
                    Some(StrSub::Utf8Cont {
                        rem: rem - 1,
                        first_lo: 0x80,
                        first_hi: 0xBF,
                    })
                }
            } else {
                None
            }
        }
    }
}
