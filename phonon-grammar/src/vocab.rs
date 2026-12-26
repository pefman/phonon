//! Vocabulary byte index, compressed radix trie, and fast token bitmask computation.

use std::collections::HashMap;
use std::path::Path;

use crate::grammar::{ByteSet, Grammar};
use crate::parser::ParserState;

/// Compact bitset over vocabulary token IDs `0..vocab_size`.
#[derive(Debug, Clone)]
pub struct TokenBitMask {
    pub words: Vec<u64>,
    pub vocab_size: usize,
}

impl TokenBitMask {
    pub fn empty(vocab_size: usize) -> Self {
        Self {
            words: vec![0u64; vocab_size.div_ceil(64)],
            vocab_size,
        }
    }

    #[inline]
    pub fn set(&mut self, token_id: u32) {
        let idx = token_id as usize;
        if idx < self.vocab_size {
            self.words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    pub fn contains(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        idx < self.vocab_size && ((self.words[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Apply this mask to a logits slice: set every disallowed token to `f32::NEG_INFINITY`.
    /// Any logits indices beyond `self.vocab_size` (padding slots) are also masked to `-inf`.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        let n_words = self.words.len();
        let full_words = (logits.len() / 64).min(n_words);
        for w_idx in 0..full_words {
            let word = self.words[w_idx];
            if word == u64::MAX {
                continue;
            }
            let base = w_idx * 64;
            if word == 0 {
                logits[base..base + 64].fill(f32::NEG_INFINITY);
                continue;
            }
            let mut inv = !word;
            while inv != 0 {
                let bit = inv.trailing_zeros() as usize;
                logits[base + bit] = f32::NEG_INFINITY;
                inv &= inv - 1;
            }
        }
        let tail_start = full_words * 64;
        for (i, slot) in logits[tail_start..].iter_mut().enumerate() {
            let tid = tail_start + i;
            if tid >= self.vocab_size || ((self.words[tid >> 6] >> (tid & 63)) & 1) == 0 {
                *slot = f32::NEG_INFINITY;
            }
        }
    }
}

/// Compressed radix trie over byte sequences -> token IDs.
#[derive(Debug, Clone)]
struct RadixNode {
    /// Edge bytes leading into this node from its parent (empty for root).
    edge: Vec<u8>,
    /// Token IDs that end at this node.
    tokens: Vec<u32>,
    /// Bitset of first bytes of all children (for O(1) intersection with grammar allowed_bytes).
    child_first_bytes: ByteSet,
    /// Children sorted by `edge[0]`.
    children: Vec<(u8, u32)>,
}

impl RadixNode {
    fn new(edge: Vec<u8>) -> Self {
        Self {
            edge,
            tokens: Vec::new(),
            child_first_bytes: ByteSet::EMPTY,
            children: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
struct RadixTrie {
    nodes: Vec<RadixNode>,
}

impl RadixTrie {
    fn build(entries: &[(u32, &[u8])]) -> Self {
        let mut trie = Self {
            nodes: vec![RadixNode::new(Vec::new())],
        };
        for &(tid, bytes) in entries {
            if !bytes.is_empty() {
                trie.insert(tid, bytes);
            }
        }
        trie
    }

    fn insert(&mut self, token_id: u32, mut bytes: &[u8]) {
        let mut cur: usize = 0;
        while !bytes.is_empty() {
            let first = bytes[0];
            let pos = self.nodes[cur]
                .children
                .binary_search_by_key(&first, |&(b, _)| b);
            match pos {
                Err(ins_idx) => {
                    let new_id = self.nodes.len() as u32;
                    let mut node = RadixNode::new(bytes.to_vec());
                    node.tokens.push(token_id);
                    self.nodes.push(node);
                    self.nodes[cur].children.insert(ins_idx, (first, new_id));
                    self.nodes[cur].child_first_bytes.insert(first);
                    return;
                }
                Ok(child_pos) => {
                    let child_id = self.nodes[cur].children[child_pos].1 as usize;
                    let common = common_prefix_len(&self.nodes[child_id].edge, bytes);
                    let edge_len = self.nodes[child_id].edge.len();
                    if common == edge_len {
                        // Full match of edge; descend.
                        bytes = &bytes[common..];
                        cur = child_id;
                    } else {
                        // Split `child_id` at `common`.
                        let split_prefix = self.nodes[child_id].edge[..common].to_vec();
                        let old_suffix = self.nodes[child_id].edge[common..].to_vec();
                        let old_suffix_first = old_suffix[0];

                        // Move old child's fields into a new node.
                        let moved_id = self.nodes.len() as u32;
                        let mut moved_node = RadixNode::new(old_suffix);
                        std::mem::swap(&mut moved_node.tokens, &mut self.nodes[child_id].tokens);
                        std::mem::swap(
                            &mut moved_node.children,
                            &mut self.nodes[child_id].children,
                        );
                        moved_node.child_first_bytes = self.nodes[child_id].child_first_bytes;
                        self.nodes.push(moved_node);

                        // Reset `child_id` as the split intermediate node.
                        self.nodes[child_id].edge = split_prefix;
                        self.nodes[child_id].children.clear();
                        self.nodes[child_id].child_first_bytes = ByteSet::EMPTY;
                        self.nodes[child_id]
                            .children
                            .push((old_suffix_first, moved_id));
                        self.nodes[child_id]
                            .child_first_bytes
                            .insert(old_suffix_first);

                        let rem = &bytes[common..];
                        if rem.is_empty() {
                            self.nodes[child_id].tokens.push(token_id);
                        } else {
                            let new_id = self.nodes.len() as u32;
                            let new_first = rem[0];
                            let mut new_node = RadixNode::new(rem.to_vec());
                            new_node.tokens.push(token_id);
                            self.nodes.push(new_node);
                            let idx = self.nodes[child_id]
                                .children
                                .binary_search_by_key(&new_first, |&(b, _)| b)
                                .unwrap_err();
                            self.nodes[child_id]
                                .children
                                .insert(idx, (new_first, new_id));
                            self.nodes[child_id].child_first_bytes.insert(new_first);
                        }
                        return;
                    }
                }
            }
        }
        self.nodes[cur].tokens.push(token_id);
    }

    /// DFS the trie from `state`, marking every token ID whose byte sequence keeps the
    /// grammar alive (`!next.is_dead()`).
    fn collect_allowed(
        &self,
        grammar: &Grammar,
        root_state: &ParserState,
        mask: &mut TokenBitMask,
    ) {
        if root_state.stacks.is_empty() {
            return;
        }
        self.dfs(0, grammar, root_state, mask);
    }

    fn dfs(
        &self,
        node_idx: usize,
        grammar: &Grammar,
        state: &ParserState,
        mask: &mut TokenBitMask,
    ) {
        let node = &self.nodes[node_idx];
        if node.children.is_empty() {
            return;
        }
        let allowed = state.allowed_bytes(grammar);
        // Fast check: if intersection of child_first_bytes and allowed is empty, prune!
        let mut any = false;
        for w in 0..4 {
            if (allowed.0[w] & node.child_first_bytes.0[w]) != 0 {
                any = true;
                break;
            }
        }
        if !any {
            return;
        }

        for &(first_b, child_id) in &node.children {
            if !allowed.contains(first_b) {
                continue;
            }
            let child = &self.nodes[child_id as usize];
            let next_state = state.step_bytes(grammar, &child.edge);
            if next_state.is_dead() {
                continue;
            }
            for &tid in &child.tokens {
                mask.set(tid);
            }
            if !next_state.stacks.is_empty() && !child.children.is_empty() {
                self.dfs(child_id as usize, grammar, &next_state, mask);
            }
        }
    }
}

#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Precomputed vocabulary index shared across all requests for a loaded tokenizer.
#[derive(Debug, Clone)]
pub struct VocabIndex {
    vocab_size: usize,
    /// Raw byte sequence for each regular BPE token (`None` for special/unused IDs).
    token_bytes: Vec<Option<Vec<u8>>>,
    /// Full radix trie over all regular BPE tokens.
    full_trie: RadixTrie,
    /// Sub-trie over only the ~1.5% non-plain-JSON-string tokens (tokens containing `"`,
    /// `\\`, control bytes < 0x20, or partial UTF-8).
    non_plain_trie: RadixTrie,
    /// Precomputed bitmask of all valid complete UTF-8 tokens containing no `"`, `\\`,
    /// or byte < 0x20 (98.5% of Qwen4's vocab).
    plain_string_mask: TokenBitMask,
    /// List of (token_id, utf8_char_len) for plain JSON string tokens, used for fast
    /// bounded-length string masking (maxLength).
    plain_string_lens: Vec<(u32, u16)>,
}

impl VocabIndex {
    /// Build a `VocabIndex` from a raw list of `(token_id, bytes)` pairs (useful for tests).
    pub fn from_token_bytes(vocab_size: usize, tokens: Vec<(u32, Vec<u8>)>) -> Self {
        let mut token_bytes: Vec<Option<Vec<u8>>> = vec![None; vocab_size];
        for (tid, bytes) in tokens {
            if (tid as usize) < vocab_size {
                token_bytes[tid as usize] = Some(bytes);
            }
        }
        Self::build_from_table(vocab_size, token_bytes)
    }

    /// Parse a HuggingFace ByteLevel BPE `tokenizer.json` directly into a `VocabIndex`.
    /// Added tokens are treated as special (excluded from regular BPE bytes; stop tokens
    /// are enabled explicitly by the matcher when the grammar reaches an accepting state).
    pub fn from_tokenizer_json(path: &Path) -> Result<Self, String> {
        let data =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&data).map_err(|e| format!("parse {}: {e}", path.display()))?;

        let vocab_obj = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
            .ok_or_else(|| format!("{}: missing model.vocab object", path.display()))?;

        let mut max_id: usize = vocab_obj.len();
        if let Some(added) = root.get("added_tokens").and_then(|a| a.as_array()) {
            for item in added {
                if let Some(id) = item.get("id").and_then(|v| v.as_u64()) {
                    max_id = max_id.max(id as usize + 1);
                }
            }
        }
        for v in vocab_obj.values() {
            if let Some(id) = v.as_u64() {
                max_id = max_id.max(id as usize + 1);
            }
        }

        let u2b = gpt2_unicode_to_byte_map();
        let mut token_bytes: Vec<Option<Vec<u8>>> = vec![None; max_id];

        for (tok_str, id_val) in vocab_obj {
            let Some(id) = id_val.as_u64() else { continue };
            let mut raw = Vec::with_capacity(tok_str.len());
            let mut ok = true;
            for ch in tok_str.chars() {
                if let Some(&b) = u2b.get(&ch) {
                    raw.push(b);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && !raw.is_empty() {
                token_bytes[id as usize] = Some(raw);
            }
        }

        Ok(Self::build_from_table(max_id, token_bytes))
    }

    fn build_from_table(vocab_size: usize, token_bytes: Vec<Option<Vec<u8>>>) -> Self {
        let mut plain_string_mask = TokenBitMask::empty(vocab_size);
        let mut plain_string_lens: Vec<(u32, u16)> = Vec::with_capacity(vocab_size);
        let mut full_entries: Vec<(u32, &[u8])> = Vec::with_capacity(vocab_size);
        let mut non_plain_entries: Vec<(u32, &[u8])> = Vec::with_capacity(vocab_size / 32);

        for (tid, opt) in token_bytes.iter().enumerate() {
            let Some(bytes) = opt.as_deref() else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }
            full_entries.push((tid as u32, bytes));
            if is_plain_json_string_bytes(bytes) {
                plain_string_mask.set(tid as u32);
                let clen = std::str::from_utf8(bytes)
                    .unwrap()
                    .chars()
                    .count()
                    .min(u16::MAX as usize) as u16;
                plain_string_lens.push((tid as u32, clen));
            } else {
                non_plain_entries.push((tid as u32, bytes));
            }
        }

        let full_trie = RadixTrie::build(&full_entries);
        let non_plain_trie = RadixTrie::build(&non_plain_entries);

        Self {
            vocab_size,
            token_bytes,
            full_trie,
            non_plain_trie,
            plain_string_mask,
            plain_string_lens,
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.token_bytes
            .get(token_id as usize)
            .and_then(|o| o.as_deref())
    }

    /// Compute the exact allowed-token bitmask for `state` under `grammar`.
    /// `stop_token_ids` (e.g. EOS / `<|im_end|>`) are allowed iff `state.is_accepting()`.
    pub fn compute_mask(
        &self,
        grammar: &Grammar,
        state: &ParserState,
        stop_token_ids: &[u32],
    ) -> TokenBitMask {
        let mut mask = match state.plain_string_char_budget(grammar) {
            Some(None) => {
                let mut m = self.plain_string_mask.clone();
                self.non_plain_trie.collect_allowed(grammar, state, &mut m);
                m
            }
            Some(Some(rem)) => {
                let mut m = TokenBitMask::empty(self.vocab_size);
                for &(tid, clen) in &self.plain_string_lens {
                    if clen <= rem {
                        m.set(tid);
                    }
                }
                self.non_plain_trie.collect_allowed(grammar, state, &mut m);
                m
            }
            None => {
                let mut m = TokenBitMask::empty(self.vocab_size);
                self.full_trie.collect_allowed(grammar, state, &mut m);
                m
            }
        };

        if state.is_accepting() {
            for &sid in stop_token_ids {
                mask.set(sid);
            }
        }
        mask
    }
}

/// True iff `bytes` is non-empty valid UTF-8 with no `"`, `\\`, or control byte < 0x20.
fn is_plain_json_string_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    if bytes.iter().any(|&b| b < 0x20 || b == b'"' || b == b'\\') {
        return false;
    }
    std::str::from_utf8(bytes).is_ok()
}

/// Inverse of GPT-2's `bytes_to_unicode()` used by ByteLevel BPE tokenizers (including Qwen4).
fn gpt2_unicode_to_byte_map() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n: u32 = 0;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        map.insert(char::from_u32(c).unwrap(), b);
    }
    map
}
