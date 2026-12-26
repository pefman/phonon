//! Byte-level context-free grammar (CFG) representation for structured output.

use std::fmt;

/// Index of a nonterminal rule in a `Grammar`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RuleId(pub u32);

/// 256-bit set of allowed byte values `0..=255`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ByteSet(pub [u64; 4]);

impl ByteSet {
    pub const EMPTY: Self = Self([0; 4]);
    pub const ALL: Self = Self([u64::MAX; 4]);

    #[inline]
    pub const fn empty() -> Self {
        Self([0; 4])
    }

    #[inline]
    pub fn from_byte(b: u8) -> Self {
        let mut s = Self::EMPTY;
        s.insert(b);
        s
    }

    #[inline]
    pub fn from_range(lo: u8, hi: u8) -> Self {
        let mut s = Self::EMPTY;
        if lo <= hi {
            for b in lo..=hi {
                s.insert(b);
            }
        }
        s
    }

    #[inline]
    pub fn insert(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    #[inline]
    pub fn remove(&mut self, b: u8) {
        self.0[(b >> 6) as usize] &= !(1u64 << (b & 63));
    }

    #[inline]
    pub fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] >> (b & 63)) & 1 != 0
    }

    #[inline]
    pub fn union_with(&mut self, other: &Self) {
        for i in 0..4 {
            self.0[i] |= other.0[i];
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }

    #[inline]
    pub fn invert(&self) -> Self {
        Self([!self.0[0], !self.0[1], !self.0[2], !self.0[3]])
    }
}

impl fmt::Debug for ByteSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ByteSet({:016x}_{:016x}_{:016x}_{:016x})",
            self.0[3], self.0[2], self.0[1], self.0[0]
        )
    }
}

/// Atomic element inside a CFG production alternative.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Atom {
    /// Match one exact byte.
    Byte(u8),
    /// Match any byte in the 256-bit set.
    ByteClass(ByteSet),
    /// Match a non-empty fixed byte sequence.
    Literal(Vec<u8>),
    /// Invoke another nonterminal rule.
    Rule(RuleId),
    /// Fast-path unbounded JSON string body (RFC 8259): zero or more valid UTF-8
    /// unescaped characters (excluding `"`, `\\`, and 0x00..=0x1F) or JSON escape
    /// sequences (`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, `\uXXXX`).
    /// Does NOT consume the closing quote `"`.
    /// Fast-path JSON string body (RFC 8259) with optional character count bounds.
    /// Does NOT consume the opening or closing quote \`"\`.
    JsonString { min_len: u16, max_len: Option<u16> },
}

/// One alternative (sequence of atoms) of a CFG rule. An empty vec is epsilon.
pub type Alternative = Vec<Atom>;

/// A CFG nonterminal rule with one or more alternatives.
#[derive(Debug, Clone)]
pub struct Rule {
    pub name: String,
    pub alts: Vec<Alternative>,
}

/// Compiled byte-level context-free grammar with a designated root rule.
#[derive(Debug, Clone)]
pub struct Grammar {
    pub rules: Vec<Rule>,
    pub root: RuleId,
}

impl Grammar {
    pub fn new() -> Self {
        Self {
            rules: Vec::new(),
            root: RuleId(0),
        }
    }

    pub fn add_rule(&mut self, name: impl Into<String>, alts: Vec<Alternative>) -> RuleId {
        let id = RuleId(self.rules.len() as u32);
        self.rules.push(Rule {
            name: name.into(),
            alts,
        });
        id
    }

    pub fn reserve_rule(&mut self, name: impl Into<String>) -> RuleId {
        self.add_rule(name, Vec::new())
    }

    pub fn set_alts(&mut self, id: RuleId, alts: Vec<Alternative>) {
        self.rules[id.0 as usize].alts = alts;
    }

    #[inline]
    pub fn rule(&self, id: RuleId) -> &Rule {
        &self.rules[id.0 as usize]
    }
}

impl Default for Grammar {
    fn default() -> Self {
        Self::new()
    }
}
