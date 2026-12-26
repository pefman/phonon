//! Exact integer and bounded number range compiler -> CFG rules.

use crate::grammar::{Alternative, Atom, ByteSet, Grammar, RuleId};

/// Compile an exact integer range `[lo, hi]` (inclusive, `lo <= hi`) into a CFG rule.
pub fn compile_int_range(g: &mut Grammar, name: &str, lo: i64, hi: i64) -> RuleId {
    assert!(lo <= hi);
    let mut alts: Vec<Alternative> = Vec::new();

    if lo < 0 && hi >= 0 {
        // Negative part: lo..=-1  (magnitude 1..=-lo)
        let neg_hi = lo.unsigned_abs();
        for pat in unsigned_range_patterns(1, neg_hi) {
            let mut alt = vec![Atom::Byte(b'-')];
            alt.extend(pat);
            alts.push(alt);
        }
        // Non-negative part: 0..=hi
        alts.extend(unsigned_range_patterns(0, hi as u64));
    } else if hi < 0 {
        // Both negative: magnitude hi.unsigned_abs() ..= lo.unsigned_abs()
        let mag_lo = hi.unsigned_abs();
        let mag_hi = lo.unsigned_abs();
        for pat in unsigned_range_patterns(mag_lo, mag_hi) {
            let mut alt = vec![Atom::Byte(b'-')];
            alt.extend(pat);
            alts.push(alt);
        }
    } else {
        alts.extend(unsigned_range_patterns(lo as u64, hi as u64));
    }

    g.add_rule(name, alts)
}

/// Compile a one-sided integer range `>= lo` into a CFG rule.
pub fn compile_int_min(g: &mut Grammar, name: &str, lo: i64) -> RuleId {
    let digits = g.add_rule(
        format!("{name}_digits"),
        vec![
            vec![],
            vec![
                Atom::ByteClass(ByteSet::from_range(b'0', b'9')),
                Atom::Rule(RuleId(0)), // patched below
            ],
        ],
    );
    g.set_alts(
        digits,
        vec![
            vec![],
            vec![
                Atom::ByteClass(ByteSet::from_range(b'0', b'9')),
                Atom::Rule(digits),
            ],
        ],
    );

    let mut alts: Vec<Alternative> = Vec::new();
    if lo < 0 {
        // Negative values lo..=-1
        for pat in unsigned_range_patterns(1, lo.unsigned_abs()) {
            let mut alt = vec![Atom::Byte(b'-')];
            alt.extend(pat);
            alts.push(alt);
        }
        // All non-negative integers: 0 | [1-9][0-9]*
        alts.push(vec![Atom::Byte(b'0')]);
        alts.push(vec![
            Atom::ByteClass(ByteSet::from_range(b'1', b'9')),
            Atom::Rule(digits),
        ]);
    } else {
        // Non-negative >= lo: split into same-length [lo .. 10^d - 1] + any longer [1-9][0-9]{d}[0-9]*
        let lo_u = lo as u64;
        let s = lo_u.to_string();
        let d = s.len();
        let same_len_max = 10u64.saturating_pow(d as u32).saturating_sub(1);
        alts.extend(unsigned_range_patterns(lo_u, same_len_max));

        let mut longer = vec![Atom::ByteClass(ByteSet::from_range(b'1', b'9'))];
        for _ in 0..d {
            longer.push(Atom::ByteClass(ByteSet::from_range(b'0', b'9')));
        }
        longer.push(Atom::Rule(digits));
        alts.push(longer);
    }

    g.add_rule(name, alts)
}

/// Compile a one-sided integer range `<= hi` into a CFG rule.
pub fn compile_int_max(g: &mut Grammar, name: &str, hi: i64) -> RuleId {
    let digits = g.reserve_rule(format!("{name}_digits"));
    g.set_alts(
        digits,
        vec![
            vec![],
            vec![
                Atom::ByteClass(ByteSet::from_range(b'0', b'9')),
                Atom::Rule(digits),
            ],
        ],
    );

    let mut alts: Vec<Alternative> = Vec::new();
    if hi >= 0 {
        // All negative integers: -[1-9][0-9]*
        alts.push(vec![
            Atom::Byte(b'-'),
            Atom::ByteClass(ByteSet::from_range(b'1', b'9')),
            Atom::Rule(digits),
        ]);
        // Non-negative 0..=hi
        alts.extend(unsigned_range_patterns(0, hi as u64));
    } else {
        // Negative <= hi: magnitude >= hi.unsigned_abs()
        let mag_lo = hi.unsigned_abs();
        let s = mag_lo.to_string();
        let d = s.len();
        let same_len_max = 10u64.saturating_pow(d as u32).saturating_sub(1);
        for pat in unsigned_range_patterns(mag_lo, same_len_max) {
            let mut alt = vec![Atom::Byte(b'-')];
            alt.extend(pat);
            alts.push(alt);
        }
        let mut longer = vec![
            Atom::Byte(b'-'),
            Atom::ByteClass(ByteSet::from_range(b'1', b'9')),
        ];
        for _ in 0..d {
            longer.push(Atom::ByteClass(ByteSet::from_range(b'0', b'9')));
        }
        longer.push(Atom::Rule(digits));
        alts.push(longer);
    }

    g.add_rule(name, alts)
}

/// Decompose unsigned integer range `[lo, hi]` into exact decimal digit-class patterns.
fn unsigned_range_patterns(lo: u64, hi: u64) -> Vec<Alternative> {
    let mut intervals: Vec<(u64, u64)> = Vec::new();
    let mut cur = lo;
    while cur <= hi {
        let digits = if cur == 0 { 1 } else { cur.ilog10() + 1 };
        let bucket_max = if digits >= 20 {
            u64::MAX
        } else {
            10u64.pow(digits) - 1
        };
        let end = hi.min(bucket_max);
        split_intervals(cur, end, &mut intervals);
        if end == u64::MAX {
            break;
        }
        cur = end + 1;
    }
    intervals
        .into_iter()
        .map(|(a, b)| interval_to_atoms(a, b))
        .collect()
}

/// Split `[lo, hi]` into aligned decimal prefix intervals where `a` and `b` have the
/// same number of digits and differ only in trailing `0..0` vs `9..9` (plus at most one
/// varying digit position).
fn split_intervals(mut lo: u64, mut hi: u64, out: &mut Vec<(u64, u64)>) {
    let mut right: Vec<(u64, u64)> = Vec::new();
    let mut pow10: u64 = 1;

    while lo <= hi {
        // If lo..hi fit in one single-digit-varying block at scale pow10:
        if lo / (pow10 * 10) == hi / (pow10 * 10)
            && lo.is_multiple_of(pow10)
            && (hi + 1).is_multiple_of(pow10)
        {
            out.push((lo, hi));
            break;
        }
        // Align lo up to a multiple of pow10 * 10.
        if !lo.is_multiple_of(pow10 * 10) {
            let step_end = ((lo / (pow10 * 10)) + 1) * (pow10 * 10) - 1;
            if step_end >= hi {
                // Narrower block: step down by aligning inside this decade.
                out.push((lo, hi));
                break;
            }
            out.push((lo, step_end));
            lo = step_end + 1;
        }
        if lo > hi {
            break;
        }
        // Align hi down so (hi + 1) is a multiple of pow10 * 10.
        if !(hi + 1).is_multiple_of(pow10 * 10) {
            let step_start = (hi / (pow10 * 10)) * (pow10 * 10);
            if step_start <= lo {
                out.push((lo, hi));
                break;
            }
            right.push((step_start, hi));
            hi = step_start - 1;
        }
        if let Some(next_p) = pow10.checked_mul(10) {
            pow10 = next_p;
        } else {
            out.push((lo, hi));
            break;
        }
    }

    right.reverse();
    out.extend(right);
}

fn interval_to_atoms(a: u64, b: u64) -> Alternative {
    let sa = a.to_string();
    let sb = b.to_string();
    debug_assert_eq!(sa.len(), sb.len());
    let mut alt = Vec::with_capacity(sa.len());
    for (ca, cb) in sa.bytes().zip(sb.bytes()) {
        if ca == cb {
            alt.push(Atom::Byte(ca));
        } else {
            alt.push(Atom::ByteClass(ByteSet::from_range(ca, cb)));
        }
    }
    alt
}
