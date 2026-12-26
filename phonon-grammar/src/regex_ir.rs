//! Simple regex-to-CFG compiler for JSON Schema string `pattern`.
//!
//! Compiles standard regular expressions (literals, `.`, `[...]`, `[^...]`,
//! `\d`, `\D`, `\w`, `\W`, `\s`, `\S`, `*`, `+`, `?`, `{m}`, `{m,}`,
//! `{m,n}`, `|`, `(...)`, `(?:...)`, `^`, `$`) into CFG rules over valid
//! unescaped JSON string bytes. Returns a clear error for unsupported features
//! (lookarounds, backreferences, Unicode property escapes).

use crate::grammar::{Alternative, Atom, ByteSet, Grammar, RuleId};

const MAX_REPEAT_UNROLL: usize = 64;

/// Compile a JSON Schema `pattern` regex into a CFG rule matching the *contents*
/// inside JSON string quotes (the caller wraps it in `"` ... `"`).
pub fn compile_json_string_pattern(
    g: &mut Grammar,
    name: &str,
    pattern: &str,
) -> Result<RuleId, String> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut p = RegexParser {
        chars: &chars,
        pos: 0,
    };

    // Strip optional leading `^` and trailing `$` anchors.
    let anchored_start = if p.peek() == Some('^') {
        p.pos += 1;
        true
    } else {
        false
    };

    let ast = p.parse_alternation()?;
    let anchored_end = if p.peek() == Some('$') {
        p.pos += 1;
        true
    } else {
        false
    };
    if p.pos != p.chars.len() {
        return Err(format!(
            "unsupported or unexpected character '{}' at position {} in regex pattern",
            p.chars[p.pos], p.pos
        ));
    }

    let core = compile_ast(g, name, &ast)?;

    // If unanchored, allow any JSON string chars before/after the matched core.
    if anchored_start && anchored_end {
        Ok(core)
    } else {
        let mut seq = Vec::new();
        if !anchored_start {
            seq.push(Atom::JsonString {
                min_len: 0,
                max_len: None,
            });
        }
        seq.push(Atom::Rule(core));
        if !anchored_end {
            seq.push(Atom::JsonString {
                min_len: 0,
                max_len: None,
            });
        }
        Ok(g.add_rule(format!("{name}_unanchored"), vec![seq]))
    }
}

#[derive(Debug)]
enum Ast {
    Empty,
    Byte(u8),
    Class(ByteSet),
    AnyJsonChar,
    Seq(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat {
        inner: Box<Ast>,
        min: usize,
        max: Option<usize>,
    },
}

struct RegexParser<'a> {
    chars: &'a [char],
    pos: usize,
}

impl<'a> RegexParser<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn parse_alternation(&mut self) -> Result<Ast, String> {
        let mut branches = vec![self.parse_sequence()?];
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_sequence()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Ast::Alt(branches))
        }
    }

    fn parse_sequence(&mut self) -> Result<Ast, String> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' || c == '$' {
                break;
            }
            if c == '^' {
                return Err("mid-pattern '^' anchor is not supported in regex pattern".into());
            }
            let atom = self.parse_atom()?;
            let quant = self.parse_quantifier(atom)?;
            items.push(quant);
        }
        match items.len() {
            0 => Ok(Ast::Empty),
            1 => Ok(items.pop().unwrap()),
            _ => Ok(Ast::Seq(items)),
        }
    }

    fn parse_atom(&mut self) -> Result<Ast, String> {
        let c = self
            .next()
            .ok_or_else(|| "unexpected end of regex".to_string())?;
        match c {
            '.' => Ok(Ast::AnyJsonChar),
            '(' => {
                // Handle (?:...) non-capturing group; reject (?=...), (?!...), (?<=...), etc.
                if self.peek() == Some('?') {
                    self.pos += 1;
                    match self.peek() {
                        Some(':') => {
                            self.pos += 1;
                        }
                        other => {
                            return Err(format!(
                                "unsupported regex group '(?{}' (lookarounds/flags are not supported)",
                                other.unwrap_or(' ')
                            ));
                        }
                    }
                }
                let inner = self.parse_alternation()?;
                if self.next() != Some(')') {
                    return Err("unclosed '(' in regex pattern".into());
                }
                Ok(inner)
            }
            '[' => self.parse_char_class(),
            '\\' => self.parse_escape(),
            '*' | '+' | '?' | '{' => Err(format!("unexpected quantifier '{c}' in regex pattern")),
            _ => char_to_json_ast(c),
        }
    }

    fn parse_escape(&mut self) -> Result<Ast, String> {
        let c = self
            .next()
            .ok_or_else(|| "trailing '\\' in regex pattern".to_string())?;
        match c {
            'd' => Ok(Ast::Class(ByteSet::from_range(b'0', b'9'))),
            'D' => Ok(Ast::Class(invert_json_ascii(ByteSet::from_range(
                b'0', b'9',
            )))),
            'w' => Ok(Ast::Class(word_bytes())),
            'W' => Ok(Ast::Class(invert_json_ascii(word_bytes()))),
            's' => {
                // JSON whitespace inside a string: space, or escaped \t \n \r
                let mut bs = ByteSet::EMPTY;
                bs.insert(b' ');
                Ok(Ast::Class(bs))
            }
            'S' => {
                let mut bs = ByteSet::EMPTY;
                bs.insert(b' ');
                Ok(Ast::Class(invert_json_ascii(bs)))
            }
            'n' => Ok(Ast::Seq(vec![Ast::Byte(b'\\'), Ast::Byte(b'n')])),
            'r' => Ok(Ast::Seq(vec![Ast::Byte(b'\\'), Ast::Byte(b'r')])),
            't' => Ok(Ast::Seq(vec![Ast::Byte(b'\\'), Ast::Byte(b't')])),
            'p' | 'P' | 'b' | 'B' | '1'..='9' => {
                Err(format!("unsupported regex escape '\\{c}' in pattern"))
            }
            other => char_to_json_ast(other),
        }
    }

    fn parse_char_class(&mut self) -> Result<Ast, String> {
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut set = ByteSet::EMPTY;
        let mut first = true;
        while let Some(c) = self.next() {
            if c == ']' && !first {
                let final_set = if negated {
                    invert_json_ascii(set)
                } else {
                    // Exclude raw unescaped '"' and '\\' and control chars < 0x20.
                    let mut s = set;
                    for b in 0u8..0x20 {
                        s.remove(b);
                    }
                    s.remove(b'"');
                    s.remove(b'\\');
                    s
                };
                if final_set.is_empty() {
                    return Err("character class matches no valid JSON string bytes".into());
                }
                return Ok(Ast::Class(final_set));
            }
            first = false;
            if c == '\\' {
                let esc = self
                    .next()
                    .ok_or_else(|| "unclosed '[' in regex".to_string())?;
                match esc {
                    'd' => set.union_with(&ByteSet::from_range(b'0', b'9')),
                    'w' => set.union_with(&word_bytes()),
                    's' => set.insert(b' '),
                    ch if ch.is_ascii() => set.insert(ch as u8),
                    _ => return Err(format!("unsupported non-ASCII escape '\\{esc}' in [...]")),
                }
                continue;
            }
            if !c.is_ascii() {
                return Err(format!(
                    "non-ASCII character '{c}' inside [...] is not supported"
                ));
            }
            let start_b = c as u8;
            if self.peek() == Some('-') && self.chars.get(self.pos + 1) != Some(&']') {
                self.pos += 1; // consume '-'
                let end_c = self
                    .next()
                    .ok_or_else(|| "unclosed '[' range".to_string())?;
                let end_c = if end_c == '\\' {
                    self.next()
                        .ok_or_else(|| "unclosed escape in '['".to_string())?
                } else {
                    end_c
                };
                if !end_c.is_ascii() {
                    return Err(format!(
                        "non-ASCII range end '{end_c}' in [...] is not supported"
                    ));
                }
                let end_b = end_c as u8;
                if start_b > end_b {
                    return Err(format!(
                        "invalid range '{c}-{end_c}' in regex character class"
                    ));
                }
                set.union_with(&ByteSet::from_range(start_b, end_b));
            } else {
                set.insert(start_b);
            }
        }
        Err("unclosed '[' in regex pattern".into())
    }

    fn parse_quantifier(&mut self, atom: Ast) -> Result<Ast, String> {
        let Some(c) = self.peek() else {
            return Ok(atom);
        };
        let (min, max) = match c {
            '*' => {
                self.pos += 1;
                (0, None)
            }
            '+' => {
                self.pos += 1;
                (1, None)
            }
            '?' => {
                self.pos += 1;
                (0, Some(1))
            }
            '{' => {
                self.pos += 1;
                let min = self.parse_uint()?;
                let max = if self.peek() == Some('}') {
                    self.pos += 1;
                    Some(min)
                } else if self.peek() == Some(',') {
                    self.pos += 1;
                    if self.peek() == Some('}') {
                        self.pos += 1;
                        None
                    } else {
                        let hi = self.parse_uint()?;
                        if self.next() != Some('}') {
                            return Err("expected '}' in regex quantifier".into());
                        }
                        if hi < min {
                            return Err(format!("invalid quantifier {{{min},{hi}}} in regex"));
                        }
                        Some(hi)
                    }
                } else {
                    return Err("invalid '{...}' quantifier in regex".into());
                };
                if min > MAX_REPEAT_UNROLL || max.is_some_and(|m| m > MAX_REPEAT_UNROLL) {
                    return Err(format!(
                        "regex quantifier exceeds maximum supported repetition {MAX_REPEAT_UNROLL}"
                    ));
                }
                (min, max)
            }
            _ => return Ok(atom),
        };
        // Ignore optional lazy '?' modifier (same language for recognition).
        if self.peek() == Some('?') {
            self.pos += 1;
        }
        Ok(Ast::Repeat {
            inner: Box::new(atom),
            min,
            max,
        })
    }

    fn parse_uint(&mut self) -> Result<usize, String> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err("expected integer in regex quantifier".into());
        }
        let s: String = self.chars[start..self.pos].iter().collect();
        s.parse::<usize>()
            .map_err(|_| format!("invalid integer '{s}' in regex quantifier"))
    }
}

fn char_to_json_ast(c: char) -> Result<Ast, String> {
    match c {
        '"' => Ok(Ast::Seq(vec![Ast::Byte(b'\\'), Ast::Byte(b'"')])),
        '\\' => Ok(Ast::Seq(vec![Ast::Byte(b'\\'), Ast::Byte(b'\\')])),
        '\n' => Ok(Ast::Seq(vec![Ast::Byte(b'\\'), Ast::Byte(b'n')])),
        '\r' => Ok(Ast::Seq(vec![Ast::Byte(b'\\'), Ast::Byte(b'r')])),
        '\t' => Ok(Ast::Seq(vec![Ast::Byte(b'\\'), Ast::Byte(b't')])),
        c if (c as u32) < 0x20 => Err(format!(
            "control character U+{:04X} in regex pattern",
            c as u32
        )),
        _ => {
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            if s.len() == 1 {
                Ok(Ast::Byte(s.as_bytes()[0]))
            } else {
                Ok(Ast::Seq(s.bytes().map(Ast::Byte).collect()))
            }
        }
    }
}

fn word_bytes() -> ByteSet {
    let mut s = ByteSet::from_range(b'a', b'z');
    s.union_with(&ByteSet::from_range(b'A', b'Z'));
    s.union_with(&ByteSet::from_range(b'0', b'9'));
    s.insert(b'_');
    s
}

fn invert_json_ascii(excluded: ByteSet) -> ByteSet {
    let mut s = ByteSet::from_range(0x20, 0x7E);
    s.remove(b'"');
    s.remove(b'\\');
    for b in 0x20u8..=0x7Eu8 {
        if excluded.contains(b) {
            s.remove(b);
        }
    }
    s
}

fn compile_ast(g: &mut Grammar, prefix: &str, ast: &Ast) -> Result<RuleId, String> {
    match ast {
        Ast::Empty => Ok(g.add_rule(format!("{prefix}_eps"), vec![vec![]])),
        Ast::Byte(b) => Ok(g.add_rule(format!("{prefix}_b"), vec![vec![Atom::Byte(*b)]])),
        Ast::Class(bs) => Ok(g.add_rule(format!("{prefix}_cls"), vec![vec![Atom::ByteClass(*bs)]])),
        Ast::AnyJsonChar => {
            let mut bs = ByteSet::from_range(0x20, 0x7E);
            bs.remove(b'"');
            bs.remove(b'\\');
            Ok(g.add_rule(format!("{prefix}_any"), vec![vec![Atom::ByteClass(bs)]]))
        }
        Ast::Seq(items) => {
            let mut seq: Alternative = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match item {
                    Ast::Byte(b) => seq.push(Atom::Byte(*b)),
                    Ast::Class(bs) => seq.push(Atom::ByteClass(*bs)),
                    _ => {
                        let r = compile_ast(g, &format!("{prefix}_s{i}"), item)?;
                        seq.push(Atom::Rule(r));
                    }
                }
            }
            Ok(g.add_rule(format!("{prefix}_seq"), vec![seq]))
        }
        Ast::Alt(branches) => {
            let mut alts: Vec<Alternative> = Vec::with_capacity(branches.len());
            for (i, br) in branches.iter().enumerate() {
                let r = compile_ast(g, &format!("{prefix}_a{i}"), br)?;
                alts.push(vec![Atom::Rule(r)]);
            }
            Ok(g.add_rule(format!("{prefix}_alt"), alts))
        }
        Ast::Repeat { inner, min, max } => {
            let elem = compile_ast(g, &format!("{prefix}_elem"), inner)?;
            let mut seq: Alternative = Vec::new();
            for _ in 0..*min {
                seq.push(Atom::Rule(elem));
            }
            match max {
                None => {
                    // elem*
                    let star = g.reserve_rule(format!("{prefix}_star"));
                    g.set_alts(star, vec![vec![], vec![Atom::Rule(elem), Atom::Rule(star)]]);
                    seq.push(Atom::Rule(star));
                }
                Some(hi) => {
                    let opt_count = hi - min;
                    if opt_count > 0 {
                        let opt = g.add_rule(
                            format!("{prefix}_opt"),
                            vec![vec![], vec![Atom::Rule(elem)]],
                        );
                        for _ in 0..opt_count {
                            seq.push(Atom::Rule(opt));
                        }
                    }
                }
            }
            Ok(g.add_rule(format!("{prefix}_rep"), vec![seq]))
        }
    }
}
