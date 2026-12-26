//! JSON Schema -> byte-level CFG compiler.

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

use crate::GrammarError;
use crate::grammar::{Alternative, Atom, ByteSet, Grammar, RuleId};
use crate::int_range::{compile_int_max, compile_int_min, compile_int_range};
use crate::regex_ir::compile_json_string_pattern;

const MAX_ITEMS_UNROLL: usize = 64;

/// Known JSON Schema metadata keywords that do not affect validation.
const METADATA_KEYWORDS: &[&str] = &[
    "$schema",
    "$id",
    "id",
    "title",
    "description",
    "default",
    "examples",
    "$comment",
    "readOnly",
    "writeOnly",
    "deprecated",
];

/// Supported structural/validation keywords.
const SUPPORTED_KEYWORDS: &[&str] = &[
    "$defs",
    "definitions",
    "$ref",
    "type",
    "const",
    "enum",
    "anyOf",
    "oneOf",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "pattern",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
];

/// Compile a generic `{"type": "json_object"}` grammar accepting any valid JSON object.
pub fn compile_json_object_grammar() -> Grammar {
    let mut c = Compiler::new(Value::Object(Map::new()), true);
    let root = c.wrap_root(c.generic_object);
    c.g.root = root;
    c.g
}

/// Compile a JSON Schema value into a byte-level `Grammar`.
/// When `strict` is true, unsupported schema keywords return `Err(GrammarError::UnsupportedKeyword)`.
/// When `strict` is false, unsupported keywords are ignored with a stderr warning.
pub fn compile_json_schema(schema: &Value, strict: bool) -> Result<Grammar, GrammarError> {
    if !schema.is_object() && !schema.is_boolean() {
        return Err(GrammarError::InvalidSchema(
            "JSON schema must be an object or boolean".into(),
        ));
    }
    let mut c = Compiler::new(schema.clone(), strict);
    let val_rule = c.compile_node(schema, "root")?;
    let root = c.wrap_root(val_rule);
    c.g.root = root;
    Ok(c.g)
}

struct Compiler {
    g: Grammar,
    root_schema: Value,
    strict: bool,
    ws: RuleId,
    generic_string: RuleId,
    generic_integer: RuleId,
    generic_number: RuleId,
    generic_boolean: RuleId,
    generic_null: RuleId,
    generic_value: RuleId,
    generic_object: RuleId,
    generic_array: RuleId,
    /// Cache of compiled `$ref` targets (JSON pointer -> RuleId).
    ref_rules: HashMap<String, RuleId>,
    counter: usize,
}

impl Compiler {
    fn new(root_schema: Value, strict: bool) -> Self {
        let mut g = Grammar::new();

        // ws = [ \t\n\r]*
        let mut ws_bs = ByteSet::EMPTY;
        for &b in b" \t\n\r" {
            ws_bs.insert(b);
        }
        let ws = g.reserve_rule("ws");
        g.set_alts(
            ws,
            vec![vec![], vec![Atom::ByteClass(ws_bs), Atom::Rule(ws)]],
        );

        // generic_string = '"' JsonStringBody '"'
        let generic_string = g.add_rule(
            "json_string",
            vec![vec![
                Atom::Byte(b'"'),
                Atom::JsonString {
                    min_len: 0,
                    max_len: None,
                },
                Atom::Byte(b'"'),
            ]],
        );

        // digits = [0-9]*  and digits1 = [0-9][0-9]*
        let digit = ByteSet::from_range(b'0', b'9');
        let nz_digit = ByteSet::from_range(b'1', b'9');
        let digits = g.reserve_rule("digits");
        g.set_alts(
            digits,
            vec![vec![], vec![Atom::ByteClass(digit), Atom::Rule(digits)]],
        );

        // generic_integer = '-'? ('0' | [1-9][0-9]*)
        let opt_minus = g.add_rule("opt_minus", vec![vec![], vec![Atom::Byte(b'-')]]);
        let unsigned_int = g.add_rule(
            "unsigned_int",
            vec![
                vec![Atom::Byte(b'0')],
                vec![Atom::ByteClass(nz_digit), Atom::Rule(digits)],
            ],
        );
        let generic_integer = g.add_rule(
            "json_integer",
            vec![vec![Atom::Rule(opt_minus), Atom::Rule(unsigned_int)]],
        );

        // generic_number = generic_integer ('.' [0-9]+)? ([eE] [+-]? [0-9]+)?
        let opt_frac = g.add_rule(
            "opt_frac",
            vec![
                vec![],
                vec![Atom::Byte(b'.'), Atom::ByteClass(digit), Atom::Rule(digits)],
            ],
        );
        let mut exp_ch = ByteSet::EMPTY;
        exp_ch.insert(b'e');
        exp_ch.insert(b'E');
        let mut sign_ch = ByteSet::EMPTY;
        sign_ch.insert(b'+');
        sign_ch.insert(b'-');
        let opt_sign = g.add_rule("opt_sign", vec![vec![], vec![Atom::ByteClass(sign_ch)]]);
        let opt_exp = g.add_rule(
            "opt_exp",
            vec![
                vec![],
                vec![
                    Atom::ByteClass(exp_ch),
                    Atom::Rule(opt_sign),
                    Atom::ByteClass(digit),
                    Atom::Rule(digits),
                ],
            ],
        );
        let generic_number = g.add_rule(
            "json_number",
            vec![vec![
                Atom::Rule(generic_integer),
                Atom::Rule(opt_frac),
                Atom::Rule(opt_exp),
            ]],
        );

        let generic_boolean = g.add_rule(
            "json_boolean",
            vec![
                vec![Atom::Literal(b"true".to_vec())],
                vec![Atom::Literal(b"false".to_vec())],
            ],
        );
        let generic_null = g.add_rule("json_null", vec![vec![Atom::Literal(b"null".to_vec())]]);

        let generic_value = g.reserve_rule("json_value");
        let generic_object = g.reserve_rule("json_object");
        let generic_array = g.reserve_rule("json_array");

        let kv = g.add_rule(
            "json_kv",
            vec![vec![
                Atom::Rule(generic_string),
                Atom::Rule(ws),
                Atom::Byte(b':'),
                Atom::Rule(ws),
                Atom::Rule(generic_value),
            ]],
        );
        let kv_tail = g.reserve_rule("json_kv_tail");
        g.set_alts(
            kv_tail,
            vec![
                vec![],
                vec![
                    Atom::Rule(ws),
                    Atom::Byte(b','),
                    Atom::Rule(ws),
                    Atom::Rule(kv),
                    Atom::Rule(kv_tail),
                ],
            ],
        );
        g.set_alts(
            generic_object,
            vec![
                vec![Atom::Byte(b'{'), Atom::Rule(ws), Atom::Byte(b'}')],
                vec![
                    Atom::Byte(b'{'),
                    Atom::Rule(ws),
                    Atom::Rule(kv),
                    Atom::Rule(kv_tail),
                    Atom::Rule(ws),
                    Atom::Byte(b'}'),
                ],
            ],
        );

        let arr_tail = g.reserve_rule("json_arr_tail");
        g.set_alts(
            arr_tail,
            vec![
                vec![],
                vec![
                    Atom::Rule(ws),
                    Atom::Byte(b','),
                    Atom::Rule(ws),
                    Atom::Rule(generic_value),
                    Atom::Rule(arr_tail),
                ],
            ],
        );
        g.set_alts(
            generic_array,
            vec![
                vec![Atom::Byte(b'['), Atom::Rule(ws), Atom::Byte(b']')],
                vec![
                    Atom::Byte(b'['),
                    Atom::Rule(ws),
                    Atom::Rule(generic_value),
                    Atom::Rule(arr_tail),
                    Atom::Rule(ws),
                    Atom::Byte(b']'),
                ],
            ],
        );

        g.set_alts(
            generic_value,
            vec![
                vec![Atom::Rule(generic_object)],
                vec![Atom::Rule(generic_array)],
                vec![Atom::Rule(generic_string)],
                vec![Atom::Rule(generic_number)],
                vec![Atom::Rule(generic_boolean)],
                vec![Atom::Rule(generic_null)],
            ],
        );

        Self {
            g,
            root_schema,
            strict,
            ws,
            generic_string,
            generic_integer,
            generic_number,
            generic_boolean,
            generic_null,
            generic_value,
            generic_object,
            generic_array,
            ref_rules: HashMap::new(),
            counter: 0,
        }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.counter;
        self.counter += 1;
        format!("{prefix}_{id}")
    }

    /// Wrap root value with optional leading whitespace (e.g. newlines after `</think>`)
    /// and no trailing whitespace so EOS is forced immediately once the JSON completes.
    fn wrap_root(&mut self, val: RuleId) -> RuleId {
        self.g
            .add_rule("root", vec![vec![Atom::Rule(self.ws), Atom::Rule(val)]])
    }

    fn compile_node(&mut self, schema: &Value, hint: &str) -> Result<RuleId, GrammarError> {
        if let Some(b) = schema.as_bool() {
            return if b {
                Ok(self.generic_value)
            } else {
                Err(GrammarError::InvalidSchema(
                    "boolean schema 'false' matches no values".into(),
                ))
            };
        }
        let obj = schema.as_object().ok_or_else(|| {
            GrammarError::InvalidSchema(format!("{hint}: schema must be an object or boolean"))
        })?;

        // Check for unsupported keywords.
        for key in obj.keys() {
            if !METADATA_KEYWORDS.contains(&key.as_str())
                && !SUPPORTED_KEYWORDS.contains(&key.as_str())
            {
                if self.strict {
                    return Err(GrammarError::UnsupportedKeyword(format!(
                        "unsupported JSON schema keyword '{key}' at {hint}"
                    )));
                } else {
                    eprintln!(
                        "phonon-grammar: ignoring unsupported schema keyword '{key}' at {hint} (strict=false)"
                    );
                }
            }
        }

        // 1. $ref
        if let Some(ref_val) = obj.get("$ref") {
            let ref_str = ref_val.as_str().ok_or_else(|| {
                GrammarError::InvalidSchema(format!("{hint}: $ref must be a string"))
            })?;
            return self.compile_ref(ref_str);
        }

        // 2. const
        if let Some(cval) = obj.get("const") {
            let name = self.fresh(&format!("{hint}_const"));
            return Ok(self.compile_literal_value(cval, &name));
        }

        // 3. enum
        if let Some(eval) = obj.get("enum") {
            let arr = eval.as_array().ok_or_else(|| {
                GrammarError::InvalidSchema(format!("{hint}: enum must be an array"))
            })?;
            if arr.is_empty() {
                return Err(GrammarError::InvalidSchema(format!(
                    "{hint}: enum must not be empty"
                )));
            }
            let name = self.fresh(&format!("{hint}_enum"));
            let mut alts = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let r = self.compile_literal_value(item, &format!("{name}_{i}"));
                alts.push(vec![Atom::Rule(r)]);
            }
            return Ok(self.g.add_rule(name, alts));
        }

        // 4. anyOf / oneOf
        if let Some(branches_val) = obj.get("anyOf").or_else(|| obj.get("oneOf")) {
            let branches = branches_val.as_array().ok_or_else(|| {
                GrammarError::InvalidSchema(format!("{hint}: anyOf/oneOf must be an array"))
            })?;
            if branches.is_empty() {
                return Err(GrammarError::InvalidSchema(format!(
                    "{hint}: anyOf/oneOf must not be empty"
                )));
            }
            let name = self.fresh(&format!("{hint}_union"));
            let mut alts = Vec::with_capacity(branches.len());
            for (i, br) in branches.iter().enumerate() {
                let r = self.compile_node(br, &format!("{hint}_b{i}"))?;
                alts.push(vec![Atom::Rule(r)]);
            }
            return Ok(self.g.add_rule(name, alts));
        }

        // 5. type (string or array of strings, or inferred from keywords)
        if let Some(type_val) = obj.get("type") {
            if let Some(ts) = type_val.as_str() {
                return self.compile_typed(ts, obj, hint);
            } else if let Some(arr) = type_val.as_array() {
                if arr.is_empty() {
                    return Err(GrammarError::InvalidSchema(format!(
                        "{hint}: type array must not be empty"
                    )));
                }
                let name = self.fresh(&format!("{hint}_types"));
                let mut alts = Vec::with_capacity(arr.len());
                for (i, tv) in arr.iter().enumerate() {
                    let ts = tv.as_str().ok_or_else(|| {
                        GrammarError::InvalidSchema(format!(
                            "{hint}: type array entries must be strings"
                        ))
                    })?;
                    let r = self.compile_typed(ts, obj, &format!("{hint}_t{i}"))?;
                    alts.push(vec![Atom::Rule(r)]);
                }
                return Ok(self.g.add_rule(name, alts));
            } else {
                return Err(GrammarError::InvalidSchema(format!(
                    "{hint}: 'type' must be a string or array of strings"
                )));
            }
        }

        // Infer type if omitted but type-specific keywords are present.
        if obj.contains_key("properties")
            || obj.contains_key("required")
            || obj.contains_key("additionalProperties")
        {
            return self.compile_object(obj, hint);
        }
        if obj.contains_key("items") || obj.contains_key("minItems") || obj.contains_key("maxItems")
        {
            return self.compile_array(obj, hint);
        }
        if obj.contains_key("minLength")
            || obj.contains_key("maxLength")
            || obj.contains_key("pattern")
        {
            return self.compile_string(obj, hint);
        }
        if obj.contains_key("minimum")
            || obj.contains_key("maximum")
            || obj.contains_key("exclusiveMinimum")
            || obj.contains_key("exclusiveMaximum")
        {
            return self.compile_number(obj, false, hint);
        }

        // Empty schema `{}` matches any JSON value.
        Ok(self.generic_value)
    }

    fn compile_ref(&mut self, ref_str: &str) -> Result<RuleId, GrammarError> {
        if let Some(&existing) = self.ref_rules.get(ref_str) {
            return Ok(existing);
        }
        let target = resolve_json_pointer(&self.root_schema, ref_str)
            .ok_or_else(|| GrammarError::InvalidSchema(format!("unresolved $ref '{ref_str}'")))?;
        // Reserve rule first so recursive $ref cycles resolve cleanly!
        let name = self.fresh("ref");
        let placeholder = self.g.reserve_rule(&name);
        self.ref_rules.insert(ref_str.to_string(), placeholder);
        let compiled = self.compile_node(&target, &name)?;
        self.g
            .set_alts(placeholder, vec![vec![Atom::Rule(compiled)]]);
        Ok(placeholder)
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        obj: &Map<String, Value>,
        hint: &str,
    ) -> Result<RuleId, GrammarError> {
        match ty {
            "object" => self.compile_object(obj, hint),
            "array" => self.compile_array(obj, hint),
            "string" => self.compile_string(obj, hint),
            "integer" => self.compile_number(obj, true, hint),
            "number" => self.compile_number(obj, false, hint),
            "boolean" => Ok(self.generic_boolean),
            "null" => Ok(self.generic_null),
            other => Err(GrammarError::InvalidSchema(format!(
                "{hint}: unknown JSON schema type '{other}'"
            ))),
        }
    }

    fn compile_object(
        &mut self,
        obj: &Map<String, Value>,
        hint: &str,
    ) -> Result<RuleId, GrammarError> {
        let props_map: Map<String, Value> = match obj.get("properties") {
            Some(v) => v
                .as_object()
                .ok_or_else(|| {
                    GrammarError::InvalidSchema(format!("{hint}: properties must be an object"))
                })?
                .clone(),
            None => Map::new(),
        };

        let mut required_set: HashSet<String> = HashSet::new();
        if let Some(req_val) = obj.get("required") {
            let arr = req_val.as_array().ok_or_else(|| {
                GrammarError::InvalidSchema(format!("{hint}: required must be an array"))
            })?;
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    GrammarError::InvalidSchema(format!("{hint}: required entries must be strings"))
                })?;
                required_set.insert(s.to_string());
            }
        }

        // Determine additionalProperties behavior.
        enum AddlProps {
            Forbidden,
            Allowed(RuleId),
        }
        let addl = match obj.get("additionalProperties") {
            None => AddlProps::Allowed(self.generic_value),
            Some(Value::Bool(true)) => AddlProps::Allowed(self.generic_value),
            Some(Value::Bool(false)) => AddlProps::Forbidden,
            Some(sub @ Value::Object(_)) => {
                let r = self.compile_node(sub, &format!("{hint}_addl"))?;
                AddlProps::Allowed(r)
            }
            Some(_) => {
                return Err(GrammarError::InvalidSchema(format!(
                    "{hint}: additionalProperties must be a boolean or schema object"
                )));
            }
        };

        // Compile each property in deterministic order (required keys missing from properties
        // are included if additionalProperties is allowed, or rejected if forbidden).
        let mut prop_entries: Vec<(String, RuleId, bool)> = Vec::new();
        for (k, v) in &props_map {
            let val_rule = self.compile_node(v, &format!("{hint}_{k}"))?;
            let is_req = required_set.contains(k);
            prop_entries.push((k.clone(), val_rule, is_req));
        }
        for req_k in &required_set {
            if !props_map.contains_key(req_k) {
                match addl {
                    AddlProps::Forbidden => {
                        return Err(GrammarError::InvalidSchema(format!(
                            "{hint}: required property '{req_k}' is not in properties while additionalProperties is false"
                        )));
                    }
                    AddlProps::Allowed(addl_rule) => {
                        prop_entries.push((req_k.clone(), addl_rule, true));
                    }
                }
            }
        }

        // Fast path: no declared properties and additionalProperties == generic_value.
        if prop_entries.is_empty() {
            return match addl {
                AddlProps::Forbidden => {
                    let name = self.fresh(&format!("{hint}_empty_obj"));
                    Ok(self.g.add_rule(
                        name,
                        vec![vec![
                            Atom::Byte(b'{'),
                            Atom::Rule(self.ws),
                            Atom::Byte(b'}'),
                        ]],
                    ))
                }
                AddlProps::Allowed(addl_rule) if addl_rule == self.generic_value => {
                    Ok(self.generic_object)
                }
                AddlProps::Allowed(addl_rule) => Ok(self.build_homogeneous_object(addl_rule, hint)),
            };
        }

        // O(N) chain for declared properties (required & optional) + optional trailing additionalProperties.
        let n = prop_entries.len();
        let name = self.fresh(&format!("{hint}_obj"));
        let ws = self.ws;

        // Terminal states at index n (after all declared properties):
        let (tail_empty, tail_after) = match addl {
            AddlProps::Forbidden => {
                let close = self.g.add_rule(
                    format!("{name}_close"),
                    vec![vec![Atom::Rule(ws), Atom::Byte(b'}')]],
                );
                (close, close)
            }
            AddlProps::Allowed(addl_rule) => {
                let kv = self.g.add_rule(
                    format!("{name}_addl_kv"),
                    vec![vec![
                        Atom::Rule(self.generic_string),
                        Atom::Rule(ws),
                        Atom::Byte(b':'),
                        Atom::Rule(ws),
                        Atom::Rule(addl_rule),
                    ]],
                );
                let more = self.g.reserve_rule(format!("{name}_addl_more"));
                self.g.set_alts(
                    more,
                    vec![
                        vec![Atom::Rule(ws), Atom::Byte(b'}')],
                        vec![
                            Atom::Rule(ws),
                            Atom::Byte(b','),
                            Atom::Rule(ws),
                            Atom::Rule(kv),
                            Atom::Rule(more),
                        ],
                    ],
                );
                let empty_end = self.g.add_rule(
                    format!("{name}_addl_empty"),
                    vec![
                        vec![Atom::Rule(ws), Atom::Byte(b'}')],
                        vec![Atom::Rule(ws), Atom::Rule(kv), Atom::Rule(more)],
                    ],
                );
                (empty_end, more)
            }
        };

        let mut next_empty = tail_empty;
        let mut next_after = tail_after;

        for i in (0..n).rev() {
            let (ref key, val_rule, is_req) = prop_entries[i];
            let key_json = serde_json::to_string(key).unwrap().into_bytes();

            let mut kv_empty = vec![
                Atom::Rule(ws),
                Atom::Literal(key_json.clone()),
                Atom::Rule(ws),
                Atom::Byte(b':'),
                Atom::Rule(ws),
                Atom::Rule(val_rule),
                Atom::Rule(next_after),
            ];
            let mut kv_after = vec![
                Atom::Rule(ws),
                Atom::Byte(b','),
                Atom::Rule(ws),
                Atom::Literal(key_json),
                Atom::Rule(ws),
                Atom::Byte(b':'),
                Atom::Rule(ws),
                Atom::Rule(val_rule),
                Atom::Rule(next_after),
            ];

            let cur_empty = if is_req {
                self.g.add_rule(format!("{name}_e{i}"), vec![kv_empty])
            } else {
                let mut alts = Vec::with_capacity(2);
                alts.push(std::mem::take(&mut kv_empty));
                alts.push(vec![Atom::Rule(next_empty)]);
                self.g.add_rule(format!("{name}_e{i}"), alts)
            };

            let cur_after = if is_req {
                self.g.add_rule(format!("{name}_a{i}"), vec![kv_after])
            } else {
                let mut alts = Vec::with_capacity(2);
                alts.push(std::mem::take(&mut kv_after));
                alts.push(vec![Atom::Rule(next_after)]);
                self.g.add_rule(format!("{name}_a{i}"), alts)
            };

            next_empty = cur_empty;
            next_after = cur_after;
        }

        Ok(self
            .g
            .add_rule(name, vec![vec![Atom::Byte(b'{'), Atom::Rule(next_empty)]]))
    }

    fn build_homogeneous_object(&mut self, val_rule: RuleId, hint: &str) -> RuleId {
        let name = self.fresh(&format!("{hint}_map"));
        let ws = self.ws;
        let kv = self.g.add_rule(
            format!("{name}_kv"),
            vec![vec![
                Atom::Rule(self.generic_string),
                Atom::Rule(ws),
                Atom::Byte(b':'),
                Atom::Rule(ws),
                Atom::Rule(val_rule),
            ]],
        );
        let tail = self.g.reserve_rule(format!("{name}_tail"));
        self.g.set_alts(
            tail,
            vec![
                vec![],
                vec![
                    Atom::Rule(ws),
                    Atom::Byte(b','),
                    Atom::Rule(ws),
                    Atom::Rule(kv),
                    Atom::Rule(tail),
                ],
            ],
        );
        self.g.add_rule(
            name,
            vec![
                vec![Atom::Byte(b'{'), Atom::Rule(ws), Atom::Byte(b'}')],
                vec![
                    Atom::Byte(b'{'),
                    Atom::Rule(ws),
                    Atom::Rule(kv),
                    Atom::Rule(tail),
                    Atom::Rule(ws),
                    Atom::Byte(b'}'),
                ],
            ],
        )
    }

    fn compile_array(
        &mut self,
        obj: &Map<String, Value>,
        hint: &str,
    ) -> Result<RuleId, GrammarError> {
        let item_rule = match obj.get("items") {
            None => self.generic_value,
            Some(v) => self.compile_node(v, &format!("{hint}_item"))?,
        };
        let min_items = match obj.get("minItems") {
            None => 0usize,
            Some(v) => v.as_u64().ok_or_else(|| {
                GrammarError::InvalidSchema(format!(
                    "{hint}: minItems must be a non-negative integer"
                ))
            })? as usize,
        };
        let max_items = match obj.get("maxItems") {
            None => None,
            Some(v) => Some(v.as_u64().ok_or_else(|| {
                GrammarError::InvalidSchema(format!(
                    "{hint}: maxItems must be a non-negative integer"
                ))
            })? as usize),
        };
        if let Some(mx) = max_items
            && min_items > mx
        {
            return Err(GrammarError::InvalidSchema(format!(
                "{hint}: minItems ({min_items}) > maxItems ({mx})"
            )));
        }
        if min_items > MAX_ITEMS_UNROLL || max_items.is_some_and(|m| m > MAX_ITEMS_UNROLL) {
            return Err(GrammarError::UnsupportedKeyword(format!(
                "{hint}: minItems/maxItems exceeds maximum supported count {MAX_ITEMS_UNROLL}"
            )));
        }

        let ws = self.ws;
        let name = self.fresh(&format!("{hint}_arr"));

        // Unbounded array with min_items == 0:
        if min_items == 0 && max_items.is_none() {
            if item_rule == self.generic_value {
                return Ok(self.generic_array);
            }
            let tail = self.g.reserve_rule(format!("{name}_tail"));
            self.g.set_alts(
                tail,
                vec![
                    vec![],
                    vec![
                        Atom::Rule(ws),
                        Atom::Byte(b','),
                        Atom::Rule(ws),
                        Atom::Rule(item_rule),
                        Atom::Rule(tail),
                    ],
                ],
            );
            return Ok(self.g.add_rule(
                name,
                vec![
                    vec![Atom::Byte(b'['), Atom::Rule(ws), Atom::Byte(b']')],
                    vec![
                        Atom::Byte(b'['),
                        Atom::Rule(ws),
                        Atom::Rule(item_rule),
                        Atom::Rule(tail),
                        Atom::Rule(ws),
                        Atom::Byte(b']'),
                    ],
                ],
            ));
        }

        // Exact-count or bounded array:
        let mut alts: Vec<Alternative> = Vec::new();
        if min_items == 0 {
            alts.push(vec![Atom::Byte(b'['), Atom::Rule(ws), Atom::Byte(b']')]);
        }

        match max_items {
            Some(0) => {
                // Only empty array allowed.
            }
            Some(mx) => {
                // Build right-to-left optional tail for counts 1..=mx.
                let min_nonempty = min_items.max(1);
                let mut seq = vec![Atom::Byte(b'['), Atom::Rule(ws), Atom::Rule(item_rule)];
                for _ in 1..min_nonempty {
                    seq.push(Atom::Rule(ws));
                    seq.push(Atom::Byte(b','));
                    seq.push(Atom::Rule(ws));
                    seq.push(Atom::Rule(item_rule));
                }
                let opt_more = mx - min_nonempty;
                if opt_more > 0 {
                    // Build nested optional suffix: end | (ws ',' ws item suffix)
                    let mut suffix = self.g.add_rule(
                        format!("{name}_end"),
                        vec![vec![Atom::Rule(ws), Atom::Byte(b']')]],
                    );
                    for k in (0..opt_more).rev() {
                        suffix = self.g.add_rule(
                            format!("{name}_opt{k}"),
                            vec![
                                vec![Atom::Rule(ws), Atom::Byte(b']')],
                                vec![
                                    Atom::Rule(ws),
                                    Atom::Byte(b','),
                                    Atom::Rule(ws),
                                    Atom::Rule(item_rule),
                                    Atom::Rule(suffix),
                                ],
                            ],
                        );
                    }
                    seq.push(Atom::Rule(suffix));
                } else {
                    seq.push(Atom::Rule(ws));
                    seq.push(Atom::Byte(b']'));
                }
                alts.push(seq);
            }
            None => {
                // min_items >= 1, unbounded max.
                let tail = self.g.reserve_rule(format!("{name}_tail"));
                self.g.set_alts(
                    tail,
                    vec![
                        vec![],
                        vec![
                            Atom::Rule(ws),
                            Atom::Byte(b','),
                            Atom::Rule(ws),
                            Atom::Rule(item_rule),
                            Atom::Rule(tail),
                        ],
                    ],
                );
                let mut seq = vec![Atom::Byte(b'['), Atom::Rule(ws), Atom::Rule(item_rule)];
                for _ in 1..min_items {
                    seq.push(Atom::Rule(ws));
                    seq.push(Atom::Byte(b','));
                    seq.push(Atom::Rule(ws));
                    seq.push(Atom::Rule(item_rule));
                }
                seq.push(Atom::Rule(tail));
                seq.push(Atom::Rule(ws));
                seq.push(Atom::Byte(b']'));
                alts.push(seq);
            }
        }

        Ok(self.g.add_rule(name, alts))
    }

    fn compile_string(
        &mut self,
        obj: &Map<String, Value>,
        hint: &str,
    ) -> Result<RuleId, GrammarError> {
        let min_len = match obj.get("minLength") {
            None => None,
            Some(v) => Some(v.as_u64().ok_or_else(|| {
                GrammarError::InvalidSchema(format!(
                    "{hint}: minLength must be a non-negative integer"
                ))
            })? as usize),
        };
        let max_len = match obj.get("maxLength") {
            None => None,
            Some(v) => Some(v.as_u64().ok_or_else(|| {
                GrammarError::InvalidSchema(format!(
                    "{hint}: maxLength must be a non-negative integer"
                ))
            })? as usize),
        };
        if let (Some(mn), Some(mx)) = (min_len, max_len)
            && mn > mx
        {
            return Err(GrammarError::InvalidSchema(format!(
                "{hint}: minLength ({mn}) > maxLength ({mx})"
            )));
        }

        if let Some(pat_val) = obj.get("pattern") {
            if min_len.is_some() || max_len.is_some() {
                if self.strict {
                    return Err(GrammarError::UnsupportedKeyword(format!(
                        "{hint}: combining 'pattern' with minLength/maxLength is not supported"
                    )));
                }
            }
            let pat = pat_val.as_str().ok_or_else(|| {
                GrammarError::InvalidSchema(format!("{hint}: pattern must be a string"))
            })?;
            let name = self.fresh(&format!("{hint}_pat"));
            let body = compile_json_string_pattern(&mut self.g, &name, pat)
                .map_err(GrammarError::InvalidSchema)?;
            return Ok(self.g.add_rule(
                format!("{name}_str"),
                vec![vec![Atom::Byte(b'"'), Atom::Rule(body), Atom::Byte(b'"')]],
            ));
        }

        if min_len.is_none() && max_len.is_none() {
            return Ok(self.generic_string);
        }

        let mn = min_len.unwrap_or(0);
        if mn > u16::MAX as usize || max_len.is_some_and(|m| m > u16::MAX as usize) {
            return Err(GrammarError::UnsupportedKeyword(format!(
                "{hint}: minLength/maxLength exceeds maximum supported length {}",
                u16::MAX
            )));
        }
        let name = self.fresh(&format!("{hint}_str"));
        Ok(self.g.add_rule(
            name,
            vec![vec![
                Atom::Byte(b'"'),
                Atom::JsonString {
                    min_len: mn as u16,
                    max_len: max_len.map(|m| m as u16),
                },
                Atom::Byte(b'"'),
            ]],
        ))
    }

    fn compile_number(
        &mut self,
        obj: &Map<String, Value>,
        is_integer: bool,
        hint: &str,
    ) -> Result<RuleId, GrammarError> {
        let min_v = parse_opt_num(obj.get("minimum"), hint, "minimum")?;
        let max_v = parse_opt_num(obj.get("maximum"), hint, "maximum")?;
        let ex_min_v = parse_opt_num(obj.get("exclusiveMinimum"), hint, "exclusiveMinimum")?;
        let ex_max_v = parse_opt_num(obj.get("exclusiveMaximum"), hint, "exclusiveMaximum")?;

        if min_v.is_none() && max_v.is_none() && ex_min_v.is_none() && ex_max_v.is_none() {
            return Ok(if is_integer {
                self.generic_integer
            } else {
                self.generic_number
            });
        }

        // Compute tightest lower and upper bounds (val, inclusive).
        let lower: Option<(f64, bool)> = match (min_v, ex_min_v) {
            (Some(a), Some(b)) => {
                if b >= a {
                    Some((b, false))
                } else {
                    Some((a, true))
                }
            }
            (Some(a), None) => Some((a, true)),
            (None, Some(b)) => Some((b, false)),
            (None, None) => None,
        };
        let upper: Option<(f64, bool)> = match (max_v, ex_max_v) {
            (Some(a), Some(b)) => {
                if b <= a {
                    Some((b, false))
                } else {
                    Some((a, true))
                }
            }
            (Some(a), None) => Some((a, true)),
            (None, Some(b)) => Some((b, false)),
            (None, None) => None,
        };

        if let (Some((lo, lo_inc)), Some((hi, hi_inc))) = (lower, upper) {
            if lo > hi || (lo == hi && (!lo_inc || !hi_inc)) {
                return Err(GrammarError::InvalidSchema(format!(
                    "{hint}: empty numeric range [{lo}, {hi}]"
                )));
            }
        }

        let name = self.fresh(&format!("{hint}_num"));

        if is_integer {
            let lo_i: Option<i64> = lower.map(|(v, inc)| {
                if inc {
                    v.ceil() as i64
                } else {
                    (v.floor() as i64).saturating_add(1)
                }
            });
            let hi_i: Option<i64> = upper.map(|(v, inc)| {
                if inc {
                    v.floor() as i64
                } else {
                    (v.ceil() as i64).saturating_sub(1)
                }
            });
            return match (lo_i, hi_i) {
                (Some(lo), Some(hi)) => {
                    if lo > hi {
                        return Err(GrammarError::InvalidSchema(format!(
                            "{hint}: empty integer range [{lo}, {hi}]"
                        )));
                    }
                    Ok(compile_int_range(&mut self.g, &name, lo, hi))
                }
                (Some(lo), None) => Ok(compile_int_min(&mut self.g, &name, lo)),
                (None, Some(hi)) => Ok(compile_int_max(&mut self.g, &name, hi)),
                (None, None) => Ok(self.generic_integer),
            };
        }

        // Bounded floating-point `number`: sound grammar guaranteed never to exceed bounds.
        let digit = ByteSet::from_range(b'0', b'9');
        let nz = ByteSet::from_range(b'1', b'9');
        let digits = self.g.reserve_rule(format!("{name}_d"));
        self.g.set_alts(
            digits,
            vec![vec![], vec![Atom::ByteClass(digit), Atom::Rule(digits)]],
        );
        let opt_frac = self.g.add_rule(
            format!("{name}_optf"),
            vec![
                vec![],
                vec![Atom::Byte(b'.'), Atom::ByteClass(digit), Atom::Rule(digits)],
            ],
        );
        let pos_frac = self.g.add_rule(
            format!("{name}_posf"),
            vec![vec![
                Atom::Byte(b'.'),
                Atom::Rule(digits),
                Atom::ByteClass(nz),
                Atom::Rule(digits),
            ]],
        );

        let mut alts: Vec<Alternative> = Vec::new();
        match (lower, upper) {
            (Some((lo, lo_inc)), Some((hi, hi_inc))) => {
                // Non-negative sub-range if hi >= 0:
                if hi >= 0.0 {
                    let eff_lo = lo.max(0.0);
                    let eff_lo_inc = if lo < 0.0 { true } else { lo_inc };
                    let lo_int = eff_lo.ceil() as i64;
                    let hi_int = hi.floor() as i64;
                    if lo_int < hi_int {
                        // Interior [lo_int, hi_int - 1] with optional fraction (except if lo_int == eff_lo && !eff_lo_inc)
                        let interior_start = if (lo_int as f64) == eff_lo && !eff_lo_inc {
                            // At lo_int itself, require positive fraction.
                            alts.push(vec![
                                Atom::Literal(lo_int.to_string().into_bytes()),
                                Atom::Rule(pos_frac),
                            ]);
                            lo_int + 1
                        } else {
                            lo_int
                        };
                        if interior_start <= hi_int - 1 {
                            let r = compile_int_range(
                                &mut self.g,
                                &format!("{name}_pos_mid"),
                                interior_start,
                                hi_int - 1,
                            );
                            alts.push(vec![Atom::Rule(r), Atom::Rule(opt_frac)]);
                        }
                        if hi_inc && (hi_int as f64) == hi {
                            alts.push(vec![Atom::Literal(hi_int.to_string().into_bytes())]);
                        } else if (hi_int as f64) < hi {
                            alts.push(vec![Atom::Literal(hi_int.to_string().into_bytes())]);
                        }
                    } else if lo_int == hi_int {
                        if lo_inc && hi_inc && (lo_int as f64) >= eff_lo && (lo_int as f64) <= hi {
                            alts.push(vec![Atom::Literal(lo_int.to_string().into_bytes())]);
                        } else {
                            // Narrow fractional range inside [floor(eff_lo), floor(eff_lo)+1)
                            let base = eff_lo.floor() as i64;
                            let d_lo = (((eff_lo - base as f64) * 10.0).ceil() as i64).clamp(0, 9);
                            let d_hi = (((hi - base as f64) * 10.0).floor() as i64).clamp(0, 9);
                            if d_lo <= d_hi {
                                let mut s = base.to_string().into_bytes();
                                s.push(b'.');
                                alts.push(vec![
                                    Atom::Literal(s),
                                    Atom::ByteClass(ByteSet::from_range(
                                        b'0' + d_lo as u8,
                                        b'0' + d_hi as u8,
                                    )),
                                ]);
                            }
                        }
                    } else {
                        // lo_int > hi_int: both inside same integer interval [floor(eff_lo), floor(eff_lo)+1)
                        let base = eff_lo.floor() as i64;
                        let d_lo = (((eff_lo - base as f64) * 10.0).ceil() as i64).clamp(0, 9);
                        let d_hi = (((hi - base as f64) * 10.0).floor() as i64).clamp(0, 9);
                        if d_lo <= d_hi {
                            let mut s = base.to_string().into_bytes();
                            s.push(b'.');
                            alts.push(vec![
                                Atom::Literal(s),
                                Atom::ByteClass(ByteSet::from_range(
                                    b'0' + d_lo as u8,
                                    b'0' + d_hi as u8,
                                )),
                            ]);
                        }
                    }
                }
                // Negative sub-range if lo < 0:
                if lo < 0.0 {
                    let eff_hi = hi.min(0.0);
                    let mag_lo = (-eff_hi).ceil() as i64;
                    let mag_hi = (-lo).floor() as i64;
                    if mag_lo < mag_hi {
                        let r = compile_int_range(
                            &mut self.g,
                            &format!("{name}_neg_mid"),
                            mag_lo,
                            mag_hi - 1,
                        );
                        alts.push(vec![Atom::Byte(b'-'), Atom::Rule(r), Atom::Rule(opt_frac)]);
                        if lo_inc || (-lo) > (mag_hi as f64) {
                            alts.push(vec![
                                Atom::Byte(b'-'),
                                Atom::Literal(mag_hi.to_string().into_bytes()),
                            ]);
                        }
                    } else if mag_lo == mag_hi && mag_lo > 0 && lo_inc {
                        alts.push(vec![
                            Atom::Byte(b'-'),
                            Atom::Literal(mag_lo.to_string().into_bytes()),
                        ]);
                    }
                }
            }
            (Some((lo, lo_inc)), None) => {
                let lo_int = lo.ceil() as i64;
                if lo >= 0.0 {
                    if !lo_inc && (lo_int as f64) == lo {
                        alts.push(vec![
                            Atom::Literal(lo_int.to_string().into_bytes()),
                            Atom::Rule(pos_frac),
                        ]);
                        let r = compile_int_min(&mut self.g, &format!("{name}_ge"), lo_int + 1);
                        alts.push(vec![Atom::Rule(r), Atom::Rule(opt_frac)]);
                    } else {
                        let r = compile_int_min(&mut self.g, &format!("{name}_ge"), lo_int);
                        alts.push(vec![Atom::Rule(r), Atom::Rule(opt_frac)]);
                    }
                } else {
                    let r = compile_int_min(&mut self.g, &format!("{name}_ge"), lo_int);
                    alts.push(vec![Atom::Rule(r), Atom::Rule(opt_frac)]);
                }
            }
            (None, Some((hi, hi_inc))) => {
                let hi_int = hi.floor() as i64;
                if hi >= 0.0 {
                    if hi_int > 0 {
                        let r = compile_int_max(&mut self.g, &format!("{name}_le"), hi_int - 1);
                        alts.push(vec![Atom::Rule(r), Atom::Rule(opt_frac)]);
                    } else {
                        let r = compile_int_max(&mut self.g, &format!("{name}_le"), -1);
                        alts.push(vec![Atom::Rule(r), Atom::Rule(opt_frac)]);
                    }
                    if hi_inc || (hi_int as f64) < hi {
                        alts.push(vec![Atom::Literal(hi_int.to_string().into_bytes())]);
                    }
                } else {
                    let r = compile_int_max(&mut self.g, &format!("{name}_le"), hi_int);
                    alts.push(vec![Atom::Rule(r), Atom::Rule(opt_frac)]);
                }
            }
            (None, None) => return Ok(self.generic_number),
        }

        if alts.is_empty() {
            return Err(GrammarError::InvalidSchema(format!(
                "{hint}: could not construct non-empty grammar for numeric bounds"
            )));
        }
        Ok(self.g.add_rule(name, alts))
    }

    fn compile_literal_value(&mut self, val: &Value, name: &str) -> RuleId {
        let bytes = serde_json::to_string(val).unwrap().into_bytes();
        self.g.add_rule(name, vec![vec![Atom::Literal(bytes)]])
    }
}

fn parse_opt_num(v: Option<&Value>, hint: &str, kw: &str) -> Result<Option<f64>, GrammarError> {
    let Some(val) = v else { return Ok(None) };
    let f = val
        .as_f64()
        .ok_or_else(|| GrammarError::InvalidSchema(format!("{hint}: '{kw}' must be a number")))?;
    if !f.is_finite() {
        return Err(GrammarError::InvalidSchema(format!(
            "{hint}: '{kw}' must be finite"
        )));
    }
    Ok(Some(f))
}

fn resolve_json_pointer(root: &Value, ptr: &str) -> Option<Value> {
    let rest = ptr.strip_prefix("#/")?;
    let mut cur = root;
    for raw_seg in rest.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&seg)?;
    }
    Some(cur.clone())
}
