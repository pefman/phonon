//! Safetensors directory reader: index → shards → mmap'd tensor slices.
//!
//! Layout of each shard file (the `safetensors` spec): a `u64` LE header
//! length, the header JSON (may be space-padded; offsets are relative to the
//! data region that starts at `8 + header_len`), then the tensor data.
//!
//! Only what the importer needs: name → shard/offset/len/dtype/shape, and
//! zero-copy byte slices out of the mmap.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use barepack_core::{BpError, Result};

const INDEX_FILE: &str = "model.safetensors.index.json";

/// The dtypes this importer understands (the union of what the real pack
/// carries; unknown names are a hard config error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    U8,
    BF16,
    F8E4M3,
    F32,
    I64,
}

pub fn dtype_name(d: Dtype) -> &'static str {
    match d {
        Dtype::U8 => "U8",
        Dtype::BF16 => "BF16",
        Dtype::F8E4M3 => "F8_E4M3",
        Dtype::F32 => "F32",
        Dtype::I64 => "I64",
    }
}

pub fn dtype_bytes(d: Dtype) -> usize {
    match d {
        Dtype::U8 | Dtype::F8E4M3 => 1,
        Dtype::BF16 => 2,
        Dtype::F32 => 4,
        Dtype::I64 => 8,
    }
}

pub fn dtype_from_name(s: &str) -> Result<Dtype> {
    match s {
        "U8" => Ok(Dtype::U8),
        "BF16" => Ok(Dtype::BF16),
        "F8_E4M3" => Ok(Dtype::F8E4M3),
        "F32" => Ok(Dtype::F32),
        "I64" => Ok(Dtype::I64),
        other => Err(BpError::Config(format!(
            "unknown safetensors dtype '{other}'"
        ))),
    }
}

/// One tensor's location inside the directory.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Shard file name (index `weight_map` value).
    pub shard: String,
    /// Byte offset into the shard's data region (after the header).
    pub offset: usize,
    /// Byte length of the tensor data.
    pub len: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

/// An opened safetensors directory: the index's weight map plus an mmap of
/// every referenced shard.
pub struct SafetensorsDir {
    tensors: BTreeMap<String, TensorInfo>,
    shards: BTreeMap<String, ShardData>,
}

impl std::fmt::Debug for SafetensorsDir {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafetensorsDir")
            .field("tensors", &self.tensors.len())
            .field("shards", &self.shards.keys().collect::<Vec<_>>())
            .finish()
    }
}

struct ShardData {
    mmap: Mmap,
    /// Byte offset where the data region begins (`8 + header_len`).
    data_start: usize,
}

impl SafetensorsDir {
    /// Open a directory: read `model.safetensors.index.json`, mmap every
    /// referenced shard, parse each shard header, and cross-check every
    /// tensor's shape × dtype size against its data extent.
    pub fn open(dir: &Path) -> Result<Self> {
        let index_path = dir.join(INDEX_FILE);
        let index_bytes = std::fs::read(&index_path).map_err(|e| {
            BpError::Config(format!("cannot read {}: {e}", index_path.display()))
        })?;
        let index: serde_json::Value = serde_json::from_slice(&index_bytes)?;
        let weight_map = index["weight_map"]
            .as_object()
            .ok_or_else(|| BpError::Config(format!("{INDEX_FILE}: missing weight_map")))?;

        // Which shards does the index reference?
        let mut shard_names: BTreeMap<&str, ()> = BTreeMap::new();
        let mut name_to_shard: BTreeMap<&str, &str> = BTreeMap::new();
        for (name, shard) in weight_map {
            let shard = shard
                .as_str()
                .ok_or_else(|| BpError::Config(format!("weight_map[{name}]: not a string")))?;
            shard_names.insert(shard, ());
            name_to_shard.insert(name.as_str(), shard);
        }

        // Open + parse every shard.
        let mut shards: BTreeMap<String, ShardData> = BTreeMap::new();
        let mut shard_tensors: BTreeMap<String, Vec<(String, TensorInfo)>> = BTreeMap::new();
        for shard_name in shard_names.keys() {
            let path = dir.join(shard_name);
            let file = File::open(&path)
                .map_err(|e| BpError::Config(format!("cannot open {}: {e}", path.display())))?;
            // SAFETY-free mmap: the file is read-only for us and stays mapped.
            let mmap = unsafe { Mmap::map(&file)? };
            if mmap.len() < 8 {
                return Err(BpError::Bounds {
                    what: format!("{shard_name}: file shorter than the 8-byte header length"),
                });
            }
            let header_len =
                u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_start = 8 + header_len;
            if data_start > mmap.len() {
                return Err(BpError::Bounds {
                    what: format!(
                        "{shard_name}: header_len {header_len} extends past EOF ({} B)",
                        mmap.len()
                    ),
                });
            }
            let header: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])?;
            let obj = header
                .as_object()
                .ok_or_else(|| BpError::Config(format!("{shard_name}: header is not an object")))?;

            let mut entries = Vec::new();
            for (name, entry) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = dtype_from_name(
                    entry["dtype"]
                        .as_str()
                        .ok_or_else(|| {
                            BpError::Config(format!("{shard_name}[{name}]: missing dtype"))
                        })?,
                )?;
                let shape: Vec<usize> = entry["shape"]
                    .as_array()
                    .ok_or_else(|| {
                        BpError::Config(format!("{shard_name}[{name}]: missing shape"))
                    })?
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .filter(|n| *n <= usize::MAX as u64)
                            .map(|n| n as usize)
                            .ok_or_else(|| {
                                BpError::Config(format!("{shard_name}[{name}]: bad shape entry"))
                            })
                    })
                    .collect::<Result<_>>()?;
                let offsets = entry["data_offsets"]
                    .as_array()
                    .ok_or_else(|| {
                        BpError::Config(format!("{shard_name}[{name}]: missing data_offsets"))
                    })?;
                if offsets.len() != 2 {
                    return Err(BpError::Config(format!(
                        "{shard_name}[{name}]: data_offsets must have 2 entries"
                    )));
                }
                let start = offsets[0]
                    .as_u64()
                    .ok_or_else(|| {
                        BpError::Config(format!("{shard_name}[{name}]: bad data_offsets start"))
                    })? as usize;
                let end = offsets[1]
                    .as_u64()
                    .ok_or_else(|| {
                        BpError::Config(format!("{shard_name}[{name}]: bad data_offsets end"))
                    })? as usize;
                let len = end
                    .checked_sub(start)
                    .ok_or_else(|| {
                        BpError::Bounds {
                            what: format!("{shard_name}[{name}]: data_offsets not ascending"),
                        }
                    })?;
                // Cross-check: shape product × dtype size must equal the extent.
                let elems: usize = shape.iter().product();
                if elems * dtype_bytes(dtype) != len {
                    return Err(BpError::Bounds {
                        what: format!(
                            "{shard_name}[{name}]: shape {shape:?} × {} B = {} ≠ extent {len} B",
                            dtype_bytes(dtype),
                            elems * dtype_bytes(dtype)
                        ),
                    });
                }
                if data_start + end > mmap.len() {
                    return Err(BpError::Bounds {
                        what: format!(
                            "{shard_name}[{name}]: data extent {end} past shard EOF ({} B)",
                            mmap.len()
                        ),
                    });
                }
                entries.push((
                    name.clone(),
                    TensorInfo {
                        shard: shard_name.to_string(),
                        offset: start,
                        len,
                        dtype,
                        shape,
                    },
                ));
            }
            shards.insert(
                shard_name.to_string(),
                ShardData {
                    mmap,
                    data_start,
                },
            );
            shard_tensors.insert(shard_name.to_string(), entries);
        }

        // Assemble the tensor map; every indexed name must exist in its shard.
        let mut tensors: BTreeMap<String, TensorInfo> = BTreeMap::new();
        for (name, shard) in name_to_shard {
            let entries = shard_tensors
                .get(shard)
                .ok_or_else(|| BpError::Config(format!("index maps '{name}' to unknown shard")))?;
            let info = entries
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, i)| i.clone())
                .ok_or_else(|| {
                    BpError::UnknownTensor(format!("{name} not present in shard {shard}"))
                })?;
            tensors.insert(name.to_string(), info);
        }

        Ok(Self { tensors, shards })
    }

    /// Every tensor name the index maps (sorted).
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// Metadata for one tensor, or [`BpError::UnknownTensor`].
    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| BpError::UnknownTensor(name.to_string()))
    }

    /// Zero-copy byte slice of one tensor's data (from the shard mmap).
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        let shard = self
            .shards
            .get(&info.shard)
            .ok_or_else(|| BpError::UnknownSection(info.shard.clone()))?;
        let start = shard.data_start + info.offset;
        let end = start + info.len;
        if end > shard.mmap.len() {
            return Err(BpError::Bounds {
                what: format!("{name}: data past shard EOF"),
            });
        }
        Ok(&shard.mmap[start..end])
    }

    /// Number of tensors in the index.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}