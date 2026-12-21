// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental IVF_E8Q for float32 L2. See arXiv:2612.06162, sections 3 and 5.
use super::{
    bq::rotation::{apply_fast_rotation, fast_rotation_signs_len},
    quantizer::{
        Quantization, QuantizationMetadata, QuantizationType, Quantizer, QuantizerBuildParams,
        QuantizerMetadata, QuantizerStorage,
    },
    storage::{DistCalculator, VectorStore},
    transform::Transformer,
};
use crate::frag_reuse::FragReuseIndex;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, RecordBatch, UInt8Array, UInt64Array,
    cast::AsArray,
    types::{Float32Type, UInt8Type, UInt64Type},
};
use arrow_schema::{DataType, Field, SchemaRef};
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_core::{Error, ROW_ID, Result, deepsize::DeepSizeOf};
use lance_derive::async_trait;
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_linalg::distance::DistanceType;
use serde::{Deserialize, Serialize};
use std::{
    any::Any,
    ops::Range,
    sync::{Arc, OnceLock},
};

const CODE: &str = "_e8q_code";

/// Bits per eight-dimensional block. Use with VectorIndexParams::ivf_e8q.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, DeepSizeOf, PartialEq, Eq)]
pub enum Rate {
    Half,
    One,
}

impl Rate {
    fn book(self) -> &'static [[f32; 8]] {
        static HALF: OnceLock<Vec<[f32; 8]>> = OnceLock::new();
        static FULL: OnceLock<Vec<[f32; 8]>> = OnceLock::new();
        match self {
            Self::Half => HALF.get_or_init(|| {
                let mut words = Vec::with_capacity(16);
                for support in [[0, 1, 5, 6], [2, 3, 4, 7]] {
                    for mask in 0u32..16 {
                        if mask.count_ones().is_multiple_of(2) {
                            let mut word = [0.; 8];
                            for (j, i) in support.iter().enumerate() {
                                word[*i] = if mask & (1 << j) == 0 { 0.5 } else { -0.5 };
                            }
                            words.push(word);
                        }
                    }
                }
                words
            }),
            Self::One => FULL.get_or_init(|| {
                let mut words = Vec::with_capacity(256);
                for i in 0..8 {
                    for a in [-1., 1.] {
                        let mut axis = [0.; 8];
                        axis[i] = a;
                        words.push(axis);
                        for j in i + 1..8 {
                            for b in [-1., 1.] {
                                let mut pair = [0.; 8];
                                pair[i] = a * std::f32::consts::FRAC_1_SQRT_2;
                                pair[j] = b * std::f32::consts::FRAC_1_SQRT_2;
                                words.push(pair);
                            }
                        }
                    }
                }
                for mask in 0u32..256 {
                    if mask.count_ones().is_multiple_of(2) {
                        let value = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
                        words.push(std::array::from_fn(|i| {
                            if mask & (1 << i) == 0 { value } else { -value }
                        }));
                    }
                }
                words
            }),
        }
    }
}

/// Fixed rotation shared by the encoder and query path.
#[derive(Debug, Clone, Serialize, Deserialize, DeepSizeOf)]
pub struct E8Quantizer {
    pub dim: usize,
    pub rate: Rate,
    pub signs: Vec<u8>,
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

impl E8Quantizer {
    fn validate(&self, metric: DistanceType) -> Result<()> {
        if metric != DistanceType::L2
            || self.dim == 0
            || !self.dim.is_multiple_of(16)
            || self.dim > i32::MAX as usize
            || self.signs.len() != fast_rotation_signs_len(self.dim)
        {
            return Err(Error::invalid_input(format!(
                "IVF_E8Q requires L2, dimension divisible by 16 and matching rotation, got {metric:?}, dim {}, {} sign bytes",
                self.dim,
                self.signs.len()
            )));
        }
        Ok(())
    }
    fn encode(&self, x: &[f32], out: &mut Vec<u8>) {
        let norm = dot(x, x);
        let mut projection = 0.;
        let book = self.rate.book();
        let mut byte = 0;
        for (block, v) in x.as_chunks::<8>().0.iter().enumerate() {
            let mut best = f32::NEG_INFINITY;
            let mut code = 0;
            for (i, word) in book.iter().enumerate() {
                let score = dot(v, word);
                if score > best {
                    best = score;
                    code = i as u8;
                }
            }
            projection += best;
            match self.rate {
                Rate::One => out.push(code),
                Rate::Half if block % 2 == 0 => byte = code,
                Rate::Half => out.push(byte | code << 4),
            }
        }
        // The block normalization cancels in <q,c>/<x,c>.
        let scale = if projection > 0. {
            norm / projection
        } else {
            0.
        };
        out.extend(norm.to_le_bytes());
        out.extend(scale.to_le_bytes());
    }
}

impl QuantizerBuildParams for E8Quantizer {
    fn sample_size(&self) -> usize {
        0
    }
    fn is_precomputed(&self) -> bool {
        true
    }
    fn use_residual(_: DistanceType) -> bool {
        true
    }
}
impl From<E8Quantizer> for Quantizer {
    fn from(q: E8Quantizer) -> Self {
        Self::E8(q)
    }
}
impl TryFrom<Quantizer> for E8Quantizer {
    type Error = Error;
    fn try_from(q: Quantizer) -> Result<Self> {
        if let Quantizer::E8(q) = q {
            Ok(q)
        } else {
            Err(Error::index("expected E8Q"))
        }
    }
}
#[async_trait]
impl QuantizerMetadata for E8Quantizer {
    async fn load(_: &V1FileReader) -> Result<Self> {
        Err(Error::not_supported("IVF_E8Q requires V3"))
    }
}
impl Quantization for E8Quantizer {
    type BuildParams = Self;
    type Metadata = Self;
    type Storage = E8Storage;
    fn build(data: &dyn Array, metric: DistanceType, params: &Self) -> Result<Self> {
        params.validate(metric)?;
        let f = data
            .as_fixed_size_list_opt()
            .ok_or_else(|| Error::invalid_input("expected fixed size list"))?;
        if f.value_type() != DataType::Float32 || f.value_length() as usize != params.dim {
            return Err(Error::invalid_input(format!(
                "expected float32[{}], got {}",
                params.dim,
                f.data_type()
            )));
        }
        Ok(params.clone())
    }
    fn retrain(&mut self, _: &dyn Array) -> Result<()> {
        Ok(())
    }
    fn use_residual(_: DistanceType) -> bool {
        true
    }
    fn code_dim(&self) -> usize {
        8 + self.dim
            / match self.rate {
                Rate::Half => 16,
                Rate::One => 8,
            }
    }
    fn column(&self) -> &'static str {
        CODE
    }
    fn metadata_key() -> &'static str {
        "lance:e8q"
    }
    fn quantization_type() -> QuantizationType {
        QuantizationType::E8
    }
    fn metadata(&self, _: Option<QuantizationMetadata>) -> Self {
        self.clone()
    }
    fn from_metadata(m: &Self, metric: DistanceType) -> Result<Quantizer> {
        m.validate(metric)?;
        Ok(m.clone().into())
    }
    fn field(&self) -> Field {
        Field::new(
            CODE,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, true)),
                self.code_dim() as i32,
            ),
            false,
        )
    }
    fn quantize(&self, data: &dyn Array) -> Result<ArrayRef> {
        Self::build(data, DistanceType::L2, self)?;
        let f = data.as_fixed_size_list();
        let mut out = Vec::with_capacity(f.len() * self.code_dim());
        let mut rotated = vec![0.; self.dim];
        for x in f
            .values()
            .as_primitive::<Float32Type>()
            .values()
            .chunks_exact(self.dim)
        {
            apply_fast_rotation(x, &mut rotated, &self.signs);
            self.encode(&rotated, &mut out);
        }
        Ok(Arc::new(FixedSizeListArray::try_new_from_values(
            UInt8Array::from(out),
            self.code_dim() as i32,
        )?))
    }
}
#[derive(Debug)]
pub(crate) struct E8Transform(pub E8Quantizer, pub String);
impl Transformer for E8Transform {
    fn transform(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let input = batch
            .column_by_name(&self.1)
            .ok_or_else(|| Error::index(format!("missing {}", self.1)))?;
        Ok(batch
            .try_with_column(self.0.field(), self.0.quantize(input.as_ref())?)?
            .drop_column(&self.1)?)
    }
}

#[derive(Debug, Clone)]
pub struct E8Storage {
    batch: RecordBatch,
    meta: E8Quantizer,
    ids: UInt64Array,
    codes: UInt8Array,
}
impl DeepSizeOf for E8Storage {
    fn deep_size_of_children(&self, _: &mut lance_core::deepsize::Context) -> usize {
        self.batch.get_array_memory_size() + self.meta.signs.len()
    }
}
#[async_trait]
impl QuantizerStorage for E8Storage {
    type Metadata = E8Quantizer;
    fn try_from_batch(
        batch: RecordBatch,
        m: &E8Quantizer,
        metric: DistanceType,
        remap: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        m.validate(metric)?;
        if remap.is_some() {
            return Err(Error::not_supported("E8Q remapping"));
        }
        let ids = batch
            .column_by_name(ROW_ID)
            .and_then(|a| a.as_primitive_opt::<UInt64Type>())
            .ok_or_else(|| Error::index("missing E8Q row ids"))?
            .clone();
        let f = batch
            .column_by_name(CODE)
            .and_then(|a| a.as_fixed_size_list_opt())
            .ok_or_else(|| Error::index("missing E8Q codes"))?;
        if f.value_length() as usize != m.code_dim()
            || f.value_type() != DataType::UInt8
            || f.null_count() != 0
            || ids.null_count() != 0
        {
            return Err(Error::index("invalid E8Q code layout"));
        }
        let codes = f.values().as_primitive::<UInt8Type>().clone();
        Ok(Self {
            batch,
            meta: m.clone(),
            ids,
            codes,
        })
    }
    fn metadata(&self) -> &E8Quantizer {
        &self.meta
    }
    async fn load_partition(
        _: &V1FileReader,
        _: Range<usize>,
        _: DistanceType,
        _: &E8Quantizer,
        _: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        Err(Error::not_supported("IVF_E8Q requires V3"))
    }
}

pub struct E8Distance<'a> {
    store: &'a E8Storage,
    table: Vec<f32>,
    norm: f32,
}
fn scalar(x: &[u8]) -> f32 {
    f32::from_le_bytes([x[0], x[1], x[2], x[3]])
}
impl E8Storage {
    fn calculator(&self, rotated: &[f32]) -> E8Distance<'_> {
        let book = self.meta.rate.book();
        let mut table = Vec::with_capacity(book.len() * rotated.len() / 8);
        for block in rotated.as_chunks::<8>().0 {
            table.extend(book.iter().map(|w| dot(block, w)));
        }
        E8Distance {
            store: self,
            table,
            norm: dot(rotated, rotated),
        }
    }
    fn row(&self, id: u32) -> &[u8] {
        let width = self.meta.code_dim();
        let start = id as usize * width;
        &self.codes.values()[start..start + width]
    }
}
impl VectorStore for E8Storage {
    type DistanceCalculator<'a> = E8Distance<'a>;
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn schema(&self) -> &SchemaRef {
        self.batch.schema_ref()
    }
    fn to_batches(&self) -> Result<impl Iterator<Item = RecordBatch> + Send> {
        Ok(std::iter::once(self.batch.clone()))
    }
    fn len(&self) -> usize {
        self.ids.len()
    }
    fn distance_type(&self) -> DistanceType {
        DistanceType::L2
    }
    fn row_id(&self, id: u32) -> u64 {
        self.ids.value(id as usize)
    }
    fn row_ids(&self) -> impl Iterator<Item = &u64> {
        self.ids.values().iter()
    }
    fn row_ids_slice(&self) -> Option<&[u64]> {
        Some(self.ids.values())
    }
    fn append_batch(&self, _: RecordBatch, _: &str) -> Result<Self> {
        Err(Error::not_supported("IVF_E8Q append"))
    }
    fn dist_calculator(&self, query: ArrayRef, _: f32) -> E8Distance<'_> {
        let mut rotated = vec![0.; self.meta.dim];
        apply_fast_rotation(
            query.as_primitive::<Float32Type>().values(),
            &mut rotated,
            &self.meta.signs,
        );
        self.calculator(&rotated)
    }
    fn dist_calculator_from_id(&self, id: u32) -> E8Distance<'_> {
        let row = self.row(id);
        let (codes, tail) = row.split_at(row.len() - 8);
        let book = self.meta.rate.book();
        let length = (scalar(tail) / (self.meta.dim / 8) as f32).sqrt();
        let mut rotated = Vec::with_capacity(self.meta.dim);
        for &code in codes {
            if book.len() == 16 {
                rotated.extend(book[(code & 15) as usize]);
                rotated.extend(book[(code >> 4) as usize]);
            } else {
                rotated.extend(book[code as usize]);
            }
        }
        rotated.iter_mut().for_each(|v| *v *= length);
        self.calculator(&rotated)
    }
}
impl DistCalculator for E8Distance<'_> {
    fn distance(&self, id: u32) -> f32 {
        let row = self.store.row(id);
        let (codes, tail) = row.split_at(row.len() - 8);
        let ip: f32 = match self.store.meta.rate {
            Rate::One => codes
                .iter()
                .zip(self.table.as_chunks::<256>().0)
                .map(|(&c, t)| t[c as usize])
                .sum(),
            Rate::Half => codes
                .iter()
                .zip(self.table.as_chunks::<32>().0)
                .map(|(&c, t)| t[(c & 15) as usize] + t[16 + (c >> 4) as usize])
                .sum(),
        };
        self.norm + scalar(tail) - 2. * scalar(&tail[4..]) * ip
    }
    fn distance_all(&self, _: usize) -> Vec<f32> {
        (0..self.store.len())
            .map(|i| self.distance(i as u32))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Float32Array;
    use rstest::rstest;

    #[rstest]
    #[case::half(Rate::Half, 16, 9)]
    #[case::one(Rate::One, 256, 10)]
    fn packed_search(#[case] rate: Rate, #[case] count: usize, #[case] width: usize) {
        let words = rate.book();
        assert_eq!(words.len(), count);
        for (i, w) in words.iter().enumerate() {
            assert!((dot(w, w) - 1.).abs() < 1e-6);
            assert!(!words[..i].contains(w));
        }
        let codec = E8Quantizer {
            dim: 16,
            rate,
            signs: vec![0x59; fast_rotation_signs_len(16)],
        };
        assert_eq!(codec.code_dim(), width);
        let x: Vec<_> = (0..16).map(|i| i as f32 / 16.).collect();
        let mut values = vec![0.; 16];
        values.extend_from_slice(&x);
        values.extend(x.iter().map(|v| -v));
        let f = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 16).unwrap();
        let codes = codec.quantize(&f).unwrap();
        let batch = RecordBatch::try_from_iter([
            (
                ROW_ID,
                Arc::new(UInt64Array::from(vec![0, 1, 2])) as ArrayRef,
            ),
            (CODE, codes),
        ])
        .unwrap();
        let storage = E8Storage::try_from_batch(batch, &codec, DistanceType::L2, None).unwrap();
        let query = Arc::new(Float32Array::from(x.clone()));
        let scores = storage.dist_calculator(query, 0.).distance_all(1);
        let norm = dot(&x, &x);
        assert!((scores[0] - norm).abs() < 1e-5);
        assert!(scores[1].abs() < 1e-5);
        assert!((scores[2] - 4. * norm).abs() < 1e-5);
        let top = scores
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(top, 1, "recall@1 must be 1");
    }
}
