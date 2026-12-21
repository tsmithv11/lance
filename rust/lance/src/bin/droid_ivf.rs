// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Native IVF benchmark. Run inside the prepared DROID data directory.
use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator,
    cast::AsArray,
    types::{Float32Type, UInt64Type},
};
use lance::{
    Dataset,
    index::{DatasetIndexExt, DatasetIndexInternalExt, vector::VectorIndexParams},
};
use lance_arrow::FixedSizeListArrayExt;
use lance_index::{
    IndexType,
    metrics::NoOpMetricsCollector,
    vector::quantizer::Quantizer,
    vector::{
        bq::{RQBuildParams, builder::RabitQuantizer},
        e8q::{E8Quantizer, Rate},
        ivf::IvfBuildParams,
    },
};
use lance_linalg::distance::DistanceType;
use serde_json::json;
use std::{env, fs, io::Write, sync::Arc, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const D: usize = 256;

fn floats(path: &str) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if !bytes.len().is_multiple_of(D * 4) {
        return Err("invalid float input".into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

async fn create(uri: &str) -> Result<()> {
    let x = floats("base.bin")?;
    let mut batches = Vec::new();
    for chunk in x.chunks(D * 10000) {
        let v =
            FixedSizeListArray::try_new_from_values(Float32Array::from(chunk.to_vec()), D as i32)?;
        batches.push(RecordBatch::try_from_iter([(
            "vector",
            Arc::new(v) as ArrayRef,
        )])?);
    }
    let schema = batches[0].schema();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    Dataset::write(reader, uri, None).await?;
    Ok(())
}

async fn build(ds: &mut Dataset, method: &str) -> Result<()> {
    let centers = FixedSizeListArray::try_new_from_values(
        Float32Array::from(floats("centers.bin")?),
        D as i32,
    )?;
    let ivf = IvfBuildParams::try_with_centroids(128, Arc::new(centers))?;
    let signs = fs::read("signs.bin")?;
    let params = match method {
        "e8-half" | "e8-one" => VectorIndexParams::ivf_e8q(
            ivf,
            E8Quantizer {
                dim: D,
                rate: if method == "e8-half" {
                    Rate::Half
                } else {
                    Rate::One
                },
                signs,
            },
        ),
        "rq1" | "rq2" | "rq5" => {
            let bits = method[2..].parse()?;
            let mut rq = RQBuildParams::new(bits);
            let mut rotation = RabitQuantizer::new::<Float32Type>(bits, D as i32)
                .metadata_ref()
                .clone();
            rotation.fast_rotation_signs = Some(signs);
            rq.rotation = Some(rotation);
            VectorIndexParams::with_ivf_rq_params(DistanceType::L2, ivf, rq)
        }
        _ => return Err("unknown codec".into()),
    };
    let start = Instant::now();
    let idx = ds
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("motion".into()),
            &params,
            true,
        )
        .await?;
    let elapsed = start.elapsed().as_secs_f64();
    let index = ds
        .open_vector_index("vector", &idx.uuid, &NoOpMetricsCollector)
        .await?;
    let centers = index
        .ivf_model()
        .centroids_array()
        .ok_or("missing centroids")?;
    if centers
        .values()
        .as_primitive::<Float32Type>()
        .values()
        .as_ref()
        != floats("centers.bin")?.as_slice()
    {
        return Err("Lance changed the shared centroids".into());
    }
    let signs = fs::read("signs.bin")?;
    match index.quantizer() {
        Quantizer::E8(q)
            if q.signs == signs
                && matches!(
                    (method, q.rate),
                    ("e8-half", Rate::Half) | ("e8-one", Rate::One)
                ) => {}
        Quantizer::Rabit(q)
            if format!("rq{}", q.num_bits()) == method
                && q.metadata_ref().fast_rotation_signs.as_ref() == Some(&signs) => {}
        _ => return Err("wrong quantizer or rotation".into()),
    }
    let sizes: Vec<_> = (0..128).map(|i| index.partition_size(i)).collect();
    writeln!(
        std::io::stdout().lock(),
        "{}",
        json!({"uuid":idx.uuid.to_string(),"build_s":elapsed,"version":ds.version().version,"sizes":sizes})
    )?;
    Ok(())
}

async fn query(ds: &Dataset, probes: usize, factor: u32) -> Result<()> {
    let q = floats("query.bin")?;
    let truth = fs::read("truth.bin")?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b))
        .collect::<Vec<_>>();
    let queries = q
        .as_chunks::<D>()
        .0
        .iter()
        .map(|x| Float32Array::from(x.to_vec()))
        .collect::<Vec<_>>();
    if queries.len() != 100 || truth.len() != 1000 {
        return Err("expected 100 queries and top-10 truth".into());
    }
    let scanner = |key: &Float32Array| -> lance::Result<_> {
        let mut scan = ds.scan();
        scan.project::<&str>(&[])?
            .with_row_id()
            .nearest("vector", key, 10)?
            .nprobes(probes);
        if factor > 1 {
            scan.refine(factor);
        }
        Ok(scan)
    };
    let plan = scanner(&queries[0])?.explain_plan(false).await?;
    if !plan.to_ascii_uppercase().contains("IVF") {
        return Err(format!("expected IVF plan: {plan}").into());
    }
    for pass in 0..2 {
        let mut times = Vec::with_capacity(queries.len());
        let mut hits = 0;
        let before = ds.io_stats_snapshot();
        for (i, key) in queries.iter().enumerate() {
            let start = Instant::now();
            let batch = scanner(key)?.try_into_batch().await?;
            let ids = batch
                .column_by_name("_rowid")
                .ok_or("missing row id")?
                .as_primitive::<UInt64Type>()
                .values();
            times.push(start.elapsed().as_secs_f64() * 1000.);
            if ids.len() != 10 || ids.iter().enumerate().any(|(j, id)| ids[..j].contains(id)) {
                return Err("invalid top ten".into());
            }
            hits += ids
                .iter()
                .filter(|id| truth[i * 10..i * 10 + 10].contains(id))
                .count();
        }
        let after = ds.io_stats_snapshot();
        times.sort_by(f64::total_cmp);
        let cache = ds.session().index_cache_stats().await;
        writeln!(
            std::io::stdout().lock(),
            "{}",
            json!({"pass":pass,"recall":hits as f64/1000.,"p50_ms":(times[49]+times[50])/2.,"p95_ms":times[94],"qps":100000./times.iter().sum::<f64>(),"read_bytes":after.read_bytes-before.read_bytes,"read_ops":after.read_iops-before.read_iops,"cache_bytes":cache.size_bytes})
        )?;
    }
    Ok(())
}

#[tokio::main(worker_threads = 4)]
async fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    let uri = args.get(1).ok_or("expected dataset URI")?;
    match args.get(2).map(String::as_str) {
        Some("create") => create(uri).await,
        Some("build") if args.len() == 4 => build(&mut Dataset::open(uri).await?, &args[3]).await,
        Some("query") if args.len() == 5 => {
            query(
                &Dataset::open(uri).await?,
                args[3].parse()?,
                args[4].parse()?,
            )
            .await
        }
        _ => Err("expected create, build METHOD or query PROBES FACTOR".into()),
    }
}
