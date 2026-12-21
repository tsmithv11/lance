# Experimental IVF_E8Q

This fork adds a local Rust V3 IVF index for float32 squared-L2 search
over dimensions divisible by 16. See [the paper](https://arxiv.org/abs/2612.06162v2)
and [the native driver](src/bin/droid_ivf.rs).

```rust
use lance::index::{DatasetIndexExt, vector::VectorIndexParams};
use lance_index::{IndexType, vector::{bq::rotation::random_fast_rotation_signs,
    e8q::{E8Quantizer, Rate}, ivf::IvfBuildParams}};

async fn build(ds: &mut lance::Dataset) -> lance::Result<()> {
    let dim = 256;
    let q = E8Quantizer {
        dim,
        rate: Rate::Half, // or Rate::One
        signs: random_fast_rotation_signs(dim),
    };
    let params = VectorIndexParams::ivf_e8q(IvfBuildParams::new(128), q);
    ds.create_index(&["vector"], IndexType::Vector, Some("motion".into()),
                    &params, false).await?;
    Ok(())
}
```

Lance assigns IVF partitions, subtracts the centroid and applies the
same fast random rotation family as IVF_RQ. Each eight coordinates
select the maximum inner product over 240 unit roots plus 16 signed axes
or a 16-word even-parity block on complementary supports. Two half-rate
codes share one byte (low nibble first). Two little-endian f32 values
follow the packed bytes, squared residual norm and squared norm divided
by the residual's dot with the concatenated directions. Query scoring
uses per-list float lookup tables with the section 3.4 correction.
Database refinement reads the original vectors through the usual scanner.

This is a research format for disposable tables read by the same fork.
The V3 index header is IVF_E8Q and the auxiliary metadata key is lance:e8q.
The manifest uses a private runtime hint for codec settings. There is no
stable wire contract, Python binding, specialized FastScan kernel,
incremental maintenance, distributed build or HNSW support. Use fresh
local builds. Stock Lance cannot query these indexes.

Run `cargo test -p lance-index --lib vector::e8q::tests` for codec checks.
The [DROID experiment](https://github.com/tsmithv11/research-paper-experiments/tree/main/papers/2026-e8q/experiments/droid-native)
provides input preparation, measurement and full commands.
