# Dataset Protocol: kappa-mu-shadowed

The kappa-mu-shadowed dataset has **14,000,000 total samples** (14 regimes with 1,000,000 samples each).

## Split objective

The goal is to create non-overlapping splits for:

1. Full backbone training.
2. Full backbone validation.
3. NAS training and NAS validation.
4. OP estimation and curve plotting.

## Protocol

For each regime, apply:

- **50%** to backbone training.
- **20%** to backbone validation.
- **10%** to NAS pool.
- **Remaining 20%** to OP/curve evaluation.

Then split the NAS pool internally as:

- **80%** NAS train.
- **20%** NAS validation.

## Sample counts

### Global counts (14,000,000 total)

- Backbone train: **7,000,000**
- Backbone validation: **2,800,000**
- NAS pool: **1,400,000**
	- NAS train (80% of NAS pool): **1,120,000**
	- NAS validation (20% of NAS pool): **280,000**
- OP/curve evaluation: **2,800,000**

### Per-regime counts (1,000,000 each)

- Backbone train: **500,000**
- Backbone validation: **200,000**
- NAS pool: **100,000**
	- NAS train: **80,000**
	- NAS validation: **20,000**
- OP/curve evaluation: **200,000**

## Process steps

1. Load all 14 regimes.
2. For each regime, generate a seeded random permutation.
3. Slice the permuted rows into the fixed 50/20/10/20 blocks.
4. Split the 10% NAS block into 80/20 (train/validation).
5. Concatenate corresponding blocks from all regimes to form final datasets.

This preserves regime balance across all splits and ensures reproducibility when using the same random seed.

## Implementation reference

This protocol is implemented by the helper function
`load_data_all_and_prepare_protocol_splits` in `src/_helpers.py`.