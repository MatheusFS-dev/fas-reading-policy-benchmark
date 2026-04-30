import numpy as np
import scipy
from pathlib import Path

DEFAULT_DATASET_ROOT_PATH = "/media/matheus/SSD-2/matheus/datasets/FluiDRA/kappa-mu_shadowed"

def log_print(function_name: str, message: str) -> None:
    """Print a standardized log line.

    Args:
        function_name (str): Function or block identifier that emits the
            message. If this name changes, log filtering by source function
            changes accordingly. Keeping stable names improves greppability
            across runs.
        message (str): Human-readable message body. If this text is verbose,
            console output grows proportionally; concise messages reduce noise
            during large studies.

    Returns:
        None: Writes one formatted line to stdout.

    Raises:
        OSError: If stdout write fails.

    Examples:
        >>> log_print("split_rr_half", "Loaded dataset split")
    """
    print(f"[{Path(__file__).stem}:{function_name}] {message}")


# ———————————————————————————————————————————————————————————————————————————— #
#                               Raw Data Loaders                               #
# ———————————————————————————————————————————————————————————————————————————— #
def load_raw_rr(common_path: str = None):
    """Load baseline Rayleigh and Rician channel datasets.

    This function reads two ``R_simulated`` matrices from MATLAB files,
    transposes each matrix to align samples on axis 0, and converts envelope
    values to SNR-like values by squaring each element.

    Args:
        common_path (str | None): Base directory that contains the
            ``kappa0_m50`` and ``kappa5_m50`` folders.
            If a non-empty path is provided, that path is used directly.
            If ``None``, ``DEFAULT_DATASET_ROOT_PATH`` is used.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            A tuple ``(kappa0_mu1_m50, kappa5_mu1_m50)`` where each array is
            2D and organized as ``(n_samples, n_ports)``.

    Raises:
        FileNotFoundError: If any expected ``.mat`` file does not exist.
        KeyError: If the ``R_simulated`` key is missing in a file.
        OSError: If SciPy cannot read a dataset file.
    """

    if common_path is None:
        common_path = DEFAULT_DATASET_ROOT_PATH

    # Load Rayleigh data (k->0, mu=1, m->inf)
    kappa0_mu1_m50 = scipy.io.loadmat(
        f"{common_path}/kappa0_m50/FAS_kappa0.00_mu1_m50_W1.00_N100_NS1000000.mat"
    )["R_simulated"]

    # Load Rician data (k=K, mu=1, m->inf)
    kappa5_mu1_m50 = scipy.io.loadmat(
        f"{common_path}/kappa5_m50/FAS_kappa5.00_mu1_m50_W1.00_N100_NS1000000.mat"
    )["R_simulated"]

    # # Load Rician Shadowed data (k=K, mu=1, m=M)
    # kappa5_mu1_m2 = scipy.io.loadmat(
    #     f"{common_path}/kappa5_m2/FAS_kappa5.00_mu1_m2_W1.00_N100_NS1000000.mat"
    # )["R_simulated"]

    # Invert lines and columns
    kappa0_mu1_m50 = kappa0_mu1_m50.T
    kappa5_mu1_m50 = kappa5_mu1_m50.T
    # kappa5_mu1_m2 = kappa5_mu1_m2.T

    # R_simulated is the envelope, we need the SNR
    kappa0_mu1_m50 = np.power(kappa0_mu1_m50, 2)
    kappa5_mu1_m50 = np.power(kappa5_mu1_m50, 2)
    # kappa5_mu1_m2 = np.power(kappa5_mu1_m2, 2)

    return (
        kappa0_mu1_m50,
        kappa5_mu1_m50,
    )  # kappa5_mu1_m2


def load_raw_kms(common_path: str = None):
    """Load all kappa-mu shadowed datasets used in OP studies.

    The function loads 14 ``SNR_events`` matrices that cover multiple
    combinations of ``kappa``, ``mu``, and ``m`` parameters.

    Args:
        common_path (str | None): Base directory used to resolve all
            ``SNR_events`` file paths.
            If a non-empty path is provided, that path is used directly.
            If ``None``, ``DEFAULT_DATASET_ROOT_PATH`` is used.

    Returns:
        tuple[np.ndarray, ...]:
            Fourteen 2D arrays in a fixed order:
            ``(kappa0_mu1_m0, kappa0_mu1_m2, kappa0_mu1_m50, kappa0_mu2_m50,
            kappa0_mu5_m50, kappa5_mu1_m0, kappa5_mu1_m2, kappa5_mu1_m50,
            kappa5_mu2_m0, kappa5_mu2_m2, kappa5_mu2_m50, kappa5_mu5_m0,
            kappa5_mu5_m2, kappa5_mu5_m50)``.

    Raises:
        FileNotFoundError: If any expected ``.mat`` file does not exist.
        KeyError: If the ``SNR_events`` key is missing in a file.
        OSError: If SciPy cannot read a dataset file.
    """

    if common_path is None:
        common_path = DEFAULT_DATASET_ROOT_PATH

    kappa0_mu1_m0 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa1.0e-16_mu1.0_m0.0.mat"
    )["SNR_events"]
    kappa0_mu1_m2 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa1.0e-16_mu1.0_m2.0.mat"
    )["SNR_events"]
    kappa0_mu1_m50 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa1.0e-16_mu1.0_m50.0.mat"
    )["SNR_events"]
    kappa0_mu2_m50 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa1.0e-16_mu2.0_m50.0.mat"
    )["SNR_events"]
    kappa0_mu5_m50 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa1.0e-16_mu5.0_m50.0.mat"
    )["SNR_events"]
    kappa5_mu1_m0 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa5.0e+00_mu1.0_m0.0.mat"
    )["SNR_events"]
    kappa5_mu1_m2 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa5.0e+00_mu1.0_m2.0.mat"
    )["SNR_events"]
    kappa5_mu1_m50 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa5.0e+00_mu1.0_m50.0.mat"
    )["SNR_events"]
    kappa5_mu2_m0 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa5.0e+00_mu2.0_m0.0.mat"
    )["SNR_events"]
    kappa5_mu2_m2 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa5.0e+00_mu2.0_m2.0.mat"
    )["SNR_events"]
    kappa5_mu2_m50 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa5.0e+00_mu2.0_m50.0.mat"
    )["SNR_events"]
    kappa5_mu5_m0 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa5.0e+00_mu5.0_m0.0.mat"
    )["SNR_events"]
    kappa5_mu5_m2 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa5.0e+00_mu5.0_m2.0.mat"
    )["SNR_events"]
    kappa5_mu5_m50 = scipy.io.loadmat(
        f"{common_path}/SNR_events_W1.0_U1_N100_kappa5.0e+00_mu5.0_m50.0.mat"
    )["SNR_events"]

    return (
        kappa0_mu1_m0,
        kappa0_mu1_m2,
        kappa0_mu1_m50,
        kappa0_mu2_m50,
        kappa0_mu5_m50,
        kappa5_mu1_m0,
        kappa5_mu1_m2,
        kappa5_mu1_m50,
        kappa5_mu2_m0,
        kappa5_mu2_m2,
        kappa5_mu2_m50,
        kappa5_mu5_m0,
        kappa5_mu5_m2,
        kappa5_mu5_m50,
    )


# ———————————————————————————————————————————————————————————————————————————— #
#                           Training Dataset Loaders                           #
# ———————————————————————————————————————————————————————————————————————————— #
def split_rr_half(
    common_path: str = None,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Load Rayleigh/Rician data and split into contiguous train/test halves.

    This helper reproduces the same baseline preprocessing used in the DNN NAS
    scripts and then creates a deterministic split with seeded permutation:
    - For each regime, samples are shuffled by a seed-controlled RNG.
    - The first half of each shuffled regime is assigned to train.
    - The second half of each shuffled regime is assigned to test.
    - Train and test subsets from both regimes are concatenated independently.

    Args:
        common_path (str | None): Base path forwarded to ``load_data``.
            If ``None``, the default dataset root configured in ``load_data``
            is used. If a custom path is provided, files are read from that
            location.
        seed (int): Seed used to initialize ``numpy.random.default_rng``.
            If fixed, the split is reproducible. If changed, train/test
            membership changes accordingly.
        verbose (bool): Controls console logging for this split.
            If ``True``, the function prints shape summaries using
            ``[script:function]`` formatted logs. If ``False``, it runs
            silently and avoids additional stdout overhead.

    Returns:
        tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
            ``(train_dataset, test_parts)`` where ``train_dataset`` is
            ``np.float32`` with shape ``(n_train_total, n_ports)`` and
            ``test_parts`` is ``(kappa0_test, kappa5_test)`` with each array
            cast to ``np.float32``.

    Raises:
        FileNotFoundError: If expected dataset files are not found.
        KeyError: If expected MATLAB keys are not present.
        OSError: If files cannot be read.

    Examples:
        >>> train_dataset, test_parts = split_rr_half(seed=938)
        >>> train_dataset.shape[1] == test_parts[0].shape[1] == test_parts[1].shape[1]
        True
    """
    kappa0_mu1_m50, kappa5_mu1_m50 = load_raw_rr(common_path=common_path)
    rng = np.random.default_rng(seed)

    # Shuffle each regime independently to keep class balance while ensuring
    # the split is reproducible for a given seed value.
    kappa0_mu1_m50 = kappa0_mu1_m50[rng.permutation(kappa0_mu1_m50.shape[0])]
    kappa5_mu1_m50 = kappa5_mu1_m50[rng.permutation(kappa5_mu1_m50.shape[0])]

    # Split each regime independently to preserve balanced contribution from
    # both propagation conditions in train and test datasets.
    kappa0_split = kappa0_mu1_m50.shape[0] // 2
    kappa5_split = kappa5_mu1_m50.shape[0] // 2

    kappa0_train = kappa0_mu1_m50[:kappa0_split, :]
    kappa0_test = kappa0_mu1_m50[kappa0_split:, :]

    kappa5_train = kappa5_mu1_m50[:kappa5_split, :]
    kappa5_test = kappa5_mu1_m50[kappa5_split:, :]

    train_dataset = np.concatenate((kappa0_train, kappa5_train), axis=0).astype(np.float32)
    kappa0_test = kappa0_test.astype(np.float32)
    kappa5_test = kappa5_test.astype(np.float32)
    test_parts = (kappa0_test, kappa5_test)

    if verbose:
        test_total_rows = int(kappa0_test.shape[0] + kappa5_test.shape[0])
        log_print("split_rr_half", f"Train dataset shape: {train_dataset.shape}")
        log_print("split_rr_half", f"Test dataset parts: {len(test_parts)}")
        log_print("split_rr_half", f"Total test samples across parts: {test_total_rows}")

    return train_dataset, test_parts


def split_kms_ratio(
    common_path: str = None,
    seed: int = 0,
    train_ratio: float = 0.1,
    test_ratio: float = 0.9,
    verbose: bool = True,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Load all datasets, split each one, and build concatenated train/test sets.

    Args:
        common_path (str | None): Base directory used by ``load_data_all`` to locate ``.mat`` files.
            If ``None``, ``load_data_all`` uses its own default base path.
            If a valid string path is provided, all files are loaded from that custom location,
            which is useful when running on a different machine or dataset mount point.
        seed (int): Seed used to initialize ``numpy.random.default_rng``.
            A fixed value produces deterministic permutations and reproducible train/test splits.
            Changing this value changes the sampled subsets for
            every dataset, which may change downstream model performance.
        train_ratio (float): Fraction of each per-regime dataset assigned to the
            training split. If this is increased, each regime contributes more
            samples to ``train_dataset`` and fewer to ``test_dataset``.
            If this is decreased, the opposite happens. Must satisfy
            ``0.0 < train_ratio < 1.0``.
        test_ratio (float): Fraction of each per-regime dataset assigned to the
            testing split. If this is increased, each regime contributes more
            samples to ``test_dataset`` and fewer to ``train_dataset``.
            If this is decreased, the opposite happens. Must satisfy
            ``0.0 < test_ratio < 1.0`` and ``train_ratio + test_ratio == 1``
            within a small numerical tolerance.
        verbose (bool): Controls console logging for this split.
            If ``True``, the function prints dataset summary lines in the
            ``[script:function]`` format. If ``False``, no logging lines are
            emitted.

        Returns:
                tuple[np.ndarray, tuple[np.ndarray, ...]]:
                        ``(train_dataset, test_parts)`` where:
                        - ``train_dataset`` is the concatenation of all 14 training subsets
                            with shape ``(n_train_total, n_ports)``.
                        - ``test_parts`` contains 14 arrays in the same regime order as
                            ``load_raw_kms``.

    Raises:
        FileNotFoundError: If any ``.mat`` file path is invalid or missing.
        KeyError: If expected ``SNR_events`` key is missing in any loaded ``.mat`` file.
        ValueError: If any subset is empty and cannot be split, or if the
            provided ratios are invalid/inconsistent.

    Examples:
        >>> train_dataset, test_parts = split_kms_ratio(
        ...     seed=938,
        ...     train_ratio=0.2,
        ...     test_ratio=0.8,
        ... )
        >>> len(test_parts)
        14
        >>> train_dataset.shape[1]  # number of ports/features
        100
    """
    # Validate split configuration early so downstream splitting logic can
    # assume consistent, non-degenerate ratios.
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in the open interval (0, 1).")
    if not (0.0 < test_ratio < 1.0):
        raise ValueError("test_ratio must be in the open interval (0, 1).")
    if not np.isclose(train_ratio + test_ratio, 1.0, atol=1e-8):
        raise ValueError("train_ratio + test_ratio must be equal to 1.0.")

    # Use a dedicated RNG so split reproducibility depends only on the provided seed.
    rng = np.random.default_rng(seed)

    (
        kappa0_mu1_m0,
        kappa0_mu1_m2,
        kappa0_mu1_m50,
        kappa0_mu2_m50,
        kappa0_mu5_m50,
        kappa5_mu1_m0,
        kappa5_mu1_m2,
        kappa5_mu1_m50,
        kappa5_mu2_m0,
        kappa5_mu2_m2,
        kappa5_mu2_m50,
        kappa5_mu5_m0,
        kappa5_mu5_m2,
        kappa5_mu5_m50,
    ) = load_raw_kms(common_path=common_path)

    # Apply the same user-configured split policy to each subset independently to preserve
    # the original per-distribution balancing strategy before concatenation.
    def split_subset(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split one subset into train and test partitions using seeded permutation.

        Args:
            data (np.ndarray): Input subset with samples on axis 0.

        Returns:
            tuple[np.ndarray, np.ndarray]: ``(train_subset, test_subset)``.

        Raises:
            ValueError: If ``data`` is empty.
        """
        if data.shape[0] == 0:
            raise ValueError("Cannot split an empty subset.")

        permutation = rng.permutation(data.shape[0])
        # Convert ratios into per-subset sample counts while ensuring both
        # splits contain at least one sample for non-empty subsets.
        n_test = int(test_ratio * data.shape[0])
        n_test = max(1, min(n_test, data.shape[0] - 1))
        test_subset = data[permutation[:n_test]]
        train_subset = data[permutation[n_test:]]
        return train_subset, test_subset

    # ————————————— Split each regime using configured train/test ratios ————————————— #
    kappa0_mu1_m0, kappa0_mu1_m0_test = split_subset(kappa0_mu1_m0)
    kappa0_mu1_m2, kappa0_mu1_m2_test = split_subset(kappa0_mu1_m2)
    kappa0_mu1_m50, kappa0_mu1_m50_test = split_subset(kappa0_mu1_m50)
    kappa0_mu2_m50, kappa0_mu2_m50_test = split_subset(kappa0_mu2_m50)
    kappa0_mu5_m50, kappa0_mu5_m50_test = split_subset(kappa0_mu5_m50)
    kappa5_mu1_m0, kappa5_mu1_m0_test = split_subset(kappa5_mu1_m0)
    kappa5_mu1_m2, kappa5_mu1_m2_test = split_subset(kappa5_mu1_m2)
    kappa5_mu1_m50, kappa5_mu1_m50_test = split_subset(kappa5_mu1_m50)
    kappa5_mu2_m0, kappa5_mu2_m0_test = split_subset(kappa5_mu2_m0)
    kappa5_mu2_m2, kappa5_mu2_m2_test = split_subset(kappa5_mu2_m2)
    kappa5_mu2_m50, kappa5_mu2_m50_test = split_subset(kappa5_mu2_m50)
    kappa5_mu5_m0, kappa5_mu5_m0_test = split_subset(kappa5_mu5_m0)
    kappa5_mu5_m2, kappa5_mu5_m2_test = split_subset(kappa5_mu5_m2)
    kappa5_mu5_m50, kappa5_mu5_m50_test = split_subset(kappa5_mu5_m50)

    # ————————————— Concatenate all training subsamples along axis=0 ————————————— #
    train_dataset = np.concatenate(
        [
            kappa0_mu1_m0,
            kappa0_mu1_m2,
            kappa0_mu1_m50,
            kappa0_mu2_m50,
            kappa0_mu5_m50,
            kappa5_mu1_m0,
            kappa5_mu1_m2,
            kappa5_mu1_m50,
            kappa5_mu2_m0,
            kappa5_mu2_m2,
            kappa5_mu2_m50,
            kappa5_mu5_m0,
            kappa5_mu5_m2,
            kappa5_mu5_m50,
        ],
        axis=0,
    )

    # Keep test subsets separated by regime/channel for downstream analyses
    # that need per-channel evaluation.
    test_parts = (
        kappa0_mu1_m0_test,
        kappa0_mu1_m2_test,
        kappa0_mu1_m50_test,
        kappa0_mu2_m50_test,
        kappa0_mu5_m50_test,
        kappa5_mu1_m0_test,
        kappa5_mu1_m2_test,
        kappa5_mu1_m50_test,
        kappa5_mu2_m0_test,
        kappa5_mu2_m2_test,
        kappa5_mu2_m50_test,
        kappa5_mu5_m0_test,
        kappa5_mu5_m2_test,
        kappa5_mu5_m50_test,
    )
    test_total_rows = sum(part.shape[0] for part in test_parts)

    if verbose:
        log_print("split_kms_ratio", f"Train dataset shape: {train_dataset.shape}")
        log_print("split_kms_ratio", f"Test dataset parts: {len(test_parts)}")
        log_print("split_kms_ratio", f"Total test samples across parts: {test_total_rows}")
    return train_dataset, test_parts


def split_kms_50_20_10_20_protocol(
    common_path: str = None,
    seed: int = 0,
    nas_train_ratio_within_nas: float = 0.8,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Prepare kappa-mu-shadowed splits following the fixed training protocol.

    The protocol is applied independently to each of the 14 channel-regime subsets,
    then each split is concatenated across regimes to preserve the original
    distribution balancing strategy:

    - 50% for full-backbone training.
    - 20% for full-backbone validation.
    - 10% reserved for NAS, internally split into NAS train/validation.
    - Remaining samples (typically ~20%) for OP estimation and curve plotting.

    Args:
        common_path (str | None): Base directory used by ``load_data_all`` to locate
            ``.mat`` files. If ``None``, the default project dataset path is used.
            If a valid custom path is provided, all subsets are loaded from that
            location, which is useful on different machines or mounts.
        seed (int): Seed used to initialize ``numpy.random.default_rng``. A fixed
            value makes all split assignments deterministic and reproducible.
            Changing the seed changes which rows are assigned to each split.
        nas_train_ratio_within_nas (float): Fraction of the NAS 10% pool assigned
            to NAS training. If ``0.8`` (default), the NAS pool is split 80/20 into
            NAS train/validation. Increasing this value allocates more NAS samples to
            model fitting and fewer to NAS validation, which can reduce validation
            stability. Decreasing it does the opposite, improving validation stability
            but reducing NAS training data. Must satisfy ``0.0 < ratio < 1.0``.
        verbose (bool): Controls console logging for generated split summaries.
            If ``True``, summary lines are printed using the
            ``[script:function]`` format. If ``False``, the function runs
            silently.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
            ``(backbone_train, backbone_val, nas_train, nas_val, op_eval_parts)``
            where the first four arrays are concatenated across all regimes and
            ``op_eval_parts`` contains per-regime OP-evaluation arrays in the
            same order as ``load_raw_kms``.

    Raises:
        FileNotFoundError: If any required dataset file does not exist.
        KeyError: If any loaded MATLAB file misses the expected ``SNR_events`` key.
        ValueError: If ``nas_train_ratio_within_nas`` is invalid, if a subset is
            empty, or if a subset is too small to honor all non-empty protocol parts.

    Examples:
        >>> backbone_train, backbone_val, nas_train, nas_val, op_eval_parts = (
        ...     split_kms_50_20_10_20_protocol(seed=938)
        ... )
        >>> len(op_eval_parts)
        14
        >>> backbone_train.shape[1]
        100
    """
    # Validate NAS split ratio up front so the split math can assume sane bounds.
    if not (0.0 < nas_train_ratio_within_nas < 1.0):
        raise ValueError("nas_train_ratio_within_nas must be in the open interval (0, 1).")

    rng = np.random.default_rng(seed)

    subsets = load_raw_kms(common_path=common_path)

    backbone_train_parts = []
    backbone_val_parts = []
    nas_train_parts = []
    nas_val_parts = []
    op_eval_parts = []

    # Split each regime independently to keep per-regime representation balanced
    # in all downstream datasets after concatenation.
    for subset in subsets:
        n_samples = subset.shape[0]
        if n_samples == 0:
            raise ValueError("Cannot split an empty subset.")

        n_backbone_train = int(0.50 * n_samples)
        n_backbone_val = int(0.20 * n_samples)
        n_nas_pool = int(0.10 * n_samples)

        # Reserve the remainder for OP/curve plotting so all rows are assigned exactly once,
        # even when integer truncation creates small rounding differences.
        n_op_eval = n_samples - (n_backbone_train + n_backbone_val + n_nas_pool)

        # The protocol requires all parts to be non-empty; this guards tiny subsets.
        if min(n_backbone_train, n_backbone_val, n_nas_pool, n_op_eval) <= 0:
            raise ValueError("Subset is too small to apply the 50/20/10/20 protocol with non-empty splits.")

        n_nas_train = int(n_nas_pool * nas_train_ratio_within_nas)
        n_nas_val = n_nas_pool - n_nas_train
        if min(n_nas_train, n_nas_val) <= 0:
            raise ValueError(
                "nas_train_ratio_within_nas produces an empty NAS train or NAS validation split."
            )

        permutation = rng.permutation(n_samples)
        train_end = n_backbone_train
        val_end = train_end + n_backbone_val
        nas_end = val_end + n_nas_pool

        backbone_train_subset = subset[permutation[:train_end]]
        backbone_val_subset = subset[permutation[train_end:val_end]]
        nas_pool_subset = subset[permutation[val_end:nas_end]]
        op_eval_subset = subset[permutation[nas_end:]]

        nas_train_end = n_nas_train
        nas_train_subset = nas_pool_subset[:nas_train_end]
        nas_val_subset = nas_pool_subset[nas_train_end:]

        backbone_train_parts.append(backbone_train_subset)
        backbone_val_parts.append(backbone_val_subset)
        nas_train_parts.append(nas_train_subset)
        nas_val_parts.append(nas_val_subset)
        op_eval_parts.append(op_eval_subset)

    backbone_train = np.concatenate(backbone_train_parts, axis=0)
    backbone_val = np.concatenate(backbone_val_parts, axis=0)
    nas_train = np.concatenate(nas_train_parts, axis=0)
    nas_val = np.concatenate(nas_val_parts, axis=0)
    op_eval_total_rows = sum(part.shape[0] for part in op_eval_parts)

    if verbose:
        log_print(
            "split_kms_50_20_10_20_protocol",
            f"Backbone train dataset shape: {backbone_train.shape}",
        )
        log_print(
            "split_kms_50_20_10_20_protocol",
            f"Backbone validation dataset shape: {backbone_val.shape}",
        )
        log_print("split_kms_50_20_10_20_protocol", f"NAS train dataset shape: {nas_train.shape}")
        log_print(
            "split_kms_50_20_10_20_protocol",
            f"NAS validation dataset shape: {nas_val.shape}",
        )
        log_print("split_kms_50_20_10_20_protocol", f"OP/curve dataset parts: {len(op_eval_parts)}")
        log_print(
            "split_kms_50_20_10_20_protocol",
            f"Total OP/curve samples across parts: {op_eval_total_rows}",
        )

    return backbone_train, backbone_val, nas_train, nas_val, tuple(op_eval_parts)


# ———————————————————————————————————————————————————————————————————————————— #
#                       Observed Ports Sampling and Utils                      #
# ———————————————————————————————————————————————————————————————————————————— #
def get_random_observed_ports(
    sinr_data: np.ndarray,
    num_observed_ports: int,
    total_ports: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Select uniformly random distinct observed ports from a full SINR matrix.

    The sampling is performed without replacement so every selected index is unique.
    All index combinations of size ``num_observed_ports`` are equiprobable under
    ``numpy.random.Generator.choice(..., replace=False)``.

    Args:
        sinr_data (np.ndarray): Full SINR matrix with shape
            ``(n_samples, total_ports)``.
        num_observed_ports (int): Number of ports to sample and observe.
            If this value is higher, more channel information is available
            to downstream OP estimators at the cost of observing more ports.
            If this value is lower, sensing cost is reduced but observed-only
            OP can degrade because fewer ports are probed.
        total_ports (int): Total number of candidate ports represented in
            ``sinr_data``.
        rng (np.random.Generator): Random number generator used to sample
            unique indices. Passing a generator with a fixed seed enables
            reproducible selections; passing a fresh/unseeded generator yields
            non-deterministic samples.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            ``(observed_sinr, observed_indices)`` where:
            - ``observed_sinr`` has shape ``(n_samples, num_observed_ports)``.
            - ``observed_indices`` contains sorted sampled column indices.

    Raises:
        ValueError: If ``num_observed_ports`` is not in ``[1, total_ports]``.
        ValueError: If ``sinr_data`` does not have ``total_ports`` columns.

    Examples:
        >>> rng = np.random.default_rng(111)
        >>> sample = np.arange(20, dtype=float).reshape(2, 10)
        >>> observed, idxs = get_random_observed_ports(sample, 3, 10, rng)
        >>> observed.shape
        (2, 3)
    """
    # Validate input dimensions early to fail fast with a clear message.
    if sinr_data.ndim != 2 or sinr_data.shape[1] != total_ports:
        raise ValueError("sinr_data must be a 2D array with shape (n_samples, total_ports).")

    # Sampling without replacement requires the requested budget to be within
    # the available port range and strictly positive.
    if num_observed_ports < 1 or num_observed_ports > total_ports:
        raise ValueError("num_observed_ports must satisfy 1 <= num_observed_ports <= total_ports.")

    # Draw a uniform subset of distinct indices and sort it so downstream
    # processing remains stable and easier to inspect.
    observed_indices = np.sort(rng.choice(total_ports, size=num_observed_ports, replace=False))
    observed_sinr = sinr_data[:, observed_indices]
    return observed_sinr, observed_indices


def get_observed_ports(sinr_data, num_observed_ports, total_ports):
    """Select equally spaced observed ports from a full SINR matrix.

    Args:
        sinr_data (np.ndarray): Full SINR matrix with shape
            ``(n_samples, total_ports)``.
        num_observed_ports (int): Number of ports to keep as observed features.
            Larger values preserve more information but increase input size.
            Smaller values reduce sensing/feature cost but may reduce accuracy.
        total_ports (int): Total number of ports represented in ``sinr_data``.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            ``(observed_sinr, observed_indices)`` where:
            - ``observed_sinr`` has shape ``(n_samples, num_observed_ports)``.
            - ``observed_indices`` contains the selected column indices.

    Raises:
        IndexError: If ``total_ports`` is incompatible with ``sinr_data`` width.
        ValueError: If NumPy cannot generate valid evenly spaced indices.
    """
    observed_indices = np.linspace(0, total_ports - 1, num_observed_ports, dtype=int)
    observed_sinr = sinr_data[:, observed_indices]

    return observed_sinr, observed_indices


def getOP(
    observed_indices: np.ndarray,
    predicted_values: np.ndarray,
    true_values: np.ndarray,
    threshold: float,
    snr_linear: float,
    total_ports: int,
) -> float:
    """Estimate outage probability using observed and model-predicted port choices.

    For each sample, this function compares two choices:
    the best observed port (restricted to ``observed_indices``) and the best port
    indicated by ``predicted_values``. It then evaluates whether the selected value
    crosses ``threshold / snr_linear`` and computes outage as
    ``1 - P(selected_value > threshold / snr_linear)``.

    Args:
        observed_indices (np.ndarray): Indices of ports physically observed at runtime.
        predicted_values (np.ndarray): Model output matrix with predicted scores for
            every port and each sample.
        true_values (np.ndarray): Ground-truth matrix used to evaluate selected ports.
        threshold (float): Outage threshold in linear domain numerator.
        snr_linear (float): SNR scaling in linear domain denominator.
        total_ports (int): Total number of ports in the full channel vector.

    Returns:
        float: Outage probability in ``[0, 1]``.

    Raises:
        ValueError: If input matrices have inconsistent sample dimensions.
        IndexError: If port indices are out of bounds.
    """

    # Initialize an array with negative infinity to store the observed values
    observed_values_matrix = np.full((true_values.shape[0], total_ports), -np.inf, dtype=np.float64)

    # Assign the true values of the observed ports (channels) to the matrix
    observed_values_matrix[:, observed_indices] = true_values[:, observed_indices]

    # Find the index of the highest predicted value for each sample
    best_predicted_indices = np.argmax(predicted_values, axis=1)

    # Initialize an array with negative infinity to store the predicted values
    predicted_values_matrix = np.full((true_values.shape[0], total_ports), -np.inf, dtype=np.float64)

    # Assign the true value corresponding to the predicted best port
    predicted_values_matrix[np.arange(len(best_predicted_indices)), best_predicted_indices] = true_values[
        np.arange(len(best_predicted_indices)), best_predicted_indices
    ]

    # Take the element-wise maximum between the observed and predicted value matrices
    best_value_matrix = np.maximum(observed_values_matrix, predicted_values_matrix)

    # print("Shape of Best Value Matrix:", best_value_matrix.shape)

    # Find the index of the best predicted or observed port (channel) for each sample
    best_predicted_or_observed_ports = np.argmax(best_value_matrix, axis=1)

    # print("Shape of Best Predicted/Observed Ports:", best_predicted_or_observed_ports.shape)
    # print("Number of Selected Ports:", len(best_predicted_or_observed_ports))

    # Retrieve the actual values corresponding to the best selected ports
    selected_values = best_value_matrix[np.arange(len(true_values)), best_predicted_or_observed_ports]

    # print("Shape of Selected Values:", selected_values.shape)

    # Determine which selected values are above the given threshold
    above_threshold = selected_values > (threshold / snr_linear)

    # print("Shape of Above Threshold Array:", above_threshold.shape)

    # Compute the outage probability: probability that the selected value is below the threshold
    outage_probability = 1.0 - (np.sum(above_threshold) / len(true_values))

    return outage_probability


def getObservedOP(
    observed_indices: np.ndarray, true_values: np.ndarray, threshold: float, snr_linear: float
) -> float:
    """Compute outage probability using only observed ports.

    Args:
        observed_indices (np.ndarray): Indices of observed ports.
        true_values (np.ndarray): Ground-truth SINR matrix for all ports.
        threshold (float): Outage threshold in linear domain numerator.
        snr_linear (float): SNR scaling in linear domain denominator.

    Returns:
        float: Outage probability in ``[0, 1]`` defined as
            ``1 - P(max_observed > threshold / snr_linear)``.

    Raises:
        IndexError: If any observed index is out of bounds.
        ValueError: If ``true_values`` is empty.
    """
    # extract only observed-port SINRs
    observed_sinr = true_values[:, observed_indices]
    # best per sample
    best_obs = np.max(observed_sinr, axis=1)
    # fraction above threshold
    p_above = np.mean(best_obs > (threshold / snr_linear))
    return 1.0 - p_above


def getIdealOP(true_values: np.ndarray, threshold: float, snr_linear: float) -> float:
    """Compute genie-aided outage probability assuming all ports are known.

    Args:
        true_values (np.ndarray): Ground-truth SINR matrix for all ports.
        threshold (float): Outage threshold in linear domain numerator.
        snr_linear (float): SNR scaling in linear domain denominator.

    Returns:
        float: Ideal outage probability in ``[0, 1]`` defined as
            ``1 - P(max_all_ports > threshold / snr_linear)``.

    Raises:
        ValueError: If ``true_values`` is empty.
    """
    best_all = np.max(true_values, axis=1)
    p_above = np.mean(best_all > (threshold / snr_linear))
    return 1.0 - p_above
