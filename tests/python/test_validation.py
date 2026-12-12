"""Validation tests for Digital Annealer utilities."""

import numpy as np
import pytest

from digitalannealer.utils.normalization import _csr_row_offsets
from digitalannealer.utils.validation import (
    normalize_ising_to_dense,
    normalize_ising_to_sparse,
    validate_ising_input,
)


def test_validate_ising_dict_rejects_non_finite_bias():
    """Dict h containing NaN should be rejected."""
    h = {0: np.nan}
    J = {(0, 0): 0.0}

    with pytest.raises(ValueError, match="non-finite value"):
        validate_ising_input(h, J)


def test_validate_ising_dict_rejects_non_finite_coupling():
    """Dict J containing Inf should be rejected."""
    h = {0: 0.0, 1: 0.0}
    J = {(0, 1): np.inf}

    with pytest.raises(ValueError, match="non-finite value"):
        validate_ising_input(h, J)


def test_normalize_dense_rejects_mixed_input_types():
    """Dense normalizer should reject mixed dict/array input types explicitly."""
    with pytest.raises(TypeError, match="If h is a dict, J must also be a dict"):
        normalize_ising_to_dense({0: 0.0}, np.zeros((1, 1)))


def test_normalize_sparse_rejects_mixed_input_types():
    """Sparse normalizer should reject mixed dict/array input types explicitly."""
    with pytest.raises(TypeError, match="If h is a dict, J must also be a dict"):
        normalize_ising_to_sparse({0: 0.0}, np.zeros((1, 1)))


def test_normalize_dense_keeps_symmetric_matrix_without_averaging():
    """An already symmetric J (e.g. from qubo_to_ising) is copied, not re-averaged:
    the result is a new array equal to the input, even for entries whose
    (J + J.T) would overflow float64."""
    big = np.finfo(np.float64).max / 1.5
    J = np.array([[0.0, big, 0.25], [big, 0.0, -1.0], [0.25, -1.0, 0.0]])

    _, J_dense, _ = normalize_ising_to_dense(np.zeros(3), J)

    assert J_dense is not J
    np.testing.assert_array_equal(J_dense, J)


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(
            "matrix",
            marks=pytest.mark.filterwarnings("ignore::PendingDeprecationWarning"),
        ),
        "memmap",
    ],
)
def test_normalize_dense_symmetric_subclass_input_is_not_aliased(kind, tmp_path):
    """For ndarray subclasses np.asarray returns a new object over the caller's
    buffer; the symmetric path must still return memory of its own."""
    values = np.array([[0.0, 1.0], [1.0, 0.0]])
    if kind == "matrix":
        J = np.matrix(values)
    else:
        J = np.memmap(tmp_path / "J.dat", dtype=np.float64, mode="w+", shape=(2, 2))
        J[:] = values

    _, J_dense, _ = normalize_ising_to_dense(np.zeros(2), J)
    J_dense[0, 1] = 99.0

    assert not np.may_share_memory(J_dense, J)
    np.testing.assert_array_equal(np.asarray(J), values)


def test_normalize_dense_averages_asymmetric_matrix():
    """Asymmetric J keeps the (J + J.T) / 2 convention."""
    J = np.array([[0.0, 1.0], [3.0, 0.0]], dtype=np.float32)

    _, J_dense, _ = normalize_ising_to_dense(np.zeros(2), J)

    np.testing.assert_array_equal(J_dense, [[0.0, 2.0], [2.0, 0.0]])
    assert J_dense.dtype == np.float64


def test_csr_row_offsets_rejects_more_entries_than_int32_indexes():
    """The backend indexes CSR with int32, and samplers skip its CSR re-check, so
    the normalizer itself must refuse more than 2**31 - 1 stored entries."""
    limit = int(np.iinfo(np.int32).max)
    np.testing.assert_array_equal(_csr_row_offsets([limit, 0]), [0, limit, limit])
    with pytest.raises(ValueError, match="at most 2147483647"):
        _csr_row_offsets([limit, 1])
