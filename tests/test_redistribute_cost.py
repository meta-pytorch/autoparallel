# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

import math

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor.placement_types import (
    Partial,
    Placement,
    Replicate,
    Shard,
    _StridedShard,
)

from autoparallel.cost_models.collective_runtime_estimation import (
    _build_mesh_topo,
    collective_comm_cost,
    estimate_strategy_comms_cost,
    override_cost_model_device_count,
    redistribute_cost,
    reset_comms_cost_cache,
)
from autoparallel.cost_models.compute_estimation import (
    compute_read_write_time,
    override_cost_model_device_name,
)

MESH_SIZE = 8
# An 896 MiB fp32 tensor whose _StridedShard(0, sf=458752) -> Replicate was priced free.
NUMEL = 458752 * 512
META = TensorMeta(torch.Size([NUMEL]), (1,), torch.float32)
META_2D = TensorMeta(torch.Size([MESH_SIZE * 64, 1024]), (1024, 1), torch.float32)
STRIDED = _StridedShard(0, split_factor=458752)


class _UnknownPlacement(Placement):
    def __eq__(self, other):
        return type(other) is _UnknownPlacement

    def __hash__(self):
        return hash(type(self))


@pytest.fixture(scope="module")
def mesh():
    return init_device_mesh("cpu", (MESH_SIZE,))


@pytest.fixture(autouse=True)
def fake_device():
    reset_comms_cost_cache()
    with override_cost_model_device_count(MESH_SIZE), override_cost_model_device_name(
        "H100"
    ):
        yield
    reset_comms_cost_cache()


def _cost(mesh, src, tgt, meta=META):
    return estimate_strategy_comms_cost(
        DTensorSpec(mesh, (src,), meta), DTensorSpec(mesh, (tgt,), meta)
    )


def _primitive(mesh, collective, nbytes):
    topo = _build_mesh_topo(mesh, MESH_SIZE)
    return collective_comm_cost(collective, int(nbytes), (MESH_SIZE,), 0, topo)


def _nbytes(meta):
    return math.prod(meta.shape) * meta.dtype.itemsize


def test_strided_to_replicate_costs_at_least_shard_to_replicate(mesh):
    shard = _cost(mesh, Shard(0), Replicate())
    strided = _cost(mesh, STRIDED, Replicate())
    assert shard > 0
    assert strided >= shard
    full = _nbytes(META)
    assert strided == pytest.approx(
        _primitive(mesh, "allgather", full) + compute_read_write_time(2 * full)
    )


@pytest.mark.parametrize(
    "src,tgt",
    [
        (STRIDED, Shard(0)),
        (_StridedShard(0, split_factor=2), Shard(1)),
        (Shard(0), _StridedShard(0, split_factor=2)),
        (_StridedShard(0, split_factor=2), _StridedShard(0, split_factor=4)),
    ],
)
def test_strided_shard_to_shard_goes_through_replicate(mesh, src, tgt):
    meta = META if src is STRIDED else META_2D
    gather = _cost(mesh, src, Replicate(), meta)
    assert gather > 0
    assert _cost(mesh, src, tgt, meta) == pytest.approx(gather)


def test_replicate_to_strided_is_free(mesh):
    assert _cost(mesh, Replicate(), STRIDED) == 0.0
    two_d = init_device_mesh("cpu", (2, MESH_SIZE // 2))
    meta = META_2D
    src = DTensorSpec(two_d, (Shard(1), Replicate()), meta)
    tgt = DTensorSpec(two_d, (Shard(1), _StridedShard(0, split_factor=2)), meta)
    assert redistribute_cost(src, tgt, [0, 1]) == 0.0


def test_partial_to_strided_is_an_allreduce(mesh):
    assert _cost(mesh, Partial(), STRIDED) == pytest.approx(
        _primitive(mesh, "allreduce", _nbytes(META))
    )


def test_strided_to_partial_is_banned(mesh):
    assert _cost(mesh, STRIDED, Partial()) == float("inf")


def test_unknown_placement_raises(mesh):
    with pytest.raises(NotImplementedError, match="No redistribute cost"):
        _cost(mesh, _UnknownPlacement(), Replicate())
    with pytest.raises(NotImplementedError, match="No redistribute cost"):
        _cost(mesh, Shard(0), _UnknownPlacement())


def test_partial_type_conversion_is_banned(mesh):
    assert _cost(mesh, Partial("sum"), Partial("avg")) == float("inf")


def test_non_strided_costs_unchanged(mesh):
    meta = META_2D
    full = _nbytes(meta)
    local = full / MESH_SIZE
    allgather = _primitive(mesh, "allgather", full)
    all_to_all = _primitive(mesh, "all_to_all", local)
    allreduce = _primitive(mesh, "allreduce", full)
    reduce_scatter = _primitive(mesh, "reduce_scatter", full)
    expected = {
        (Shard(0), Replicate()): allgather,
        (Shard(1), Replicate()): allgather + compute_read_write_time(2 * full),
        (Shard(0), Shard(1)): all_to_all + compute_read_write_time(2 * local),
        (Shard(1), Shard(0)): all_to_all + compute_read_write_time(2 * local),
        (Partial(), Replicate()): allreduce,
        (Partial(), Shard(0)): reduce_scatter,
        (Partial(), Shard(1)): reduce_scatter + compute_read_write_time(2 * full),
        (Replicate(), Shard(1)): 0.0,
        (Shard(0), Partial()): float("inf"),
        (Replicate(), Partial()): float("inf"),
        (Shard(0), Shard(0)): 0.0,
    }
    for (src, tgt), cost in expected.items():
        assert _cost(mesh, src, tgt, meta) == pytest.approx(cost), (src, tgt)
