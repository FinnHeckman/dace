# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Offloading turns a table of literals into an SDFG constant, which needs no copy."""

import sys

import numpy as np
import pytest
from shared_graphs import add_kernel, copy_pairs, cuda_backend, offloaded

import dace
from dace import nodes

LENGTH = 16
TABLE = (1.0, 2.0, 0.5, -3.0)
HOST_READS = ["interstate", "tasklet"]


def fill_then_kernel(host_read: str | None = None) -> dace.SDFG:
    """Tasklets fill ``table`` in one state. A map reads ``table[i % 4]`` in the next.

    ``host_read`` adds a read on the host: ``interstate`` reads ``table[1]`` on the edge between the states, and
    ``tasklet`` reads ``table[2]`` after the kernel.
    """
    sdfg = dace.SDFG(f"fill_then_kernel_{host_read}")
    for name, size in (("x", LENGTH), ("y", LENGTH), ("first", 1)):
        sdfg.add_array(name, [size], dace.float64)
    sdfg.add_transient("table", [len(TABLE)], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    table = fill.add_write("table")
    for index, value in enumerate(TABLE):
        tasklet = fill.add_tasklet(f"fill_{index}", {}, {"out"}, f"out = {value}")
        fill.add_edge(tasklet, "out", table, None, dace.Memlet(f"table[{index}]"))
    use = sdfg.add_state("use")
    reads = {"x_in": "x[i]", "t_in": f"table[i % {len(TABLE)}]"}
    add_kernel(use, "scale", f"0:{LENGTH}", reads, "o = x_in * t_in", {"o": "y[i]"})
    sdfg.add_edge(fill, use, dace.InterstateEdge(assignments={"k": "table[1]"} if host_read == "interstate" else {}))
    if host_read == "tasklet":
        after = sdfg.add_state_after(use, "after")
        tasklet = after.add_tasklet("peek", {"inp"}, {"out"}, "out = inp")
        after.add_edge(after.add_read("table"), None, tasklet, "inp", dace.Memlet("table[2]"))
        after.add_edge(tasklet, "out", after.add_write("first"), None, dace.Memlet("first[0]"))
    sdfg.validate()
    return sdfg


def check_the_table_is_a_constant(sdfg: dace.SDFG) -> None:
    assert list(sdfg.constants["const_table"]) == list(TABLE)
    assert not [pair for pair in copy_pairs(sdfg) if "table" in "".join(pair)]


@pytest.mark.parametrize("host_read", HOST_READS)
def test_a_literal_table_is_a_constant_and_never_copied(host_read):
    sdfg = offloaded(fill_then_kernel(host_read))
    check_the_table_is_a_constant(sdfg)
    fill = next(state for state in sdfg.states() if state.label == "fill")
    assert not [node for node in fill.nodes() if isinstance(node, nodes.Tasklet)], "the fill still runs"


def test_a_constant_table_is_declared_once_per_side_and_never_passed_to_a_kernel():
    sdfg = offloaded(fill_then_kernel())
    with cuda_backend():
        objects = sdfg.generate_code()
    host = next(obj.clean_code for obj in objects if obj.language == "cpp" and obj.name == sdfg.name)
    device = next(obj.clean_code for obj in objects if obj.title == "CUDA")
    declaration = "double const_table[4] = {"
    assert host.count(declaration) == 1, host
    assert declaration in device, device
    kernel = device[device.index("__global__") :]
    assert kernel.count(declaration) <= 1, kernel
    signature = kernel[: kernel.index("{")]
    assert "table" not in signature, signature


def test_a_table_in_a_nested_sdfg_outside_every_map_is_folded():
    inner = fill_then_kernel()
    sdfg = dace.SDFG("nested_fill_then_kernel")
    for name in ("x", "y", "first"):
        sdfg.add_array(name, inner.arrays[name].shape, dace.float64)
    state = sdfg.add_state(is_start_block=True)
    node = state.add_nested_sdfg(inner, {"x"}, {"y", "first"})
    state.add_edge(state.add_read("x"), None, node, "x", dace.Memlet.from_array("x", sdfg.arrays["x"]))
    for name in ("y", "first"):
        state.add_edge(node, name, state.add_write(name), None, dace.Memlet.from_array(name, sdfg.arrays[name]))
    sdfg.validate()
    sdfg.apply_gpu_transformations(simplify=False)
    check_the_table_is_a_constant(sdfg)


@pytest.mark.gpu
@pytest.mark.parametrize("host_read", HOST_READS)
def test_a_table_read_in_a_kernel_computes_what_numpy_computes(host_read: str) -> None:
    sdfg = offloaded(fill_then_kernel(host_read))
    x, y, first = np.random.default_rng(3).random(LENGTH), np.zeros(LENGTH), np.zeros(1)
    sdfg(x=x, y=y, first=first)
    table = np.array(TABLE)
    np.testing.assert_array_equal(y, x * table[np.arange(LENGTH) % len(TABLE)])
    if host_read == "tasklet":
        np.testing.assert_array_equal(first, table[2:3])


@dace.program
def table_through_a_view(A: dace.float64[4000]):
    T = np.empty([4], dtype=np.float64)
    T[0] = 0.5
    T[1] = 1.5
    T[2] = 2.5
    T[3] = 3.5
    V = np.reshape(T, [2, 2])
    for i in dace.map[0:4000]:
        A[i] = V[i % 2, 1]


# Reproducer (never remove): a kernel read a constant table through a view and got a host pointer (review of #2553)
def test_a_table_that_a_kernel_reads_through_a_view_is_in_device_memory():
    sdfg = table_through_a_view.to_sdfg()
    sdfg.apply_gpu_transformations(simplify=False)
    assert not sdfg.constants
    descs = [node.desc(sdfg) for state in sdfg.states() for node in state.data_nodes()]
    views = [desc for desc in descs if isinstance(desc, dace.data.View)]
    assert views and all(view.storage == dace.StorageType.GPU_Global for view in views)


def test_host_data_names_a_table_that_becomes_a_constant():
    @dace.program
    def with_a_table(A: dace.float64[4000]):
        T = np.empty([2], dtype=np.float64)
        T[0] = 0.5
        T[1] = 1.5
        for i in dace.map[0:4000]:
            A[i] = T[i % 2]

    sdfg = with_a_table.to_sdfg(simplify=True)
    assert "T" in sdfg.arrays
    sdfg.apply_gpu_transformations(simplify=False, host_data=["T"])
    assert list(sdfg.constants["const_T"]) == [0.5, 1.5]
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert maps and all(entry.schedule not in dace.dtypes.GPU_SCHEDULES for entry in maps)


if __name__ == "__main__":
    for host_read in HOST_READS:
        test_a_literal_table_is_a_constant_and_never_copied(host_read)
    test_a_constant_table_is_declared_once_per_side_and_never_passed_to_a_kernel()
    test_a_table_in_a_nested_sdfg_outside_every_map_is_folded()
    test_a_table_that_a_kernel_reads_through_a_view_is_in_device_memory()
    test_host_data_names_a_table_that_becomes_a_constant()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        for host_read in HOST_READS:
            test_a_table_read_in_a_kernel_computes_what_numpy_computes(host_read)
