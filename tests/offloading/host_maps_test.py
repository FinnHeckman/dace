# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Which maps become kernels and which become loops on the host, with and without the options ``host_maps`` and
``host_data``."""

import sys

import numpy as np
import pytest
from shared_graphs import (
    N,
    add_kernel,
    copies,
    map_guids,
    map_schedules,
    offloaded,
    sdfg_with_arrays,
)

import dace
from dace import dtypes, nodes
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToGPU, PrepareForOffloading

M = dace.symbol("M", positive=True)


def loop_variables(sdfg: dace.SDFG) -> list[str]:
    return [
        region.loop_variable
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion)
    ]


def map_around_a_map(outer: int | dace.symbol, inner: int | dace.symbol) -> dace.SDFG:
    """A map over ``i`` in ``0:outer`` around a map over ``j`` in ``0:inner`` that computes ``A[i, j] += 1``."""
    sdfg = dace.SDFG("map_around_a_map")
    sdfg.add_array("A", [outer, inner], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": f"0:{outer}"})
    inner_entry, inner_exit = state.add_map("inner", {"j": f"0:{inner}"})
    task = state.add_tasklet("add", {"a"}, {"b"}, "b = a + 1")
    read, write = state.add_read("A"), state.add_write("A")
    state.add_memlet_path(read, outer_entry, inner_entry, task, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(task, inner_exit, outer_exit, write, src_conn="b", memlet=dace.Memlet("A[i, j]"))
    sdfg.validate()
    return sdfg


#: The extents of the outer and the inner map, whether the outer map has a GPU schedule, and the kernel.
SMALL_MAP_CASES = [
    (4, N, False, "inner"),
    (4, 128, False, "inner"),
    (4, 8, False, "outer"),
    (128, N, False, "outer"),
    (M, N, False, "outer"),
    (4, N, True, "outer"),
]


def check_the_kernel(sdfg: dace.SDFG, kernel: str) -> None:
    """Checks that ``kernel`` is the only kernel of ``map_around_a_map``. If it is the inner map, the outer map is a
    loop."""
    device, sequential = dace.ScheduleType.GPU_Device, dace.ScheduleType.Sequential
    assert map_schedules(sdfg) == ({"inner": device} if kernel == "inner" else {"outer": device, "inner": sequential})
    assert loop_variables(sdfg) == (["i"] if kernel == "inner" else [])


@pytest.mark.parametrize(("outer", "inner", "scheduled", "kernel"), SMALL_MAP_CASES)
def test_a_small_map_around_a_larger_one_is_no_kernel_unless_it_is_scheduled(outer, inner, scheduled, kernel):
    sdfg = map_around_a_map(outer, inner)
    if scheduled:
        (entry,) = [n for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and not s.entry_node(n)]
        entry.map.schedule = dace.ScheduleType.GPU_Device
    sdfg.apply_gpu_transformations(simplify=False)
    check_the_kernel(sdfg, kernel)


def test_small_map_size_sets_which_map_is_small():
    sdfg = map_around_a_map(4, N)
    ppl.Pipeline([PrepareForOffloading(small_map_size=4), OffloadToGPU()]).apply_pass(sdfg, {})
    check_the_kernel(sdfg, "outer")


def test_a_map_with_a_small_constant_extent_is_small():
    sdfg = map_around_a_map(M, N)
    sdfg.add_constant("M", 4)
    sdfg.apply_gpu_transformations(simplify=False)
    check_the_kernel(sdfg, "inner")


def test_a_host_map_inside_a_host_map_stays_on_the_host():
    """``host_maps`` names both maps, so neither becomes a loop or a kernel."""
    sdfg = map_around_a_map(4, N)
    sdfg.apply_gpu_transformations(host_maps=map_guids(sdfg, "outer") + map_guids(sdfg, "inner"), simplify=False)
    schedules = map_schedules(sdfg)
    assert schedules.keys() == {"outer", "inner"} and dace.ScheduleType.GPU_Device not in schedules.values()
    assert not loop_variables(sdfg) and not copies(sdfg)


def host_map_between_kernels() -> dace.SDFG:
    """``B = 2 * A; C = 2 * B; D = 2 * C`` in one state."""
    sdfg = dace.SDFG("host_map_between_kernels")
    for name in "ABCD":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    accesses = {name: state.add_access(name) for name in "ABCD"}
    for label, source, target in (("first", "A", "B"), ("middle", "B", "C"), ("last", "C", "D")):
        add_kernel(
            state,
            label,
            "0:N",
            {"x": f"{source}[i]"},
            "y = 2 * x",
            {"y": f"{target}[i]"},
            input_nodes=accesses,
            output_nodes=accesses,
        )
    sdfg.validate()
    return sdfg


OPTIONS = ["host_maps", "host_data"]


@pytest.mark.parametrize("option", OPTIONS)
def test_a_host_map_between_kernels_uses_host_memory(option):
    """The map stays a parallel map on the host. If ``C`` stays on the host, so does ``last``, which reads ``C``."""
    sdfg = host_map_between_kernels()
    if option == "host_maps":
        sdfg.apply_gpu_transformations(host_maps=map_guids(sdfg, "middle_map"))
        on_host = {"middle_map"}
    else:
        sdfg.apply_gpu_transformations(host_data=["C"])
        on_host = {"middle_map", "last_map"}
    assert map_schedules(sdfg).keys() == {"first_map", "middle_map", "last_map"}
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.MapEntry):
            continue
        kept = node.map.label in on_host
        assert (node.map.schedule == dace.ScheduleType.GPU_Device) != kept, node
        for edge in (*state.in_edges(node), *state.out_edges(state.exit_node(node))):
            assert (state.sdfg.arrays[edge.data.data].storage == dace.StorageType.GPU_Global) != kept, edge.data


@pytest.mark.parametrize("option", OPTIONS)
def test_a_map_on_the_host_with_a_gpu_schedule_is_refused(option):
    sdfg = host_map_between_kernels()
    (middle,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and "middle" in n.map.label]
    middle.map.schedule = dace.ScheduleType.GPU_Device
    options = {"host_maps": [middle.guid]} if option == "host_maps" else {"host_data": ["C"]}
    with pytest.raises(ValueError, match="middle.*have a GPU schedule"):
        sdfg.apply_gpu_transformations(**options)


def test_a_host_map_ordered_after_a_kernel_without_data_is_refused():
    sdfg = dace.SDFG("ordered")
    for name in "AB":
        sdfg.add_array(name, [8], dace.float64)
    state = sdfg.add_state()
    ends = [add_kernel(state, f"write_{n}", "0:8", {}, "o = 1.0", {"o": f"{n}[i]"}) for n in "AB"]
    state.add_nedge(ends[0][2], ends[1][1], dace.Memlet())
    with pytest.raises(NotImplementedError, match="cannot be split"):
        sdfg.apply_gpu_transformations(host_maps=[ends[1][1].guid])


def test_unknown_host_maps_and_host_data_are_refused():
    for options in ({"host_maps": ["no_such_guid"]}, {"host_data": ["no_such_array"]}):
        with pytest.raises(ValueError, match="no_such"):
            map_around_a_map(4, N).apply_gpu_transformations(**options)


# Reproducer (never remove): the pass did not see a kernel in a nested SDFG below two host maps (review of #2553)
def test_a_map_in_a_nested_sdfg_below_two_host_maps_is_a_kernel():
    body = dace.SDFG("body")
    body.add_array("a", [20], dace.float64)
    loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
    body.add_node(loop, is_start_block=True)
    add_kernel(loop.add_state(is_start_block=True), "inner", "0:20", {}, "o = 1.0", {"o": "a[i]"})
    sdfg = dace.SDFG("nested_below_two_maps")
    sdfg.add_array("A", [2, 2, 20], dace.float64)
    state = sdfg.add_state()
    (first, first_exit), (second, second_exit) = (
        state.add_map("first", {"i": "0:2"}),
        state.add_map("second", {"j": "0:2"}),
    )
    call = state.add_nested_sdfg(body, {}, {"a"})
    state.add_nedge(first, second, dace.Memlet())
    state.add_nedge(second, call, dace.Memlet())
    memlet = dace.Memlet("A[i, j, 0:20]")
    state.add_memlet_path(call, second_exit, first_exit, state.add_write("A"), src_conn="a", memlet=memlet)
    sdfg.apply_gpu_transformations(host_maps=[first.guid, second.guid], simplify=False)
    assert map_schedules(sdfg)["inner_map"] == dace.ScheduleType.GPU_Device


def test_a_host_map_inside_a_kernel_is_refused():
    sdfg = map_around_a_map(M, N)
    with pytest.raises(ValueError, match="names inner, but not outer"):
        sdfg.apply_gpu_transformations(host_maps=map_guids(sdfg, "inner"), simplify=False)


# Reproducer (never remove): a host map and a kernel that write through one node could not be separated (review of #2553)
def test_a_host_map_and_a_kernel_write_parts_of_one_array():
    sdfg = dace.SDFG("host_map_and_kernel_write_parts")
    sdfg.add_array("B", [M], dace.float64)
    state = sdfg.add_state()
    written = state.add_write("B")
    add_kernel(state, "host", "0:4", {}, "o = i", {"o": "B[i]"}, output_nodes={"B": written})
    add_kernel(state, "device", "4:M", {}, "o = i", {"o": "B[i]"}, output_nodes={"B": written})
    sdfg.apply_gpu_transformations(host_maps=map_guids(sdfg, "host_map"), simplify=False)
    schedules = map_schedules(sdfg)
    assert schedules["device_map"] == dace.ScheduleType.GPU_Device != schedules["host_map"]


def callback_in_a_map_sdfg() -> dace.SDFG:
    """A map with a callback inside, connected as the frontend does it. The frontend itself refuses a callback in a map
    if the program uses its result."""
    sdfg = dace.SDFG("callback_in_a_map")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_scalar("__pystate", dace.int32, transient=True)
    sdfg.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))

    state = sdfg.add_state("body", is_start_block=True)
    entry, exit_ = state.add_map("over_i", {"i": "0:8"})
    task = state.add_tasklet("call_host", {"__inp", "__istate"}, {"__out", "__ostate"}, "__out = host_only(__inp)")
    state.add_memlet_path(state.add_read("A"), entry, task, dst_conn="__inp", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(task, exit_, state.add_write("B"), src_conn="__out", memlet=dace.Memlet("B[i]"))
    before, after = state.add_read("__pystate"), state.add_write("__pystate")
    state.add_nedge(entry, before, dace.Memlet())
    state.add_edge(before, None, task, "__istate", dace.Memlet("__pystate[0]"))
    state.add_edge(task, "__ostate", after, None, dace.Memlet("__pystate[0]"))
    state.add_nedge(after, exit_, dace.Memlet())
    sdfg.validate()
    return sdfg


def test_a_map_around_a_callback_becomes_a_loop():
    """A kernel cannot issue a callback, so the map becomes a loop without any option."""
    sdfg = offloaded(callback_in_a_map_sdfg())
    assert not map_schedules(sdfg) and loop_variables(sdfg) == ["i"]


# Reproducer (never remove): a map with ``float(a)`` became a loop, because the program has a callback named ``f``
# (#2553)
def test_a_callback_is_recognized_by_its_whole_name():
    sdfg = sdfg_with_arrays("A", "B")
    sdfg.add_symbol("f", dtypes.callback(None, dace.float64))
    _, entry, _ = add_kernel(sdfg.add_state(), "kernel", "0:N", {"a": "A[i]"}, "o = float(a)", {"o": "B[i]"})
    offloaded(sdfg)
    assert entry.map.schedule == dace.ScheduleType.GPU_Device


def row_sums_with_a_device_reduce() -> dace.SDFG:
    """A map over rows with a reduction inside. The chosen expansion is a cub call that only the host can issue."""
    sdfg = dace.SDFG("row_sums_with_a_device_reduce")
    sdfg.add_array("A", [8, 64], dace.float64)
    sdfg.add_array("out", [8], dace.float64)
    state = sdfg.add_state("rows")
    entry, exit_node = state.add_map("rows", {"i": "0:8"})
    reduce = state.add_reduce("lambda a, b: a + b", None, 0)
    reduce.implementation = "CUDA (device)"
    state.add_memlet_path(state.add_read("A"), entry, reduce, memlet=dace.Memlet("A[i, 0:64]"))
    state.add_memlet_path(reduce, exit_node, state.add_write("out"), memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def test_a_map_around_a_host_issued_library_call_launches_it_from_the_host():
    """A kernel cannot issue a cub device reduce, so the map around it becomes a loop."""
    sdfg = offloaded(row_sums_with_a_device_reduce())
    assert not any(isinstance(node, nodes.MapEntry) for node, _ in sdfg.all_nodes_recursive())
    ((reduce, state),) = [
        (node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.LibraryNode)
    ]
    assert isinstance(state.parent_graph, LoopRegion)
    assert reduce.schedule == dtypes.ScheduleType.GPU_Device
    operands = {edge.data.data for edge in state.all_edges(reduce)}
    assert all(state.sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global for name in operands), operands


def test_a_map_around_an_in_kernel_reduce_is_the_kernel():
    sdfg = row_sums_with_a_device_reduce()
    next(node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.LibraryNode)).implementation = None
    offloaded(sdfg)
    rows = next(node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry))
    assert rows.map.schedule == dtypes.ScheduleType.GPU_Device


@pytest.mark.gpu
def test_a_host_launched_device_reduce_computes_what_numpy_computes():
    sdfg = offloaded(row_sums_with_a_device_reduce())
    A = np.random.default_rng(0).random((8, 64))
    out = np.zeros(8)
    sdfg(A=A, out=out)
    np.testing.assert_allclose(out, A.sum(axis=1))


if __name__ == "__main__":
    for case in SMALL_MAP_CASES:
        test_a_small_map_around_a_larger_one_is_no_kernel_unless_it_is_scheduled(*case)
    test_small_map_size_sets_which_map_is_small()
    test_a_map_with_a_small_constant_extent_is_small()
    test_a_host_map_inside_a_host_map_stays_on_the_host()
    for option in OPTIONS:
        test_a_host_map_between_kernels_uses_host_memory(option)
        test_a_map_on_the_host_with_a_gpu_schedule_is_refused(option)
    test_a_host_map_ordered_after_a_kernel_without_data_is_refused()
    test_unknown_host_maps_and_host_data_are_refused()
    test_a_map_in_a_nested_sdfg_below_two_host_maps_is_a_kernel()
    test_a_host_map_inside_a_kernel_is_refused()
    test_a_host_map_and_a_kernel_write_parts_of_one_array()
    test_a_map_around_a_callback_becomes_a_loop()
    test_a_callback_is_recognized_by_its_whole_name()
    test_a_map_around_a_host_issued_library_call_launches_it_from_the_host()
    test_a_map_around_an_in_kernel_reduce_is_the_kernel()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        test_a_host_launched_device_reduce_computes_what_numpy_computes()
