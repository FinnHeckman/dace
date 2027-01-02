# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The copy of a single element moves into the map that reads it, if the map only uses it as data."""

import pytest
from shared_graphs import (
    N,
    add_branch,
    add_kernel,
    copy_that_adds_to_an_array,
    cuda_backend,
    dots_added_up_by_a_host_map,
    kernel_range_read_from_an_array,
    offloaded,
    sdfg_with_arrays,
)

import dace
from dace import Memlet, nodes
from dace.transformation.passes.offloading.single_element import read_elements_in_kernels

LENGTH = 16


def copy_into_map(dynamic_range: bool) -> tuple[dace.SDFG, nodes.MapEntry]:
    """``L[0] -> s -> map``. The map uses ``s`` in its range or as an input of its tasklet."""
    sdfg = dace.SDFG(f"copy_into_map_{dynamic_range}")
    sdfg.add_array("L", [1], dace.int32)
    sdfg.add_array("out", [LENGTH], dace.float64)
    sdfg.add_scalar("s", dace.int32, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:n" if dynamic_range else f"0:{LENGTH}"})
    scalar = state.add_access("s")
    state.add_edge(state.add_read("L"), None, scalar, None, Memlet("L[0]"))
    if dynamic_range:
        entry.add_in_connector("n")
        state.add_edge(scalar, None, entry, "n", Memlet("s[0]"))
        tasklet = state.add_tasklet("t", {}, {"o"}, "o = 1.0")
        state.add_edge(entry, None, tasklet, None, Memlet())
    else:
        tasklet = state.add_tasklet("t", {"v"}, {"o"}, "o = v")
        state.add_memlet_path(scalar, entry, tasklet, dst_conn="v", memlet=Memlet("s[0]"))
    state.add_memlet_path(tasklet, exit_, state.add_write("out"), src_conn="o", memlet=Memlet("out[i]"))
    sdfg.validate()
    return sdfg, entry


def test_a_copy_read_through_a_pass_through_connector_moves_into_the_map():
    sdfg, entry = copy_into_map(dynamic_range=False)

    read_elements_in_kernels(sdfg)

    sdfg.validate()
    (edge,) = [e for e in sdfg.start_state.in_edges(entry) if not e.data.is_empty()]
    assert isinstance(edge.src, nodes.AccessNode) and edge.src.data == "L", edge.src


def test_a_copy_feeding_a_dynamic_map_input_stays_where_it_is():
    """The range of the map needs the connector ``n``. Without it, ``n`` would be an undefined symbol."""
    sdfg, entry = copy_into_map(dynamic_range=True)

    read_elements_in_kernels(sdfg)

    assert "n" in entry.in_connectors, sorted(entry.in_connectors)
    (edge,) = [e for e in sdfg.start_state.in_edges(entry) if e.dst_conn == "n"]
    assert edge.src.data == "s", edge.src


# Reproducer (never remove): an empty memlet into a scalar moved to a connector that needs data (ac20c6ffd0)
def test_an_ordering_edge_into_a_scalar_is_not_a_copy():
    """The empty memlet from ``L`` to ``s`` copies nothing, so nothing moves into the map (ICON velocity tendencies)."""
    sdfg, entry = copy_into_map(dynamic_range=False)
    state = sdfg.start_state
    (copy,) = [e for e in state.edges() if isinstance(e.src, nodes.AccessNode) and e.src.data == "L"]
    state.remove_edge(copy)
    state.add_nedge(copy.src, copy.dst, Memlet())

    read_elements_in_kernels(sdfg)

    sdfg.validate()
    (edge,) = [e for e in state.in_edges(entry) if e.dst_conn == "IN_s"]
    assert edge.src.data == "s" and not edge.data.is_empty(), edge


ACCUMULATING_COPIES = [copy_that_adds_to_an_array, dots_added_up_by_a_host_map]


# Reproducer (never remove): a copy to device or host memory had a WCR, which code generation refuses (#2553)
@pytest.mark.parametrize("build", ACCUMULATING_COPIES)
def test_no_copy_accumulates(build):
    sdfg = offloaded(build())
    accumulating = [
        edge
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for edge in state.edges()
        if edge.data.wcr is not None
    ]
    assert accumulating, "the sum is lost"
    assert not any(
        isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode) for edge in accumulating
    )


# Reproducer (never remove): the host read the range of a kernel through a device pointer (#2553)
@pytest.mark.parametrize("written_by_a_kernel", [False, True])
def test_the_host_reads_a_kernel_range_from_host_memory(written_by_a_kernel):
    sdfg = offloaded(kernel_range_read_from_an_array(written_by_a_kernel))
    ((entry, state),) = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.label == "scale"
    ]
    assert entry.map.schedule == dace.ScheduleType.GPU_Device
    (edge,) = [edge for edge in state.in_edges(entry) if edge.dst_conn == "end"]
    assert sdfg.arrays[edge.data.data].storage == dace.StorageType.Default


def one_element_read_by_two_maps() -> dace.SDFG:
    """The host copies ``s = A[3]``. Two maps read ``s``."""
    sdfg = dace.SDFG("one_element_read_by_two_maps")
    for name in "ABC":
        sdfg.add_array(name, [LENGTH], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state("main")
    source = state.add_read("A")
    element = state.add_access("s")
    state.add_edge(source, None, element, None, dace.Memlet("A[3] -> [0]"))
    for name in "BC":
        entry, exit_node = state.add_map(f"scale_{name}", {"i": f"0:{LENGTH}"})
        tasklet = state.add_tasklet(f"times_{name}", {"x": None, "y": None}, {"o": None}, "o = x * y")
        state.add_memlet_path(element, entry, tasklet, dst_conn="x", memlet=dace.Memlet("s[0]"))
        state.add_memlet_path(source, entry, tasklet, dst_conn="y", memlet=dace.Memlet("A[i]"))
        state.add_memlet_path(tasklet, exit_node, state.add_write(name), src_conn="o", memlet=dace.Memlet(f"{name}[i]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the copy of an element that two maps read moved into the first map (#2553)
def test_a_single_element_two_maps_read_stays_outside_both():
    """The second map cannot read a node inside the first map."""
    sdfg = offloaded(one_element_read_by_two_maps())
    state = next(state for state in sdfg.states() if state.label == "main")
    scopes = state.scope_dict()
    tasklets = {node.label: scopes[node].map.label for node in state.nodes() if isinstance(node, nodes.Tasklet)}
    assert tasklets == {"times_B": "scale_B", "times_C": "scale_C"}, tasklets
    assert all(scopes[node] is None for node in state.data_nodes() if node.data == "s")


def scalar_or_stream_read_by_a_kernel(source: str) -> tuple[dace.SDFG, dace.SDFGState, nodes.AccessNode]:
    """``s = source[0]``, then ``B[i] = s`` in a map."""
    sdfg = sdfg_with_arrays("A", "B")
    sdfg.add_stream("S", dace.float64, buffer_size=N)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)
    scalar = state.add_access("s")
    state.add_nedge(state.add_read(source), scalar, Memlet(f"{source}[0]"))
    add_kernel(state, "kernel", "0:N", {"a": "s[0]"}, "o = a", {"o": "B[i]"}, input_nodes={"s": scalar})
    return sdfg, state, scalar


#: The container with the element, and what reads the element again after the kernel.
ELEMENTS_IN_FRONT_OF_A_KERNEL = [("A", "copy"), ("A", "branch"), ("S", None)]


# Reproducers (never remove): the read of an element moved into a map (#2553)
# * copy: the map may have no iteration. The scalar then had no value.
# * branch: the later branch read an undefined value.
# * stream: each iteration popped an element.
@pytest.mark.parametrize(("source", "later"), ELEMENTS_IN_FRONT_OF_A_KERNEL)
def test_an_element_is_read_once_in_front_of_a_kernel(source, later):
    sdfg, state, scalar = scalar_or_stream_read_by_a_kernel(source)
    if later == "copy":
        sdfg.add_array("C", [N], dace.float64)
        last = sdfg.add_state_after(state)
        last.add_nedge(last.add_read("s"), last.add_write("C"), Memlet("C[1]"))
    elif later == "branch":
        _, arm = add_branch(sdfg, state, "s > 0")
        add_kernel(arm.add_state(is_start_block=True), "kernel", "0:N", {}, "o = 1.0", {"o": "B[i]"})
    offloaded(sdfg)
    assert state.scope_dict()[scalar] is None


# Reproducer (never remove): a scalar in host storage inside a kernel crashed code generation (comparison of #2553 with
# main)
def test_an_element_that_moves_into_a_kernel_leaves_host_memory():
    sdfg = dace.SDFG("element_in_host_memory")
    sdfg.add_array("A", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("s", dace.float64, transient=True, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state()
    element = state.add_access("s")
    state.add_nedge(state.add_read("A"), element, dace.Memlet("A[3]"))
    add_kernel(state, "kernel", "0:N", {"a": "s[0]"}, "o = a", {"o": "B[i]"}, input_nodes={"s": element})
    sdfg.apply_gpu_transformations(simplify=False)
    with cuda_backend():
        assert sdfg.generate_code()


if __name__ == "__main__":
    test_a_copy_read_through_a_pass_through_connector_moves_into_the_map()
    test_a_copy_feeding_a_dynamic_map_input_stays_where_it_is()
    test_an_ordering_edge_into_a_scalar_is_not_a_copy()
    for build in ACCUMULATING_COPIES:
        test_no_copy_accumulates(build)
    for written_by_a_kernel in (False, True):
        test_the_host_reads_a_kernel_range_from_host_memory(written_by_a_kernel)
    test_a_single_element_two_maps_read_stays_outside_both()
    for source, later in ELEMENTS_IN_FRONT_OF_A_KERNEL:
        test_an_element_is_read_once_in_front_of_a_kernel(source, later)
    test_an_element_that_moves_into_a_kernel_leaves_host_memory()
