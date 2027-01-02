# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Which code stays on the host beside kernels, and which tasklets become kernels with one iteration."""

import pytest
from shared_graphs import (
    N,
    add_host_copy,
    add_kernel,
    copies,
    copy_pairs,
    host_accumulator_beside_a_kernel_in_a_loop,
    kernel_signatures,
    map_guids,
    map_schedules,
    nested_body_reading_a_device_scalar,
    offloaded,
    sdfg_with_arrays,
    two_host_tasklets_beside_a_kernel_then_an_interstate_read,
    writes_container,
)

import dace
from dace import Memlet, dtypes, nodes
from dace.libraries import blas
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.offloading import PrepareForOffloading


# Reproducer (never remove): the fusion of the wrapped tasklets validated the SDFG before it had copies (CloudSC pap)
def test_fusing_the_wrappers_does_not_validate_before_the_copies_exist():
    """The interstate edge reads ``B`` in device memory until the pass inserts the copies."""
    sdfg = offloaded(two_host_tasklets_beside_a_kernel_then_an_interstate_read())

    mixed = next(state for state in sdfg.states() if state.label == "mixed")
    scopes = mixed.scope_dict()
    wrappers = {
        scopes[node]
        for node in mixed.nodes()
        if isinstance(node, dace.nodes.Tasklet) and node.label in ("first", "second")
    }
    assert len(wrappers) == 1, "one kernel holds both tasklets"
    assert next(iter(wrappers)).map.schedule == dtypes.ScheduleType.GPU_Device
    edge = next(edge for edge in sdfg.all_interstate_edges() if edge.dst.label == "after")
    assert set(edge.data.used_arrays(sdfg.arrays)) == {"host_B"}, edge.data.assignments


def free_computation_with_a_reading_and_a_sourceless_tasklet() -> dace.SDFG:
    """A kernel and three host tasklets in one state. ``scale`` reads an array, ``seed`` reads nothing, and ``combine``
    uses the results of both (tsvc ``s252``)."""
    sdfg = dace.SDFG("free_computation_with_a_reading_and_a_sourceless_tasklet")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("B", [256], dace.float64)
    sdfg.add_scalar("half", dace.float64, transient=True)
    sdfg.add_scalar("bias", dace.float64, transient=True)
    state = sdfg.add_state("mixed")

    add_kernel(state, "device", "0:256", {"inp": "A[i]"}, "out = inp * 2.0", {"out": "B[i]"})

    scale = state.add_tasklet("scale", {"inp": None}, {"out": None}, "out = inp * 0.5")
    half = state.add_access("half")
    state.add_edge(state.add_read("A"), None, scale, "inp", dace.Memlet("A[0]"))
    state.add_edge(scale, "out", half, None, dace.Memlet("half[0]"))

    seed = state.add_tasklet("seed", {}, {"out": None}, "out = 1.0")
    bias = state.add_access("bias")
    state.add_edge(seed, "out", bias, None, dace.Memlet("bias[0]"))

    combine = state.add_tasklet("combine", {"lhs": None, "rhs": None}, {"out": None}, "out = lhs + rhs")
    state.add_edge(half, None, combine, "lhs", dace.Memlet("half[0]"))
    state.add_edge(bias, None, combine, "rhs", dace.Memlet("bias[0]"))
    state.add_edge(combine, "out", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    return sdfg


def test_the_host_tasklets_that_touch_an_array_beside_a_kernel_are_wrapped():
    """``seed`` uses no array and stays on the host. The kernel of ``combine`` takes the result of ``seed`` by value."""
    sdfg = free_computation_with_a_reading_and_a_sourceless_tasklet()
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()
    wrapped = {
        node.label: state.entry_node(node) is not None
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.Tasklet)
    }
    assert wrapped["scale"] and wrapped["combine"] and not wrapped["seed"], wrapped


# Reproducer (never remove): the host read an element directly from device memory (npbench nbody, d8d3052a82)
def test_a_host_accumulator_is_copied_once_each_way_and_not_wrapped():
    """Only host code uses ``PE``, so the loop needs no copy of it and no extra kernel."""
    sdfg = offloaded(host_accumulator_beside_a_kernel_in_a_loop())
    body = next(state for state in sdfg.states() if state.label == "body")
    (bump,) = [node for node in body.nodes() if isinstance(node, dace.nodes.Tasklet) and node.label == "bump"]
    assert body.entry_node(bump) is None
    assert copies(sdfg) == [("PE", "host_PE", sdfg), ("host_PE", "PE", sdfg)]


def host_code_beside_a_kernel(writes: bool) -> dace.SDFG:
    """Two tasklets and a kernel read ``A`` in one state. The second tasklet reads ``A`` after the first one. With
    ``writes``, the first tasklet writes the element that the second reads. Otherwise an empty memlet orders them."""
    sdfg = dace.SDFG(f"host_code_beside_a_kernel_{writes}")
    for name in "ABCD":
        sdfg.add_array(name, [16], dace.float64)
    state = sdfg.add_state()
    source, middle = state.add_read("A"), state.add_access("A")
    first = state.add_tasklet("first", ["a"], ["o"], "o = a + 1")
    second = state.add_tasklet("second", ["a"], ["o"], "o = 2 * a")
    state.add_edge(source, None, first, "a", dace.Memlet("A[0]"))
    if writes:
        state.add_edge(first, "o", middle, None, dace.Memlet("A[1]"))
    else:
        state.add_edge(first, "o", state.add_write("D"), None, dace.Memlet("D[0]"))
        state.add_nedge(first, middle, dace.Memlet())
    state.add_edge(middle, None, second, "a", dace.Memlet("A[1]"))
    state.add_edge(second, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    add_kernel(state, "kernel", "2:16", {"a": "A[i]"}, "o = a", {"o": "C[i]"}, input_nodes={"A": source})
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the kernel around host code wrote back an array that it only read (#2553)
def test_an_array_that_wrapped_code_only_reads_is_not_copied_back():
    sdfg = offloaded(host_code_beside_a_kernel(writes=False))
    assert not any(writes_container(state, "A") for state in sdfg.states())


def test_an_array_that_wrapped_code_writes_is_no_constant_argument():
    sdfg = offloaded(host_code_beside_a_kernel(writes=True))
    wrappers = [line for line in kernel_signatures(sdfg) if "size1_wrap" in line]
    (writer,) = [line for line in wrappers if "gpu_B" not in line]  # the other kernel only reads ``A``
    assert "gpu_A" in writer and "const double" not in writer, writer
    assert any(writes_container(state, "A") for state in sdfg.states())


# Reproducer (never remove): a view has nodes for two arrays. A tasklet that wrote one array counted as a user of the
# other (#2553)
def test_a_view_of_two_arrays_does_not_mix_them_up():
    """A kernel reads ``A`` through ``v``, and host code writes ``B`` through ``v``."""
    sdfg = dace.SDFG("view_of_two_arrays")
    for name in "ABC":
        sdfg.add_array(name, [16], dace.float64)
    sdfg.add_view("v", [16], dace.float64)
    state = sdfg.add_state()
    read, write = state.add_access("v"), state.add_access("v")
    state.add_edge(state.add_read("A"), None, read, "views", dace.Memlet("A[0:16]"))
    add_kernel(state, "kernel", "0:16", {"a": "v[i]"}, "o = a", {"o": "C[i]"}, input_nodes={"v": read})
    one = state.add_tasklet("one", [], ["o"], "o = 1")
    state.add_edge(one, "o", write, None, dace.Memlet("v[0]"))
    state.add_edge(write, "views", state.add_write("B"), None, dace.Memlet("B[0:16]"))
    sdfg.validate()

    offloaded(sdfg)
    kernels = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    assert [entry.map.label for entry in kernels] == ["kernel_map"], "the tasklet stays on the host"


def body_with_a_kernel_beside_a_kernel(written: str) -> dace.SDFG:
    """A nested SDFG fills ``written`` in a kernel and then reads ``a[0]`` on the host. ``a`` is ``A``. If ``written``
    is ``b``, it is ``A`` too. If it is ``c``, it is ``C``, and another kernel beside the nested SDFG reads ``A``."""
    body = dace.SDFG("body")
    for name in ("a", written, "out"):
        body.add_array(name, [N], dace.float64)
    fill = body.add_state(is_start_block=True)
    add_kernel(fill, "kernel", "0:N", {}, "o = 5.0", {"o": f"{written}[i]"})
    add_host_copy(body.add_state_after(fill), "a[0]", "out[0]")
    sdfg = sdfg_with_arrays("A", "B", "C", "O")
    state = sdfg.add_state()
    if written == "c":
        add_kernel(state, "kernel", "0:N", {"a": "A[i]"}, "o = a", {"o": "B[i]"})
    call = state.add_nested_sdfg(body, {"a": None}, {written: None, "out": None}, {"N": "N"})
    state.add_edge(state.add_read("A"), None, call, "a", Memlet("A[0:N]"))
    for connector, name in ((written, "A" if written == "b" else "C"), ("out", "O")):
        state.add_edge(call, connector, state.add_write(name), None, Memlet(f"{name}[0:N]"))
    return sdfg


# Reproducer (never remove): a nested SDFG got one container through two connectors. A kernel wrote it through one, and
# the host read an old copy through the other (#2553)
def test_a_container_bound_twice_is_copied_before_the_host_reads_it():
    assert copy_pairs(offloaded(body_with_a_kernel_beside_a_kernel(written="b"))) == [("gpu_A", "A")]


# Reproducer (never remove): a nested SDFG with a kernel was refused if a kernel beside it read the same array (#2553)
def test_a_nested_sdfg_beside_a_kernel_on_the_same_array_is_offloaded():
    sdfg = body_with_a_kernel_beside_a_kernel(written="c")
    offloaded(sdfg)
    kernels = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert [n.map.schedule for n in kernels] == [dace.ScheduleType.GPU_Device] * 2


# Reproducer (never remove): one kernel wrapped the host tasklets before and after a dot product, which made a cycle
# (spcl/dace #2877)
def test_host_tasklets_on_both_sides_of_device_work_stay_apart():
    sdfg = sdfg_with_arrays("A", "X", "Y")
    sdfg.add_transient("d", [1], dace.float64)
    state = sdfg.add_state()
    shared, x, d = state.add_read("A"), state.add_access("X"), state.add_access("d")
    before = state.add_tasklet("before", {"a"}, {"o"}, "o = a")
    after = state.add_tasklet("after", {"a", "s"}, {"o"}, "o = a + s")
    dot = blas.Dot("dot", n=N)
    state.add_edge(shared, None, before, "a", Memlet("A[0]"))
    state.add_edge(shared, None, after, "a", Memlet("A[1]"))
    state.add_edge(before, "o", x, None, Memlet("X[0]"))
    state.add_edge(x, None, dot, "_x", Memlet("X[0:N]"))
    state.add_edge(shared, None, dot, "_y", Memlet("A[0:N]"))
    state.add_edge(dot, "_result", d, None, Memlet("d[0]"))
    state.add_edge(d, None, after, "s", Memlet("d[0]"))
    state.add_edge(after, "o", state.add_write("Y"), None, Memlet("Y[0]"))
    offloaded(sdfg)


# Reproducer (never remove): a kernel that uses only scalars did not count as a kernel (fuzzing of #2553, seed 2190)
def test_host_code_that_shares_a_scalar_with_a_kernel_of_scalars_joins_it():
    sdfg = dace.SDFG("kernel_of_scalars")
    for name in "mt":
        sdfg.add_scalar(name, dace.float64, transient=True)
    sdfg.add_array("A", [N], dace.float64)
    fill = sdfg.add_state(is_start_block=True)
    add_host_copy(fill, "1", "m[0]")
    state = sdfg.add_state_after(fill)
    host = state.add_tasklet("host", {}, {"o"}, "o = 2")
    before, after = state.add_access("t"), state.add_access("t")
    state.add_edge(host, "o", before, None, dace.Memlet("t[0]"))
    entry, exit_node = state.add_map("kernel", {"i": "0:1"})
    copy = state.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    state.add_memlet_path(state.add_read("m"), entry, copy, dst_conn="a", memlet=dace.Memlet("m[0]"))
    state.add_memlet_path(copy, exit_node, after, src_conn="o", memlet=dace.Memlet("t[0]"))
    state.add_nedge(before, entry, dace.Memlet())
    use = sdfg.add_state_after(state)
    add_kernel(use, "use", "0:N", {"a": "t[0]"}, "o = a", {"o": "A[i]"})
    sdfg.apply_gpu_transformations(simplify=False)
    assert host in state.nodes() and state.entry_node(host) is not None


def body_reading_a_device_element_on_the_host() -> dace.SDFG:
    """``A`` is stored on the device. A nested SDFG takes it as ``s``, and its host loop adds ``s[0]`` to each
    ``out[i]``."""
    body = dace.SDFG("add_on_the_host")
    body.add_array("s", [8], dace.float64)
    body.add_array("out", [8], dace.float64)
    loop = LoopRegion("over_out", "i < 8", "i", "i = 0", "i = i + 1")
    body.add_node(loop, is_start_block=True)
    step = loop.add_state("add", is_start_block=True)
    add = step.add_tasklet("add", {"o_in": None, "s_in": None}, {"o": None}, "o = o_in + s_in")
    step.add_edge(step.add_read("out"), None, add, "o_in", dace.Memlet("out[i]"))
    step.add_edge(step.add_read("s"), None, add, "s_in", dace.Memlet("s[0]"))
    step.add_edge(add, "o", step.add_write("out"), None, dace.Memlet("out[i]"))

    sdfg = dace.SDFG("body_reading_a_device_element_on_the_host")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("out", [8], dace.float64)
    state = sdfg.add_state("call")
    call = state.add_nested_sdfg(body, {"s": None, "out": None}, {"out": None})
    state.add_edge(state.add_read("A"), None, call, "s", dace.Memlet("A[0:8]"))
    state.add_edge(state.add_read("out"), None, call, "out", dace.Memlet("out[0:8]"))
    state.add_edge(call, "out", state.add_write("out"), None, dace.Memlet("out[0:8]"))
    sdfg.validate()
    for desc in sdfg.arrays.values():
        desc.storage = dtypes.StorageType.GPU_Global
    return sdfg


# Reproducer (never remove): host code in a nested SDFG read an element from device memory (npbench azimint_hist)
def test_a_device_element_a_body_reads_on_the_host_is_staged_on_the_host():
    """The tasklet of the nested SDFG only reads host memory."""
    sdfg = offloaded(body_reading_a_device_element_on_the_host())
    ((add, state),) = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.Tasklet)]
    read = [edge.data.data for edge in state.in_edges(add)]
    assert read and all(sdfg.arrays[name].storage == dtypes.StorageType.Default for name in read), read


def device_scalar_bound_through_a_host_map() -> dace.SDFG:
    """``for jb in map[0:2]: B[jb] = body(s=A)``. The scalar ``A`` is stored on the device, and a host tasklet reads it
    as ``s``."""
    body = dace.SDFG("read_s")
    body.add_scalar("s", dace.float64)
    body.add_symbol("jb", dace.int64)
    body.add_array("o", [2], dace.float64)
    inner = body.add_state("host_read")
    bump = inner.add_tasklet("bump", {"x": None}, {"y": None}, "y = x + 1")
    inner.add_edge(inner.add_read("s"), None, bump, "x", dace.Memlet("s[0]"))
    inner.add_edge(bump, "y", inner.add_write("o"), None, dace.Memlet("o[jb]"))

    sdfg = dace.SDFG("device_scalar_bound_through_a_host_map")
    sdfg.add_scalar("A", dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [2], dace.float64)
    state = sdfg.add_state("blocks")
    entry, exit_ = state.add_map("blocks", {"jb": "0:2"})
    call = state.add_nested_sdfg(body, {"s"}, {"o"})
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="s", memlet=dace.Memlet("A[0]"))
    state.add_memlet_path(call, exit_, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[0:2]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): a nested SDFG in a host map took a scalar. The copy of the scalar read a node outside its
# scope (0262dfdc40)
def test_a_device_scalar_a_host_maps_body_reads_on_the_host_is_read_from_host_memory():
    """The map stays on the host, and its tasklet reads a copy of ``A`` in host memory."""
    sdfg = device_scalar_bound_through_a_host_map()
    sdfg.apply_gpu_transformations(host_maps=map_guids(sdfg, "blocks"), simplify=False)
    ((bump, state),) = [
        (node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.Tasklet)
    ]
    assert not is_devicelevel_gpu(state.sdfg, state, bump), "one host read needs no kernel"
    (read,) = state.in_edges(bump)
    assert state.sdfg.arrays[read.data.data].storage != dtypes.StorageType.GPU_Global, read.data
    assert ("A", read.data.data) in copy_pairs(sdfg)


# Reproducer (never remove): a condition in a nested SDFG read a device pointer, and the pass did not finish for a read
# on an edge (#2553)
@pytest.mark.parametrize("in_condition", [False, True])
def test_a_scalar_a_nested_body_reads_on_the_host_is_bound_to_host_memory(in_condition):
    sdfg = offloaded(nested_body_reading_a_device_scalar(in_condition))
    reads = [name for edge in sdfg.all_interstate_edges() for name in edge.data.used_arrays(sdfg.arrays)]
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, ConditionalBlock):
            reads += [name for name in block.branches[0][0].get_free_symbols() if name in sdfg.arrays]
    assert reads and all(sdfg.arrays[name].storage == dtypes.StorageType.Default for name in reads), reads


# Reproducer (never remove): a map on the host ran before the kernel that an empty memlet puts first (fuzzing of #2553)
@pytest.mark.parametrize("small", (True, False), ids=("small_map", "host_map"))
def test_host_code_waits_for_the_kernel_that_an_ordering_edge_puts_first(small: bool):
    sdfg = dace.SDFG(f"ordered_kernels_{int(small)}")
    for name in "ABD":
        sdfg.add_array(name, [4, N], dace.float64)
    state = sdfg.add_state()
    first, second = state.add_access("A"), state.add_access("A")
    add_kernel(state, "first", "0:N", {"a": "B[0, i]"}, "o = a", {"o": "A[0, i]"}, output_nodes={"A": first})
    entry, exit_node = state.add_map("second", {"k": "0:4"} if small else {"k": "0:4", "i": "0:N"})
    copy = state.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    entries, exits = [entry], [exit_node]
    if small:
        inner_entry, inner_exit = state.add_map("inner", {"i": "0:N"})
        entries, exits = [entry, inner_entry], [inner_exit, exit_node]
    state.add_memlet_path(state.add_read("D"), *entries, copy, dst_conn="a", memlet=dace.Memlet("D[k, i]"))
    state.add_memlet_path(copy, *exits, second, src_conn="o", memlet=dace.Memlet("A[k, i]"))
    state.add_nedge(first, entry, dace.Memlet())
    sdfg.apply_gpu_transformations(simplify=False, host_maps=None if small else map_guids(sdfg, "second"))
    maps = [
        node.map
        for block in sdfg.bfs_nodes()
        for inside in ([block] if isinstance(block, dace.SDFGState) else block.states())
        for node in inside.nodes()
        if isinstance(node, nodes.MapEntry)
    ]
    assert [entry.label for entry in maps] == ["first_map", "inner" if small else "second"]
    assert maps[0].schedule == dace.ScheduleType.GPU_Device


def body_beside_a_kernel(host_code: str) -> tuple[dace.SDFG, list[str]]:
    """A kernel writes ``A``. In the same state, a nested SDFG copies ``A`` to ``C`` in a callback or in a map. Also
    returns the GUID of this map."""
    body = dace.SDFG("body")
    for name in "AC":
        body.add_array(name, [8], dace.float64)
    work = body.add_state()
    if host_code == "callback":
        body.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))
        task = work.add_tasklet("host", ["x"], ["y"], "y = host_only(x)")
        work.add_edge(work.add_read("A"), None, task, "x", dace.Memlet("A[0]"))
        work.add_edge(task, "y", work.add_write("C"), None, dace.Memlet("C[0]"))
    else:
        ends = {"x": dace.Memlet("A[i]")}, "y = x", {"y": dace.Memlet("C[i]")}
        work.add_mapped_tasklet("host", {"i": "0:8"}, *ends, external_edges=True)
    sdfg = dace.SDFG("body_beside_a_kernel")
    for name in "AC":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_view("V", [8], dace.float64)
    symbols = {}
    if host_code == "callback":
        sdfg.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))
        symbols["host_only"] = "host_only"
    state = sdfg.add_state()
    written = state.add_access("A")
    ends = {}, "o = 1.0", {"o": dace.Memlet("A[i]")}
    state.add_mapped_tasklet("kernel", {"i": "0:8"}, *ends, output_nodes={"A": written}, external_edges=True)
    call = state.add_nested_sdfg(body, {"A"}, {"C"}, symbols)
    state.add_edge(written, None, call, "A", dace.Memlet("A[0:8]"))
    state.add_edge(call, "C", state.add_write("C"), None, dace.Memlet("C[0:8]"))
    sdfg.validate()
    return sdfg, map_guids(sdfg, "host_map")


HOST_CODE_IN_A_BODY = ["callback", "host_maps", "host_data"]


# Reproducer (never remove): a kernel wrapped a nested SDFG with a callback or a host map (#2553)
@pytest.mark.parametrize("option", HOST_CODE_IN_A_BODY)
def test_host_code_in_a_nested_sdfg_beside_a_kernel_stays_on_the_host(option):
    sdfg, guids = body_beside_a_kernel("callback" if option == "callback" else "map")
    options = {"callback": {}, "host_maps": {"host_maps": guids}, "host_data": {"host_data": ["C"]}}[option]
    sdfg.apply_gpu_transformations(simplify=False, **options)
    ((task, state),) = [
        (n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet) and n.label == "host"
    ]
    assert not is_devicelevel_gpu(state.sdfg, state, task)
    assert map_schedules(sdfg)["kernel_map"] == dace.ScheduleType.GPU_Device


# Reproducer (never remove): ``host_data`` did not work for scalars or for an array that a nested SDFG takes through a
# view (#2553)
def test_host_data_holds_for_scalars_and_behind_views():
    sdfg = dace.SDFG("sum_into_a_scalar")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    add = {"o": dace.Memlet("s[0]", wcr="lambda a, b: a + b")}
    sdfg.add_state().add_mapped_tasklet(
        "sum", {"i": "0:8"}, {"a": dace.Memlet("A[i]")}, "o = a", add, external_edges=True
    )
    sdfg.apply_gpu_transformations(simplify=False, host_data=["s"])
    assert dace.ScheduleType.GPU_Device not in map_schedules(sdfg).values()

    sdfg, _ = body_beside_a_kernel("map")
    state = sdfg.start_state
    (edge,) = [edge for edge in state.edges() if isinstance(edge.dst, nodes.NestedSDFG)]
    view = state.add_access("V")
    state.remove_edge(edge)
    state.add_edge(edge.src, None, view, "views", dace.Memlet("A[0:8]"))
    state.add_edge(view, None, edge.dst, "A", dace.Memlet("V[0:8]"))
    sdfg.apply_gpu_transformations(simplify=False, host_data=["A"])
    assert dace.ScheduleType.GPU_Device not in map_schedules(sdfg).values()


def callback_beside_kernels_sdfg() -> dace.SDFG:
    """``B = 2 * A; B[1] = host_only(B[0]); A = 2 * B`` in one state. The callback runs between two kernels."""
    sdfg = dace.SDFG("callback_beside_kernels")
    for name in "AB":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))
    state = sdfg.add_state()
    task = state.add_tasklet("call_host", ["__inp"], ["__out"], "__out = host_only(__inp)")
    for name, source, target in (("before", "A", "B"), ("after", "B", "A")):
        access = state.add_access("B")
        add_kernel(
            state,
            name,
            "0:8",
            {"a": f"{source}[i]"},
            "o = 2 * a",
            {"o": f"{target}[i]"},
            input_nodes={"B": access},
            output_nodes={"B": access},
        )
        if name == "before":
            state.add_edge(access, None, task, "__inp", dace.Memlet("B[0]"))
        else:
            state.add_edge(task, "__out", access, None, dace.Memlet("B[1]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the pass did not finish if a callback and a kernel used the same array (#2553)
def test_a_callback_beside_kernels_reads_and_writes_host_memory():
    sdfg = offloaded(callback_beside_kernels_sdfg())
    ((task, state),) = [(n, s) for n, s in sdfg.all_nodes_recursive() if n.label == "call_host"]
    assert state.entry_node(task) is None
    assert all(sdfg.arrays[e.data.data].storage == dace.StorageType.Default for e in state.all_edges(task))
    assert list(map_schedules(sdfg).values()) == [dace.ScheduleType.GPU_Device] * 2


def test_a_consume_scope_is_refused_before_anything_changes():
    sdfg = dace.SDFG("kernel_then_consume")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_stream("S", dace.int32, transient=True)
    kernel = sdfg.add_state(is_start_block=True)
    add_kernel(kernel, "kernel", "0:256", {}, "o = 1.0", {"o": "A[i]"})
    state = sdfg.add_state_after(kernel)
    entry, exit_node = state.add_consume("consume", ("p", 4))
    task = state.add_tasklet("task", {"s"}, {}, "pass")
    state.add_edge(state.add_read("S"), None, entry, "IN_stream", dace.Memlet("S[0]", dynamic=True))
    state.add_edge(entry, "OUT_stream", task, "s", dace.Memlet("S[0]", dynamic=True))
    state.add_nedge(task, exit_node, dace.Memlet())
    with pytest.raises(NotImplementedError, match="consume"):
        sdfg.apply_gpu_transformations()
    assert all(
        n.schedule not in dace.dtypes.GPU_SCHEDULES
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry)
    )


def test_a_nested_sdfg_that_cannot_be_inlined_is_refused():
    inner = dace.SDFG("inner")
    inner.add_array("a", [256], dace.float64)
    add_kernel(inner.add_state(), "kernel", "0:256", {}, "o = 1.0", {"o": "a[i]"})
    sdfg = dace.SDFG("outer")
    sdfg.add_array("A", [256], dace.float64)
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(inner, {}, {"a"})
    nested.no_inline = True
    state.add_edge(nested, "a", state.add_write("A"), None, dace.Memlet("A[0:256]"))
    with pytest.raises(NotImplementedError, match="InlineSDFGs"):
        PrepareForOffloading().apply_pass(sdfg, {})


if __name__ == "__main__":
    test_fusing_the_wrappers_does_not_validate_before_the_copies_exist()
    test_the_host_tasklets_that_touch_an_array_beside_a_kernel_are_wrapped()
    test_a_host_accumulator_is_copied_once_each_way_and_not_wrapped()
    test_an_array_that_wrapped_code_only_reads_is_not_copied_back()
    test_an_array_that_wrapped_code_writes_is_no_constant_argument()
    test_a_view_of_two_arrays_does_not_mix_them_up()
    test_host_tasklets_on_both_sides_of_device_work_stay_apart()
    test_host_code_that_shares_a_scalar_with_a_kernel_of_scalars_joins_it()
    test_a_container_bound_twice_is_copied_before_the_host_reads_it()
    test_a_nested_sdfg_beside_a_kernel_on_the_same_array_is_offloaded()
    test_a_device_element_a_body_reads_on_the_host_is_staged_on_the_host()
    test_a_device_scalar_a_host_maps_body_reads_on_the_host_is_read_from_host_memory()
    for in_condition in (False, True):
        test_a_scalar_a_nested_body_reads_on_the_host_is_bound_to_host_memory(in_condition)
    for small in (True, False):
        test_host_code_waits_for_the_kernel_that_an_ordering_edge_puts_first(small)
    for option in HOST_CODE_IN_A_BODY:
        test_host_code_in_a_nested_sdfg_beside_a_kernel_stays_on_the_host(option)
    test_host_data_holds_for_scalars_and_behind_views()
    test_a_callback_beside_kernels_reads_and_writes_host_memory()
    test_a_consume_scope_is_refused_before_anything_changes()
    test_a_nested_sdfg_that_cannot_be_inlined_is_refused()
