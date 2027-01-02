# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Where the pass stores data: twins, scalars that kernels write, private and shared memory, streams and views."""

import pytest
from shared_graphs import (
    N,
    add_host_copy,
    add_kernel,
    copy_pairs,
    count_then_fill,
    cuda_backend,
    kernel_signatures,
    map_schedules,
    offloaded,
    register_array_two_kernels_share,
    sdfg_with_arrays,
)

import dace
from dace import Memlet, data, dtypes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import infer_types
from dace.sdfg import utils as sdutil
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToGPU

LENGTH = 16


def cpu_heap_sdfg() -> dace.SDFG:
    """A map that reads and writes arrays in ``CPU_Heap`` storage, which ``auto_optimize`` for the CPU sets."""
    sdfg = dace.SDFG("cpu_heap_offload")
    for name in ("A", "B"):
        sdfg.add_array(name, [32], dace.float64, storage=dace.dtypes.StorageType.CPU_Heap)
    state = sdfg.add_state("compute")
    add_kernel(state, "double", "0:32", {"a": "A[i]"}, "b = a * 2.0", {"b": "B[i]"})
    return sdfg


# Reproducer (never remove): a kernel used an array on the heap of the host (npbench vadv)
def test_a_kernel_uses_and_the_pass_reports_the_device_copies_of_arrays_on_the_heap():
    """Checks the graph, because validation accepts a kernel that uses the array on the host."""
    sdfg = cpu_heap_sdfg()
    placed = ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})["OffloadToGPU"]
    sdfg.validate()
    assert placed is not None and {name.split(".", 1)[1] for name in placed} == {"gpu_A", "gpu_B"}, placed
    ((entry, state),) = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    ends = (*state.in_edges(entry), *state.out_edges(state.exit_node(entry)))
    assert {edge.data.data for edge in ends} == {"gpu_A", "gpu_B"}


def test_a_graph_with_nothing_to_offload_reports_no_change():
    sdfg = dace.SDFG("host_only")
    sdfg.add_scalar("s", dace.float64)
    add_host_copy(sdfg.add_state(), "1.0", "s[0]")
    assert ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {}) is None


def column_major_input() -> dace.SDFG:
    """A kernel doubles the column-major ``A`` into ``B``."""
    sdfg = dace.SDFG("column_major_input")
    sdfg.add_array("A", [4, 8], dace.float64, strides=[1, 4])
    sdfg.add_array("B", [4, 8], dace.float64)
    state = sdfg.add_state("kernel")
    state.add_mapped_tasklet(
        "double",
        {"i": "0:4", "j": "0:8"},
        {"a": dace.Memlet("A[i, j]")},
        "b = 2 * a",
        {"b": dace.Memlet("B[i, j]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the twin of a column-major array was row-major and did not match the argument of a nested
# SDFG (ICON velocity tendencies, ac20c6ffd0)
def test_a_device_twin_keeps_the_layout_of_its_home():
    sdfg = offloaded(column_major_input())
    home, twin = sdfg.arrays["A"], sdfg.arrays["gpu_A"]
    assert (twin.strides, twin.total_size) == (home.strides, home.total_size), (twin.strides, home.strides)


# Reproducer (never remove): the pass used the array ``gpu_x`` of the program as the twin of ``x`` and overwrote it
# (#2553)
def test_an_argument_named_as_a_twin_is_left_alone():
    sdfg = sdfg_with_arrays("x", "host_x", "gpu_x")
    add_kernel(sdfg.add_state(), "kernel", "0:N", {"a": "x[i]", "b": "host_x[i]"}, "o = a + b", {"o": "gpu_x[i]"})
    pairs = copy_pairs(offloaded(sdfg))
    assert ("x", "gpu_x") not in pairs, pairs
    assert len(pairs) == 3 and all(
        sdfg.arrays[name].storage == dace.StorageType.Default for name in ("host_x", "gpu_x")
    )


def test_the_twin_of_external_memory_is_no_external_memory():
    sdfg = dace.SDFG("external_twin")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_transient("T", [256], dace.float64, lifetime=dace.dtypes.AllocationLifetime.External)
    kernel = sdfg.add_state(is_start_block=True)
    add_kernel(kernel, "kernel", "0:256", {}, "o = 1.0", {"o": "T[i]"})
    host = sdfg.add_state_after(kernel)
    add_host_copy(host, "T[0]", "A[0]")
    sdfg.apply_gpu_transformations(simplify=False)
    assert sdfg.arrays["T"].lifetime == dace.dtypes.AllocationLifetime.External
    assert sdfg.arrays["host_T"].lifetime != dace.dtypes.AllocationLifetime.External


def kernel_then_host_staging_copy() -> dace.SDFG:
    """A kernel writes ``A``. The host then copies ``A[0]`` into the scalar ``s``."""
    sdfg = dace.SDFG("kernel_then_host_staging_copy")
    sdfg.add_array("A", [8], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state("main", is_start_block=True)
    _, _, exit_node = add_kernel(
        state, "fill", "0:8", {}, "a = 1.0", {"a": "A[i]"}, schedule=dtypes.ScheduleType.GPU_Device
    )
    written = state.out_edges(exit_node)[0].dst
    state.add_edge(written, None, state.add_write("s"), None, dace.Memlet("A[0] -> [0]"))
    return sdfg


# Reproducer (never remove): a scalar on the host moved to the device, because it was copied from the output of a kernel
# (polybench durbin)
def test_a_host_copy_out_of_a_kernel_output_is_not_a_kernel_write():
    """The host issues the copy into ``s``, so ``s`` stays a scalar on the host."""
    sdfg = offloaded(kernel_then_host_staging_copy())
    assert isinstance(sdfg.arrays["s"], data.Scalar) and sdfg.arrays["s"].storage == dtypes.StorageType.Default


def kernel_writing_a_scalar_a_later_state_reads() -> dace.SDFG:
    """One state computes ``B = 2 * A`` in a kernel and ``acc = B[0] + 1; B[1] = 3 * acc`` in tasklets, which become
    kernels too. The next state computes ``A[0] = acc``."""
    sdfg = dace.SDFG("kernel_writing_a_scalar_a_later_state_reads")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("B", [256], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)

    produce = sdfg.add_state("produce")
    add_kernel(produce, "device", "0:256", {"inp": "A[i]"}, "out = inp * 2.0", {"out": "B[i]"})
    pick = produce.add_tasklet("pick", {"inp": None}, {"out": None}, "out = inp + 1.0")
    acc = produce.add_access("acc")
    produce.add_edge(produce.add_read("B"), None, pick, "inp", dace.Memlet("B[0]"))
    produce.add_edge(pick, "out", acc, None, dace.Memlet("acc[0]"))
    use = produce.add_tasklet("use", {"inp": None}, {"out": None}, "out = inp * 3.0")
    produce.add_edge(acc, None, use, "inp", dace.Memlet("acc[0]"))
    produce.add_edge(use, "out", produce.add_write("B"), None, dace.Memlet("B[1]"))

    consume = sdfg.add_state_after(produce, "consume")
    spread = consume.add_tasklet("spread", {"inp": None}, {"out": None}, "out = inp")
    consume.add_edge(consume.add_read("acc"), None, spread, "inp", dace.Memlet("acc[0]"))
    consume.add_edge(spread, "out", consume.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): a kernel wrote a scalar that it took by value, so the write was lost (polybench durbin)
def test_a_scalar_a_kernel_writes_and_a_later_state_reads_is_device_resident():
    """The scalar must be in device memory, and the kernel must take a pointer to it."""
    sdfg = kernel_writing_a_scalar_a_later_state_reads()
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()

    written = [name for name, desc in sdfg.arrays.items() if name.startswith("acc") and desc.transient]
    resident = [name for name in written if sdfg.arrays[name].storage in GPU_RESIDENT_STORAGES]
    assert resident, written
    signatures = kernel_signatures(sdfg)
    assert signatures
    by_value = [line for line in signatures for name in resident if f"double {name}" in line]
    assert not by_value, by_value


def ordering_edge_after_a_kernel() -> dace.SDFG:
    """A kernel writes ``A``, and a second kernel reads the scalar ``s``. An empty memlet leads from ``A`` to ``s``."""
    sdfg = dace.SDFG("ordering_edge_after_a_kernel")
    sdfg.add_array("A", [LENGTH], dace.float64)
    sdfg.add_array("B", [LENGTH], dace.float64)
    sdfg.add_scalar("s", dace.float64)
    state = sdfg.add_state("ordered")
    _, _, exit_a = add_kernel(state, "write_a", f"0:{LENGTH}", {}, "o = 1.0", {"o": "A[i]"})
    written = state.out_edges(exit_a)[0].dst
    _, entry_b, _ = add_kernel(state, "scale_b", f"0:{LENGTH}", {"inp": "s[0]"}, "o = inp * 2.0", {"o": "B[i]"})
    state.add_nedge(written, state.in_edges(entry_b)[0].src, dace.Memlet())
    sdfg.validate()
    return sdfg


# Reproducer (never remove): an empty memlet into a scalar moved the scalar to the device (CloudSC zpsupsatsrce)
def test_an_ordering_edge_does_not_make_a_scalar_device_written():
    """No kernel writes ``s``, so the kernel takes it by value and it needs no copy."""
    sdfg = offloaded(ordering_edge_after_a_kernel())
    assert isinstance(sdfg.arrays["s"], data.Scalar), sdfg.arrays["s"]
    assert not [name for name in sdfg.arrays if name != "s" and name.endswith("_s")], list(sdfg.arrays)


# Reproducer (never remove): after ``simplify``, a host tasklet wrote an integer in device memory (review of #2553)
def test_an_integer_sum_that_starts_on_the_host_is_still_valid_after_simplify():
    sdfg = count_then_fill.to_sdfg()
    sdfg.apply_gpu_transformations()
    assert list(map_schedules(sdfg).values()) == [dace.ScheduleType.GPU_Device] * 2
    with cuda_backend():
        assert sdfg.generate_code()


# Reproducer (never remove): if a kernel wrote one scalar, the scalars of all nested SDFGs became arrays (#2553)
def test_the_scalars_in_the_body_of_a_kernel_stay_scalars():
    body = dace.SDFG("body")
    for name in "ab":
        body.add_array(name, [LENGTH], dace.float64)
    body.add_symbol("i", dace.int64)
    body.add_scalar("local", dace.float64, transient=True)
    work = body.add_state()
    double = work.add_tasklet("double", ["x"], ["o"], "o = 2 * x")
    keep = work.add_tasklet("keep", ["x"], ["o"], "o = x")
    local = work.add_access("local")
    work.add_edge(work.add_read("a"), None, double, "x", dace.Memlet("a[i]"))
    work.add_edge(double, "o", local, None, dace.Memlet("local[0]"))
    work.add_edge(local, None, keep, "x", dace.Memlet("local[0]"))
    work.add_edge(keep, "o", work.add_write("b"), None, dace.Memlet("b[i]"))

    sdfg = dace.SDFG("scalars_in_a_body")
    for name in "AB":
        sdfg.add_array(name, [LENGTH], dace.float64)
    sdfg.add_scalar("total", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": f"0:{LENGTH}"})
    call = state.add_nested_sdfg(body, {"a"}, {"b"}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="a", memlet=dace.Memlet(f"A[0:{LENGTH}]"))
    state.add_memlet_path(call, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet(f"B[0:{LENGTH}]"))
    reduce = state.add_reduce("lambda x, y: x + y", None, 0)
    state.add_nedge(state.add_read("A"), reduce, dace.Memlet(f"A[0:{LENGTH}]"))
    state.add_nedge(reduce, state.add_write("total"), dace.Memlet("total[0]"))

    offloaded(sdfg)
    assert isinstance(sdfg.arrays["total"], data.Array), "the kernel writes it"
    assert isinstance(body.arrays["local"], data.Scalar), "each thread has its own"


# Reproducer (never remove): the pass took the exit of a thread-block map for the exit of the kernel, so a scalar inside
# the kernel became an array (review of #2553)
def test_a_scalar_that_a_thread_block_map_writes_for_its_kernel_stays_a_scalar():
    """Each block sums its row of ``A`` in ``total``."""
    sdfg = dace.SDFG("scalar_of_a_block")
    sdfg.add_array("A", [LENGTH, 32], dace.float64)
    sdfg.add_array("B", [LENGTH], dace.float64)
    sdfg.add_scalar("total", dace.float64, transient=True)
    state = sdfg.add_state()
    blocks, blocks_exit = state.add_map("blocks", {"b": f"0:{LENGTH}"}, schedule=dtypes.ScheduleType.GPU_Device)
    threads, threads_exit = state.add_map("threads", {"i": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    term = state.add_tasklet("term", ["a"], ["o"], "o = a")
    keep = state.add_tasklet("keep", ["t"], ["o"], "o = t")
    total = state.add_access("total")
    add = dace.Memlet("total[0]", wcr="lambda x, y: x + y")
    state.add_memlet_path(state.add_read("A"), blocks, threads, term, dst_conn="a", memlet=dace.Memlet("A[b, i]"))
    state.add_memlet_path(term, threads_exit, total, src_conn="o", memlet=add)
    state.add_edge(total, None, keep, "t", dace.Memlet("total[0]"))
    state.add_memlet_path(keep, blocks_exit, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[b]"))
    sdfg.validate()

    offloaded(sdfg)
    assert isinstance(sdfg.arrays["total"], data.Scalar)


def test_an_opaque_scalar_that_a_kernel_writes_is_refused():
    sdfg = dace.SDFG("opaque")
    sdfg.add_scalar("handle", dtypes.opaque("handle_t"), transient=True)
    add_kernel(sdfg.add_state(), "kernel", "0:4", {}, "o = 0", {"o": "handle[0]"})
    with pytest.raises(NotImplementedError, match="handle"):
        offloaded(sdfg)


def kernel_with_a_shared_tile() -> dace.SDFG:
    """A kernel with two inner maps. The first copies ``A`` into the ``GPU_Shared`` transient ``tile``, and the second
    reads it."""
    sdfg = dace.SDFG("kernel_with_a_shared_tile")
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_array("B", [64], dace.float64)
    sdfg.add_transient("tile", [32], dace.float64, storage=dtypes.StorageType.GPU_Shared)
    state = sdfg.add_state("kernel")
    blocks, blocks_exit = state.add_map("blocks", {"b": "0:2"})
    load_entry, load_exit = state.add_map("load", {"t": "0:32"})
    use_entry, use_exit = state.add_map("use", {"t": "0:32"})
    load = state.add_tasklet("load", {"a": None}, {"o": None}, "o = a")
    use = state.add_tasklet("use", {"s": None}, {"o": None}, "o = s * 2")
    tile = state.add_access("tile")
    state.add_memlet_path(
        state.add_read("A"), blocks, load_entry, load, dst_conn="a", memlet=dace.Memlet("A[b * 32 + t]")
    )
    state.add_memlet_path(load, load_exit, tile, src_conn="o", memlet=dace.Memlet("tile[t]"))
    state.add_memlet_path(tile, use_entry, use, dst_conn="s", memlet=dace.Memlet("tile[t]"))
    state.add_memlet_path(
        use, use_exit, blocks_exit, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[b * 32 + t]")
    )
    sdfg.validate()
    return sdfg


# Reproducer (never remove): a tile in shared memory became a register of each thread (1ae2f04579)
def test_a_shared_memory_transient_keeps_its_storage():
    sdfg = offloaded(kernel_with_a_shared_tile())
    assert sdfg.arrays["tile"].storage == dtypes.StorageType.GPU_Shared


# Reproducer (never remove): two kernels used a register array, which is on the stack of the host (ICON, ac20c6ffd0)
def test_a_register_array_two_kernels_share_is_device_memory():
    sdfg = offloaded(register_array_two_kernels_share())
    assert sdfg.arrays["tmp"].storage == dtypes.StorageType.GPU_Global


# Reproducer (never remove): the pass made the thread-block maps of the user sequential (#2553)
def test_thread_block_maps_stay_and_share_their_buffer():
    """One thread-block map fills ``T``, and the next reads it. In a register, each thread would have its own ``T``."""
    sdfg = dace.SDFG("thread_block_maps")
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_transient("T", [32], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("blocks", {"b": "0:64:32"}, schedule=dtypes.ScheduleType.GPU_Device)
    first, first_exit = state.add_map("first", {"i": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    second, second_exit = state.add_map("second", {"i": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    fill = state.add_tasklet("fill", [], ["o"], "o = b + i")
    reverse = state.add_tasklet("reverse", ["t"], ["o"], "o = t")
    state.add_nedge(entry, first, dace.Memlet())
    state.add_nedge(first, fill, dace.Memlet())
    buffer = state.add_access("T")
    state.add_memlet_path(fill, first_exit, buffer, src_conn="o", memlet=dace.Memlet("T[i]"))
    state.add_memlet_path(buffer, second, reverse, dst_conn="t", memlet=dace.Memlet("T[31 - i]"))
    state.add_memlet_path(
        reverse, second_exit, exit_, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[b + i]")
    )
    sdfg.validate()

    offloaded(sdfg)
    assert [entry.map.schedule, first.map.schedule, second.map.schedule] == [
        dtypes.ScheduleType.GPU_Device,
        dtypes.ScheduleType.GPU_ThreadBlock,
        dtypes.ScheduleType.GPU_ThreadBlock,
    ]
    assert sdfg.arrays["T"].storage == dtypes.StorageType.Default, "code generation makes it shared memory"


# Reproducer (never remove): all threads of a kernel shared one scratch array in device memory (#2553)
def test_a_transient_one_kernel_of_a_nested_sdfg_uses_is_a_register():
    body = dace.SDFG("body")
    body.add_array("A", [LENGTH], dace.float64)
    body.add_transient("scratch", [2], dace.float64)
    work = body.add_state()
    entry, exit_node = work.add_map("scale", {"i": f"0:{LENGTH}"})
    fill = work.add_tasklet("fill", ["a"], ["o"], "o = 2 * a")
    keep = work.add_tasklet("keep", ["s"], ["o"], "o = s")
    scratch = work.add_access("scratch")
    work.add_memlet_path(work.add_read("A"), entry, fill, dst_conn="a", memlet=dace.Memlet("A[i]"))
    work.add_edge(fill, "o", scratch, None, dace.Memlet("scratch[1]"))
    work.add_edge(scratch, None, keep, "s", dace.Memlet("scratch[1]"))
    work.add_memlet_path(keep, exit_node, work.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    sdfg = dace.SDFG("nested_scratch")
    sdfg.add_array("A", [LENGTH], dace.float64)
    state = sdfg.add_state()
    call = state.add_nested_sdfg(body, {"A"}, {"A"})
    state.add_edge(state.add_read("A"), None, call, "A", dace.Memlet(f"A[0:{LENGTH}]"))
    state.add_edge(call, "A", state.add_write("A"), None, dace.Memlet(f"A[0:{LENGTH}]"))

    offloaded(sdfg)
    infer_types.set_default_schedule_and_storage_types(sdfg)
    assert sdfg.arrays["scratch"].storage == dtypes.StorageType.Register


# Reproducer (never remove): a tile that all threads of a block share became a register of each thread (#2553)
def test_a_tile_shared_by_the_blocks_in_two_nested_sdfgs_is_no_register():
    sdfg = sdfg_with_arrays("A", "B")
    sdfg.add_transient("tile", [8], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"b": "0:N"})
    tile = state.add_access("tile")
    for label, source, target in (("fill", "A[j]", "tile[j]"), ("use", "tile[7 - j]", "B[j]")):
        body = dace.SDFG(label)
        read, write = source.split("[")[0], target.split("[")[0]
        for name in (read, write):
            body.add_array(name, sdfg.arrays[name].shape, dace.float64)
        body.add_state().add_mapped_tasklet(
            "threads",
            {"j": "0:8"},
            {"x": Memlet(source)},
            "y = x",
            {"y": Memlet(target)},
            schedule=dace.ScheduleType.GPU_ThreadBlock,
            external_edges=True,
        )
        call = state.add_nested_sdfg(body, {read}, {write})
        if label == "fill":
            state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="A", memlet=Memlet("A[0:N]"))
            state.add_edge(call, "tile", tile, None, Memlet("tile[0:8]"))
        else:
            state.add_edge(tile, None, call, "tile", Memlet("tile[0:8]"))
            state.add_memlet_path(call, exit_node, state.add_write("B"), src_conn="B", memlet=Memlet("B[0:N]"))
    offloaded(sdfg)
    infer_types.set_default_schedule_and_storage_types(sdfg)
    assert sdfg.arrays["tile"].storage == dace.StorageType.GPU_Shared


def test_an_array_that_a_kernel_writes_inside_its_map_is_no_constant_argument():
    """The access node of the write is inside the map, so no edge leaves the map with ``A``."""
    sdfg = dace.SDFG("written_inside_the_map")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    double = state.add_tasklet("double", {"a"}, {"o"}, "o = 2 * a")
    shift = state.add_tasklet("shift", {"a"}, {"o"}, "o = a + 1")
    inside = state.add_access("A")
    state.add_memlet_path(state.add_read("A"), entry, double, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(double, "o", inside, None, dace.Memlet("A[i]"))
    state.add_edge(inside, None, shift, "a", dace.Memlet("A[i]"))
    state.add_memlet_path(shift, exit_node, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    kernels = kernel_signatures(sdfg)
    assert kernels and not any("const double* __restrict__ A" in line for line in kernels), kernels


# Reproducer (never remove): a stream that a kernel fills stayed on the host, and code generation failed (#2553)
def test_a_stream_that_a_kernel_fills_is_on_the_device():
    sdfg = sdfg_with_arrays("A", "B")
    sdfg.add_stream("found", dace.float64, transient=True, buffer_size=N)
    push = sdfg.add_state(is_start_block=True)
    add_kernel(push, "kernel", "0:N", {"a": "A[i]"}, "o = a", {"o": "found[0]"})
    drain = sdfg.add_state_after(push)
    drain.add_nedge(drain.add_read("found"), drain.add_write("B"), Memlet("B[0:N]"))
    offloaded(sdfg)
    assert sdfg.arrays["found"].storage == dace.StorageType.GPU_Global
    with cuda_backend():
        assert sdfg.generate_code()


def view_on_both_sides_sdfg() -> dace.SDFG:
    """``C_view`` is a view of ``C``. A kernel reads it in one state, and host code reads it in the next (npbench
    mandelbrot2)."""
    sdfg = dace.SDFG("view_on_both_sides")
    sdfg.add_array("C", [4, 5], dace.float64)
    sdfg.add_array("out", [20], dace.float64)
    sdfg.add_array("total", [1], dace.float64)
    sdfg.add_view("C_view", [20], dace.float64)

    device = sdfg.add_state("on_the_device", is_start_block=True)
    flat = device.add_access("C_view")
    device.add_edge(device.add_read("C"), None, flat, "views", dace.Memlet("C[0:4, 0:5]"))
    entry, exit_ = device.add_map("scale", dict(i="0:20"))
    scale = device.add_tasklet("scale", {"x"}, {"y"}, "y = x * 2.0")
    device.add_memlet_path(flat, entry, scale, dst_conn="x", memlet=dace.Memlet("C_view[i]"))
    device.add_memlet_path(scale, exit_, device.add_write("out"), src_conn="y", memlet=dace.Memlet("out[i]"))

    host = sdfg.add_state("on_the_host")
    sdfg.add_edge(device, host, dace.InterstateEdge())
    host_flat = host.add_access("C_view")
    host.add_edge(host.add_read("C"), None, host_flat, "views", dace.Memlet("C[0:4, 0:5]"))
    pick = host.add_tasklet("pick", {"x"}, {"y"}, "y = x")
    host.add_edge(host_flat, None, pick, "x", dace.Memlet("C_view[0]"))
    host.add_edge(pick, "y", host.add_write("total"), None, dace.Memlet("total[0]"))

    sdfg.fill_scope_connectors()
    sdfg.validate()
    return sdfg


# Reproducer (never remove): a view was not stored where its container was (npbench mandelbrot2, 7e2b80fce9)
def test_a_view_of_a_staged_container_is_staged_with_it():
    """A view has one storage. A view that kernels and host code read therefore needs a twin."""
    sdfg = offloaded(view_on_both_sides_sdfg())

    views = {name: desc for name, desc in sdfg.arrays.items() if isinstance(desc, dace.data.View)}
    assert len(views) > 1, f"the view was not staged with its container: {sorted(views)}"

    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data not in views:
                continue
            origin = sdutil.get_last_view_node(state, node)
            assert origin is not None, f"{node.data} in {state.label} aliases nothing"
            assert views[node.data].storage == sdfg.arrays[origin.data].storage, (
                f"{node.data} ({views[node.data].storage}) does not live where "
                f"{origin.data} ({sdfg.arrays[origin.data].storage}) does"
            )


# Reproducer (never remove): a kernel used the twin of a reference, but nothing sets the twin (#2553)
def test_a_reference_in_a_kernel_is_refused():
    sdfg = sdfg_with_arrays("A")
    sdfg.add_reference("r", [N], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_edge(state.add_read("A"), None, state.add_write("r"), "set", Memlet("A[0:N]"))
    add_kernel(sdfg.add_state_after(state), "kernel", "0:N", {}, "o = 2.0", {"o": "r[i]"})
    with pytest.raises(NotImplementedError, match="reference 'r'"):
        offloaded(sdfg)


# Reproducer (never remove): the host read device memory through a reference to an array that a kernel wrote (#2553)
@pytest.mark.parametrize("through_view", [False, True])
def test_a_reference_to_what_a_kernel_writes_is_refused(through_view):
    sdfg = sdfg_with_arrays("A", "B")
    sdfg.add_reference("r", [N], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    add_kernel(state, "kernel", "0:N", {}, "o = 2.0", {"o": "A[i]"})
    point = sdfg.add_state_after(state)
    source = point.add_read("A")
    if through_view:
        sdfg.add_view("v", [N], dace.float64)
        view = point.add_access("v")
        point.add_edge(source, None, view, "views", Memlet("A[0:N]"))
        source = view
    point.add_edge(source, None, point.add_write("r"), "set", Memlet(f"{source.data}[0:N]"))
    add_host_copy(sdfg.add_state_after(point), "r[2]", "B[0]")
    with pytest.raises(NotImplementedError, match="reference 'r'"):
        offloaded(sdfg)


# Reproducer (never remove): a kernel read the array of a structure through a host pointer (#2553)
def test_a_structure_in_a_kernel_is_refused():
    sdfg = sdfg_with_arrays("B")
    sdfg.add_datadesc("s", dace.data.Structure({"values": dace.float64[8]}, name="Values"))
    sdfg.add_view("v", [8], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("v")
    state.add_edge(state.add_read("s"), None, view, "views", Memlet("s.values[0:8]"))
    add_kernel(state, "kernel", "0:8", {"x": "v[i]"}, "o = x", {"o": "B[i]"}, input_nodes={"v": view})
    with pytest.raises(NotImplementedError, match="structure or container array in host memory"):
        offloaded(sdfg)


if __name__ == "__main__":
    test_a_kernel_uses_and_the_pass_reports_the_device_copies_of_arrays_on_the_heap()
    test_a_graph_with_nothing_to_offload_reports_no_change()
    test_a_device_twin_keeps_the_layout_of_its_home()
    test_an_argument_named_as_a_twin_is_left_alone()
    test_the_twin_of_external_memory_is_no_external_memory()
    test_a_host_copy_out_of_a_kernel_output_is_not_a_kernel_write()
    test_a_scalar_a_kernel_writes_and_a_later_state_reads_is_device_resident()
    test_an_ordering_edge_does_not_make_a_scalar_device_written()
    test_an_integer_sum_that_starts_on_the_host_is_still_valid_after_simplify()
    test_the_scalars_in_the_body_of_a_kernel_stay_scalars()
    test_a_scalar_that_a_thread_block_map_writes_for_its_kernel_stays_a_scalar()
    test_an_opaque_scalar_that_a_kernel_writes_is_refused()
    test_a_shared_memory_transient_keeps_its_storage()
    test_a_register_array_two_kernels_share_is_device_memory()
    test_thread_block_maps_stay_and_share_their_buffer()
    test_a_transient_one_kernel_of_a_nested_sdfg_uses_is_a_register()
    test_a_tile_shared_by_the_blocks_in_two_nested_sdfgs_is_no_register()
    test_an_array_that_a_kernel_writes_inside_its_map_is_no_constant_argument()
    test_a_stream_that_a_kernel_fills_is_on_the_device()
    test_a_view_of_a_staged_container_is_staged_with_it()
    test_a_reference_in_a_kernel_is_refused()
    for through_view in (False, True):
        test_a_reference_to_what_a_kernel_writes_is_refused(through_view)
    test_a_structure_in_a_kernel_is_refused()
