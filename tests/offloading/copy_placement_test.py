# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Where the pass inserts copies: at the entry, before host code, around conditionals and returns. A state that
overwrites a whole array needs no copy."""

import ast
from copy import deepcopy

import numpy as np
import pytest
from shared_graphs import (
    N,
    add_branch,
    add_host_copy,
    add_kernel,
    copies,
    copy_pairs,
    fill_then_maybe_a_kernel,
    in_a_loop,
    later_arm_writes_then_gap_then_host_read,
    map_schedules,
    offloaded,
    sdfg_with_arrays,
)

import dace
from dace import Memlet, dtypes
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import GPUTransformMap
from dace.transformation.optimizer import Optimizer
from dace.transformation.passes.offloading import OffloadToGPU, PrepareForOffloading
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising


# Reproducer (never remove): a copy to the device after a host state separated it from the kernels, so they could not
# form a persistent kernel (gpu_scalar_execution_context_test, a49b491103)
@pytest.mark.parametrize("branch_first", [False, True])
def test_the_first_copy_of_an_argument_stands_at_the_entry(branch_first):
    """The copy does not move before a branch, which may return."""
    sdfg = dace.SDFG("first_copy")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_symbol("c", dace.int64)
    init = sdfg.add_state(is_start_block=True)
    add_host_copy(init, "12.3", "t[0]")
    before = init
    if branch_first:
        before, arm = add_branch(sdfg, init, "c > 0")
        arm.add_node(ReturnBlock("leave"), is_start_block=True)
    kernel = sdfg.add_state("kernel")
    sdfg.add_edge(before, kernel, dace.InterstateEdge())
    add_kernel(kernel, "add", "0:16", {"a": "A[i]", "s": "t[0]"}, "o = a + s", {"o": "A[i]"})
    sdfg.validate()
    sdfg.apply_gpu_transformations(simplify=False)
    assert sdfg.start_block.label.startswith("copy_A_") != branch_first, sdfg.start_block.label
    (copied,) = [state for state in sdfg.states() if state.label.startswith("copy_A_to_gpu")]
    assert (sdfg.in_degree(copied) == 0) != branch_first


#: More states than the recursion limit of Python, which is 1000.
LONG_CHAIN = 1100


def empty_chain_then_kernel(length: int) -> dace.SDFG:
    """``length`` empty states and then a kernel over ``A``."""
    sdfg = dace.SDFG("empty_chain_then_kernel")
    sdfg.add_array("A", [16], dace.float64)
    previous = sdfg.add_state("first", is_start_block=True)
    for index in range(length - 1):
        previous = sdfg.add_state_after(previous, f"empty_{index}")
    last = sdfg.add_state_after(previous, "kernel")
    add_kernel(last, "scale", "0:16", {"a": "A[i]"}, "o = a * 2.0", {"o": "A[i]"})
    return sdfg


def test_the_placement_does_not_recurse_once_per_block():
    """The chain is longer than the recursion limit. No state in it uses ``A``, so the copy is at the entry."""
    sdfg = empty_chain_then_kernel(LONG_CHAIN)
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})
    assert sdfg.start_block.label.startswith("copy_A_"), sdfg.start_block.label
    assert sdfg.number_of_nodes() == LONG_CHAIN + 3


def host_tasklet_behind_an_interstate_read() -> dace.SDFG:
    """A map over ``A``, an interstate edge that reads ``C``, and a state with a host tasklet that writes ``A[0]``."""
    sdfg = dace.SDFG("host_tasklet_behind_an_interstate_read")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("C", [256], dace.int64)
    first = sdfg.add_state("device_work")
    add_kernel(first, "scale", "0:256", {"inp": "A[i]"}, "out = inp * 2.0", {"out": "A[i]"})
    second = sdfg.add_state("host_work")
    tasklet = second.add_tasklet("bump", {"inp": None}, {"out": None}, "out = inp + 1.0")
    second.add_edge(second.add_read("A"), None, tasklet, "inp", dace.Memlet("A[0]"))
    second.add_edge(tasklet, "out", second.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"k": "C[0]"}))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): after an interstate read, a host tasklet wrote the array on the device (tsvc s315)
def test_an_interstate_read_does_not_hand_the_next_state_the_device_name():
    """The host tasklet after the edge writes host memory."""
    sdfg = host_tasklet_behind_an_interstate_read()
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()
    host_state = next(state for state in sdfg.states() if state.label == "host_work")
    written = {edge.data.data for edge in host_state.edges() if not edge.data.is_empty()}
    assert not [name for name in written if sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global], written


def fallback_arm_first_then_an_interstate_read() -> dace.SDFG:
    """A conditional with a host loop in its first arm and a kernel in its second. A later edge reads ``A[0]``, and
    nothing else uses ``A``."""
    sdfg = dace.SDFG("fallback_arm_first_then_an_interstate_read")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [4], dace.int64)
    sdfg.add_array("B", [16], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)

    dispatch = ConditionalBlock("dispatch")
    fallback = ControlFlowRegion("fallback", sdfg=sdfg)
    loop = LoopRegion("seq", "i < 16", "i", "i = 0", "i = i + 1")
    fallback.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    bump = body.add_tasklet("bump", {"inp": None}, {"out": None}, "out = inp + 1.0")
    body.add_edge(body.add_read("B"), None, bump, "inp", dace.Memlet("B[i]"))
    body.add_edge(bump, "out", body.add_write("B"), None, dace.Memlet("B[i]"))
    dispatch.add_branch(CodeBlock("N < 4"), fallback)
    parallel = ControlFlowRegion("parallel", sdfg=sdfg)
    add_kernel(
        parallel.add_state("par", is_start_block=True),
        "bump_all",
        "0:16",
        {"inp": "B[i]"},
        "out = inp + 1.0",
        {"out": "B[i]"},
    )
    dispatch.add_branch(None, parallel)
    sdfg.add_node(dispatch)
    sdfg.add_edge(start, dispatch, dace.InterstateEdge())

    between = sdfg.add_state("between")
    add_kernel(between, "double", "0:16", {"inp": "B[i]"}, "out = inp * 2.0", {"out": "B[i]"})
    sdfg.add_edge(dispatch, between, dace.InterstateEdge())
    after = sdfg.add_state("after")
    add_kernel(after, "shift", "0:16", {"inp": "B[i]"}, "out = inp + k", {"out": "B[i]"})
    sdfg.add_edge(between, after, dace.InterstateEdge(assignments={"k": "A[0]"}))
    sdfg.validate()
    # The caller passes both arrays in device memory
    for desc in sdfg.arrays.values():
        desc.storage = dtypes.StorageType.GPU_Global
    return sdfg


# Reproducer (never remove): the pass lost the side of an array in a branch, so the next edge read device memory (QE
# vexx_k)
def test_an_edge_after_a_conditional_reads_the_twin_of_an_argument():
    """No arm uses ``A``. The edge reads its twin on the host, and one copy fills the twin."""
    sdfg = offloaded(fallback_arm_first_then_an_interstate_read())

    edge = next(edge for edge in sdfg.all_interstate_edges() if edge.dst.label == "after")
    assert set(edge.data.used_arrays(sdfg.arrays)) == {"host_A"}, edge.data.assignments
    assert [pair for pair in copy_pairs(sdfg) if "A" in pair] == [("A", "host_A")]


@dace.program
def read_on_both_sides_of_a_loop(A: dace.float64[N], B: dace.float64[N]):
    for k in range(N):
        for i in dace.map[0:N]:
            B[i] = B[i] + A[i]
        if A[k] > 1.0:
            for i in dace.map[0:N]:
                B[i] = B[i] * 2.0


def test_an_array_that_nothing_writes_is_copied_once_when_its_reads_alternate_in_a_loop():
    """In every iteration, a kernel and a condition read ``A``."""
    sdfg = offloaded(read_on_both_sides_of_a_loop.to_sdfg(simplify=True))
    assert [copy for copy in copies(sdfg) if "A" in copy] == [("A", "gpu_A", sdfg)]


@dace.program
def laplace_program(A: dace.float64[N], T: dace.int64):
    tmp = np.zeros_like(A)
    for _ in range(T):
        for i in dace.map[1 : N - 1]:
            tmp[i] = A[i - 1] - 2 * A[i] + A[i + 1]
        for i in dace.map[1 : N - 1]:
            A[i] = tmp[i - 1] - 2 * tmp[i] + tmp[i + 1]


# Reproducer (never remove): an array that nothing writes was copied back, which wrote to an input (laplace, a01de1e1a3)
def test_a_map_over_a_read_only_container_survives_being_nested():
    """``GPUTransformMap`` nests the map. The nested SDFG cannot write back an array that it only reads."""
    sdfg = laplace_program.to_sdfg()
    matches = list(Optimizer(sdfg).get_pattern_matches(patterns=[GPUTransformMap]))
    assert matches

    for match in matches:
        candidate = deepcopy(sdfg)
        cfg = candidate.cfg_list[match.cfg_id]
        target = cfg.sdfg if not isinstance(cfg, dace.SDFG) else cfg
        graph = cfg.node(match.state_id) if match.state_id >= 0 else cfg
        match._sdfg = target
        match.apply(graph, target)
        candidate.validate()


@dace.program
def kernel_arm_then_host_read(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    if c > 0:
        for i in dace.map[0:N]:
            A[i] = A[i] * 2.0
    B[0] = A[0]


def test_the_copies_of_a_one_armed_conditional_stay_inside_its_arm():
    """The path that skips the arm pays for no copy."""
    sdfg = offloaded(kernel_arm_then_host_read.to_sdfg(simplify=True))
    guard = next(block for block in sdfg.nodes() if isinstance(block, ConditionalBlock))
    ((_, arm),) = guard.branches

    assert {copy for copy in copies(sdfg) if "gpu_A" in copy} == {("A", "gpu_A", arm), ("gpu_A", "A", arm)}


# Reproducer (never remove): after a branch, the pass did not know the side of a container that only the later arm used
# (03eec51bdb)
def test_the_blocks_after_a_conditional_know_where_its_later_arm_left_the_data():
    sdfg = offloaded(later_arm_writes_then_gap_then_host_read())
    undeclared = {
        (state.label, node.data)
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data not in sdfg.arrays
    }
    assert not undeclared, undeclared
    read = next(state for state in sdfg.states() if state.label == "read_T")
    (read_T,) = [node for node in read.data_nodes() if node.data in ("T", "host_T")]
    assert sdfg.arrays[read_T.data].storage != dace.StorageType.GPU_Global
    assert ("T", read_T.data) in copy_pairs(sdfg), copy_pairs(sdfg)


# Reproducer (never remove): the path that skips the branch did not fill the twin that the host reads next (review of
# #2553)
def test_the_path_without_a_kernel_fills_what_the_host_reads_next():
    sdfg = fill_then_maybe_a_kernel.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False)
    (branch,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    blocks = list(sdfg.bfs_nodes())
    after = [block for block in blocks[blocks.index(branch) + 1 :] if isinstance(block, dace.SDFGState)]
    readers = [state for state in after if "host_T" in {node.data for node in state.source_nodes()}]
    assert readers, "the host reads T after the branch"
    # The path that skips the branch runs these states
    outside = [block for block in blocks[: blocks.index(readers[0])] if isinstance(block, dace.SDFGState)]
    assert ("T", "host_T") in [pair for state in outside for pair in copy_pairs(state)]


@dace.program
def loop_ending_in_host_branches(A: dace.float64[N], B: dace.float64[N], X: dace.float64[4], c: dace.int64):
    for k in range(4):
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0
        if c > 2:
            A[0] = X[0]
        elif c > 1:
            A[1] = X[1]
        elif c > 0:
            A[2] = X[2]
        else:
            A[3] = X[3]


# Reproducer (never remove): a loop that ended in a branch got one copy per arm (CloudSC)
def test_a_loop_ending_in_a_conditional_copies_back_to_the_device_once():
    """``host_data`` keeps ``X`` on the host, so every arm writes ``A`` there."""
    sdfg = loop_ending_in_host_branches.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(simplify=False, host_data=["X"])
    copied = [copy[:2] for copy in copies(sdfg) if in_a_loop(copy.region)]
    assert [pair for pair in copied if "gpu_A" in pair] == [("A", "gpu_A")], copied


#: A row of this many conditionals has 2^32 paths. The pass visits each arm once.
IN_A_ROW = 32


@dace.program
def conditionals_in_a_row(A: dace.float64[N], c: dace.int64):
    for step in range(3):
        for i in dace.map[0:N]:
            A[i] = A[i] * 0.5
        for j in dace.unroll(range(IN_A_ROW)):
            if c > j:
                for i in dace.map[0:N]:
                    A[i] = A[i] + 1.0
            else:
                for i in dace.map[0:N]:
                    A[i] = A[i] - 1.0


def test_conditionals_in_a_row_are_offloaded_and_keep_the_data_on_the_device():
    """The pass finishes, every map is a kernel, and the loop contains no copy."""
    sdfg = offloaded(conditionals_in_a_row.to_sdfg(simplify=True))
    schedules = [n.map.schedule for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert schedules == [dace.ScheduleType.GPU_Device] * (2 * IN_A_ROW + 1)
    assert not any(in_a_loop(copy.region) for copy in copies(sdfg))


def host_only_two_arm_branch_sdfg() -> dace.SDFG:
    """A condition on ``A[0]`` picks one of two host tasklets that write ``A[0]``. The program ends after each arm."""
    sdfg = dace.SDFG("host_only_two_arm_branch")
    sdfg.add_array("A", [4], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    for label, condition, value in (("big", "A[0] > 5.0", "1.0"), ("small", "not (A[0] > 5.0)", "-1.0")):
        arm = sdfg.add_state(label)
        add_host_copy(arm, value, "A[0]")
        sdfg.add_edge(fill, arm, dace.InterstateEdge(condition=condition))
    sdfg.validate()
    return sdfg


def test_a_host_only_branch_gets_no_blocks_from_offloading() -> None:
    """The program has no kernel, so the pass adds no copy."""
    sdfg = host_only_two_arm_branch_sdfg()
    raised = deepcopy(sdfg)
    ControlFlowRaising().apply_pass(raised, {})

    offloaded(sdfg)

    assert sorted(block.label for block in sdfg.all_control_flow_blocks(recursive=True)) == sorted(
        block.label for block in raised.all_control_flow_blocks(recursive=True)
    )


# Reproducer (never remove): all arms of a branch return. The state after them still used data on the device (fuzzing of
# #2553)
def test_states_that_no_path_reaches_are_removed():
    sdfg = dace.SDFG("unreachable")
    sdfg.add_transient("T", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    branch = ConditionalBlock("either")
    before = sdfg.add_state(is_start_block=True)
    sdfg.add_node(branch)
    sdfg.add_edge(before, branch, dace.InterstateEdge())
    for index, condition in enumerate(("c > 0", None)):
        arm = ControlFlowRegion(f"arm_{index}", sdfg=sdfg)
        branch.add_branch(CodeBlock(condition) if condition else None, arm)
        kernel = arm.add_state(is_start_block=True)
        add_kernel(kernel, "kernel", "0:N", {"a": "B[i]"}, "o = a", {"o": "T[i]"})
        leave = ReturnBlock(f"return_{index}")
        arm.add_node(leave)
        arm.add_edge(kernel, leave, dace.InterstateEdge())
    dead = sdfg.add_state("dead")
    sdfg.add_edge(branch, dead, dace.InterstateEdge())
    add_host_copy(dead, "T[0]", "B[0]")
    sdfg.apply_gpu_transformations(simplify=False)
    assert dead not in sdfg.nodes()


# Reproducer (never remove): a length-1 argument was only copied back at the end, so an early return lost its value
# (#2553)
def test_a_return_keeps_a_length_one_result():
    sdfg = sdfg_with_arrays("B")
    sdfg.add_array("out", [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    add_host_copy(first, "1.0", "out[0]")
    sdfg.add_symbol("c", dace.int64)
    branch, arm = add_branch(sdfg, first, "c > 0")
    arm.add_node(ReturnBlock("leave"), is_start_block=True)
    add_kernel(sdfg.add_state_after(branch), "kernel", "0:N", {"a": "B[i]"}, "o = 2 * a", {"o": "B[i]"})
    offloaded(sdfg)
    assert [node.data for node in first.sink_nodes()] == ["out"]


# Reproducer (never remove): the next call read an old value of a persistent container, which the host wrote last
# (#2553)
def test_a_persistent_container_ends_a_call_where_the_next_one_reads_it():
    sdfg = sdfg_with_arrays("A")
    sdfg.add_transient("total", [N], dace.float64, lifetime=dace.AllocationLifetime.Persistent)
    kernel = sdfg.add_state(is_start_block=True)
    add_kernel(kernel, "kernel", "0:N", {"a": "total[i]"}, "o = a", {"o": "A[i]"})
    host = sdfg.add_state_after(kernel)
    add_host_copy(host, "1.0 + 2.0", "total[0]")
    pairs = copy_pairs(offloaded(sdfg))
    (read,), (written,) = ([node.data for node in ends] for ends in (kernel.source_nodes(), host.sink_nodes()))
    assert read != written and pairs.count((written, read)) == 1, pairs


# Reproducer (never remove): an optional length-1 argument was read before the test for None, which crashed (#2553)
@pytest.mark.parametrize("in_kernel", [False, True])
def test_an_optional_length_one_argument_is_read_behind_its_guard_only(in_kernel):
    """A tasklet or a kernel reads the argument. Without a kernel, the pass adds no copy."""
    sdfg = sdfg_with_arrays("B")
    sdfg.add_array("maybe", [1], dace.float64)
    sdfg.arrays["maybe"].optional = True
    sdfg.add_symbol("c", dace.int64)
    _, arm = add_branch(sdfg, sdfg.add_state(is_start_block=True), "c > 0")
    inside = arm.add_state(is_start_block=True)
    if in_kernel:
        add_kernel(inside, "kernel", "0:N", {"a": "maybe[0]"}, "o = a", {"o": "B[i]"})
    else:
        add_host_copy(inside, "maybe[0]", "B[0]")
    offloaded(sdfg)
    readers = [state for state in sdfg.states() for node in state.data_nodes() if node.data == "maybe"]
    assert readers and all(state.parent_graph is arm for state in readers), readers
    assert in_kernel or readers == [inside]


# Reproducer (never remove): ``if A is not None`` became ``if host_A is not None``, which is always true (review of
# #2553)
def test_a_none_test_reads_the_pointer_of_the_caller():
    sdfg = dace.SDFG("optional_on_the_device")
    sdfg.add_array("A", [256], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.arrays["A"].optional = True
    sdfg.add_array("B", [256], dace.float64)
    before = sdfg.add_state(is_start_block=True)
    branch, arm = add_branch(sdfg, before, "A is not None")
    add_kernel(arm.add_state(is_start_block=True), "kernel", "0:256", {"a": "A[i]"}, "o = a", {"o": "B[i]"})
    sdfg.apply_gpu_transformations(simplify=False)
    (branch,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    names = {node.id for part in branch.branches[0][0].code for node in ast.walk(part) if isinstance(node, ast.Name)}
    assert names == {"A"} and "host_A" not in sdfg.arrays
    assert list(map_schedules(sdfg).values()) == [dace.ScheduleType.GPU_Device]


NONE_TESTS_WITH_A_READ = ("(A is not None) and (A[0] > 0)", "A is not None")


@pytest.mark.parametrize("condition", NONE_TESTS_WITH_A_READ)
def test_a_none_test_that_needs_a_copy_of_the_data_is_refused(condition: str):
    sdfg = dace.SDFG("none_test_and_read")
    sdfg.add_array("A", [256], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.arrays["A"].optional = True
    sdfg.add_symbol("given", dace.bool_)
    first = sdfg.add_state(is_start_block=True)
    if condition == "A is not None":  # validation treats a test on an edge as a read
        sdfg.add_edge(first, sdfg.add_state(), dace.InterstateEdge(assignments={"given": condition}))
    else:
        branch, arm = add_branch(sdfg, first, condition)
        arm.add_state(is_start_block=True)
    with pytest.raises(NotImplementedError, match="against None"):
        sdfg.apply_gpu_transformations(simplify=False)


# Reproducer (never remove): a condition read a view that the generated code did not declare (review of #2553)
def test_a_condition_on_a_view_of_device_data_is_refused():
    sdfg = dace.SDFG("condition_on_a_view")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_view("v", [10], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    kernel = sdfg.add_state(is_start_block=True)
    add_kernel(kernel, "kernel", "0:256", {}, "o = 1.0", {"o": "A[i]"})
    look = sdfg.add_state_after(kernel)
    view = look.add_access("v")
    look.add_edge(look.add_read("A"), None, view, "views", dace.Memlet("A[10:20]"))
    look.add_nedge(view, look.add_write("s"), dace.Memlet("v[0]"))
    branch, arm = add_branch(sdfg, look, "v[0] > 0")
    arm.add_state(is_start_block=True)
    with pytest.raises(NotImplementedError, match="view 'v'"):
        sdfg.apply_gpu_transformations(simplify=False)


def test_a_block_that_leaves_through_one_conditional_edge_is_refused() -> None:
    """Runs the pass alone, because the pipeline would first raise the control flow."""
    sdfg = dace.SDFG("one_conditional_edge")
    sdfg.add_symbol("n", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    sdfg.add_edge(start, sdfg.add_state("end"), dace.InterstateEdge(condition="n > 0"))
    with pytest.raises(NotImplementedError, match=r"structured control flow.*'start'"):
        PrepareForOffloading().apply_pass(sdfg, {})


def test_offloading_without_a_prepared_state_is_refused():
    """A kernel and a host tasklet read ``A`` in one state. ``PrepareForOffloading`` would separate or join them."""
    sdfg = dace.SDFG("not_prepared")
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    state = sdfg.add_state()
    add_kernel(state, "kernel", "0:256", {"a": "A[i]"}, "o = a", {"o": "B[i]"}, schedule=dace.ScheduleType.GPU_Device)
    add_host_copy(state, "A[0]", "B[0]")
    with pytest.raises(RuntimeError, match="right after PrepareForOffloading"):
        OffloadToGPU().apply_pass(sdfg, {})


#: The element that iteration ``i, j`` of a 4 x 4 map writes, the shape of the array, and whether the array is copied.
MAP_WRITES = [
    ("2*i + 3*j", 16, True),
    ("2*i", 7, True),
    ("4*i + j", 16, True),
    ("i, j", (5, 4), True),
    ("i, j", (4, 4), False),
    ("j, 3 - i", (4, 4), False),
]


# Reproducer (never remove): a map that skips elements counted as a full overwrite, so the skipped elements were garbage
# (spcl/dace main and #2553)
@pytest.mark.parametrize(("index", "size", "copied"), MAP_WRITES)
def test_an_array_is_copied_unless_a_map_writes_each_element(index, size, copied):
    sdfg = dace.SDFG("overwritten")
    sdfg.add_array("A", size if isinstance(size, tuple) else [size], dace.float64)
    write = {"o": Memlet(f"A[{index}]")}
    sdfg.add_state().add_mapped_tasklet("kernel", {"i": "0:4", "j": "0:4"}, {}, "o = 1.0", write, external_edges=True)
    assert (("A", "gpu_A") in copy_pairs(offloaded(sdfg))) == copied


def test_an_array_is_copied_if_a_memlet_covers_more_than_it_writes():
    """The memlet of each iteration covers all of ``A``, but the map only writes every second element."""
    sdfg = dace.SDFG("one_of_all_elements")
    sdfg.add_array("A", [16], dace.float64)
    write = {"o": Memlet("A[0:16]", volume=1)}
    sdfg.add_state().add_mapped_tasklet("kernel", {"i": "0:8"}, {}, "o[2 * i] = 1.0", write, external_edges=True)
    assert ("A", "gpu_A") in copy_pairs(offloaded(sdfg))


# Reproducer (never remove): the inner map may have no iteration, but the pass skipped the copy to the device (spcl/dace
# main and #2553)
def test_an_array_is_copied_if_an_inner_map_may_not_run():
    sdfg = dace.SDFG("inner_map_without_iterations")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_symbol("M", dace.int64)
    ranges = {"i": "0:16", "j": "0:M - 1"}
    sdfg.add_state().add_mapped_tasklet("kernel", ranges, {}, "o = 1.0", {"o": Memlet("A[i]")}, external_edges=True)
    assert ("A", "gpu_A") in copy_pairs(offloaded(sdfg))


# Reproducer (never remove): the pass took a partial write for a full overwrite and skipped the copy to the device. The
# memlet was too wide, or the write was diagonal
@pytest.mark.parametrize("diagonal", (True, False))
def test_a_partial_write_keeps_the_elements_it_skips(diagonal: bool):
    sdfg = dace.SDFG("partial_write")
    sdfg.add_array("A", [N, N] if diagonal else [N], dace.float64)
    sdfg.add_transient("x", [1], dace.float64)
    state = sdfg.add_state()
    write = state.add_access("A")
    entry, exit_node = state.add_map("kernel", {"i": "0:N", "k": "0:N"} if diagonal else {"i": "1:N-1"})
    one = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    x = state.add_access("x")
    state.add_nedge(entry, one, dace.Memlet())
    state.add_edge(one, "o", x, None, dace.Memlet("x[0]"))
    state.add_memlet_path(x, exit_node, write, memlet=dace.Memlet("A[i, i]" if diagonal else "A[i]"))
    (out,) = state.in_edges(write)
    out.data = dace.Memlet("A[0:N, 0:N]" if diagonal else "A[0:N]")
    sdfg.apply_gpu_transformations(simplify=False)
    assert ("A", "gpu_A") in copy_pairs(sdfg)


# Reproducer (never remove): two writes with a gap between them counted as a full overwrite (review of #2553)
def test_two_writes_with_a_gap_keep_the_elements_between_them():
    sdfg = dace.SDFG("two_writes")
    sdfg.add_array("A", [256], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"t": "0:2", "i": "0:64"})
    exit_node.add_in_connector("IN_A")
    exit_node.add_out_connector("OUT_A")
    for offset in (0, 192):
        one = state.add_tasklet(f"one_{offset}", {}, {"o"}, "o = 1")
        state.add_nedge(entry, one, dace.Memlet())
        state.add_edge(one, "o", exit_node, "IN_A", dace.Memlet(f"A[i + {offset}]"))
    state.add_edge(exit_node, "OUT_A", state.add_write("A"), None, dace.Memlet("A[0:256]", volume=256))
    sdfg.apply_gpu_transformations(simplify=False)
    assert any(node.data == "A" and s.out_degree(node) for s in sdfg.states() for node in s.data_nodes())


if __name__ == "__main__":
    for branch_first in (False, True):
        test_the_first_copy_of_an_argument_stands_at_the_entry(branch_first)
    test_the_placement_does_not_recurse_once_per_block()
    test_an_interstate_read_does_not_hand_the_next_state_the_device_name()
    test_an_edge_after_a_conditional_reads_the_twin_of_an_argument()
    test_an_array_that_nothing_writes_is_copied_once_when_its_reads_alternate_in_a_loop()
    test_a_map_over_a_read_only_container_survives_being_nested()
    test_the_copies_of_a_one_armed_conditional_stay_inside_its_arm()
    test_the_blocks_after_a_conditional_know_where_its_later_arm_left_the_data()
    test_the_path_without_a_kernel_fills_what_the_host_reads_next()
    test_a_loop_ending_in_a_conditional_copies_back_to_the_device_once()
    test_conditionals_in_a_row_are_offloaded_and_keep_the_data_on_the_device()
    test_a_host_only_branch_gets_no_blocks_from_offloading()
    test_states_that_no_path_reaches_are_removed()
    test_a_return_keeps_a_length_one_result()
    test_a_persistent_container_ends_a_call_where_the_next_one_reads_it()
    for in_kernel in (False, True):
        test_an_optional_length_one_argument_is_read_behind_its_guard_only(in_kernel)
    test_a_none_test_reads_the_pointer_of_the_caller()
    for condition in NONE_TESTS_WITH_A_READ:
        test_a_none_test_that_needs_a_copy_of_the_data_is_refused(condition)
    test_a_condition_on_a_view_of_device_data_is_refused()
    test_a_block_that_leaves_through_one_conditional_edge_is_refused()
    test_offloading_without_a_prepared_state_is_refused()
    for case in MAP_WRITES:
        test_an_array_is_copied_unless_a_map_writes_each_element(*case)
    test_an_array_is_copied_if_a_memlet_covers_more_than_it_writes()
    test_an_array_is_copied_if_an_inner_map_may_not_run()
    for diagonal in (True, False):
        test_a_partial_write_keeps_the_elements_it_skips(diagonal)
    test_two_writes_with_a_gap_keep_the_elements_between_them()
