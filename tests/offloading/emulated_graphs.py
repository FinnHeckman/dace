# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The programs that ``device_emulation_test.py`` runs with emulated device memory and on a GPU."""

import numpy as np
from shared_graphs import (
    N,
    add_branch,
    add_host_copy,
    add_kernel,
    copy_that_adds_to_an_array,
    count_then_fill,
    dots_added_up_by_a_host_map,
    host_accumulator_beside_a_kernel_in_a_loop,
    kernel_range_read_from_an_array,
    nested_body_reading_a_device_scalar,
    register_array_two_kernels_share,
    two_host_tasklets_beside_a_kernel_then_an_interstate_read,
)

import dace
from dace import InterstateEdge, Memlet, SDFGState, nodes
from dace.libraries.blas.nodes.dot import Dot
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock


def add_dot(state: SDFGState, vector: nodes.AccessNode, result: str) -> nodes.AccessNode:
    """Adds the library node ``result[0] = dot(vector[0:2], vector[0:2])`` and returns the node of the result. The sum
    of two terms has the same bits in either order."""
    dot = Dot(f"dot_{result}")
    state.add_node(dot)
    for connector in ("_x", "_y"):
        state.add_edge(vector, None, dot, connector, Memlet(f"{vector.data}[0:2]"))
    written = state.add_access(result)
    state.add_edge(dot, "_result", written, None, Memlet(f"{result}[0]"))
    return written


def add_host_sum(state: SDFGState, inputs: list[nodes.AccessNode], output: str) -> nodes.AccessNode:
    """Adds a tasklet outside every map and returns the node of ``output``, which has the form ``name[index]``. The
    result is one plus the sum of the first elements of ``inputs``."""
    names = [f"i{index}" for index in range(len(inputs))]
    tasklet = state.add_tasklet(f"sum_{output[0]}", names, ["o"], f"o = {' + '.join([*names, '1'])}")
    for name, node in zip(names, inputs):
        state.add_edge(node, None, tasklet, name, Memlet(f"{node.data}[0]"))
    written = state.add_access(output[: output.index("[")])
    state.add_edge(tasklet, "o", written, None, Memlet(output))
    return written


def host_code_on_both_sides_of_a_dot() -> dace.SDFG:
    """``B[0] = A[0] + 1; r = dot(B[0:2], B[0:2]); C[0] = A[0] + r + 1``. Both sums read the same node of ``A``."""
    sdfg = dace.SDFG("host_code_on_both_sides_of_a_dot")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("r", [1], dace.float64)
    state = sdfg.add_state()
    shared = state.add_access("A")
    result = add_dot(state, add_host_sum(state, [shared], "B[0]"), "r")
    add_host_sum(state, [shared, result], "C[0]")
    sdfg.validate()
    return sdfg


def two_host_regions_crossed_by_two_dots() -> dace.SDFG:
    """Two sums read ``A``, and two read ``B``. A dot product leads from each pair to the other. Wrapping both pairs in
    kernels would make a cycle."""
    sdfg = dace.SDFG("two_host_regions_crossed_by_two_dots")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    for name, size in {"x": 2, "y": 2, "dot_x": 1, "dot_y": 1}.items():
        sdfg.add_transient(name, [size], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    for name in "xy":
        add_kernel(start, name, "0:2", {}, "o = i", {"o": f"{name}[i]"})
    state = sdfg.add_state_after(start, "main")
    first, second = state.add_access("A"), state.add_access("B")
    dot_x = add_dot(state, add_host_sum(state, [first], "x[0]"), "dot_x")
    dot_y = add_dot(state, add_host_sum(state, [second], "y[0]"), "dot_y")
    add_host_sum(state, [second, dot_x], "C[0]")
    add_host_sum(state, [first, dot_y], "C[1]")
    sdfg.validate()
    return sdfg


def dot_over_a_value_the_host_reads_first() -> dace.SDFG:
    """``B[0] = r + 1; r = dot(A[0:2], A[0:2]); C[0] = r + 1``, as in minife. An empty memlet puts the first read of
    ``r`` before its write."""
    sdfg = dace.SDFG("dot_over_a_value_the_host_reads_first")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("r", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    add_dot(start, start.add_access("A"), "r")
    state = sdfg.add_state_after(start, "main")
    old = add_host_sum(state, [state.add_access("r")], "B[0]")
    new = add_dot(state, state.add_access("A"), "r")
    state.add_nedge(state.predecessors(old)[0], new, Memlet())
    add_host_sum(state, [new], "C[0]")
    sdfg.validate()
    return sdfg


def nested_kernel_reading_a_host_value() -> dace.SDFG:
    """The host computes ``x = A[0] + 1``. A second host sum and a kernel in a nested SDFG read ``x``."""
    body = dace.SDFG("body")
    body.add_array("x", [1], dace.float64)
    body.add_array("C", [N], dace.float64)
    add_kernel(body.add_state(), "spread", "0:N", {"a": "x[0]"}, "o = a", {"o": "C[i]"})
    sdfg = dace.SDFG("nested_kernel_reading_a_host_value")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("x", [1], dace.float64)
    state = sdfg.add_state()
    *_, exit_node = add_kernel(state, "fill", "0:N", {}, "o = i", {"o": "A[i]"})
    value = add_host_sum(state, [state.successors(exit_node)[0]], "x[0]")
    add_host_sum(state, [value], "B[0]")
    call = state.add_nested_sdfg(body, {"x"}, {"C"}, symbol_mapping={"N": "N"})
    state.add_edge(value, None, call, "x", Memlet("x[0]"))
    state.add_edge(call, "C", state.add_write("C"), None, Memlet("C[0:N]"))
    sdfg.validate()
    return sdfg


def host_work_between_the_kernels_of_a_host_map() -> dace.SDFG:
    """``for h: T = A[4 * h : 4 * h + 4]; T[0] += 1; B[4 * h : 4 * h + 4] = 2 * T``."""
    sdfg = dace.SDFG("host_work_between_the_kernels_of_a_host_map")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("host", {"h": "0:2"})
    first, first_exit = state.add_map("first", {"i": "0:4"})
    second, second_exit = state.add_map("second", {"i": "0:4"})
    copy = state.add_tasklet("copy", ["a"], ["t"], "t = a")
    double = state.add_tasklet("double", ["t"], ["b"], "b = 2 * t")
    filled = state.add_access("T")
    state.add_memlet_path(state.add_read("A"), entry, first, copy, dst_conn="a", memlet=Memlet("A[4 * h + i]"))
    state.add_memlet_path(copy, first_exit, filled, src_conn="t", memlet=Memlet("T[i]"))
    changed = add_host_sum(state, [filled], "T[0]")
    state.add_memlet_path(changed, second, double, dst_conn="t", memlet=Memlet("T[i]"))
    state.add_memlet_path(
        double, second_exit, exit_node, state.add_write("B"), src_conn="b", memlet=Memlet("B[4 * h + i]")
    )
    sdfg.validate()
    return sdfg


def kernel_in_a_host_map_summing_into_a_scalar() -> dace.SDFG:
    """``s = 0; for h: s += sum(range(4)); B[0] = s + 1``. A kernel computes the inner sum."""
    sdfg = dace.SDFG("kernel_in_a_host_map_summing_into_a_scalar")
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    start = sdfg.add_state("start", is_start_block=True)
    zero = start.add_tasklet("zero", [], ["o"], "o = 0")
    start.add_edge(zero, "o", start.add_write("s"), None, Memlet("s[0]"))
    state = sdfg.add_state_after(start, "sum")
    entry, exit_node = state.add_map("host", {"h": "0:2"})
    inner, inner_exit = state.add_map("inner", {"i": "0:4"})
    term = state.add_tasklet("term", [], ["o"], "o = i")
    state.add_nedge(entry, inner, Memlet())
    state.add_nedge(inner, term, Memlet())
    total = Memlet("s[0]", wcr="lambda x, y: x + y")
    state.add_memlet_path(term, inner_exit, exit_node, state.add_write("s"), src_conn="o", memlet=total)
    end = sdfg.add_state_after(state, "end")
    add_host_sum(end, [end.add_read("s")], "B[0]")
    sdfg.validate()
    return sdfg


def block_bound_read_on_the_host(in_condition: bool) -> dace.SDFG:
    """A host tasklet loads ``e`` from a table that the kernels read too. A nested SDFG in the map over the blocks uses
    ``e`` as the extent of its kernel or in a condition, as in ICON."""
    body = dace.SDFG("body")
    body.add_scalar("e", dace.int32)
    body.add_array("table", [4], dace.int32)
    body.add_symbol("h", dace.int64)
    for name in "AB":
        body.add_array(name, [N], dace.float64)
    head = body.add_state("head", is_start_block=True)
    if in_condition:
        guard, arm = add_branch(body, head, "h + 2 < e")
        work = arm.add_state("work", is_start_block=True)
    else:
        body.add_symbol("end", dace.int32)
        work = body.add_state_after(head, "work", assignments={"end": "e"})
    add_kernel(
        work,
        "scale",
        "0:4" if in_condition else "0:end",
        {"a": "A[4 * h + i]", "t": "table[0]"},
        "o = a * t",
        {"o": "B[4 * h + i]"},
    )

    sdfg = dace.SDFG("block_bound_read_on_the_host")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("table", [4], dace.int32)
    sdfg.add_scalar("e", dace.int32, transient=True)
    start = sdfg.add_state("start", is_start_block=True)
    add_kernel(start, "table", "0:4", {}, "o = i + 1", {"o": "table[i]"})
    state = sdfg.add_state_after(start, "main")
    table, bound = state.add_read("table"), state.add_access("e")
    load = state.add_tasklet("load", ["t"], ["o"], "o = t")
    state.add_edge(table, None, load, "t", Memlet("table[2]"))
    state.add_edge(load, "o", bound, None, Memlet("e[0]"))
    entry, exit_node = state.add_map("host", {"h": "0:2"})
    call = state.add_nested_sdfg(body, {"e", "table", "A"}, {"B"}, symbol_mapping={"h": "h", "N": "N"})
    for source, memlet in ((bound, "e[0]"), (table, "table[0:4]"), (state.add_read("A"), "A[0:N]")):
        state.add_memlet_path(source, entry, call, dst_conn=source.data, memlet=Memlet(memlet))
    state.add_memlet_path(call, exit_node, state.add_write("B"), src_conn="B", memlet=Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


def host_map_over_two_parameters() -> dace.SDFG:
    """``for g, h: B[4 * g + 2 * h + i] = 2 * A[4 * g + 2 * h + i]``. A kernel runs over the two values of ``i``."""
    sdfg = dace.SDFG("host_map_over_two_parameters")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("host", {"g": "0:2", "h": "0:2"})
    inner, inner_exit = state.add_map("inner", {"i": "0:2"})
    double = state.add_tasklet("double", ["a"], ["b"], "b = 2 * a")
    element = "4 * g + 2 * h + i"
    state.add_memlet_path(state.add_read("A"), entry, inner, double, dst_conn="a", memlet=Memlet(f"A[{element}]"))
    state.add_memlet_path(
        double, inner_exit, exit_node, state.add_write("B"), src_conn="b", memlet=Memlet(f"B[{element}]")
    )
    sdfg.validate()
    return sdfg


def loop_until_a_sum_is_small() -> dace.SDFG:
    """``total = 2; while total > 1: A = A / 2; total = sum(A)``. Kernels compute both statements. The loop ends after
    20 iterations."""
    sdfg = dace.SDFG("loop_until_a_sum_is_small")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_scalar("total", dace.float64, transient=True)
    start = sdfg.add_state("start", is_start_block=True)
    two = start.add_tasklet("two", [], ["o"], "o = 2")
    start.add_edge(two, "o", start.add_write("total"), None, Memlet("total[0]"))
    sdfg.add_symbol("k", dace.int64)
    loop = LoopRegion("until_small", "total > 1 and k < 20")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, InterstateEdge(assignments={"k": "0"}))
    halve = loop.add_state("halve", is_start_block=True)
    add_kernel(halve, "halve", "0:N", {"a": "A[i]"}, "o = a / 2", {"o": "A[i]"})
    add_up = loop.add_state_after(halve, "add_up", assignments={"k": "k + 1"})
    reduce = add_up.add_reduce("lambda x, y: x + y", None, 0)
    add_up.add_edge(add_up.add_read("A"), None, reduce, None, Memlet("A[0:N]"))
    add_up.add_edge(reduce, None, add_up.add_write("total"), None, Memlet("total[0]"))
    sdfg.validate()
    return sdfg


def kernel_overwriting_the_element_it_divides_by() -> dace.SDFG:
    """``p = A[0]; A = A / p`` in one state. A kernel computes the division."""
    sdfg = dace.SDFG("kernel_overwriting_the_element_it_divides_by")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_scalar("p", dace.float64, transient=True)
    state = sdfg.add_state()
    values, pivot = state.add_read("A"), state.add_access("p")
    state.add_nedge(values, pivot, Memlet("A[0] -> [0]"))
    entry, exit_node = state.add_map("divide", {"i": "0:N"})
    divide = state.add_tasklet("divide", ["a", "d"], ["o"], "o = a / d")
    state.add_memlet_path(values, entry, divide, dst_conn="a", memlet=Memlet("A[i]"))
    state.add_memlet_path(pivot, entry, divide, dst_conn="d", memlet=Memlet("p[0]"))
    state.add_memlet_path(divide, exit_node, state.add_write("A"), src_conn="o", memlet=Memlet("A[i]"))
    sdfg.validate()
    return sdfg


def transient_filled_by_copies_in_a_loop() -> dace.SDFG:
    """``for i: T[i] = A[i]``, then ``B = 2 * T``. The first part consists of copies outside every map, and the second
    is a kernel."""
    sdfg = dace.SDFG("transient_filled_by_copies_in_a_loop")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    loop = LoopRegion("fill", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    copy = loop.add_state("copy", is_start_block=True)
    copy.add_nedge(copy.add_read("A"), copy.add_write("T"), Memlet("A[i] -> [i]"))
    add_kernel(sdfg.add_state_after(loop, "double"), "double", "0:N", {"t": "T[i]"}, "o = 2 * t", {"o": "B[i]"})
    sdfg.validate()
    return sdfg


def transient_of_an_arm_that_returns() -> dace.SDFG:
    """``if c > 2: T[0] = A[0]; B[0] = T[0]; return``, then ``T = A; B = 2 * T``. The arm consists of copies outside
    every map, and the rest runs in kernels."""
    sdfg = dace.SDFG("transient_of_an_arm_that_returns")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    guard.add_branch(CodeBlock("c > 2"), arm)
    copy = arm.add_state("copy", is_start_block=True)
    first = copy.add_access("T")
    copy.add_nedge(copy.add_read("A"), first, Memlet("A[0] -> [0]"))
    copy.add_nedge(first, copy.add_write("B"), Memlet("T[0] -> [0]"))
    leave = ReturnBlock("leave")
    arm.add_node(leave)
    arm.add_edge(copy, leave, InterstateEdge())
    fill = sdfg.add_state_after(guard, "fill")
    add_kernel(fill, "fill", "0:N", {"a": "A[i]"}, "o = a", {"o": "T[i]"})
    add_kernel(sdfg.add_state_after(fill, "double"), "double", "0:N", {"t": "T[i]"}, "o = 2 * t", {"o": "B[i]"})
    sdfg.validate()
    return sdfg


def kernel_with_a_one_iteration_inner_map() -> dace.SDFG:
    """A map around a map with one iteration. The inner map writes and reads the length-1 transient ``acc``."""
    sdfg = dace.SDFG("kernel_with_a_one_iteration_inner_map")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("B", [256], dace.float64)
    sdfg.add_array("acc", [1], dace.float64, transient=True)
    state = sdfg.add_state("kernel")
    outer_entry, outer_exit = state.add_map("device", {"i": "0:256"})
    inner_entry, inner_exit = state.add_map("once", {"k": "0:1"})
    double = state.add_tasklet("double", {"inp": None}, {"out": None}, "out = inp * 2.0")
    acc = state.add_access("acc")
    bump = state.add_tasklet("bump", {"inp": None}, {"out": None}, "out = inp + 1.0")
    state.add_memlet_path(
        state.add_read("A"), outer_entry, inner_entry, double, dst_conn="inp", memlet=dace.Memlet("A[i]")
    )
    state.add_edge(double, "out", acc, None, dace.Memlet("acc[0]"))
    state.add_edge(acc, None, bump, "inp", dace.Memlet("acc[0]"))
    state.add_memlet_path(
        bump, inner_exit, outer_exit, state.add_write("B"), src_conn="out", memlet=dace.Memlet("B[i]")
    )
    sdfg.validate()
    return sdfg


@dace.program
def host_read_on_an_edge(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for i in dace.map[0:N]:
        A[i] = A[i] + 1.0
    x = A[0]
    if x > c:
        for i in dace.map[0:N]:
            B[i] = A[i] * x


@dace.program
def host_write_then_kernel_arm(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N], c: dace.int64):
    if c > 0:
        A[0] = 5.0
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0
    for i in dace.map[0:N]:
        C[i] = A[i] * 2.0


@dace.program
def host_write_between_kernels_in_a_loop(A: dace.float64[N], B: dace.float64[N], H: dace.float64[N], c: dace.int64):
    """``H`` stays on the host, and so does the write of ``A[0]``. The next iteration needs it on the device."""
    for k in range(4):
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0
        if k < c:
            A[0] = B[1] + H[k]


@dace.program
def break_after_host_read(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for k in range(5):
        if A[0] > 3.0:
            B[0] = k
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
        if k > c:
            break
    B[1] = A[1]


@dace.program
def continue_before_a_host_read(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for k in range(5):
        if A[0] > 3.0:
            B[0] = k
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
        if k < c:
            continue
        for i in dace.map[0:N]:
            B[i] = A[i] * 2.0


@dace.program
def transient_left_on_the_host_by_an_arm(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    T = dace.define_local([N], dace.float64)
    if c > 1:
        for i in dace.map[0:N]:
            T[i] = A[i]
        T[0] = 5.0
    elif c < 2:
        for i in dace.map[0:N]:
            T[i] = A[i] * 3.0
    for i in dace.map[0:N]:
        B[i] = T[i]


@dace.program
def return_after_a_kernel(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for i in dace.map[0:N]:
        A[i] = A[i] + 1.0
    if c > 0:
        if c > 2:
            for i in dace.map[0:N]:
                A[i] = A[i] * 3.0
        return
    for i in dace.map[0:N]:
        B[i] = A[i] * 2.0


@dace.program
def copy_into_a_host_recurrence(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    """The first arm writes ``u`` in a kernel. The second arm copies into ``u`` and updates it in a host loop."""
    t = A * 2.0
    u = np.empty_like(t)
    if c > 0:
        u[:] = t + 1.0
    else:
        u[:] = t
        for i in range(1, N):
            u[i] = u[i] + u[i - 1]
    B[:] = u


@dace.program
def overwritten_in_one_arm(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    if c > 0:
        for i in dace.map[0:N]:
            A[i] = 2.0 * i
    else:
        for i in dace.map[0:N]:
            B[i] = 3.0 * i


@dace.program
def overwritten_in_a_loop_that_may_not_run(A: dace.float64[N], c: dace.int64):
    for k in range(c):
        for i in dace.map[0:N]:
            A[i] = 2.0 * k


@dace.program
def small_maps_writing_parts_of_one_array(A: dace.float64[8, N], B: dace.float64[8, N]):
    for i in dace.map[0:4]:
        for j in dace.map[0:N]:
            B[i, j] = A[i, j]
    for i in dace.map[4:8]:
        for j in dace.map[0:N]:
            B[i, j] = 2.0 * A[i, j]


@dace.program
def map_reusing_the_name_of_a_loop_variable(A: dace.float64[N], B: dace.float64[N]):
    for i in range(4):
        s = A[i]
        for i in dace.map[0:N]:
            B[i] += s


def kernel_overwriting_the_element_it_reads_through_a_view() -> dace.SDFG:
    """``s = V[0]``, where ``V`` is a view of ``A``. A kernel then computes ``A[i] = s + 1``."""
    sdfg = dace.SDFG("kernel_overwriting_the_element_it_reads_through_a_view")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_view("V", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    view, scalar = state.add_access("V"), state.add_access("s")
    state.add_edge(state.add_read("A"), None, view, "views", Memlet("A[0:N]"))
    state.add_nedge(view, scalar, Memlet("V[0]"))
    add_kernel(state, "fill", "0:N", {"x": "s[0]"}, "o = x + 1", {"o": "A[i]"}, input_nodes={"s": scalar})
    sdfg.validate()
    return sdfg


def loop_with_a_continue() -> dace.SDFG:
    """``continue_before_a_host_read``. Full simplification would replace its ``continue`` with a condition."""
    sdfg = continue_before_a_host_read.to_sdfg(simplify=False)
    sdfg.simplify(skip={"ContinueToCondition"})
    return sdfg


def reduce_onto_the_old_values() -> dace.SDFG:
    """``B[i] += sum(T[i, :])``. A reduction without an identity starts from the old value of its output."""
    sdfg = dace.SDFG("reduce_onto_the_old_values")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("T", [N, N], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "fill", {"i": "0:N", "j": "0:N"}, {"a": Memlet("A[i]")}, "o = a", {"o": Memlet("T[i, j]")}, external_edges=True
    )
    state = sdfg.add_state_after(fill, "reduce")
    reduce = state.add_reduce("lambda x, y: x + y", [1], None)
    state.add_edge(state.add_read("T"), None, reduce, None, Memlet("T[0:N, 0:N]"))
    state.add_edge(reduce, None, state.add_write("B"), None, Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


def nested_body_writing_a_part() -> dace.SDFG:
    """A nested SDFG that takes all of ``B`` and writes three elements."""
    body = dace.SDFG("body")
    body.add_array("B", [N], dace.float64)
    add_kernel(body.add_state("fill"), "fill", "0:3", {}, "o = i", {"o": "B[i]"})
    sdfg = dace.SDFG("nested_body_writing_a_part")
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state("call")
    call = state.add_nested_sdfg(body, {}, {"B"}, symbol_mapping={"N": "N"})
    state.add_edge(call, "B", state.add_write("B"), None, Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


@dace.program
def optional_input(A: dace.float64[N] | None, B: dace.float64[N], c: dace.int64):
    for k in range(2):
        if A is not None:
            for i in dace.map[0:N]:
                B[i] = B[i] + A[i]
        else:
            for i in dace.map[0:N]:
                B[i] = B[i] * 2.0


@dace.program
def loop_then_host_read(A: dace.float64[N], B: dace.float64[N]):
    for k in range(3):
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
    s = A[0]
    if s > 2.0:
        B[0] = s


@dace.program
def loop_ending_in_branches(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for k in range(4):
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0
        if c > 2:
            A[0] = A[0] + 1.0
        elif c > 1:
            A[1] = 2.0
        elif c > 0:
            A[2] = 3.0
        else:
            A[3] = 4.0


#: For a smaller ``N``, ``later_arm_writes_then_gap_then_host_read`` takes the host arm and leaves ``T`` unwritten.
SMALL = 4


def later_arm_writes_then_gap_then_host_read() -> dace.SDFG:
    """``if N < SMALL: X[0] = 1``, else a kernel computes ``T = 2 * A``. An empty state follows. The host then computes
    ``out = T[0]``."""
    sdfg = dace.SDFG("later_arm_writes_then_gap_then_host_read")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("X", [1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)

    guard, host_arm = add_branch(sdfg, start, f"N < {SMALL}")
    add_host_copy(host_arm.add_state("touch_x", is_start_block=True), "1.0", "X[0]")
    device_arm = ControlFlowRegion("device_arm", sdfg=sdfg)
    guard.add_branch(None, device_arm)
    add_kernel(
        device_arm.add_state("write_T", is_start_block=True), "double", "0:N", {"a": "A[i]"}, "t = 2 * a", {"t": "T[i]"}
    )

    gap = sdfg.add_state("gap")
    sdfg.add_edge(guard, gap, InterstateEdge())
    add_host_copy(sdfg.add_state_after(gap, "read_T"), "T[0]", "out[0]")
    sdfg.validate()
    return sdfg


@dace.program
def fill_then_maybe_a_kernel(A: dace.float64[256], B: dace.float64[256], c: dace.int64):
    T = dace.define_local([256], dace.float64)
    T[:] = A
    if c > 1:
        for i in dace.map[0:256]:
            T[i] = T[i] + 1.0
        T[0] = 5.0
    B[0] = T[0]


def branch_on_a_device_value(early_return: bool) -> dace.SDFG:
    """A kernel computes ``A = t = 2 * A``. If ``t[0] > c``, the program returns, or a kernel computes ``A = t + 1``.
    Otherwise a kernel computes ``A = t - 1``. Interstate edges hold the conditions."""
    sdfg = dace.SDFG(f"branch_on_a_device_value_{early_return}")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    fill = sdfg.add_state("fill", is_start_block=True)
    writes = {"out_a": "A[i]", "out_t": "t[i]"}
    add_kernel(fill, "double", "0:N", {"inp": "A[i]"}, "out_a = inp * 2.0\nout_t = inp * 2.0", writes)
    if early_return:
        big = sdfg.add_return("early")
    else:
        big = sdfg.add_state("big")
        add_kernel(big, "big", "0:N", {"inp": "t[i]"}, "out = inp + 1.0", {"out": "A[i]"})
    small = sdfg.add_state("small")
    add_kernel(small, "small", "0:N", {"inp": "t[i]"}, "out = inp - 1.0", {"out": "A[i]"})
    sdfg.add_edge(fill, big, InterstateEdge(condition="t[0] > c"))
    sdfg.add_edge(fill, small, InterstateEdge(condition="not (t[0] > c)"))
    sdfg.validate()
    return sdfg


PROGRAMS = {
    "branch_on_a_device_value": lambda: branch_on_a_device_value(early_return=False),
    "return_on_a_device_value": lambda: branch_on_a_device_value(early_return=True),
    # Without simplification, the write of ``A[0]`` stays outside the kernel
    "host_write_then_kernel_arm": lambda: host_write_then_kernel_arm.to_sdfg(simplify=False),
    "host_read_on_an_edge": lambda: host_read_on_an_edge.to_sdfg(simplify=True),
    "host_write_between_kernels_in_a_loop": lambda: host_write_between_kernels_in_a_loop.to_sdfg(simplify=True),
    "break_after_host_read": lambda: break_after_host_read.to_sdfg(simplify=True),
    "continue_before_a_host_read": loop_with_a_continue,
    # Without simplification, the write of ``T[0]`` stays outside the kernel
    "transient_left_on_the_host_by_an_arm": lambda: transient_left_on_the_host_by_an_arm.to_sdfg(simplify=False),
    "return_after_a_kernel": lambda: return_after_a_kernel.to_sdfg(simplify=True),
    "copy_into_a_host_recurrence": lambda: copy_into_a_host_recurrence.to_sdfg(simplify=True),
    "loop_then_host_read": lambda: loop_then_host_read.to_sdfg(simplify=True),
    # Reproducers (never remove): the pass skipped the copy of an array to the device, although kernels did not
    # overwrite all of it (#2553)
    "overwritten_in_one_arm": lambda: overwritten_in_one_arm.to_sdfg(simplify=True),
    "overwritten_in_a_loop_that_may_not_run": lambda: overwritten_in_a_loop_that_may_not_run.to_sdfg(simplify=True),
    "reduce_onto_the_old_values": reduce_onto_the_old_values,
    "nested_body_writing_a_part": nested_body_writing_a_part,
    # Reproducers (never remove): the kernels around host tasklets formed a cycle (#2877) or had a direct edge to a
    # library node or nested SDFG
    "host_code_on_both_sides_of_a_dot": host_code_on_both_sides_of_a_dot,
    "two_host_regions_crossed_by_two_dots": two_host_regions_crossed_by_two_dots,
    "dot_over_a_value_the_host_reads_first": dot_over_a_value_the_host_reads_first,
    "nested_kernel_reading_a_host_value": nested_kernel_reading_a_host_value,
    # Reproducers (never remove): a map on the host needed copies inside it, which the pass could not insert (#2553)
    "host_work_between_the_kernels_of_a_host_map": host_work_between_the_kernels_of_a_host_map,
    "kernel_in_a_host_map_summing_into_a_scalar": kernel_in_a_host_map_summing_into_a_scalar,
    "block_bound_read_on_an_edge": lambda: block_bound_read_on_the_host(in_condition=False),
    "block_bound_read_in_a_condition": lambda: block_bound_read_on_the_host(in_condition=True),
    "host_map_over_two_parameters": host_map_over_two_parameters,
    "copy_that_adds_to_an_array": copy_that_adds_to_an_array,
    "dots_added_up_by_a_host_map": dots_added_up_by_a_host_map,
    "kernel_range_read_from_an_array": lambda: kernel_range_read_from_an_array(written_by_a_kernel=False),
    "nested_edge_reading_a_device_scalar": lambda: nested_body_reading_a_device_scalar(in_condition=False),
    "nested_condition_reading_a_device_scalar": lambda: nested_body_reading_a_device_scalar(in_condition=True),
    "kernel_range_a_kernel_writes_first": lambda: kernel_range_read_from_an_array(written_by_a_kernel=True),
    # Reproducer (never remove): the condition of a loop always read the value from before the loop (#2553)
    "loop_until_a_sum_is_small": loop_until_a_sum_is_small,
    # Reproducer (never remove): the read of ``A[0]`` moved into the kernel that overwrites it (#2553)
    "kernel_overwriting_the_element_it_divides_by": kernel_overwriting_the_element_it_divides_by,
    # Reproducers (never remove): the read of one element moved into a kernel that overwrites it through another name or
    # that redefines its index (review of #2553)
    "kernel_overwriting_the_element_it_reads_through_a_view": kernel_overwriting_the_element_it_reads_through_a_view,
    "map_reusing_the_name_of_a_loop_variable": lambda: map_reusing_the_name_of_a_loop_variable.to_sdfg(simplify=True),
    # Reproducer (never remove): a small map could not become a loop if another map wrote through the same node (review
    # of #2553)
    "small_maps_writing_parts_of_one_array": lambda: small_maps_writing_parts_of_one_array.to_sdfg(simplify=True),
    # Reproducers (never remove): after a loop or an arm, the pass did not know the side of a transient that was first
    # used there (#2553)
    "transient_filled_by_copies_in_a_loop": transient_filled_by_copies_in_a_loop,
    "transient_of_an_arm_that_returns": transient_of_an_arm_that_returns,
    # Reproducer (never remove): the path that skips the branch did not fill the twin on the host (review of #2553)
    "fill_then_maybe_a_kernel": lambda: fill_then_maybe_a_kernel.to_sdfg(simplify=True),
    "count_then_fill": lambda: count_then_fill.to_sdfg(simplify=True),
    "loop_ending_in_branches": lambda: loop_ending_in_branches.to_sdfg(simplify=True),
    # Reproducer (never remove): after a branch, the pass did not know the side of a container that only the later arm
    # used (03eec51bdb)
    "later_arm_writes_then_gap_then_host_read": later_arm_writes_then_gap_then_host_read,
    "kernel_with_a_one_iteration_inner_map": kernel_with_a_one_iteration_inner_map,
    "host_accumulator_beside_a_kernel_in_a_loop": host_accumulator_beside_a_kernel_in_a_loop,
    "register_array_two_kernels_share": register_array_two_kernels_share,
    "two_host_tasklets_then_an_interstate_read": two_host_tasklets_beside_a_kernel_then_an_interstate_read,
}


def host_state_then_kernel_in_a_loop() -> dace.SDFG:
    """``for i in range(4): A = in + 1; out = 2 * A`` with arrays of one element. The host writes ``A``, and a kernel
    writes ``out``."""
    sdfg = dace.SDFG("host_state_then_kernel_in_a_loop")
    for name in ("in", "A", "out"):
        sdfg.add_array(name, [1], dace.float64)
    loop = LoopRegion("steps", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    host = loop.add_state("host", is_start_block=True)
    add = host.add_tasklet("add", {"x"}, {"y"}, "y = x + 1")
    host.add_edge(host.add_read("in"), None, add, "x", Memlet("in[0]"))
    host.add_edge(add, "y", host.add_write("A"), None, Memlet("A[0]"))
    ends = {"a": Memlet("A[j]")}, "y = a * 2", {"y": Memlet("out[j]")}
    loop.add_state_after(host, "kernel").add_mapped_tasklet("double", {"j": "0:1"}, *ends, external_edges=True)
    sdfg.validate()
    return sdfg


@dace.program
def control_flow_in_a_kernel(inp: dace.float64[5], out: dace.float64[5]):
    for idx in dace.map[0:5]:
        tmp = dace.define_local([1], dace.float64)
        for phase in range(2):
            if phase == 0:
                tmp[0] = inp[idx] + 1.0
            else:
                out[idx] = tmp[0] * 2.0


TS = dace.symbol("TS", positive=True)


@dace.program
def kernels_and_a_host_recurrence_in_loops(
    A: dace.float64[100, 100],
    B: dace.float64[100, 100],
    C: dace.float64[100, 100],
    D: dace.float64[100, 100],
    E: dace.float64[100],
):
    for t1 in range(TS):
        for i, j in dace.map[0:100, 0:100]:
            C[i, j] = A[i, j] + B[i, j]
    for t2 in range(2):
        for j in range(100):
            for i in dace.map[0:100]:
                E[i] = E[i] + C[i, j]
        for i in range(1, 100):
            E[i] = (E[i - 1] + E[i]) / 100.0
    for t3 in range(2):
        for i, j in dace.map[0:100, 0:100]:
            D[i, j] = E[i] * 2.0 + C[i, j]


@dace.program
def host_tasklets_between_library_calls(A: dace.float64[4, 4], B: dace.float64[4, 4], out: dace.float64[4, 4]):
    B = A @ A
    B[0, 0] += A[0, 0]
    A[1, 0] += 5
    B = B @ A
    s = 5
    B[0, 3] += s
    out[1, 1] += s


@dace.program
def fill_from_a_scalar(alpha: dace.float64, A: dace.float64[16], out: dace.float64[16]):
    A[0] = alpha
    A[2] = alpha
    for i in dace.map[0:16]:
        out[i] = A[i] * 2.0 + 1.0


@dace.program
def fill_from_a_length_one_array(alpha: dace.float64[1], A: dace.float64[16], out: dace.float64[16]):
    alpha[0] = 3.0
    for i in dace.map[0:16]:
        out[i] = A[i] * 2.0 + alpha[0]


def reduction_into_a_scalar() -> dace.SDFG:
    """``out[0] = sum(inp)``. The reduction writes a transient scalar, and a copy moves it to ``out``."""
    sdfg = dace.SDFG("reduction_into_a_scalar")
    sdfg.add_array("inp", [16], dace.float64)
    sdfg.add_scalar("red_scalar", dace.float64, transient=True)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    total = state.add_access("red_scalar")
    reduce = state.add_reduce("lambda a, b: a + b", axes=(0,), identity=0)
    state.add_nedge(state.add_read("inp"), reduce, Memlet("inp[0:16]"))
    state.add_nedge(reduce, total, Memlet("red_scalar[0]"))
    state.add_nedge(total, state.add_write("out"), Memlet("red_scalar[0]"))
    sdfg.validate()
    return sdfg


@dace.program
def single_element_copy(A: dace.float64[16], B: dace.float64[16]):
    b = B[0]
    for i in dace.map[0:16]:
        A[i] = b * A[i]


SQUARE = np.arange(10000, dtype=np.float64).reshape(100, 100)
#: Programs that ``device_emulation_test.py`` runs on a GPU: the builder and the arguments.
GPU_PROGRAMS = {
    "host_state_then_kernel_in_a_loop": (
        host_state_then_kernel_in_a_loop,
        {"in": np.array([4321.1234]), "A": np.zeros(1), "out": np.zeros(1)},
    ),
    "control_flow_in_a_kernel": (control_flow_in_a_kernel.to_sdfg, {"inp": np.arange(5.0), "out": np.zeros(5)}),
    "kernels_and_a_host_recurrence_in_loops": (
        kernels_and_a_host_recurrence_in_loops.to_sdfg,
        {
            "A": SQUARE / 1000.0,
            "B": (SQUARE % 97) / 97.0,
            "C": np.zeros((100, 100)),
            "D": np.zeros((100, 100)),
            "E": np.arange(100.0, 200.0),
            "TS": np.int32(3),
        },
    ),
    "host_tasklets_between_library_calls": (
        host_tasklets_between_library_calls.to_sdfg,
        {"A": np.arange(16.0).reshape(4, 4) / 10.0, "B": np.zeros((4, 4)), "out": np.zeros((4, 4))},
    ),
    "fill_from_a_scalar": (
        fill_from_a_scalar.to_sdfg,
        {"alpha": np.float64(3.5), "A": np.zeros(16), "out": np.zeros(16)},
    ),
    "fill_from_a_length_one_array": (
        fill_from_a_length_one_array.to_sdfg,
        {"alpha": np.ones(1), "A": np.zeros(16), "out": np.zeros(16)},
    ),
    "reduction_into_a_scalar": (reduction_into_a_scalar, {"inp": np.arange(16.0) + 1.0, "out": np.zeros(1)}),
    "single_element_copy": (single_element_copy.to_sdfg, {"B": np.arange(16.0) + 5.0, "A": np.arange(16.0)}),
}
