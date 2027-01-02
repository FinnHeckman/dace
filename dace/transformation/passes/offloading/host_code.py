# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Separates host code from kernels. Code that must stay on the host gets states without kernels. A tasklet that shares
data with a kernel becomes a kernel with one iteration."""

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.memlet_utils import memlet_to_map
from dace.sdfg.state import LoopRegion
from dace.transformation.helpers import isolate_nested_sdfg, nest_state_subgraph, reconnect_edge_through_map
from dace.transformation.passes.fusion_inline import InlineSDFGs
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops
from dace.transformation.passes.offloading.locations import Locations


def accumulating_copies_to_code(sdfg: SDFG) -> None:
    """Turns each copy with a WCR outside every map into a tasklet or a map. A transfer between host and device cannot
    accumulate."""
    for state in sdfg.states():
        top_level = state.scope_children()[None]
        for edge in state.edges():
            if edge.data.wcr is None or not all(
                isinstance(node, nodes.AccessNode) and node in top_level for node in (edge.src, edge.dst)
            ):
                continue
            if edge.data.num_elements() != 1:
                memlet_to_map(edge, state, sdfg)
                continue
            # Without a subset, the copy starts at the first element.
            source, target = (
                subset or subsets.Range([(0, 0, 1)] * len(node.desc(sdfg).shape))
                for node, subset in (
                    (edge.src, edge.data.get_src_subset(edge, state)),
                    (edge.dst, edge.data.get_dst_subset(edge, state)),
                )
            )
            add = state.add_tasklet(f"accumulate_{edge.dst.data}", ["__in"], ["__out"], "__out = __in")
            state.remove_edge(edge)
            state.add_edge(edge.src, edge.src_conn, add, "__in", Memlet(data=edge.src.data, subset=source))
            state.add_edge(
                add,
                "__out",
                edge.dst,
                edge.dst_conn,
                Memlet(data=edge.dst.data, subset=target, wcr=edge.data.wcr),
            )


def nodes_kept_on_host(sdfg: SDFG, host_maps: OrderedSet[str], host_data: OrderedSet[str]) -> OrderedSet[nodes.Node]:
    """The nodes outside every map that must stay on the host: code that only the host can run, the maps of ``host_maps``,
    and all code that uses ``host_data``."""
    locations = Locations(sdfg)
    callbacks = helpers.callback_symbol_names(sdfg)
    kept: OrderedSet[nodes.Node] = OrderedSet()
    for state in sdfg.states():
        names = helpers.with_views(state, host_data)
        for node in state.scope_children()[None]:
            if isinstance(node, nodes.AccessNode):
                continue
            end = state.exit_node(node) if isinstance(node, nodes.MapEntry) else node
            used = locations.used_by(state, node) | data_of([*state.in_edges(node), *state.out_edges(end)])
            if used & names or helpers.must_run_on_host(node, callbacks) or node.guid in host_maps:
                kept.add(node)
    return kept


def isolate_host_nodes(sdfg: SDFG, host_nodes: OrderedSet[nodes.Node]) -> None:
    """Splits states until no node of ``host_nodes`` shares a state with a kernel. Copies then fit between them."""
    pending = list(sdfg.states())
    while pending:
        state = pending.pop()
        kept = next((node for node in state.scope_children()[None] if node in host_nodes), None)
        if kept is None or not helpers.kernels_of(state):
            continue
        helpers.separate_output_nodes(state, state.exit_node(kept) if isinstance(kept, nodes.MapEntry) else kept)
        # The helper splits a state around a nested SDFG, so a map is nested first.
        isolated = (
            nest_state_subgraph(sdfg, state, state.scope_subgraph(kept)) if isinstance(kept, nodes.MapEntry) else kept
        )
        if not isolate_nested_sdfg(state, isolated, test_if_applicable=True):
            raise NotImplementedError(f"State {state} cannot be split around {kept}, which stays on the host")
        before, _, after = isolate_nested_sdfg(state, isolated)
        pending += [before, after]
    InlineSDFGs().apply_pass(sdfg, {})  # undoes the nesting of the maps


def wrap_host_tasklets(sdfg: SDFG, host_nodes: OrderedSet[nodes.Node]) -> bool:
    """Wraps each tasklet that shares data with a kernel of its state in a map with one iteration.

    A tasklet in a loop also becomes a kernel if a kernel anywhere in the outermost loop uses one of its arrays and the
    loop writes that array. As host code, the tasklet would move the whole array to the host and back in every
    iteration. States with one of ``host_nodes`` take no part in this rule.

    :return: True if the function wrapped a tasklet.
    """
    locations = Locations(sdfg)
    # A scalar that a kernel writes becomes an array on the device. Tasklets beside kernels that use it follow it there.
    kernel_scalars = helpers.scalars_written_by_kernels(sdfg)
    in_kernels = {
        state: OrderedSet(name for kernel in helpers.kernels_of(state) for name in locations.used_by(state, kernel))
        for state in sdfg.states()
    }
    needed_on_host = helpers.control_flow_reads(sdfg)
    loop_of: dict[SDFGState, LoopRegion] = {}
    for state in in_kernels:
        if any(node in host_nodes for node in state.nodes()):
            needed_on_host |= OrderedSet(node.data for node in state.data_nodes())
        elif loops := enclosing_loops(state):
            loop_of[state] = loops[-1]
    written_in_loop = {
        loop: OrderedSet(node.data for state in loop.states() for node in state.data_nodes() if node.has_writes(state))
        for loop in OrderedSet(loop_of.values())
    }
    device_in_loop = {
        loop: OrderedSet(name for state in loop.states() for name in in_kernels[state]) & names
        for loop, names in written_in_loop.items()
    }
    loop_copies = [
        (loop, names & written_in_loop[loop])
        for state, loop in loop_of.items()
        for names in locations.copied_pairs(state)
        if not names & needed_on_host
    ]
    candidates = [
        (state, node, locations.used_by(state, node) | data_of(state.all_edges(node)))
        for state in in_kernels
        if any(helpers.kernels_of(other) for other in (loop_of[state].states() if state in loop_of else [state]))
        for node in state.scope_children()[None]
        if isinstance(node, nodes.Tasklet)
    ]
    # Each new kernel and each copy can bring more tasklets to the device.
    wrapped = False
    progress = True
    while progress:
        progress = False
        for loop, names in loop_copies:
            if names & device_in_loop[loop] and names - device_in_loop[loop]:
                device_in_loop[loop] |= names
                progress = True
        for item in list(candidates):
            state, node, used = item
            loop = loop_of.get(state)
            if not used & (
                in_kernels[state] | kernel_scalars | (device_in_loop[loop] if loop is not None else OrderedSet())
            ):
                continue
            candidates.remove(item)
            arrays = OrderedSet(name for name in used if helpers.is_array(name, sdfg))
            in_kernels[state] |= arrays
            if loop is not None:
                device_in_loop[loop] |= arrays & written_in_loop[loop]
            kernel_scalars |= OrderedSet(
                name for name in data_of(state.out_edges(node)) if isinstance(sdfg.arrays[name], data.Scalar)
            )
            wrap_in_size1_map(state, node)
            wrapped = progress = True
    return wrapped


def data_of(edges: list[MultiConnectorEdge[Memlet]]) -> OrderedSet[str]:
    return OrderedSet(edge.data.data for edge in edges if not edge.data.is_empty())


def wrap_in_size1_map(state: SDFGState, node: nodes.CodeNode) -> None:
    entry, exit_node = state.add_map("size1_wrap_region", {"__wrap_i": "0:1"}, schedule=dtypes.ScheduleType.GPU_Device)
    edges = state.all_edges(node)
    if all(edge.data.is_empty() for edge in state.in_edges(node)):
        state.add_nedge(entry, node, Memlet())
    if all(edge.data.is_empty() for edge in state.out_edges(node)):
        state.add_nedge(node, exit_node, Memlet())
    for edge in edges:
        enters = edge.dst is node
        if not edge.data.is_empty():
            reconnect_edge_through_map(state, edge, entry if enters else exit_node, keep_src=enters)
            continue
        state.remove_edge(edge)
        if enters:
            state.add_nedge(edge.src, entry, edge.data)
        else:
            state.add_nedge(exit_node, edge.dst, edge.data)
