# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The offloaded SDFG computes the same results as the original.

Most tests need no GPU. Buffers on the host replace device memory, and kernels run as sequential loops. All containers
that the pass adds start with values that no program computes. A missing or misplaced copy therefore changes the
results. The last test runs programs on a GPU.
"""

import contextlib
import copy
import sys
import tempfile
from collections.abc import Iterator

import numpy as np
import pytest
from emulated_graphs import GPU_PROGRAMS, PROGRAMS, optional_input
from shared_graphs import N, map_guids, offloaded

import dace
from dace import Memlet, dtypes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToGPU, PrepareForOffloading
from dace.transformation.passes.offloading.offloading_helpers import control_flow_reads, is_array_stored_on_GPU

LENGTH = 8
CONDITIONS = [0, 1, 2, 3, 10]
#: Initial value of new integer containers. No program computes it, and a map with this extent has no iteration.
SENTINEL = -987654


def emulate_device(sdfg: dace.SDFG) -> dace.SDFG:
    """Makes the kernels of ``sdfg`` run on the host."""
    for nested in sdfg.all_sdfgs_recursive():
        for desc in nested.arrays.values():
            if desc.storage == dtypes.StorageType.GPU_Global:
                desc.storage = dtypes.StorageType.CPU_Heap
        for node, _ in nested.all_nodes_recursive():
            if isinstance(node, dace.nodes.MapEntry) and node.map.schedule in dtypes.GPU_SCHEDULES:
                node.map.schedule = dtypes.ScheduleType.Sequential
            elif isinstance(node, dace.nodes.LibraryNode):
                node.schedule = dtypes.ScheduleType.Sequential
                node.implementation = "pure"
    return sdfg


def container_names(sdfg: dace.SDFG) -> set[str]:
    return {name for nested in sdfg.all_sdfgs_recursive() for name in nested.arrays}


def poison_new_transients(sdfg: dace.SDFG, known: set[str]) -> None:
    """Fills each transient that is not in ``known`` with NaN, or with ``SENTINEL`` if it holds integers."""
    for nested in list(sdfg.all_sdfgs_recursive()):
        new = [
            name
            for name, desc in nested.arrays.items()
            if desc.transient
            and name not in known
            and name not in nested.constants
            and isinstance(desc, (dace.data.Array, dace.data.Scalar))
            and not isinstance(desc, dace.data.View)
        ]
        if not new:
            continue
        poison = nested.add_state_before(nested.start_block, "poison", is_start_block=True)
        for name in new:
            desc = nested.arrays[name]
            ranges = {f"i{axis}": f"0:{extent}" for axis, extent in enumerate(desc.shape)}
            floating = desc.dtype.as_numpy_dtype().kind in "fc"
            poison.add_mapped_tasklet(
                f"poison_{name}",
                ranges,
                {},
                'o = std::nan("");' if floating else f"o = {SENTINEL};",
                {"o": Memlet(f"{name}[{', '.join(ranges)}]")},
                external_edges=True,
                language=dace.Language.CPP,
            )


def offloaded_on_the_host(sdfg: dace.SDFG) -> dace.SDFG:
    """Returns an offloaded and emulated copy of ``sdfg``. Maps with the label ``host`` and the array ``H`` stay on the
    host."""
    off = copy.deepcopy(sdfg)
    off.name = f"{sdfg.name}_offloaded"
    host_data = [name for name in off.arrays if name == "H"]
    prepare = PrepareForOffloading(host_maps=map_guids(off, "host"), host_data=host_data)
    results = ppl.Pipeline([prepare, OffloadToGPU()]).apply_pass(off, {})
    assert results["PrepareForOffloading"], "the pass created no kernel"
    # The emulation makes device memory readable, so it would hide these reads
    for level in off.all_sdfgs_recursive():
        on_device = [name for name in control_flow_reads(level) if is_array_stored_on_GPU(level, name)]
        assert not on_device, f"control flow in {level.label} reads {on_device} in device memory"
    emulate_device(off)
    poison_new_transients(off, container_names(sdfg))
    off.validate()
    return off


def random_arguments(signature: dict[str, dace.data.Data], condition: int) -> dict[str, np.ndarray | int]:
    """An argument for each entry of ``signature``. ``N`` is ``LENGTH``, and every other scalar is ``condition``."""
    rng = np.random.default_rng(7)
    arguments: dict[str, np.ndarray | int] = {}
    for name, desc in signature.items():
        if not isinstance(desc, dace.data.Array):
            arguments[name] = LENGTH if name == "N" else condition
            continue
        shape = [int(dace.symbolic.evaluate(extent, {N: LENGTH})) for extent in desc.shape]
        # Integers are 1 or 2, other values are between 1 and 2
        values = rng.integers(1, 3, shape) if desc.dtype.as_numpy_dtype().kind == "i" else rng.random(shape) + 1.0
        arguments[name] = values.astype(desc.dtype.as_numpy_dtype())
    return arguments


@contextlib.contextmanager
def own_build_folder() -> Iterator[None]:
    """Builds in a temporary folder. Parallel test workers use the same SDFG names, so each needs its own."""
    with tempfile.TemporaryDirectory() as folder, dace.config.set_temporary("default_build_folder", value=folder):
        yield


def check_same_results(original: dace.SDFG, emulated: dace.SDFG) -> None:
    """Runs both SDFGs for every condition and compares the results. ``original`` must be emulated too, because it can
    have GPU library nodes."""
    # A twin can add the argument ``N``.
    signature = {**original.arglist(), **emulated.arglist()}
    scalars = [name for name, desc in signature.items() if not isinstance(desc, dace.data.Array)]
    with own_build_folder():
        run_offloaded, run_original = emulated.compile(), original.compile()
        for condition in CONDITIONS if set(scalars) - {"N"} else [0]:
            want, got = random_arguments(signature, condition), random_arguments(signature, condition)
            run_original(**{name: want[name] for name in original.arglist()})
            run_offloaded(**{name: got[name] for name in emulated.arglist()})
            for name, value in want.items():
                np.testing.assert_array_equal(got[name], value, err_msg=f"{name} for the condition {condition}")


@pytest.mark.parametrize("program", sorted(PROGRAMS))
def test_the_offloaded_program_computes_what_the_original_computes(program):
    original = PROGRAMS[program]()
    check_same_results(emulate_device(original), offloaded_on_the_host(original))


DIRECTIONS = ["to_gpu", "to_host"]


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_the_emulation_notices_a_missing_copy(direction):
    original = PROGRAMS["host_write_then_kernel_arm"]()
    emulated = offloaded_on_the_host(original)
    emulated.name = f"{emulated.name}_without_a_copy_{direction}"
    removed = next(state for state in emulated.states() if state.label.startswith("copy_") and direction in state.label)
    removed.remove_nodes_from(list(removed.nodes()))
    with pytest.raises(AssertionError, match="for the condition"):
        check_same_results(emulate_device(original), emulated)


# Reproducer (never remove): the pass copied an optional argument that was None (#2553)
@pytest.mark.parametrize("given", [False, True])
def test_an_optional_argument_is_copied_only_under_its_guard(given):
    original = optional_input.to_sdfg(simplify=True)
    A = np.arange(LENGTH, dtype=np.float64)
    B = np.ones(LENGTH)
    with own_build_folder():
        offloaded_on_the_host(original).compile()(A=A if given else None, B=B, c=0, N=LENGTH)
    np.testing.assert_array_equal(B, 1 + 2 * A if given else np.full(LENGTH, 4.0))


@pytest.mark.gpu
@pytest.mark.parametrize("program", GPU_PROGRAMS)
def test_the_offloaded_program_computes_on_a_gpu_what_the_host_computes(program: str) -> None:
    build, arguments = GPU_PROGRAMS[program]
    sdfg = build()
    on_host, on_device = copy.deepcopy(arguments), copy.deepcopy(arguments)
    sdfg(**on_host)
    offloaded(sdfg)
    sdfg._recompile = True
    sdfg(**on_device)
    for name, want in on_host.items():
        np.testing.assert_allclose(on_device[name], want, err_msg=name)


if __name__ == "__main__":
    for program in sorted(PROGRAMS):
        test_the_offloaded_program_computes_what_the_original_computes(program)
    for direction in DIRECTIONS:
        test_the_emulation_notices_a_missing_copy(direction)
    for given in (False, True):
        test_an_optional_argument_is_copied_only_under_its_guard(given)
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        for program in GPU_PROGRAMS:
            test_the_offloaded_program_computes_on_a_gpu_what_the_host_computes(program)
