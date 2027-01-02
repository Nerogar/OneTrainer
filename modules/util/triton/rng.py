"""Shared Philox helpers for in-kernel random draws.

Replicates torch's CUDA distribution kernels
(``distribution_elementwise_grid_stride_kernel`` in
``aten/src/ATen/native/cuda/DistributionTemplates.h``): block_size 256,
grid capped at ``SMs * (max_threads_per_mp // 256)`` blocks, unroll 4.
Element ``i`` of a draw of ``numel`` elements uses

    counter    = base_counter + i // (stride * 4)
    subsequence = i % stride
    lane        = (i // stride) % 4

where ``stride = 256 * grid.x`` and ``base_counter`` is the generator's
philox offset // 4 at draw time. Each draw advances the host philox
offset by ``4 * ((numel - 1) // (stride * 4) + 1)``.

The draw reproduces ``torch.randint(0, 2**16, generator=gen)`` bitwise
(``uniform_int`` for range 2^16 reduces to ``philox4[...] & 0xFFFF``);
the fused SR path's noise is therefore identical to torch's draws (the pure
SR copy form stays bitwise-identical to the split torch path in
modules/util/bf16_stochastic_rounding.py).
"""

from __future__ import annotations

import torch

_DEVICE_PROPS: dict = {}


def philox_stride(numel: int, device: torch.device) -> int:
    """Grid-stride of torch's philox distribution kernel for a draw of
    ``numel`` elements (``calc_execution_policy``): block_size 256, grid
    capped at SMs * (max_threads_per_mp // 256)."""
    props = _DEVICE_PROPS.get(device)
    if props is None:
        props = torch.cuda.get_device_properties(device)
        _DEVICE_PROPS[device] = props
    grid = min((numel + 255) // 256,
               props.multi_processor_count * (props.max_threads_per_multi_processor // 256))
    return 256 * grid


def philox_draw_advance(numel: int, device: torch.device) -> int:
    """Number of philox counters consumed by one draw of ``numel``
    elements (host offset advances by 4x this)."""
    return (numel - 1) // (philox_stride(numel, device) * 4) + 1


def extract_philox_draws(
    numels: list[int], devices: list[torch.device], get_generator,
) -> tuple[list[int], list[int]]:
    """Extract (seed, counter) per draw from each device's generator and
    advance it by the draws' consumption, in ``numels`` order.

    ``get_generator(device)`` returns the ``torch.Generator`` for that
    device (caller guarantees it exists / is seeded). Returns
    ``(seeds, counters)`` aligned with ``numels``; each counter is the
    philox counter (offset // 4) at that draw's start."""
    seeds: list[int] = [0] * len(numels)
    counters: list[int] = [0] * len(numels)
    by_device: dict = {}
    for pos, device in enumerate(devices):
        by_device.setdefault(device, []).append(pos)
    for device, positions in by_device.items():
        gen = get_generator(device)
        seed_t, offset_t, _ = gen.philox_state(0)
        ctr = int(offset_t.item()) // 4
        for pos in positions:
            seeds[pos] = int(seed_t.item())
            counters[pos] = ctr
            ctr += philox_draw_advance(numels[pos], device)
        gen.set_offset(4 * ctr)
    return seeds, counters
