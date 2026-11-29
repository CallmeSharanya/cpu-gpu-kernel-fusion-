"""Operation definitions shared by profiling, planning, and execution."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType

from cpu_gpu_kernel_fusion.stages import cpu


@dataclass(frozen=True)
class Operation:
    cpu_impl: Callable
    gpu_impl: str | None
    param_schema: Mapping[str, Callable[[int], bool]]
    fused_with: str | None = None
    output_shape: Callable[[tuple[int, int], Mapping[str, int]], tuple[int, int]] = (
        lambda shape, params: shape
    )


REGISTRY = {
    "resize": Operation(cpu.resize, "resize", {
        "width": lambda value: value > 0,
        "height": lambda value: value > 0,
    }, output_shape=lambda shape, params: (params["height"], params["width"])),
    "denoise": Operation(cpu.denoise, "denoise", {
        "kernel_size": lambda value: value > 0 and value % 2 == 1,
    }, fused_with="edge"),
    "edge": Operation(cpu.edge, "edge", {}),
    "threshold": Operation(cpu.threshold, "threshold", {
        "threshold_value": lambda value: 0 <= value <= 255,
    }),
}


@dataclass(frozen=True)
class Stage:
    op: str
    params: Mapping[str, int]

    def bind(self, gpu_backend=None):
        operation = REGISTRY[self.op]
        implementation = operation.cpu_impl
        if gpu_backend is not None:
            if operation.gpu_impl is None:
                raise ValueError(f"No GPU implementation for {self.op}")
            implementation = getattr(gpu_backend, operation.gpu_impl)
        return partial(implementation, **self.params)

    def output_shape(self, shape: tuple[int, int]) -> tuple[int, int]:
        return REGISTRY[self.op].output_shape(shape, self.params)


def parse_pipeline(raw: object) -> tuple[Stage, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("pipeline must be a non-empty list")
    stages = []
    for item in raw:
        if not isinstance(item, dict) or "op" not in item or set(item) - {"op", "params"}:
            raise ValueError("Each stage requires op and accepts params")
        name = item["op"]
        if not isinstance(name, str) or name not in REGISTRY:
            raise ValueError(f"Unknown operation {name!r}")
        params = item.get("params", {})
        schema = REGISTRY[name].param_schema
        if not isinstance(params, dict) or set(params) != set(schema):
            raise ValueError(f"{name} requires parameters {sorted(schema)}")
        for key, validator in schema.items():
            if type(params[key]) is not int or not validator(params[key]):
                raise ValueError(f"Invalid parameter {name}.{key}")
        stages.append(Stage(name, MappingProxyType(params.copy())))
    return tuple(stages)
