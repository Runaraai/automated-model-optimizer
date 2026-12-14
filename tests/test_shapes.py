"""Fixed ISL/OSL shape workloads (isl<N>-osl<M>) for bench."""
import importlib.util
import sys
import types
from pathlib import Path

from amo.verbs import bench as B


def test_shape_tokens_and_validation():
    assert B.workload_tokens("isl1024-osl8192") == (1024, 0, 8192)
    assert B.workload_tokens("chat") == (512, 2048, 256)
    assert B.bad_workloads(["chat", "isl8192-osl1024", "isl1k-osl8k", "nope"]) == ["isl1k-osl8k", "nope"]


def test_estimate_uses_shape_output_length():
    short = B.estimate_arm_s(["isl1024-osl128"], [4], 8, 2, False)
    long = B.estimate_arm_s(["isl1024-osl8192"], [4], 8, 2, False)
    assert long > 10 * (short - B.EST_STARTUP_S - 30)


def test_ladder_builds_fixed_shape_spec(monkeypatch):
    # ladder.py imports layer4-m0 at module level; give it stand-ins with a real-enough WorkloadSpec
    from dataclasses import dataclass, field

    @dataclass
    class WorkloadSpec:
        name: str
        traffic: str
        input_tokens: int
        output_tokens: int
        length_jitter: float = 0.25
        history_tokens: int = 0
        notes: list = field(default_factory=list)

    l4 = types.ModuleType("layer4")
    for sub in ("client", "metrics", "workloads", "server"):
        m = types.ModuleType(f"layer4.{sub}")
        setattr(l4, sub, m)
        monkeypatch.setitem(sys.modules, f"layer4.{sub}", m)
    l4.workloads.WorkloadSpec = WorkloadSpec
    l4.server.Server = l4.server.ServerConfig = object
    l4.server.SERVED_NAME = "m"
    monkeypatch.setitem(sys.modules, "layer4", l4)
    src = Path(B.__file__).resolve().parent.parent / "remote_scripts" / "ladder.py"
    spec = importlib.util.spec_from_file_location("amo_ladder_t", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    w = mod.shape_spec("isl8192-osl1024")
    assert (w.input_tokens, w.output_tokens, w.length_jitter, w.traffic) == (8192, 1024, 0.0, "closed")
    assert mod.shape_spec("chat") is None
