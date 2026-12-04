"""phantomhit: how often does your cache-aware LLM router believe in KV blocks that are gone?"""

from .sim import POLICIES, SimConfig, Simulator, simulate, summarize
from .workload import WorkloadConfig

__all__ = ["POLICIES", "SimConfig", "Simulator", "WorkloadConfig", "simulate", "summarize"]
__version__ = "0.1.0"
