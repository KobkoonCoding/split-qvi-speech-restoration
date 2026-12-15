"""Published methods that Algorithm 1 is compared with; parameter sources in Table 1 of the paper.

Every `run_<name>(blocks, x0, params, iterations, callback=None)` returns (x, Record, Counter) like
`sqvi.run`. The default parameter objects hold each paper's own values.
"""
from .agwu import AgwuParams, run_agwu
from .alakoya_mann import MannParams, run_alakoya_mann
from .alakoya_tseng import TsengParams, run_alakoya_tseng
from .thuy_toan import ThuyToanParams, run_thuy_toan

__all__ = [
    "AgwuParams",
    "MannParams",
    "ThuyToanParams",
    "TsengParams",
    "run_agwu",
    "run_alakoya_mann",
    "run_alakoya_tseng",
    "run_thuy_toan",
]
