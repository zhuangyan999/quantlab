"""策略基类。"""
from __future__ import annotations

import pandas as pd


class Strategy:
    name = "base"
    description = ""

    def setup(self, data: dict[str, pd.DataFrame]) -> None:
        """回测开始前拿到全量行情用于预计算（不要偷看未来）。"""
        self.data = data

    def on_start(self, ctx) -> None:
        pass

    def on_bar(self, ctx) -> None:
        raise NotImplementedError

    def on_finish(self, ctx) -> None:
        pass
