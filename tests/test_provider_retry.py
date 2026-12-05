"""模型调用的重试策略测试。

背景：2026-12-05 复现全量评测时，第三方推理服务在突发流量下返回了一个
400「参数无效」，直接打断了整轮 sensitivity 实验。这里锁定两条行为：
瞬时错误（400/408/429/5xx/连接中断）退避重试；鉴权类错误（401/403/404）
立即失败，不浪费退避时间。
"""
from __future__ import annotations

import pytest

from app import providers as p


class _Err(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status


def test_transient_error_is_retried_then_succeeds(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(p.time, "sleep", lambda s: slept.append(s))
    calls: list[int] = []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise _Err(400)  # 硅基流动在限流时实际返回的就是 400
        return "ok"

    assert p._with_retry(fn, what="test", attempts=3, base_delay=1.0) == "ok"
    assert len(calls) == 3
    assert slept == [1.0, 2.0], "退避时间应指数增长"


@pytest.mark.parametrize("status", [401, 403, 404])
def test_auth_and_not_found_errors_fail_fast(monkeypatch, status):
    calls: list[int] = []
    monkeypatch.setattr(p.time, "sleep", lambda s: pytest.fail("鉴权错误不应退避"))

    def fn():
        calls.append(1)
        raise _Err(status)

    with pytest.raises(_Err):
        p._with_retry(fn, what="test", attempts=3)
    assert len(calls) == 1


def test_retry_gives_up_after_attempts(monkeypatch):
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    calls: list[int] = []

    def fn():
        calls.append(1)
        raise _Err(503)

    with pytest.raises(_Err):
        p._with_retry(fn, what="test", attempts=3, base_delay=0.01)
    assert len(calls) == 3
