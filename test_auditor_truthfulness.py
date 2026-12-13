# -*- coding: utf-8 -*-
"""
test_auditor_truthfulness.py — 감사 리포트가 계좌 상태를 '지어내지 않는지' 검증.

배경(2026-12-13): daily_quant_auditor.py 에 "실계좌 잔고: 전액 출금 안전 보존" 문구가
하드코딩되어 있었지만 실계좌에서는 봇이 가동 중이었다(잔고 약 $5,180). 이 테스트는
  - 실계좌 잔고/포지션을 읽기 전용으로 그대로 표기하고,
  - 키가 없거나 조회에 실패하면 0원·'전액 출금'으로 단정하지 않으며,
  - 모의계좌 헤더(x-simulated-trading)는 데모 조회에만 붙는지
를 고정한다. 네트워크는 사용하지 않는다(requests.get 대체).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import daily_quant_auditor as da  # noqa: E402


class _Resp:
    def __init__(self, code=200, payload=None):
        self.status_code = code
        self._payload = payload or {}

    def json(self):
        return self._payload


BAL_OK = {"code": "0", "data": [{"totalEq": "6000.5", "details": [
    {"ccy": "USDT", "eq": "5180.43"}, {"ccy": "BTC", "eq": "0.01"}]}]}
POS_OK = {"code": "0", "data": [
    {"instId": "BTC-USDT-SWAP", "pos": "-1", "upl": "-7.5"},
    {"instId": "ETH-USDT-SWAP", "pos": "0", "upl": "0"},
    {"instId": "SOL-USDT-SWAP", "pos": "3", "upl": "19.84"},
]}


def _install(monkeypatch, balance, positions, seen=None):
    def fake_get(url, headers=None, timeout=None, **kw):
        if seen is not None:
            seen.append(("sim" if "x-simulated-trading" in (headers or {}) else "live", url))
        if "/account/balance" in url:
            return balance
        if "/account/positions" in url:
            return positions
        return _Resp(404, {})
    monkeypatch.setattr(da.requests, "get", fake_get)


def _facts_text(facts):
    return "\n".join(f"{k}: {v}" for k, v in facts)


def test_live_balance_is_reported_as_read(monkeypatch, tmp_path):
    _install(monkeypatch, _Resp(200, BAL_OK), _Resp(200, POS_OK))
    live = da._fetch_okx_account("k", "s", "p", simulated=False,
                                 prior_file=str(tmp_path / "live.json"), label="OKX 실계좌")
    assert live["ok"] is True
    assert live["positions_ok"] is True
    assert live["equity"] == pytest.approx(5180.43)
    assert live["total_eq"] == pytest.approx(6000.5)
    assert live["unrealized_pnl"] == pytest.approx(12.34)   # 0 포지션 제외, -7.5 + 19.84

    text = _facts_text(da._live_account_facts(live))
    assert "$5,180.43" in text
    assert "2개" in text
    assert "전액 출금 안전 보존" not in text


def test_missing_keys_never_claims_withdrawn(monkeypatch, tmp_path):
    _install(monkeypatch, _Resp(200, BAL_OK), _Resp(200, POS_OK))
    live = da._fetch_okx_account("", "", "", simulated=False,
                                 prior_file=str(tmp_path / "live.json"), label="OKX 실계좌")
    assert live["ok"] is False and live["key_present"] is False
    text = _facts_text(da._live_account_facts(live))
    assert "미확인" in text
    assert "전액 출금 안전 보존" not in text
    assert "실계좌 잔고: 전액 출금" not in text
    assert "$0.00" not in text
    assert "이 리포트로 확인되지 않음" in text
    assert not (tmp_path / "live.json").exists()   # 실패를 기준선으로 저장하지 않음


def test_auth_failure_is_not_reported_as_zero(monkeypatch, tmp_path):
    failed = _Resp(200, {"code": "50111", "msg": "Invalid apiKey", "data": []})
    _install(monkeypatch, failed, failed)
    live = da._fetch_okx_account("bad", "bad", "bad", simulated=False,
                                 prior_file=str(tmp_path / "live.json"), label="OKX 실계좌")
    assert live["ok"] is False
    text = _facts_text(da._live_account_facts(live))
    assert "조회 실패" in text and "50111" in text
    assert "$0.00" not in text


def test_positions_failure_is_not_reported_as_zero_positions(monkeypatch, tmp_path):
    _install(monkeypatch, _Resp(200, BAL_OK), _Resp(500, {}))
    live = da._fetch_okx_account("k", "s", "p", simulated=False,
                                 prior_file=str(tmp_path / "live.json"), label="OKX 실계좌")
    assert live["ok"] is True          # 잔고는 읽었음
    assert live["positions_ok"] is False
    text = _facts_text(da._live_account_facts(live))
    assert "보유 포지션: 0개" not in text
    assert "미확인" in text


def test_demo_header_only_on_demo_and_success_updates_checkpoint(monkeypatch, tmp_path):
    seen = []
    _install(monkeypatch, _Resp(200, BAL_OK), _Resp(200, POS_OK), seen=seen)
    prior = str(tmp_path / "demo.json")

    demo = da._fetch_okx_account("dk", "ds", "dp", simulated=True,
                                 prior_file=prior, label="OKX 데모")
    live = da._fetch_okx_account("lk", "ls", "lp", simulated=False,
                                 prior_file=str(tmp_path / "live.json"), label="OKX 실계좌")

    balance_headers = [s for s, u in seen if u.endswith("/api/v5/account/balance")]
    assert balance_headers == ["sim", "live"], seen
    assert demo["ok"] and live["ok"]
    assert os.path.exists(prior)       # 성공 시에만 기준선 갱신
