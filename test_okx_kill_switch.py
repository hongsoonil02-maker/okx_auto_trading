# -*- coding: utf-8 -*-
"""
test_okx_kill_switch.py — Unit tests for the P0 kill-switch close-path fix in okx_kill_switch.py.

Covered:
  1. tdMode comes from the position (mgnMode/marginMode), not a hardcoded "cross"
  2. posSide follows the account position mode (net_mode -> "net", long_short -> "long"/"short")
  3. _is_active / stop / start handle both `systemctl --user` and system units, and the halt file
     records which scope was actually stopped (legacy entries still work)
  4. flatten_all sends the position's own tdMode/posSide, retries once with the other tdMode on
     rejection, and reports positions that are still open afterwards
  5. trigger() records stopped services + leftover positions without swallowing either

Run:  python3 -m pytest test_okx_kill_switch.py -q
"""

import asyncio
import subprocess

import pytest

import okx_kill_switch as oks

SUI = "SUI/USDT:USDT"
BTC = "BTC/USDT:USDT"


# ── helpers ──────────────────────────────────────────────────────────────────────────────
def _position(symbol=SUI, side="long", contracts=10.0, mgn_mode="isolated", pos_side="net",
              margin_mode=None):
    info = {"instId": symbol.replace("/", "-").replace(":USDT", "-SWAP") if ":" in symbol else symbol,
            "posSide": pos_side}
    if mgn_mode is not None:
        info["mgnMode"] = mgn_mode
    pos = {"symbol": symbol, "side": side, "contracts": contracts, "info": info}
    if margin_mode is not None:
        pos["marginMode"] = margin_mode
    return pos


class _FakeSystemctl:
    """Answers `systemctl [--user] show/is-active/stop/start` like the real thing would."""

    def __init__(self, units, fail_verbs=None):
        # units: {(scope, unit): "active"|"inactive"}
        self.units = dict(units)
        self.calls = []
        self.fail_verbs = set(fail_verbs or ())

    @staticmethod
    def _parse(cmd):
        scope = "user" if "--user" in cmd else "system"
        parts = [c for c in cmd if c != "--user"]
        idx = parts.index("systemctl")
        verb = parts[idx + 1] if len(parts) > idx + 1 else ""
        unit = parts[-1] if len(parts) > idx + 2 else ""
        return scope, verb, unit

    def __call__(self, cmd, **kwargs):
        cmd = list(cmd)
        self.calls.append(cmd)
        scope, verb, unit = self._parse(cmd)
        state = self.units.get((scope, unit))
        if verb == "show":
            if state is None:
                return subprocess.CompletedProcess(cmd, 0, stdout="LoadState=not-found\nActiveState=inactive\n")
            return subprocess.CompletedProcess(cmd, 0, stdout=f"LoadState=loaded\nActiveState={state}\n")
        if verb == "is-active":
            return subprocess.CompletedProcess(cmd, 0 if state == "active" else 3)
        if (scope, unit, verb) in self.fail_verbs:
            return subprocess.CompletedProcess(cmd, 1, stderr="permission denied")
        if verb in ("stop", "start"):
            self.units[(scope, unit)] = "inactive" if verb == "stop" else "active"
            return subprocess.CompletedProcess(cmd, 0)
        return subprocess.CompletedProcess(cmd, 1, stderr=f"unknown verb {verb}")

    def verbs(self):
        return [self._parse(c) for c in self.calls]


class _FakeExchange:
    """Minimal async exchange: records orders, optionally removes the position on close."""

    def __init__(self, positions=None, open_orders=None, close_on_order=True, fail=None):
        self.positions = list(positions or [])
        self.open_orders = list(open_orders or [])
        self.orders = []
        self.cancelled = []
        self.close_on_order = close_on_order
        self.fail = dict(fail or {})    # {(symbol, tdMode): Exception}
        self.fetch_positions_calls = 0

    async def fetch_open_orders(self, params=None):
        if params and params.get("trigger"):
            return []
        return list(self.open_orders)

    async def cancel_order(self, oid, symbol, params=None):
        self.cancelled.append((oid, symbol))
        return {"id": oid}

    async def fetch_positions(self):
        self.fetch_positions_calls += 1
        return [dict(p) for p in self.positions]

    async def create_order(self, symbol, type, side, amount, params=None):
        params = dict(params or {})
        key = (symbol, params.get("tdMode"))
        if key in self.fail:
            raise self.fail[key]
        self.orders.append({"symbol": symbol, "type": type, "side": side, "amount": amount, "params": params})
        if self.close_on_order:
            self.positions = [p for p in self.positions if p.get("symbol") != symbol]
        return {"id": f"ord{len(self.orders)}"}


def _ks(monkeypatch, systemctl, positions=None, pos_mode="net_mode", **exchange_kwargs):
    ks = oks.KillSwitch()
    ks.pos_mode = pos_mode
    ks.exchange = _FakeExchange(positions=positions, **exchange_kwargs)
    monkeypatch.setattr(oks.subprocess, "run", systemctl)
    monkeypatch.setattr(oks, "send_alert", lambda *a, **k: None)
    monkeypatch.setattr(oks.asyncio, "sleep", lambda *_: _immediate())
    return ks


async def _immediate():
    return None


def _run(coro):
    return asyncio.run(coro)


# ── 1. tdMode / posSide resolution ──────────────────────────────────────────────────────
def test_td_mode_uses_position_margin_mode():
    assert oks.resolve_td_mode({"marginMode": "isolated"}) == "isolated"
    assert oks.resolve_td_mode({"info": {"mgnMode": "isolated"}}) == "isolated"
    assert oks.resolve_td_mode({"mgnMode": "cross"}) == "cross"
    assert oks.resolve_td_mode({"marginMode": "ISOLATED"}) == "isolated"


def test_td_mode_falls_back_to_cross_only_when_unknown():
    assert oks.resolve_td_mode({}) == "cross"
    assert oks.resolve_td_mode({"marginMode": "portfolio"}) == "cross"
    assert oks.resolve_td_mode({"marginMode": None, "info": {}}) == "cross"


def test_pos_side_follows_account_position_mode():
    # OKX always reports posSide on SWAP positions -> it wins
    assert oks.resolve_pos_side({"info": {"posSide": "net"}, "side": "long"}, "net_mode") == "net"
    assert oks.resolve_pos_side({"info": {"posSide": "long"}, "side": "long"}, "long_short_mode") == "long"
    assert oks.resolve_pos_side({"info": {"posSide": "short"}, "side": "short"}, "long_short_mode") == "short"
    # no raw posSide -> use the account mode
    assert oks.resolve_pos_side({"side": "long"}, "net_mode") == "net"
    assert oks.resolve_pos_side({"side": "short"}, "long_short_mode") == "short"
    # unknown mode -> net (the live bot's mode)
    assert oks.resolve_pos_side({"side": "long"}, "") == "net"


def test_split_service_entry_handles_scope_prefix_and_legacy_names():
    assert oks.split_service_entry("system:okx_isk_live_trader.service") == ("system", "okx_isk_live_trader.service")
    assert oks.split_service_entry("user:okx_tori_executor.timer") == ("user", "okx_tori_executor.timer")
    assert oks.split_service_entry("okx_isk_live_trader.service") == (None, "okx_isk_live_trader.service")


# ── 2. unit detection / stop / start (user + system) ────────────────────────────────────
def test_is_active_sees_system_units(monkeypatch):
    fake = _FakeSystemctl({("system", "okx_isk_live_trader.service"): "active"})
    ks = _ks(monkeypatch, fake)
    assert ks._is_active("okx_isk_live_trader.service") is True
    assert ks._is_active("okx_cameron_4h_swing.service") is False


def test_is_active_sees_user_units(monkeypatch):
    fake = _FakeSystemctl({("user", "okx_tori_executor.timer"): "active"})
    ks = _ks(monkeypatch, fake)
    assert ks._is_active("okx_tori_executor.timer") is True


def test_stop_services_stops_the_scope_that_is_running(monkeypatch):
    fake = _FakeSystemctl({
        ("system", "okx_isk_live_trader.service"): "active",
        ("user", "okx_tori_executor.timer"): "active",
        ("user", "okx_cameron_4h_swing.service"): "inactive",
    })
    ks = _ks(monkeypatch, fake)

    stopped = ks.stop_services()

    assert set(stopped) == {"system:okx_isk_live_trader.service", "user:okx_tori_executor.timer"}
    assert ["systemctl", "stop", "okx_isk_live_trader.service"] in fake.calls
    assert ["systemctl", "--user", "stop", "okx_tori_executor.timer"] in fake.calls
    # inactive / missing units are never stopped
    assert not any(c[-1] == "okx_cameron_4h_swing.service" and "stop" in c for c in fake.calls)


def test_stop_services_sudo_retry_for_system_unit(monkeypatch):
    svc = "okx_isk_live_trader.service"
    fake = _FakeSystemctl({("system", svc): "active"}, fail_verbs={("system", svc, "stop")})
    ks = _ks(monkeypatch, fake)

    stopped = ks.stop_services()

    assert stopped == []           # both attempts failed -> honestly reported as not stopped
    assert ["sudo", "-n", "systemctl", "stop", svc] in fake.calls


def test_start_services_uses_recorded_scope_and_legacy_names(monkeypatch):
    fake = _FakeSystemctl({("system", "okx_isk_live_trader.service"): "inactive",
                           ("user", "okx_tori_executor.timer"): "inactive"})
    ks = _ks(monkeypatch, fake)

    ks.start_services(["system:okx_isk_live_trader.service", "okx_tori_executor.timer"])

    assert ["systemctl", "start", "okx_isk_live_trader.service"] in fake.calls
    assert ["systemctl", "--user", "start", "okx_tori_executor.timer"] in fake.calls


def test_log_service_status_reports_scope_without_touching_state(monkeypatch):
    fake = _FakeSystemctl({("system", "okx_isk_live_trader.service"): "active"})
    ks = _ks(monkeypatch, fake)
    ks.log_service_status()
    assert all(verb in ("show", "is-active") for _, verb, _ in fake.verbs())


# ── 3. flatten_all ──────────────────────────────────────────────────────────────────────
def test_flatten_all_sends_position_td_mode_and_net_pos_side(monkeypatch):
    fake = _FakeSystemctl({})
    ks = _ks(monkeypatch, fake, positions=[
        _position(SUI, "long", 10.0, "isolated", "net"),
        _position(BTC, "short", 2.0, "cross", "net"),
    ])

    remaining = _run(ks.flatten_all())

    assert remaining == []
    by_symbol = {o["symbol"]: o for o in ks.exchange.orders}
    # 5x isolated position is now closed with tdMode=isolated (was hardcoded "cross" before)
    assert by_symbol[SUI]["params"]["tdMode"] == "isolated"
    assert by_symbol[SUI]["params"]["posSide"] == "net"
    assert by_symbol[SUI]["side"] == "sell" and by_symbol[SUI]["type"] == "market"
    # net-mode account: posSide must be "net" even though the position is short
    assert by_symbol[BTC]["params"]["posSide"] == "net"
    assert by_symbol[BTC]["params"]["tdMode"] == "cross"
    assert by_symbol[BTC]["side"] == "buy"
    assert all(o["params"]["reduceOnly"] is True for o in ks.exchange.orders)


def test_flatten_all_uses_long_short_pos_side_in_hedge_mode(monkeypatch):
    fake = _FakeSystemctl({})
    ks = _ks(monkeypatch, fake, positions=[_position(BTC, "short", 1.0, "isolated", "short")],
             pos_mode="long_short_mode")

    assert _run(ks.flatten_all()) == []
    order = ks.exchange.orders[0]
    assert order["params"]["posSide"] == "short"
    assert order["side"] == "buy"
    # OKX: reduceOnly is net-mode only, so hedge-mode closes must not send it
    assert "reduceOnly" not in order["params"]


def test_flatten_all_defaults_to_cross_when_mode_missing(monkeypatch):
    fake = _FakeSystemctl({})
    pos = {"symbol": SUI, "side": "long", "contracts": 5.0, "info": {}}
    ks = _ks(monkeypatch, fake, positions=[pos])

    assert _run(ks.flatten_all()) == []
    assert ks.exchange.orders[0]["params"]["tdMode"] == "cross"


def test_flatten_all_retries_with_other_td_mode_on_rejection(monkeypatch):
    fake = _FakeSystemctl({})
    pos = {"symbol": SUI, "side": "long", "contracts": 5.0, "info": {"posSide": "net"}}  # mode unknown
    ks = _ks(monkeypatch, fake, positions=[pos],
             fail={(SUI, "cross"): RuntimeError("51169 margin mode mismatch")})

    remaining = _run(ks.flatten_all())

    assert remaining == []
    assert [o["params"]["tdMode"] for o in ks.exchange.orders] == ["isolated"]


def test_flatten_all_reports_positions_left_open(monkeypatch):
    fake = _FakeSystemctl({})
    ks = _ks(monkeypatch, fake, positions=[_position(SUI, "long", 10.0)],
             close_on_order=False)      # exchange accepts the order but position stays

    remaining = _run(ks.flatten_all())

    assert len(remaining) == 1
    assert SUI in remaining[0] and "tdMode=isolated" in remaining[0]


def test_flatten_all_cancels_open_orders(monkeypatch):
    fake = _FakeSystemctl({})
    ks = _ks(monkeypatch, fake, positions=[], open_orders=[{"id": "111", "symbol": SUI}])

    _run(ks.flatten_all())

    assert ("111", SUI) in ks.exchange.cancelled


# ── 4. trigger ──────────────────────────────────────────────────────────────────────────
def test_trigger_records_scope_and_leftover_positions(monkeypatch, tmp_path):
    fake = _FakeSystemctl({})
    ks = _ks(monkeypatch, fake, positions=[_position(SUI, "long", 10.0)], close_on_order=False)
    halt_file = tmp_path / "halt.json"
    monkeypatch.setattr(oks, "HALT_FILE", str(halt_file))
    monkeypatch.setattr(ks, "stop_services", lambda: ["system:okx_isk_live_trader.service"])
    alerts = []
    monkeypatch.setattr(oks, "send_alert", lambda msg, *a, **k: alerts.append(msg))

    _run(ks.trigger("일간 DD: 5200 -> 4600", dry_run=False))

    saved = oks.load_json(str(halt_file), {})
    assert saved["stopped_services"] == ["system:okx_isk_live_trader.service"]
    assert len(saved["positions_left"]) == 1
    assert saved["resume_at"] > saved["halted_at"]
    assert any("잔존" in a for a in alerts)          # silent failure is escalated


def test_trigger_dry_run_places_no_orders(monkeypatch):
    fake = _FakeSystemctl({})
    ks = _ks(monkeypatch, fake, positions=[_position(SUI, "long", 10.0)])
    monkeypatch.setattr(oks, "HALT_FILE", "/nonexistent/halt.json")

    _run(ks.trigger("주간 DD", dry_run=True))

    assert ks.exchange.orders == []
    assert ks.halt is None


def test_verify_flat_is_quiet_when_flat(monkeypatch):
    fake = _FakeSystemctl({})
    ks = _ks(monkeypatch, fake, positions=[])
    assert _run(ks.verify_flat(wait_sec=0)) == []


def test_verify_flat_survives_exchange_error(monkeypatch):
    fake = _FakeSystemctl({})
    ks = _ks(monkeypatch, fake)

    async def boom():
        raise RuntimeError("network down")

    ks.exchange.fetch_positions = boom
    assert _run(ks.verify_flat(wait_sec=0)) == []
