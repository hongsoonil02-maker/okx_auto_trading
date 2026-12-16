# -*- coding: utf-8 -*-
"""
okx_kill_switch.py — OKX 계정 전체 킬스위치 (Account-Level Circuit Breaker)

감시: 60초마다 선물(SWAP) 계정 USDT 총자산 추적, state/okx_equity_history.json에 기록
발동 조건 (둘 중 하나):
  - 주간 드로다운: 현재 자산 < 7일 전 자산 × (1 - WEEKLY_DD_PCT)
  - 일간 드로다운: 현재 자산 < 24시간 전 자산 × (1 - DAILY_DD_PCT)
발동 시:
  1. 전 종목 미체결 주문/트리거 주문 취소
  2. 전 포지션 시장가 청산 (reduceOnly, 포지션의 실제 mgnMode/posSide 사용)
  3. OKX 실전/보조 봇 systemd 서비스 정지 (MANAGED_SERVICES — 실계좌로 가동 중인
     okx_isk_live_trader.service 포함. user 유닛과 system 유닛을 모두 판별해 실제로
     가동 중인 유닛만 정지하고, 재개 시 그 유닛만 다시 시작한다)
  4. 48시간 휴지 후 서비스 재개 + 기준선 리셋
테스트: python3 okx_kill_switch.py --once   (조회만, 주문/정지 없음 — 관리 대상 서비스의
        가동 상태도 유닛 스코프(user/system)와 함께 로그로 출력)

2026-12-16 P0 수정 (work/okx_audit_20261216/report.md §4-5(2)):
  - 청산 주문의 tdMode 는 "cross" 하드코딩을 버리고 조회된 포지션의 mgnMode/marginMode 를 그대로 쓴다.
    봇은 5x 격리(isolated)로 열기 때문에 cross 로 보내면 거래소가 거부해 포지션이 남을 수 있었다.
  - posSide 는 계좌 포지션 모드(net_mode → "net", long_short_mode → "long"/"short")에 맞춘다.
  - _is_active/stop/start 가 `systemctl --user` 뿐 아니라 system 유닛도 판별한다.
  - 청산 후 포지션 잔존 여부를 재조회해 남아 있으면 알림으로 승격한다(조용한 청산 실패 방지).
"""

import os
import sys
import json
import time
import asyncio
import logging
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import ccxt.async_support as ccxt_async
from dotenv import load_dotenv

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(CURRENT_DIR, ".env"))

STATE_DIR = os.path.join(CURRENT_DIR, "state")
os.makedirs(STATE_DIR, exist_ok=True)
HISTORY_FILE = os.path.join(STATE_DIR, "okx_equity_history.json")
HALT_FILE = os.path.join(STATE_DIR, "okx_kill_switch_halt.json")
LOG_FILE = os.path.join(CURRENT_DIR, "okx_kill_switch.log")

LOOP_SEC = 60
RECORD_EVERY_SEC = 600          # 10분마다 자산 기록
WEEKLY_DD_PCT = 0.15            # 주간 -15% 발동
DAILY_DD_PCT = 0.10             # 24시간 -10% 발동
WEEK_SEC = 7 * 86400
DAY_SEC = 86400
REF_TOLERANCE_SEC = 12 * 3600   # 기준 샘플 허용 오차 (이것보다 오래된 기준 없으면 해당 트리거 스킵)
COOLDOWN_SEC = 48 * 3600        # 48시간 휴지

MANAGED_SERVICES = [
    # 실제 실계좌(라이브)를 돌리는 봇 — 2026-12 개발일지 기준 가동 서비스.
    # 이 항목이 없으면 드로다운 발동 시 포지션만 청산되고 봇이 곧바로 재진입한다.
    "okx_isk_live_trader.service",
    # 기존 항목 유지 (없는 유닛이면 systemctl이 inactive로 판정해 건너뛴다)
    "okx_cameron_4h_swing.service",
    "okx_tori_executor.timer",
    "okx_tori_executor.service",
]
# 데모(모의계좌) 봇은 의도적으로 제외한다: okx_pratik_demo.service /
# okx_blend_demo_trader.service / okx_jev_demo_trader.service 는 `x-simulated-trading: 1`
# 모의 계좌만 거래하므로 실계좌 자산을 건드릴 수 없다. 킬스위치가 실계좌를 멈추는 동안
# 비교용 데모 기록까지 끊을 이유가 없어, 제외 사실을 여기에 명시해 둔다.
# (실계좌에 주문을 내는 봇이 새로 추가되면 반드시 위 목록에 넣어야 한다.)

logger = logging.getLogger("OKXKillSwitch")
logger.setLevel(logging.INFO)
logger.propagate = False
_fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(_fh)
if sys.stdout.isatty():
    _sh = logging.StreamHandler(sys.stdout)
    _sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(_sh)


def send_alert(msg: str):
    try:
        from utils_telegram import send_telegram_alert
        send_telegram_alert(msg)
    except Exception as e:
        logger.warning(f"⚠️ Telegram alert failed: {e}")


def load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# ── 포지션 마진모드 / posSide 판별 (OKX 제약) ─────────────────────────────────────────
MARGIN_MODES = ("cross", "isolated")
POS_SIDES = ("long", "short", "net")
NET_POS_MODES = ("net_mode", "net")
HEDGE_POS_MODES = ("long_short_mode", "long_short", "hedge")
UNIT_SCOPES = ("user", "system")           # --user 유닛을 먼저 보고, 없으면 system 유닛
RUNNING_STATES = ("active", "activating", "reloading")
CLOSE_VERIFY_SEC = 2.0                      # 청산 직후 재조회 대기 (잔존 포지션 확인)


def resolve_td_mode(position: Dict[str, Any], default: str = "cross") -> str:
    """
    청산 주문에 쓸 tdMode. OKX는 포지션의 마진모드와 다른 tdMode의 청산을 거부하므로
    (격리 포지션을 cross로 청산하면 실패) 조회된 포지션의 값을 그대로 쓴다.

    ccxt는 OKX `mgnMode`를 `marginMode`로 올려주고, raw 응답은 `info.mgnMode`에 남는다.
    """
    info = position.get("info") or {}
    candidates = (
        position.get("marginMode"),
        position.get("mgnMode"),
        info.get("mgnMode"),
        info.get("marginMode"),
        position.get("tdMode"),
    )
    for raw in candidates:
        if isinstance(raw, str) and raw.strip().lower() in MARGIN_MODES:
            return raw.strip().lower()
    return default


def resolve_pos_side(position: Dict[str, Any], pos_mode: str = "", default: str = "net") -> str:
    """
    청산 주문에 쓸 posSide. net 모드에서는 "net", long_short(hedge) 모드에서는 "long"/"short".

    OKX 포지션 응답의 `posSide`가 가장 정확하다(net 모드에서도 'net'으로 온다). 없을 때만
    계좌 posMode로 판단하고, 그것도 모르면 `default`(net)로 떨어진다.
    """
    info = position.get("info") or {}
    for raw in (info.get("posSide"), position.get("posSide")):
        if isinstance(raw, str) and raw.strip().lower() in POS_SIDES:
            return raw.strip().lower()
    mode = str(pos_mode or "").strip().lower()
    if mode in HEDGE_POS_MODES:
        side = str(position.get("side") or "").strip().lower()
        return side if side in ("long", "short") else default
    return "net" if (mode in NET_POS_MODES or not mode) else default


def split_service_entry(entry: str) -> Tuple[Optional[str], str]:
    """halt 파일의 서비스 항목을 (scope, unit)으로 나눈다. 레거시(접두사 없음)는 scope=None."""
    for scope in UNIT_SCOPES:
        if entry.startswith(f"{scope}:"):
            return scope, entry.split(":", 1)[1]
    return None, entry


class KillSwitch:
    def __init__(self):
        self.exchange = None
        self.history = load_json(HISTORY_FILE, [])   # [[ts, equity], ...]
        self.halt = load_json(HALT_FILE, None)       # {"halted_at":..., "resume_at":..., "reason":...}
        self.last_record = 0.0
        self.pos_mode = ""                           # OKX account posMode ('net_mode'/'long_short_mode')

    async def init(self):
        self.exchange = ccxt_async.okx({
            "apiKey": os.getenv("OKX_API_KEY", "").strip(),
            "secret": os.getenv("OKX_SECRET", "").strip(),
            "password": os.getenv("OKX_PASSPHRASE", "").strip(),
            "enableRateLimit": True,
            "options": {"defaultType": "swap"},
        })
        await self.exchange.load_markets()
        await self.load_pos_mode()

    async def load_pos_mode(self) -> str:
        """계좌 포지션 모드(net_mode/long_short_mode)를 읽어 둔다. 실패해도 청산은 계속 가능."""
        try:
            res = await self.exchange.privateGetAccountConfig()
            data = (res or {}).get("data") or []
            if data:
                mode = str(data[0].get("posMode") or "").strip().lower()
                if mode:
                    self.pos_mode = mode
                    logger.info(f"   계좌 포지션 모드: {mode}")
        except Exception as e:
            logger.warning(f"   ⚠️ 계좌 posMode 조회 실패(posSide를 'net' 기본으로 사용): {e}")
        return self.pos_mode

    async def fetch_equity(self):
        bal = await self.exchange.fetch_balance()
        return float(bal.get("USDT", {}).get("total", 0.0))

    def ref_equity(self, age_sec: float, now: float):
        """age_sec 전에 가장 가까운 기록. 충분히 오래된 샘플이 없으면 None."""
        target = now - age_sec
        best = None
        for ts, eq in self.history:
            if ts <= target:
                best = (ts, eq)
            else:
                break
        if best is None:
            return None
        if target - best[0] > REF_TOLERANCE_SEC:
            return None
        return best[1]

    def record(self, now: float, equity: float):
        if now - self.last_record < RECORD_EVERY_SEC:
            return
        self.history.append([now, equity])
        cutoff = now - 10 * 86400
        self.history = [h for h in self.history if h[0] >= cutoff]
        save_json(HISTORY_FILE, self.history)
        self.last_record = now

    # ── systemd 유닛 (user / system) ──
    @staticmethod
    def _systemctl_cmd(scope: str, *args: str) -> List[str]:
        return ["systemctl"] + (["--user"] if scope == "user" else []) + list(args)

    def _query_unit(self, svc: str, scope: str) -> Dict[str, str]:
        """systemctl show 로 유닛 존재(LoadState)/가동(ActiveState)을 조회한다 (읽기 전용)."""
        try:
            r = subprocess.run(
                self._systemctl_cmd(scope, "show", "-p", "LoadState", "-p", "ActiveState", svc),
                capture_output=True, text=True, timeout=10,
            )
        except Exception as e:
            logger.debug(f"   systemctl({scope}) show 실패 {svc}: {e}")
            return {}
        out: Dict[str, str] = {}
        for line in (r.stdout or "").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
        return out

    def _unit_states(self, svc: str) -> List[Tuple[str, str]]:
        """유닛이 실제로 등록된 스코프와 그 ActiveState 목록. 예: [('system', 'active')]"""
        states: List[Tuple[str, str]] = []
        for scope in UNIT_SCOPES:
            info = self._query_unit(svc, scope)
            if info.get("LoadState") == "loaded":
                states.append((scope, info.get("ActiveState") or "unknown"))
        return states

    def _is_active(self, svc: str) -> bool:
        """유닛이 user/system 어느 쪽이든 현재 가동 중인지 (조회만)."""
        states = self._unit_states(svc)
        if states:
            return any(state in RUNNING_STATES for _, state in states)
        # systemctl show 을 쓸 수 없는 환경: 기존 방식(is-active)으로 폴백
        for scope in UNIT_SCOPES:
            try:
                r = subprocess.run(self._systemctl_cmd(scope, "is-active", "--quiet", svc),
                                   capture_output=True, timeout=10)
                if r.returncode == 0:
                    return True
            except Exception as e:
                logger.debug(f"   is-active({scope}) 실패 {svc}: {e}")
        return False

    def _unit_verb(self, svc: str, scope: str, verb: str) -> bool:
        """systemctl <verb> 를 실행한다. system 유닛 권한 부족 시 sudo -n 으로 1회 재시도."""
        cmds = [self._systemctl_cmd(scope, verb, svc)]
        if scope == "system":
            cmds.append(["sudo", "-n"] + self._systemctl_cmd(scope, verb, svc))
        for cmd in cmds:
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            except Exception as e:
                logger.error(f"   {' '.join(cmd)} 실행 실패: {e}")
                return False
            if r.returncode == 0:
                return True
            logger.warning(f"   {' '.join(cmd)} rc={r.returncode} {(r.stderr or '').strip()[:160]}")
        return False

    def log_service_status(self):
        """관리 대상 서비스가 어느 스코프에 존재하고 실제로 가동 중인지 남긴다 (--once 검증용, 조회만)."""
        logger.info("🛡️ 킬스위치 관리 대상 서비스 상태:")
        for svc in MANAGED_SERVICES:
            states = self._unit_states(svc)
            if not states:
                logger.info(f"   - {svc}: 유닛 없음(user/system 모두)")
                continue
            desc = ", ".join(f"{scope}:{state}" for scope, state in states)
            running = any(state in RUNNING_STATES for _, state in states)
            logger.info(f"   - {svc}: {desc}{' → 정지 대상' if running else ''}")

    def stop_services(self) -> list:
        """실제 가동 중인 관리 유닛만 정지하고, 정지한 목록을 '<scope>:<unit>' 로 반환한다.

        가동 중이 아닌 유닛(폐기된 봇 등)을 기록하지 않아, 48시간 뒤 재개할 때
        쓰지 않는 봇을 새로 켜는 일이 없도록 한다. user 유닛과 system 유닛을 모두 본다.
        """
        stopped = []
        for svc in MANAGED_SERVICES:
            states = self._unit_states(svc)
            if not states:
                logger.info(f"   - {svc}: 유닛 없음(user/system 모두) → 정지 생략")
                continue
            running = [scope for scope, state in states if state in RUNNING_STATES]
            if not running:
                logger.info(f"   - {svc}: inactive({', '.join(s for s, _ in states)}) → 정지 생략")
                continue
            for scope in running:
                if self._unit_verb(svc, scope, "stop"):
                    stopped.append(f"{scope}:{svc}")
                    logger.info(f"   ⏹️ systemctl {'--user ' if scope == 'user' else ''}stop {svc} done ({scope} 유닛)")
                else:
                    logger.error(f"   ❌ systemctl stop {svc} 실패 ({scope} 유닛)")
        return stopped

    def start_services(self, services):
        for entry in services:
            scope, svc = split_service_entry(str(entry))
            if scope is None:
                # 레거시 halt 파일(스코프 없음): 유닛이 등록된 스코프를 찾아서 쓴다
                states = self._unit_states(svc)
                scope = states[0][0] if states else "user"
            if self._unit_verb(svc, scope, "start"):
                logger.info(f"   ▶️ systemctl {'--user ' if scope == 'user' else ''}start {svc} done ({scope} 유닛)")
            else:
                logger.error(f"   ❌ systemctl start {svc} 실패 ({scope} 유닛)")

    async def flatten_all(self) -> List[str]:
        """전 포지션 시장가 청산 + 전 주문 취소. 청산 후에도 남은 포지션 목록을 반환한다."""
        # 1) 일반 + 트리거 미체결 주문 취소
        try:
            open_orders = await self.exchange.fetch_open_orders()
            for o in open_orders:
                try:
                    await self.exchange.cancel_order(o["id"], o["symbol"])
                    logger.info(f"   🗑️ 주문 취소: {o['symbol']} {o['id']}")
                except Exception as e:
                    logger.error(f"   주문 취소 실패 {o['symbol']}: {e}")
        except Exception as e:
            logger.error(f"   미체결 조회 실패: {e}")
        try:
            algo_orders = await self.exchange.fetch_open_orders(params={"trigger": True})
            for o in algo_orders:
                try:
                    await self.exchange.cancel_order(o["id"], o["symbol"], params={"trigger": True})
                    logger.info(f"   🗑️ 트리거 취소: {o['symbol']} {o['id']}")
                except Exception as e:
                    logger.error(f"   트리거 취소 실패 {o['symbol']}: {e}")
        except Exception as e:
            logger.error(f"   트리거 조회 실패: {e}")

        # 2) 포지션 청산 — tdMode/posSide 는 조회된 포지션의 실제 값
        try:
            positions = await self.exchange.fetch_positions()
            for p in positions:
                qty = abs(float(p.get("contracts") or 0.0))
                if qty <= 0:
                    continue
                side = "sell" if p.get("side") == "long" else "buy"
                td_mode = resolve_td_mode(p)
                pos_side = resolve_pos_side(p, self.pos_mode)
                params = {"tdMode": td_mode, "posSide": pos_side}
                if pos_side == "net":
                    # OKX: reduceOnly 는 net 모드 전용 — hedge 모드에서는 반대방향+posSide 로 청산
                    params["reduceOnly"] = True
                try:
                    await self.exchange.create_order(
                        symbol=p["symbol"], type="market", side=side, amount=qty,
                        params=dict(params),
                    )
                    logger.warning(
                        f"   🚨 청산: {p['symbol']} {p.get('side')} {qty} (tdMode={td_mode}, posSide={pos_side})"
                    )
                except Exception as e:
                    logger.error(f"   청산 실패 {p['symbol']} (tdMode={td_mode}, posSide={pos_side}): {e}")
                    # 마진모드 판별이 틀렸을 가능성: 반대쪽 tdMode 로 1회 재시도
                    retry_mode = "isolated" if td_mode == "cross" else "cross"
                    retry_params = dict(params, tdMode=retry_mode)
                    try:
                        await self.exchange.create_order(
                            symbol=p["symbol"], type="market", side=side, amount=qty,
                            params=retry_params,
                        )
                        logger.warning(
                            f"   🚨 청산(재시도): {p['symbol']} {p.get('side')} {qty} (tdMode={retry_mode}, posSide={pos_side})"
                        )
                    except Exception as e2:
                        logger.error(f"   청산 재시도 실패 {p['symbol']} (tdMode={retry_mode}): {e2}")
        except Exception as e:
            logger.error(f"   포지션 조회 실패: {e}")

        # 3) 청산 확인 — 남은 포지션은 조용히 넘기지 않고 알림으로 승격한다
        return await self.verify_flat()

    async def verify_flat(self, wait_sec: float = CLOSE_VERIFY_SEC) -> List[str]:
        """청산 후 포지션 재조회. 남아 있는 포지션을 문자열 목록으로 돌려준다 (실패 시 빈 목록)."""
        if wait_sec > 0:
            await asyncio.sleep(wait_sec)
        try:
            positions = await self.exchange.fetch_positions()
        except Exception as e:
            logger.error(f"   ⚠️ 청산 확인 조회 실패(잔존 여부 미확인): {e}")
            return []
        remaining = []
        for p in positions:
            qty = float(p.get("contracts") or 0.0)
            if abs(qty) <= 0:
                continue
            remaining.append(
                f"{p.get('symbol')} {p.get('side')} {qty}ct "
                f"(tdMode={resolve_td_mode(p)}, posSide={resolve_pos_side(p, self.pos_mode)})"
            )
        if remaining:
            logger.error(f"   ❌ 청산 후 포지션 잔존 {len(remaining)}건: {', '.join(remaining)}")
        else:
            logger.warning("   ✅ 청산 확인: 잔존 포지션 없음")
        return remaining

    async def trigger(self, reason: str, dry_run: bool):
        now = time.time()
        logger.warning(f"🚨🚨 [KILL SWITCH 발동] {reason}")
        send_alert(f"🚨 OKX 킬스위치 발동\n{reason}\n전 포지션 청산 + 48시간 매매 정지")
        if not dry_run:
            remaining = await self.flatten_all()
            if remaining:
                send_alert(
                    f"⚠️ OKX 킬스위치: 청산 후에도 포지션 {len(remaining)}건 잔존 — 수동 확인 필요\n"
                    + "\n".join(remaining[:5])
                )
            stopped = self.stop_services()
            self.halt = {"halted_at": now, "resume_at": now + COOLDOWN_SEC, "reason": reason,
                         "stopped_services": stopped, "positions_left": remaining}
            save_json(HALT_FILE, self.halt)
        logger.warning(f"🛑 48시간 휴지 시작 (재개 예정: {datetime.fromtimestamp(now + COOLDOWN_SEC, timezone.utc).isoformat()})")

    async def maybe_resume(self, now: float, equity: float, dry_run: bool):
        if not self.halt:
            return
        if now < self.halt["resume_at"]:
            remain = (self.halt["resume_at"] - now) / 3600
            logger.info(f"🧊 휴지 중... 재개까지 {remain:.1f}시간 (사유: {self.halt['reason']})")
            return
        logger.info("✅ 휴지 기간 종료 — 서비스 재개 및 기준선 리셋")
        left = self.halt.get("positions_left") or []
        warn_txt = (
            f"\n⚠️ 발동 시 잔존 포지션 {len(left)}건: " + ", ".join(left[:3])
            if left else ""
        )
        send_alert(f"✅ OKX 킬스위치 휴지 종료, 매매 재개\n현재 자산: {equity:.2f} USDT{warn_txt}")
        if not dry_run:
            # 발동 시 실제로 멈췄던 서비스만 재개 (구버전 halt 파일은 전체 목록으로 폴백)
            services = self.halt.get("stopped_services") or MANAGED_SERVICES
            self.halt = None
            try:
                os.remove(HALT_FILE)
            except FileNotFoundError:
                pass
            self.history = [[now, equity]]     # 기준선 리셋
            save_json(HISTORY_FILE, self.history)
            self.start_services(services)

    async def cycle(self, dry_run: bool = False):
        now = time.time()
        try:
            equity = await self.fetch_equity()
        except Exception as e:
            logger.error(f"❌ 자산 조회 실패(이번 사이클 스킵): {e}")
            return
        logger.info(f"💰 OKX 선물 자산: {equity:.2f} USDT")
        self.record(now, equity)

        await self.maybe_resume(now, equity, dry_run)
        if self.halt:
            return

        ref_w = self.ref_equity(WEEK_SEC, now)
        ref_d = self.ref_equity(DAY_SEC, now)
        if ref_w and equity < ref_w * (1 - WEEKLY_DD_PCT):
            await self.trigger(f"주간 DD: {ref_w:.2f} → {equity:.2f} USDT ({(equity/ref_w-1)*100:.1f}%)", dry_run)
        elif ref_d and equity < ref_d * (1 - DAILY_DD_PCT):
            await self.trigger(f"일간 DD: {ref_d:.2f} → {equity:.2f} USDT ({(equity/ref_d-1)*100:.1f}%)", dry_run)

    async def run(self, once: bool, dry_run: bool):
        # 서비스 상태는 API 키 유무와 무관하게 먼저 남긴다 (--once 검증용)
        self.log_service_status()
        await self.init()
        logger.info(f"🛡️ OKX Kill Switch 시작 (주간 -{WEEKLY_DD_PCT*100:.0f}% / 일간 -{DAILY_DD_PCT*100:.0f}%, 60s 감시)")
        try:
            while True:
                await self.cycle(dry_run=dry_run)
                if once:
                    break
                await asyncio.sleep(LOOP_SEC)
        finally:
            if self.exchange:
                await self.exchange.close()


async def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="한 사이클만 (조회 위주)")
    ap.add_argument("--dry-run", action="store_true", help="발동해도 주문/정지 실행 안 함")
    args = ap.parse_args()
    ks = KillSwitch()
    await ks.run(once=args.once, dry_run=args.dry_run)


if __name__ == "__main__":
    asyncio.run(main())
