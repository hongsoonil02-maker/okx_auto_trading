# -*- coding: utf-8 -*-
"""
daily_quant_auditor.py — Autonomous Daily Quant Audit & Telegram Dispatch
Runs daily at 06:30 KST (after US market close).
Fetches Alpaca Paper & OKX Demo accounts, calculates PnL/Returns/Positions,
writes a daily Markdown audit report, and sends a concise Telegram briefing.

v2 (2026-12-13): 실계좌(OKX Live) 잔고를 **읽기 전용**으로 함께 조회한다.
  - 예전에는 "실계좌 잔고: 전액 출금 안전 보존" 문구가 하드코딩되어 있었으나,
    실제로는 실계좌에서 봇이 가동 중이었다(잔고 약 $5,180). 그래서 문구를 지우고
    실제 잔고·포지션을 조회해 그대로 표시한다.
  - 조회에 실패하거나 키가 없으면 '미확인'으로 남긴다. 0원/전액 출금으로 단정하지 않는다.
  - 주문·설정 변경은 하지 않는다(전부 GET).
"""

import os
import sys
import time
import json
import hmac
import base64
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List
import requests
from dotenv import load_dotenv

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(CURRENT_DIR, ".env"))

from bot_utils import send_telegram, load_state, save_state

OKX_BASE_URL = "https://www.okx.com"

LOG_FILE = os.path.join(CURRENT_DIR, "daily_quant_auditor.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, encoding="utf-8")
    ]
)
logger = logging.getLogger("DailyQuantAuditor")

# KST Timezone Helper
KST = timezone(timedelta(hours=9))

def get_alpaca_stats() -> Dict[str, Any]:
    api_key = os.getenv("ALPACA_API_KEY", "")
    secret_key = os.getenv("ALPACA_SECRET_KEY", "")
    base_url = os.getenv("ALPACA_REST_URL", "https://paper-api.alpaca.markets/v2")
    headers = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key}

    stats = {
        "ok": False,
        "equity": 0.0,
        "last_equity": 0.0,
        "cash": 0.0,
        "daily_pnl": 0.0,
        "daily_pnl_pct": 0.0,
        "positions": [],
        "fill_count": 0
    }

    try:
        # Account
        r = requests.get(f"{base_url}/account", headers=headers, timeout=8)
        if r.status_code == 200:
            acc = r.json()
            eq = float(acc.get("equity", 0.0))
            last_eq = float(acc.get("last_equity", eq))
            cash = float(acc.get("cash", 0.0))
            diff = eq - last_eq
            diff_pct = (diff / last_eq * 100.0) if last_eq > 0 else 0.0

            stats["ok"] = True
            stats["equity"] = eq
            stats["last_equity"] = last_eq
            stats["cash"] = cash
            stats["daily_pnl"] = diff
            stats["daily_pnl_pct"] = diff_pct

        # Positions
        rp = requests.get(f"{base_url}/positions", headers=headers, timeout=8)
        if rp.status_code == 200:
            stats["positions"] = rp.json()

        # Activities (Fills)
        ra = requests.get(f"{base_url}/account/activities?activity_types=FILL&direction=desc&page_size=10", headers=headers, timeout=8)
        if ra.status_code == 200:
            stats["fill_count"] = len(ra.json())

    except Exception as e:
        logger.error(f"Alpaca audit error: {e}")

    return stats


def _okx_sign_headers(key: str, secret: str, passphrase: str, method: str, path: str,
                      simulated: bool) -> Dict[str, str]:
    """OKX V5 API 서명 헤더. simulated=True면 모의계좌 헤더를 붙인다."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    pre_hash = ts + method.upper() + path
    sign = base64.b64encode(
        hmac.new(secret.encode("utf-8"), pre_hash.encode("utf-8"), digestmod="sha256").digest()
    ).decode("utf-8")
    headers = {
        "OK-ACCESS-KEY": key,
        "OK-ACCESS-SIGN": sign,
        "OK-ACCESS-TIMESTAMP": ts,
        "OK-ACCESS-PASSPHRASE": passphrase,
        "Content-Type": "application/json",
    }
    if simulated:
        headers["x-simulated-trading"] = "1"
    return headers


def _fetch_okx_account(key: str, secret: str, passphrase: str, simulated: bool,
                       prior_file: str, label: str) -> Dict[str, Any]:
    """OKX 계좌 1개를 읽기 전용으로 조회한다 (주문·설정 변경 없음).

    - simulated=True → 모의(Demo) 계좌, False → 실계좌(Live)
    - 잔고 기준은 USDT 거래 자본(eq). totalEq는 유휴 코인을 포함해 성과가 왜곡되므로 참고값.
    - 조회 실패/키 미설정이면 ok=False + error 사유를 남긴다.
      잔고를 0으로 단정하지 않는다(예전 "전액 출금" 오표기의 원인).
    """
    stats = {
        "ok": False,
        "label": label,
        "simulated": simulated,
        "key_present": bool(key and secret and passphrase),
        "equity": 0.0,
        "total_eq": 0.0,
        "prior_equity": 0.0,
        "daily_pnl": 0.0,
        "daily_pnl_pct": 0.0,
        "unrealized_pnl": 0.0,
        "positions": [],
        "positions_ok": False,
        "positions_error": "",
        "error": "",
    }
    if not stats["key_present"]:
        stats["error"] = "API 키/시크릿/패스프레이즈 미설정"
        logger.warning(f"{label}: 조회 생략 — {stats['error']}")
        return stats

    prior_eq = 0.0
    if os.path.exists(prior_file):
        try:
            with open(prior_file, "r") as f:
                prior_eq = float(json.load(f).get("equity", 0.0))
        except Exception:
            pass

    # 1) 잔고
    try:
        path = "/api/v5/account/balance"
        rb = requests.get(f"{OKX_BASE_URL}{path}",
                          headers=_okx_sign_headers(key, secret, passphrase, "GET", path, simulated),
                          timeout=8)
        if rb.status_code != 200:
            stats["error"] = f"HTTP {rb.status_code}"
        else:
            payload = rb.json()
            if str(payload.get("code", "")) != "0":
                stats["error"] = f"code {payload.get('code')}: {payload.get('msg', '')}".strip()
            else:
                data = payload.get("data", [])
                if not data:
                    stats["error"] = "응답 data 없음"
                else:
                    usdt_eq = 0.0
                    for d in data[0].get("details", []):
                        if d.get("ccy") == "USDT":
                            usdt_eq = float(d.get("eq", 0.0) or 0.0)
                    total_eq = float(data[0].get("totalEq", 0.0) or 0.0)
                    eq = usdt_eq if usdt_eq > 0 else total_eq
                    stats["ok"] = True
                    stats["equity"] = eq
                    stats["total_eq"] = total_eq
                    if prior_eq > 0:
                        stats["prior_equity"] = prior_eq
                        stats["daily_pnl"] = eq - prior_eq
                        stats["daily_pnl_pct"] = (eq - prior_eq) / prior_eq * 100.0
                    else:
                        stats["prior_equity"] = eq
                    # 성공했을 때만 기준선 갱신 (실패를 0으로 덮어쓰지 않음)
                    os.makedirs(os.path.dirname(prior_file), exist_ok=True)
                    with open(prior_file, "w") as f:
                        json.dump({"equity": eq, "timestamp": datetime.now(timezone.utc).isoformat()}, f)
    except Exception as e:
        stats["error"] = f"잔고 조회 예외: {e}"
        logger.error(f"{label} balance error: {e}")

    # 2) 포지션 (잔고 조회와 별개로 시도)
    try:
        path = "/api/v5/account/positions?instType=SWAP"
        rp = requests.get(f"{OKX_BASE_URL}{path}",
                          headers=_okx_sign_headers(key, secret, passphrase, "GET", path, simulated),
                          timeout=8)
        if rp.status_code == 200:
            payload = rp.json()
            if str(payload.get("code", "")) != "0":
                stats["positions_error"] = f"code {payload.get('code')}: {payload.get('msg', '')}".strip()
                if not stats["error"]:
                    stats["error"] = f"포지션 조회 {stats['positions_error']}"
            else:
                positions = [p for p in payload.get("data", [])
                             if abs(float(p.get("pos", 0.0) or 0.0)) > 0]
                stats["positions"] = positions
                stats["positions_ok"] = True
                stats["unrealized_pnl"] = sum(float(p.get("upl", 0.0) or 0.0) for p in positions)
        else:
            stats["positions_error"] = f"HTTP {rp.status_code}"
            if not stats["error"]:
                stats["error"] = f"포지션 조회 HTTP {rp.status_code}"
    except Exception as e:
        stats["positions_error"] = f"예외: {e}"
        if not stats["error"]:
            stats["error"] = f"포지션 조회 예외: {e}"
        logger.error(f"{label} positions error: {e}")

    return stats


def get_okx_stats() -> Dict[str, Any]:
    """OKX 모의(Demo) 계좌 — x-simulated-trading: 1. 데모 성과 비교 기준."""
    return _fetch_okx_account(
        os.getenv("OKX_DEMO_API_KEY", "").strip(),
        os.getenv("OKX_DEMO_SECRET", "").strip(),
        os.getenv("OKX_DEMO_PASSPHRASE", "").strip(),
        simulated=True,
        prior_file=os.path.join(CURRENT_DIR, "state", "okx_prior_equity_usdt.json"),
        label="OKX 데모",
    )


def get_okx_live_stats() -> Dict[str, Any]:
    """OKX 실계좌(Live) 잔고·포지션 — 읽기 전용.

    실계좌 키는 킬스위치(okx_kill_switch.py)·emergency_close.py와 동일한
    OKX_API_KEY / OKX_SECRET / OKX_PASSPHRASE 를 쓴다. 모의 헤더를 붙이지 않으며
    주문은 내지 않는다. 키가 없거나 조회에 실패하면 '미확인'으로 표기하고,
    "전액 출금" 같은 단정은 하지 않는다.
    """
    return _fetch_okx_account(
        os.getenv("OKX_API_KEY", "").strip(),
        os.getenv("OKX_SECRET", "").strip(),
        os.getenv("OKX_PASSPHRASE", "").strip(),
        simulated=False,
        prior_file=os.path.join(CURRENT_DIR, "state", "okx_live_prior_equity_usdt.json"),
        label="OKX 실계좌",
    )


def _live_account_facts(live: Dict[str, Any]) -> List[Any]:
    """실계좌 현황을 (라벨, 값) 목록으로. 텔레그램과 Markdown이 같은 문구를 쓴다.

    조회 실패 시에는 잔고를 0으로 쓰지 않고 '미확인'으로 남긴다.
    """
    if live["ok"]:
        facts = [("선물 계좌 USDT", f"${live['equity']:,.2f}")]
        if live["positions_ok"]:
            upl = live["unrealized_pnl"]
            upl_sign = "+" if upl >= 0 else "-"
            facts.append(("보유 포지션",
                          f"{len(live['positions'])}개 (미실현 {upl_sign}${abs(upl):,.2f})"))
        else:
            # 포지션 조회가 실패했으면 '0개'로 단정하지 않는다
            facts.append(("보유 포지션",
                          f"미확인 — {live['positions_error'] or '조회 실패'}"))
        if live["prior_equity"] > 0 and live["daily_pnl"] != 0.0:
            s = "+" if live["daily_pnl"] >= 0 else "-"
            facts.append(("직전 감사 대비",
                          f"{s}${abs(live['daily_pnl']):,.2f} ({s}{abs(live['daily_pnl_pct']):.2f}%)"))
        facts.append(("조회 방식", "읽기 전용 (주문 없음)"))
        return facts
    if not live["key_present"]:
        return [
            ("잔고·포지션", "미확인 — 실계좌 API 키(OKX_API_KEY/OKX_SECRET/OKX_PASSPHRASE) 미설정"),
            ("해석 주의", "'전액 출금' 여부는 이 리포트로 확인되지 않음"),
        ]
    return [
        ("잔고·포지션", f"미확인 — 조회 실패: {live['error']}"),
        ("해석 주의", "0원으로 단정하지 않음"),
    ]


def run_daily_audit():
    now_kst = datetime.now(KST)
    date_str = now_kst.strftime("%Y-%m-%d")
    time_str = now_kst.strftime("%H:%M:%S")

    logger.info(f"🚀 [Daily Quant Audit] Starting run for {date_str} {time_str} KST...")

    alpaca = get_alpaca_stats()
    okx = get_okx_stats()
    live = get_okx_live_stats()

    # Build Telegram text
    a_sign = "+" if alpaca["daily_pnl"] >= 0 else "-"

    a_pos_desc = f"{len(alpaca['positions'])}개" if alpaca['positions'] else "0개 (100% 현금 대기)"

    if okx["ok"]:
        o_sign = "+" if okx["daily_pnl"] >= 0 else "-"
        o_pos_desc = (f"{len(okx['positions'])}개" if okx['positions_ok']
                      else f"미확인 (포지션 조회 실패: {okx['positions_error']})")
        okx_block = (
            f"🪙 OKX (Futures Demo):\n"
            f"• USDT 거래 자본: ${okx['equity']:,.2f} ({o_sign}${abs(okx['daily_pnl']):,.2f} / {o_sign}{abs(okx['daily_pnl_pct']):.2f}%)\n"
            f"• 참고) 총 데모 평가액: ${okx.get('total_eq', 0.0):,.2f} (유휴 코인 포함, 성과 지표 아님)\n"
            f"• 모드: 100% 모의 계좌 (x-simulated-trading=1)\n"
            f"• 보유 포지션: {o_pos_desc}\n"
        )
    else:
        okx_block = (
            f"🪙 OKX (Futures Demo):\n"
            f"• 조회 실패 — {okx['error']} (데모 잔고 미확인, 0원으로 단정하지 않음)\n"
        )

    live_block = (
        "🛡️ OKX 실계좌 (Live · 읽기 전용):\n"
        + "\n".join(f"• {k}: {v}" for k, v in _live_account_facts(live))
        + "\n"
    )

    tg_msg = (
        f"📊 [100-Bagger 퀀트 랩 일일 성과 감사]\n"
        f"📅 {date_str} {now_kst.strftime('%H:%M')} KST 브리핑\n\n"
        f"🇺🇸 Alpaca (Nasdaq Paper):\n"
        f"• 계좌 평가액: ${alpaca['equity']:,.2f} ({a_sign}${abs(alpaca['daily_pnl']):,.2f} / {a_sign}{abs(alpaca['daily_pnl_pct']):.2f}%)\n"
        f"• 가용 현금: ${alpaca['cash']:,.2f}\n"
        f"• 보유 포지션: {a_pos_desc}\n\n"
        f"{okx_block}\n"
        f"{live_block}\n"
        f"🛡️ 봇 엔진 상태:\n"
        f"• Alpaca: H3 다자산 ETF 로테이션 (lb126+ma150, 월간 리밸런싱) Active (Paper)\n"
        f"• OKX: 데모(모의) 계좌 조회만 수행 — 가동 서비스·전략·레버리지는 이 리포트에서 확인하지 않음"
    )

    logger.info("Telegram message prepared:\n" + tg_msg)
    send_telegram(tg_msg)

    # Save Markdown report
    reports_dir = os.path.join(CURRENT_DIR, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, f"quant_audit_{date_str}.md")

    if okx["ok"]:
        o_sign = "+" if okx["daily_pnl"] >= 0 else "-"
        okx_pos_md = (f"{len(okx['positions'])}개" if okx["positions_ok"]
                      else f"미확인 (포지션 조회 실패: {okx['positions_error']})")
        okx_md = f"""- **USDT 거래 자본 (성과 기준):** ${okx['equity']:,.2f}
- **일일 변동 (USDT 기준):** {o_sign}${abs(okx['daily_pnl']):,.2f} ({o_sign}{abs(okx['daily_pnl_pct']):.2f}%)
- **참고) 총 데모 평가액:** ${okx.get('total_eq', 0.0):,.2f} (유휴 데모 코인 1BTC/100OKB/1ETH 포함 — 성과 지표 아님)
- **계좌 모드:** 100% 모의 (`x-simulated-trading: 1`) — 레버리지·가동 전략명은 서버에서 확인 필요
- **보유 포지션 수:** {okx_pos_md}"""
    else:
        okx_md = f"""- **조회 실패:** {okx['error']}
- **해석 주의:** 데모 잔고는 미확인이며 0원으로 단정하지 않습니다."""

    live_md = "\n".join(f"- **{k}:** {v}" for k, v in _live_account_facts(live))

    md_content = f"""# 📊 100-Bagger 퀀트 랩 일일 성과 감사 리포트 ({date_str})

- **감사 일시:** {date_str} {time_str} KST
- **계좌 모드:** Alpaca Paper · OKX Demo(모의) 조회 + OKX 실계좌 읽기 전용 현황

---

## 1. Alpaca Nasdaq Paper Trading
- **총 계좌 평가액:** ${alpaca['equity']:,.2f}
- **전일 대비 손익:** {a_sign}${abs(alpaca['daily_pnl']):,.2f} ({a_sign}{abs(alpaca['daily_pnl_pct']):.2f}%)
- **가용 현금:** ${alpaca['cash']:,.2f}
- **보유 포지션 수:** {len(alpaca['positions'])}개
- **최근 체결 건수:** {alpaca['fill_count']}건

## 2. OKX Futures Demo Trading
{okx_md}

## 3. OKX 실계좌 (Live) — 읽기 전용 현황
{live_md}

> 실계좌 키(`OKX_API_KEY`)로 잔고와 포지션만 읽습니다. 주문·설정 변경은 하지 않습니다.

## 4. 감사 범위 및 한계 (정직 고지)
1. **읽기 전용:** 이 리포트는 계좌 조회(GET)만 수행하며 주문·설정 변경을 하지 않습니다.
2. **OKX 데모:** 모의 계좌(`x-simulated-trading: 1`)만 조회합니다. 실계좌 성과와는 별개입니다.
3. **OKX 실계좌:** 잔고·포지션을 읽어 그대로 표시합니다. 키가 없거나 조회에 실패하면 **미확인**으로 표기하며, 출금·잔고 상태를 단정하지 않습니다.
4. **가동 서비스·전략·레버리지:** 서버에서 확인해야 하는 값이라 이 리포트는 수치를 단정하지 않습니다. (실전 엔진 `okx_isk_swing_trader.py`는 아직 이 저장소에 커밋되어 있지 않습니다.)
5. **감사가 보지 못하는 것:** 체결 원장(fee/funding/MFE·MAE)은 이 리포트에 포함되지 않습니다.

---
*Auto-generated by DailyQuantAuditor Engine*
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    logger.info(f"✅ Daily audit report saved to {report_path}")

if __name__ == "__main__":
    run_daily_audit()
