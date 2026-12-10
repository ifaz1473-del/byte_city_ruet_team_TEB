from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from compiler import CompiledRule, CompiledRuleset, RuleCompiler, RuleCompilationError

DHAKA_TZ = timezone(timedelta(hours=6))
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ALLOWED_TYPES = {
    "SESSION_START",
    "SESSION_END",
    "RULES_UPDATE",
    "LOGIN",
    "DEVICE_CHANGE",
    "SIM_SWAP",
    "PASSWORD_RESET",
    "BENEFICIARY_ADD",
    "TRANSFER",
    "MFS_CASHOUT",
    "CARD_TXN",
    "BILL_PAY",
    "SALARY_CREDIT",
    "REMITTANCE_IN",
    "ANALYST_VERDICT",
}

MONEY_IN_TYPES = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_OUT_TYPES = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES
OUTGOING_PAYMENT_TYPES = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}

ALLOWED_RAILS = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
ALLOWED_ENTRY_MODES = {"ONLINE", "POS"}
ALLOWED_VERDICTS = {"FRAUD", "LEGIT"}
ALLOWED_SEGMENTS = {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
ALLOWED_AGE_BANDS = {"18-25", "26-35", "36-45", "46-59", "60+"}
ALLOWED_DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
ALLOWED_REASONS = {
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
}

DECISION_SEVERITY = {"APPROVE": 1, "HOLD": 2, "DECLINE": 3}

ENVELOPE_REQUIRED = {"session_id", "seq", "type", "ts", "received_at"}
CUSTOMER_REQUIRED = {
    "id",
    "segment",
    "age_band",
    "account_age_days",
    "last_active_days",
    "avg_monthly_out",
    "home_geo",
}
COUNTERPARTY_REQUIRED = {"account_id", "bank", "name", "first_seen"}
BENEFICIARY_REQUIRED = {"account_id", "bank", "name"}
MERCHANT_REQUIRED = {"id", "category", "country"}
CONFIG_REQUIRED = {
    "night_start",
    "night_end",
    "hold_capacity_per_hour",
    "gap_timeout_ms",
    "accounts",
    "rules",
}

TYPE_EXTRA_REQUIRED: dict[str, set[str]] = {
    "SESSION_START": {"config"},
    "SESSION_END": set(),
    "RULES_UPDATE": {"rules"},
    "LOGIN": {"customer", "device_id", "geo", "success"},
    "DEVICE_CHANGE": {"customer", "old_device_id", "new_device_id"},
    "SIM_SWAP": {"customer"},
    "PASSWORD_RESET": {"customer", "device_id", "method"},
    "BENEFICIARY_ADD": {"customer", "beneficiary"},
    "TRANSFER": {"customer", "account_id", "amount", "rail", "device_id", "geo", "counterparty"},
    "MFS_CASHOUT": {"customer", "account_id", "amount", "agent_id", "geo"},
    "CARD_TXN": {"customer", "account_id", "amount", "card_id", "merchant", "entry_mode"},
    "BILL_PAY": {"customer", "account_id", "amount", "biller_category"},
    "SALARY_CREDIT": {"customer", "account_id", "amount", "source"},
    "REMITTANCE_IN": {"customer", "account_id", "amount", "source_country"},
    "ANALYST_VERDICT": {"ref_seq", "verdict"},
}


def is_strict_int(val: Any) -> bool:
    return type(val) is int


def is_strict_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def parse_ts(val: Any) -> datetime | None:
    if type(val) is not str or not TS_RE.match(val):
        return None
    try:
        dt = datetime.fromisoformat(val)
        if dt.utcoffset() != timedelta(hours=6):
            return None
        return dt
    except ValueError:
        return None


def parse_date_str(val: Any) -> datetime | None:
    if type(val) is not str or not DATE_RE.match(val):
        return None
    try:
        return datetime.strptime(val, "%Y-%m-%d").replace(tzinfo=DHAKA_TZ)
    except ValueError:
        return None


def nfc_lower(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


class ValidationErrorCode(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status = status
        self.code = code


def reject_non_finite_json(_val: str) -> Any:
    raise ValidationErrorCode(400, "MALFORMED_JSON")


def validate_customer(cust: Any) -> None:
    if type(cust) is not dict:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for k in CUSTOMER_REQUIRED:
        if k not in cust or cust[k] is None:
            raise ValidationErrorCode(400, "MISSING_FIELD")
    if type(cust["id"]) is not str or not cust["id"]:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    if type(cust["segment"]) is not str or cust["segment"] not in ALLOWED_SEGMENTS:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    if type(cust["age_band"]) is not str or cust["age_band"] not in ALLOWED_AGE_BANDS:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for int_k in ("account_age_days", "last_active_days", "avg_monthly_out"):
        if not is_strict_int(cust[int_k]):
            raise ValidationErrorCode(400, "INVALID_FIELD")
    if cust["avg_monthly_out"] < 0 or cust["account_age_days"] < 0 or cust["last_active_days"] < 0:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    if type(cust["home_geo"]) is not str:
        raise ValidationErrorCode(400, "INVALID_FIELD")


def validate_counterparty(cp: Any) -> None:
    if type(cp) is not dict:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for k in COUNTERPARTY_REQUIRED:
        if k not in cp:
            raise ValidationErrorCode(400, "MISSING_FIELD")
        if k != "first_seen" and cp[k] is None:
            raise ValidationErrorCode(400, "MISSING_FIELD")
    for str_k in ("account_id", "bank", "name"):
        if type(cp[str_k]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")
    if cp["first_seen"] is not None and parse_date_str(cp["first_seen"]) is None:
        raise ValidationErrorCode(400, "INVALID_FIELD")


def validate_beneficiary(ben: Any) -> None:
    if type(ben) is not dict:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for k in BENEFICIARY_REQUIRED:
        if k not in ben or ben[k] is None:
            raise ValidationErrorCode(400, "MISSING_FIELD")
        if type(ben[k]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")


def validate_merchant(m: Any) -> None:
    if type(m) is not dict:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for k in MERCHANT_REQUIRED:
        if k not in m or m[k] is None:
            raise ValidationErrorCode(400, "MISSING_FIELD")
        if type(m[k]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")


def validate_ruleset_obj(rules_obj: Any) -> None:
    if type(rules_obj) is not dict:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for k in ("version", "default", "rules"):
        if k not in rules_obj or rules_obj[k] is None:
            raise ValidationErrorCode(400, "MISSING_FIELD")
    if type(rules_obj["version"]) is not str:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    dflt = rules_obj["default"]
    if type(dflt) is not dict:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for k in ("decision", "reason"):
        if k not in dflt or dflt[k] is None:
            raise ValidationErrorCode(400, "MISSING_FIELD")
    if dflt["decision"] not in ALLOWED_DECISIONS or dflt["reason"] not in ALLOWED_REASONS:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    if type(rules_obj["rules"]) is not list:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for r in rules_obj["rules"]:
        if type(r) is not dict:
            raise ValidationErrorCode(400, "INVALID_FIELD")
        for k in ("id", "priority", "enabled", "text"):
            if k not in r or r[k] is None:
                raise ValidationErrorCode(400, "MISSING_FIELD")
        if (
            type(r["id"]) is not str
            or not is_strict_int(r["priority"])
            or type(r["enabled"]) is not bool
            or type(r["text"]) is not str
        ):
            raise ValidationErrorCode(400, "INVALID_FIELD")


def validate_config(cfg: Any) -> None:
    if type(cfg) is not dict:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for k in CONFIG_REQUIRED:
        if k not in cfg or cfg[k] is None:
            raise ValidationErrorCode(400, "MISSING_FIELD")
    if parse_ts(cfg["night_start"]) is None or parse_ts(cfg["night_end"]) is None:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    if not is_strict_int(cfg["hold_capacity_per_hour"]) or cfg["hold_capacity_per_hour"] < 0:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    if not is_strict_int(cfg["gap_timeout_ms"]) or cfg["gap_timeout_ms"] < 0:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    if type(cfg["accounts"]) is not list:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    for acc in cfg["accounts"]:
        if type(acc) is not dict:
            raise ValidationErrorCode(400, "INVALID_FIELD")
        for k in ("account_id", "customer_id", "balance"):
            if k not in acc or acc[k] is None:
                raise ValidationErrorCode(400, "MISSING_FIELD")
        if (
            type(acc["account_id"]) is not str
            or type(acc["customer_id"]) is not str
            or not is_strict_int(acc["balance"])
        ):
            raise ValidationErrorCode(400, "INVALID_FIELD")
    validate_ruleset_obj(cfg["rules"])


def validate_event_schema(ev: Any) -> str:
    if type(ev) is not dict:
        raise ValidationErrorCode(400, "MALFORMED_JSON")

    for k in ENVELOPE_REQUIRED:
        if k not in ev or ev[k] is None:
            raise ValidationErrorCode(400, "MISSING_FIELD")

    if type(ev["session_id"]) is not str or not ev["session_id"]:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    if not is_strict_int(ev["seq"]) or ev["seq"] < 1:
        raise ValidationErrorCode(400, "INVALID_FIELD")
    if type(ev["type"]) is not str:
        raise ValidationErrorCode(400, "INVALID_FIELD")

    ev_type = ev["type"]
    if ev_type not in ALLOWED_TYPES:
        raise ValidationErrorCode(400, "UNKNOWN_TYPE")

    if parse_ts(ev["ts"]) is None or parse_ts(ev["received_at"]) is None:
        raise ValidationErrorCode(400, "INVALID_FIELD")

    extra_req = TYPE_EXTRA_REQUIRED[ev_type]
    for k in extra_req:
        if k not in ev or ev[k] is None:
            raise ValidationErrorCode(400, "MISSING_FIELD")

    if "customer" in extra_req:
        validate_customer(ev["customer"])

    if "account_id" in extra_req and type(ev["account_id"]) is not str:
        raise ValidationErrorCode(400, "INVALID_FIELD")

    if "amount" in extra_req and (not is_strict_int(ev["amount"]) or ev["amount"] <= 0):
        raise ValidationErrorCode(400, "INVALID_FIELD")

    if ev_type == "TRANSFER":
        if type(ev["rail"]) is not str or ev["rail"] not in ALLOWED_RAILS:
            raise ValidationErrorCode(400, "INVALID_FIELD")
        if type(ev["device_id"]) is not str or type(ev["geo"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")
        validate_counterparty(ev["counterparty"])
        if "memo" in ev and ev["memo"] is not None and type(ev["memo"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "MFS_CASHOUT":
        if type(ev["agent_id"]) is not str or type(ev["geo"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")
        if "memo" in ev and ev["memo"] is not None and type(ev["memo"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "CARD_TXN":
        if type(ev["card_id"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")
        validate_merchant(ev["merchant"])
        if type(ev["entry_mode"]) is not str or ev["entry_mode"] not in ALLOWED_ENTRY_MODES:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "BILL_PAY":
        if type(ev["biller_category"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "SALARY_CREDIT":
        if type(ev["source"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "REMITTANCE_IN":
        if type(ev["source_country"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "LOGIN":
        if type(ev["device_id"]) is not str or type(ev["geo"]) is not str or type(ev["success"]) is not bool:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "DEVICE_CHANGE":
        if type(ev["old_device_id"]) is not str or type(ev["new_device_id"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "PASSWORD_RESET":
        if type(ev["device_id"]) is not str or type(ev["method"]) is not str:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "BENEFICIARY_ADD":
        validate_beneficiary(ev["beneficiary"])

    elif ev_type == "ANALYST_VERDICT":
        if not is_strict_int(ev["ref_seq"]) or ev["ref_seq"] < 1:
            raise ValidationErrorCode(400, "INVALID_FIELD")
        if type(ev["verdict"]) is not str or ev["verdict"] not in ALLOWED_VERDICTS:
            raise ValidationErrorCode(400, "INVALID_FIELD")

    elif ev_type == "RULES_UPDATE":
        validate_ruleset_obj(ev["rules"])

    elif ev_type == "SESSION_START":
        validate_config(ev["config"])

    return ev_type


@dataclass
class AccountState:
    account_id: str
    customer_id: str
    available: int
    reserved: int = 0
    frozen: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class HoldRecord:
    ref_seq: int
    account_id: str
    amount: int
    is_internal: bool
    counterparty_account_id: str | None
    status: str = "OPEN"


@dataclass
class ProcessedRecord:
    seq: int
    event: dict[str, Any]
    ts_dt: datetime
    status: int
    body: dict[str, Any]
    decision: str
    is_transfer: bool = False
    payee_account_id: str | None = None


@dataclass
class SessionState:
    session_id: str
    gap_timeout_ms: int = 1500
    hold_capacity_per_hour: int = 0
    accounts: dict[str, AccountState] = field(default_factory=dict)
    ruleset: CompiledRuleset | None = None
    next_expected_seq: int = 1
    stale_seqs: set[int] = field(default_factory=set)
    processed: dict[int, ProcessedRecord] = field(default_factory=dict)
    holds: dict[int, HoldRecord] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    holds_used_by_hour: dict[str, int] = field(default_factory=dict)
    inflight_futures: dict[int, asyncio.Future[tuple[int, dict[str, Any]]]] = field(default_factory=dict)
    inflight_payloads: dict[int, dict[str, Any]] = field(default_factory=dict)
    dispatcher_cond: asyncio.Condition = field(default_factory=asyncio.Condition)


def resolve_fact_value(
    fact_name: str,
    ev: dict[str, Any] | None,
    facts_map: dict[str, Any],
) -> tuple[bool, Any]:
    if ev is not None and fact_name.startswith("event."):
        cur: Any = ev
        for part in fact_name[6:].split("."):
            if type(cur) is not dict or part not in cur:
                return False, None
            cur = cur[part]
        if cur is None:
            return False, None
        return True, cur

    if fact_name in facts_map and facts_map[fact_name] is not None:
        return True, facts_map[fact_name]
    return False, None


def eval_leaf(leaf: dict[str, Any], facts_map: dict[str, Any], ev: dict[str, Any] | None = None) -> bool:
    fact_name = leaf.get("fact")
    op = leaf.get("op")
    val = leaf.get("value")

    if type(fact_name) is not str:
        return False

    present, fval = resolve_fact_value(fact_name, ev, facts_map)

    if op == "is_missing":
        return not present

    if not present:
        return False

    if op == "eq":
        if type(fval) is bool or type(val) is bool:
            return type(fval) is bool and type(val) is bool and fval == val
        if type(fval) is not type(val):
            return False
        return fval == val

    if op == "neq":
        if type(fval) is bool or type(val) is bool:
            if type(fval) is not bool or type(val) is not bool:
                return False
            return fval != val
        if type(fval) is not type(val):
            return False
        return fval != val

    if op in ("gt", "gte", "lt", "lte"):
        if type(fval) is bool or not is_strict_number(fval):
            return False
        if type(val) is bool or not is_strict_number(val):
            return False
        if op == "gt":
            return fval > val
        if op == "gte":
            return fval >= val
        if op == "lt":
            return fval < val
        return fval <= val

    if op in ("in", "not_in"):
        if type(val) is not list:
            return False
        matched = False
        for item in val:
            if item is None:
                continue
            if type(fval) is bool or type(item) is bool:
                if type(fval) is bool and type(item) is bool and fval == item:
                    matched = True
                    break
            elif type(fval) is type(item) and fval == item:
                matched = True
                break
        return matched if op == "in" else not matched

    if op == "contains_any":
        if type(fval) is not str or type(val) is not list:
            return False
        hay = nfc_lower(fval)
        for item in val:
            if type(item) is not str:
                continue
            if nfc_lower(item) in hay:
                return True
        return False

    return False


def eval_condition(cond: dict[str, Any], facts_map: dict[str, Any], ev: dict[str, Any] | None = None) -> bool:
    if "all" in cond and type(cond["all"]) is list:
        return all(eval_condition(c, facts_map, ev) for c in cond["all"])
    if "any" in cond and type(cond["any"]) is list:
        return any(eval_condition(c, facts_map, ev) for c in cond["any"])
    if "not" in cond and type(cond["not"]) is dict:
        return not eval_condition(cond["not"], facts_map, ev)
    if "fact" in cond:
        return eval_leaf(cond, facts_map, ev)
    return False


def collect_fact_keys_from_cond(cond: dict[str, Any], out: list[str]) -> None:
    if "all" in cond and type(cond["all"]) is list:
        for c in cond["all"]:
            collect_fact_keys_from_cond(c, out)
    elif "any" in cond and type(cond["any"]) is list:
        for c in cond["any"]:
            collect_fact_keys_from_cond(c, out)
    elif "not" in cond and type(cond["not"]) is dict:
        collect_fact_keys_from_cond(cond["not"], out)
    elif "fact" in cond and type(cond["fact"]) is str:
        fk = cond["fact"]
        if not fk.startswith("event.") and fk not in out:
            out.append(fk)


def compute_feature_value(
    fname: str,
    ev: dict[str, Any],
    ts_dt: datetime,
    history: list[ProcessedRecord],
    session: SessionState,
) -> Any:
    ev_type = ev["type"]
    cust_id = ev.get("customer", {}).get("id") if type(ev.get("customer")) is dict else None
    acc_id = ev.get("account_id")
    card_id = ev.get("card_id")
    dev_id = ev.get("device_id")
    cp_acc_id = ev.get("counterparty", {}).get("account_id") if type(ev.get("counterparty")) is dict else None

    def in_window(rec_dt: datetime, minutes: int, include_current: bool) -> bool:
        delta_sec = (ts_dt - rec_dt).total_seconds()
        if delta_sec < 0:
            return False
        if not include_current and delta_sec == 0:
            return False
        return delta_sec <= minutes * 60

    def mins_since(rec_dt: datetime) -> int:
        return int((ts_dt - rec_dt).total_seconds() // 60)

    def distinct_count(vals: list[Any]) -> int:
        seen: list[tuple[type, Any]] = []
        for v in vals:
            if v is None:
                continue
            t = type(v)
            if (t, v) not in seen:
                seen.append((t, v))
        return len(seen)

    def qualifying_records(include_current: bool) -> list[tuple[dict[str, Any], datetime]]:
        items = [(r.event, r.ts_dt) for r in history]
        if include_current:
            items.append((ev, ts_dt))
        return items

    if fname == "f.agents_90m":
        if acc_id is None:
            return None
        agents = [
            e["agent_id"]
            for e, dt in qualifying_records(True)
            if e.get("type") == "MFS_CASHOUT"
            and e.get("account_id") == acc_id
            and in_window(dt, 90, True)
            and "agent_id" in e
            and e["agent_id"] is not None
        ]
        return distinct_count(agents)

    if fname == "f.bills_20m":
        if acc_id is None:
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") == "BILL_PAY" and e.get("account_id") == acc_id and in_window(dt, 20, False)
        )

    for prefix in (r"f\.card_(\d+)m", r"f\.card_cnt_(\d+)m", r"f\.card_count_(\d+)m", r"f\.card_txn_(\d+)m"):
        m = re.fullmatch(prefix, fname)
        if m:
            w = int(m.group(1))
            if card_id is None:
                return None
            return sum(
                1
                for e, dt in qualifying_records(False)
                if e.get("type") == "CARD_TXN" and e.get("card_id") == card_id and in_window(dt, w, False)
            )

    if fname == "f.card_max_120m":
        if card_id is None:
            return None
        vals = [
            e["amount"]
            for e, dt in qualifying_records(True)
            if e.get("type") == "CARD_TXN"
            and e.get("card_id") == card_id
            and in_window(dt, 120, True)
            and is_strict_number(e.get("amount"))
        ]
        return max(vals) if vals else None

    if fname == "f.card_max_30m":
        if card_id is None:
            return None
        vals = [
            e["amount"]
            for e, dt in qualifying_records(False)
            if e.get("type") == "CARD_TXN"
            and e.get("card_id") == card_id
            and in_window(dt, 30, False)
            and is_strict_number(e.get("amount"))
        ]
        return max(vals) if vals else None

    if fname == "f.cash_count_60m":
        if cust_id is None:
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") == "MFS_CASHOUT"
            and e.get("customer", {}).get("id") == cust_id
            and in_window(dt, 60, False)
        )

    if fname == "f.cash_max_45m":
        if acc_id is None:
            return None
        vals = [
            e["amount"]
            for e, dt in qualifying_records(False)
            if e.get("type") == "MFS_CASHOUT"
            and e.get("account_id") == acc_id
            and in_window(dt, 45, False)
            and is_strict_number(e.get("amount"))
        ]
        return max(vals) if vals else None

    if fname == "f.cashouts_10m":
        if acc_id is None:
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") == "MFS_CASHOUT" and e.get("account_id") == acc_id and in_window(dt, 10, False)
        )

    if fname == "f.cp_senders_30m":
        if cp_acc_id is None:
            return None
        senders = [
            e["account_id"]
            for e, dt in qualifying_records(True)
            if e.get("type") == "TRANSFER"
            and e.get("counterparty", {}).get("account_id") == cp_acc_id
            and in_window(dt, 30, True)
            and "account_id" in e
        ]
        return distinct_count(senders)

    if fname == "f.cust_amt_60m":
        if cust_id is None:
            return None
        return sum(
            e["amount"]
            for e, dt in qualifying_records(False)
            if e.get("type") in ("TRANSFER", "LOGIN")
            and e.get("customer", {}).get("id") == cust_id
            and in_window(dt, 60, False)
            and is_strict_number(e.get("amount"))
        )

    if fname == "f.dev_big_60m":
        if dev_id is None or ev_type in ("MFS_CASHOUT", "CARD_TXN", "BILL_PAY"):
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") in ("TRANSFER", "MFS_CASHOUT")
            and e.get("device_id") == dev_id
            and in_window(dt, 60, False)
            and is_strict_number(e.get("amount"))
            and e["amount"] >= 10000
        )

    if fname == "f.dev_fail_30m":
        if dev_id is None or ev_type in ("MFS_CASHOUT", "CARD_TXN", "BILL_PAY"):
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") == "LOGIN"
            and e.get("device_id") == dev_id
            and in_window(dt, 30, False)
            and e.get("success") is False
        )

    if fname == "f.dev_people_60m":
        if dev_id is None or ev_type in ("MFS_CASHOUT", "CARD_TXN", "BILL_PAY"):
            return None
        people = [
            e.get("customer", {}).get("id")
            for e, dt in qualifying_records(False)
            if e.get("type") in ("LOGIN", "TRANSFER")
            and e.get("device_id") == dev_id
            and in_window(dt, 60, False)
        ]
        return distinct_count(people)

    if fname == "f.devices_60m":
        if cust_id is None:
            return None
        devs = [
            e.get("device_id")
            for e, dt in qualifying_records(False)
            if e.get("type") == "LOGIN"
            and e.get("customer", {}).get("id") == cust_id
            and in_window(dt, 60, False)
            and e.get("device_id") is not None
        ]
        return distinct_count(devs)

    if fname == "f.failed_25m":
        if cust_id is None:
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") == "LOGIN"
            and e.get("customer", {}).get("id") == cust_id
            and in_window(dt, 25, False)
            and e.get("success") is False
        )

    m = re.fullmatch(r"f\.failed_logins_(\d+)m", fname)
    if m:
        w = int(m.group(1))
        if w not in (20, 30, 45, 60) or cust_id is None:
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") == "LOGIN"
            and e.get("customer", {}).get("id") == cust_id
            and in_window(dt, w, False)
            and e.get("success") is False
        )

    if fname == "f.last_memo":
        if acc_id is None:
            return None
        for r in reversed(history):
            if r.event.get("type") == "TRANSFER" and r.event.get("account_id") == acc_id:
                memo = r.event.get("memo")
                return memo if type(memo) is str else None
        return None

    if fname == "f.last_out_memo":
        if acc_id is None:
            return None
        for r in reversed(history):
            if r.event.get("type") in ("TRANSFER", "MFS_CASHOUT") and r.event.get("account_id") == acc_id:
                memo = r.event.get("memo")
                return memo if type(memo) is str else None
        return None

    if fname == "f.last_reset_method":
        if cust_id is None:
            return None
        for r in reversed(history):
            if r.event.get("type") == "PASSWORD_RESET" and r.event.get("customer", {}).get("id") == cust_id:
                method = r.event.get("method")
                return method if type(method) is str else None
        return None

    if fname == "f.mins_since_device_change":
        if cust_id is None:
            return None
        for r in reversed(history):
            if r.event.get("type") == "DEVICE_CHANGE" and r.event.get("customer", {}).get("id") == cust_id:
                return mins_since(r.ts_dt)
        return None

    if fname == "f.mins_since_fail":
        if cust_id is None:
            return None
        for r in reversed(history):
            if (
                r.event.get("type") == "LOGIN"
                and r.event.get("customer", {}).get("id") == cust_id
                and r.event.get("success") is False
            ):
                return mins_since(r.ts_dt)
        return None

    if fname == "f.mins_since_login":
        if cust_id is None:
            return None
        for r in reversed(history):
            if (
                r.event.get("type") == "LOGIN"
                and r.event.get("customer", {}).get("id") == cust_id
                and r.event.get("success") is True
            ):
                return mins_since(r.ts_dt)
        return None

    if fname == "f.mins_since_out":
        if acc_id is None:
            return None
        for r in reversed(history):
            if r.event.get("type") in OUTGOING_PAYMENT_TYPES and r.event.get("account_id") == acc_id:
                return mins_since(r.ts_dt)
        return None

    if fname == "f.mins_since_reset":
        if cust_id is None:
            return None
        for r in reversed(history):
            if r.event.get("type") == "PASSWORD_RESET" and r.event.get("customer", {}).get("id") == cust_id:
                return mins_since(r.ts_dt)
        return None

    if fname == "f.mins_since_sim_swap":
        if cust_id is None:
            return None
        for r in reversed(history):
            if r.event.get("type") == "SIM_SWAP" and r.event.get("customer", {}).get("id") == cust_id:
                return mins_since(r.ts_dt)
        return None

    if fname == "f.new_device":
        if cust_id is None:
            return None
        for r in reversed(history):
            if r.event.get("type") == "DEVICE_CHANGE" and r.event.get("customer", {}).get("id") == cust_id:
                nd = r.event.get("new_device_id")
                return nd if type(nd) is str else None
        return None

    if fname == "f.out_cnt_60m":
        if acc_id is None:
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") in OUTGOING_PAYMENT_TYPES and e.get("account_id") == acc_id and in_window(dt, 60, False)
        )

    m = re.fullmatch(r"f\.out_count_(\d+)m", fname)
    if m:
        w = int(m.group(1))
        if w not in (10, 15, 20, 25, 30) or acc_id is None:
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") in OUTGOING_PAYMENT_TYPES and e.get("account_id") == acc_id and in_window(dt, w, False)
        )

    if fname == "f.out_new_sum_90m":
        if acc_id is None:
            return None
        return sum(
            e["amount"]
            for e, dt in qualifying_records(False)
            if e.get("type") == "TRANSFER"
            and e.get("account_id") == acc_id
            and in_window(dt, 90, False)
            and e.get("counterparty", {}).get("first_seen") is None
            and is_strict_number(e.get("amount"))
        )

    if fname == "f.out_sum_30m_inc":
        if acc_id is None:
            return None
        return sum(
            e["amount"]
            for e, dt in qualifying_records(True)
            if e.get("type") in OUTGOING_PAYMENT_TYPES
            and e.get("account_id") == acc_id
            and in_window(dt, 30, True)
            and is_strict_number(e.get("amount"))
        )

    m = re.fullmatch(r"f\.out_sum_(\d+)m", fname)
    if m:
        w = int(m.group(1))
        if w not in (15, 30, 60, 90) or acc_id is None:
            return None
        return sum(
            e["amount"]
            for e, dt in qualifying_records(False)
            if e.get("type") in OUTGOING_PAYMENT_TYPES
            and e.get("account_id") == acc_id
            and in_window(dt, w, False)
            and is_strict_number(e.get("amount"))
        )

    if fname == "f.payers_60m":
        if cp_acc_id is None:
            return None
        payers = [
            e.get("account_id")
            for e, dt in qualifying_records(False)
            if e.get("type") == "TRANSFER"
            and e.get("counterparty", {}).get("account_id") == cp_acc_id
            and in_window(dt, 60, False)
        ]
        return distinct_count(payers)

    if fname == "f.senders_15m":
        if cp_acc_id is None:
            return None
        senders = [
            e.get("account_id")
            for e, dt in qualifying_records(True)
            if e.get("type") == "TRANSFER"
            and e.get("counterparty", {}).get("account_id") == cp_acc_id
            and in_window(dt, 15, True)
        ]
        return distinct_count(senders)

    if fname == "f.senders_to_cp_60m":
        if cp_acc_id is None:
            return None
        senders = [
            e.get("account_id")
            for e, dt in qualifying_records(True)
            if e.get("type") == "TRANSFER"
            and e.get("counterparty", {}).get("account_id") == cp_acc_id
            and in_window(dt, 60, True)
        ]
        return distinct_count(senders)

    if fname == "f.small_card_10m":
        if card_id is None:
            return None
        return sum(
            1
            for e, dt in qualifying_records(False)
            if e.get("type") == "CARD_TXN"
            and e.get("card_id") == card_id
            and in_window(dt, 10, False)
            and is_strict_number(e.get("amount"))
            and e["amount"] <= 100
        )

    if fname == "f.tr_max_60m":
        if acc_id is None:
            return None
        vals = [
            e["amount"]
            for e, dt in qualifying_records(False)
            if e.get("type") == "TRANSFER"
            and e.get("account_id") == acc_id
            and in_window(dt, 60, False)
            and is_strict_number(e.get("amount"))
        ]
        return max(vals) if vals else None

    return None


def compute_fact_value(
    key: str,
    ev: dict[str, Any],
    ts_dt: datetime,
    acc_available_before: int,
    history: list[ProcessedRecord],
    session: SessionState,
) -> Any:
    ev_type = ev["type"]

    if key == "account.balance":
        return acc_available_before if ev_type in MONEY_OUT_TYPES else None

    if key == "txn.hour":
        return ts_dt.astimezone(DHAKA_TZ).hour if ev_type in MONEY_OUT_TYPES else None

    if key == "txn.geo_is_home":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        geo = ev.get("geo")
        home_geo = ev.get("customer", {}).get("home_geo")
        if type(geo) is not str or type(home_geo) is not str:
            return None
        return geo == home_geo

    if key == "txn.amount_pct_of_monthly_avg":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        amt = ev.get("amount")
        avg_out = ev.get("customer", {}).get("avg_monthly_out", 0)
        if not is_strict_number(amt) or not is_strict_number(avg_out):
            return None
        return (int(amt) * 100) // max(1, int(avg_out))

    if key == "counterparty.is_new":
        if ev_type != "TRANSFER":
            return None
        return ev.get("counterparty", {}).get("first_seen") is None

    if key == "counterparty.first_seen_days":
        if ev_type != "TRANSFER":
            return None
        fs = ev.get("counterparty", {}).get("first_seen")
        if fs is None:
            return None
        fs_dt = parse_date_str(fs)
        if fs_dt is None:
            return None
        ev_date = ts_dt.astimezone(DHAKA_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
        return (ev_date - fs_dt).days

    if key == "counterparty.confirmed_fraud":
        if ev_type != "TRANSFER":
            return None
        cp_id = ev.get("counterparty", {}).get("account_id")
        return cp_id in session.confirmed_fraud_payees if type(cp_id) is str else False

    if key == "counterparty.mins_since_beneficiary_add":
        if ev_type != "TRANSFER":
            return None
        cust_id = ev.get("customer", {}).get("id")
        cp_id = ev.get("counterparty", {}).get("account_id")
        if cust_id is None or cp_id is None:
            return None
        for r in reversed(history):
            if (
                r.event.get("type") == "BENEFICIARY_ADD"
                and r.event.get("customer", {}).get("id") == cust_id
                and r.event.get("beneficiary", {}).get("account_id") == cp_id
            ):
                return int((ts_dt - r.ts_dt).total_seconds() // 60)
        return None

    if key.startswith("f."):
        return compute_feature_value(key, ev, ts_dt, history, session)

    return None


def combine_matched_rules(
    matched: list[CompiledRule],
    default_decision: str,
    default_reason: str,
) -> tuple[str, list[str], list[str]]:
    if not matched:
        return default_decision, ([default_reason] if default_reason != "NONE" else ["NONE"]), []

    final_dec = max(matched, key=lambda r: DECISION_SEVERITY.get(r.decision, 0)).decision
    reasons: list[str] = []
    for r in matched:
        if r.reason != "NONE" and r.reason not in reasons:
            reasons.append(r.reason)
    if not reasons:
        reasons = ["NONE"]
    matched_ids = [r.id for r in matched]
    return final_dec, reasons, matched_ids


class NightWatchEngine:
    def __init__(self, compiler: RuleCompiler | None = None):
        self.sessions: dict[str, SessionState] = {}
        self.global_lock = asyncio.Lock()
        self.compiler = compiler or RuleCompiler()

    async def get_or_create_session(self, session_id: str) -> SessionState:
        async with self.global_lock:
            if session_id not in self.sessions:
                self.sessions[session_id] = SessionState(session_id=session_id)
            return self.sessions[session_id]

    async def precheck_and_register(
        self, raw_bytes: bytes
    ) -> tuple[SessionState | None, int, dict[str, Any], bool, dict[str, Any] | None]:
        try:
            text = raw_bytes.decode("utf-8")
            parsed = json.loads(text, parse_constant=reject_non_finite_json)
        except ValidationErrorCode:
            raise
        except Exception:
            raise ValidationErrorCode(400, "MALFORMED_JSON")

        validate_event_schema(parsed)
        ev_type = parsed["type"]
        session_id = parsed["session_id"]
        seq = parsed["seq"]

        if ev_type == "SESSION_START":
            session = await self.get_or_create_session(session_id)
        else:
            async with self.global_lock:
                session = self.sessions.get(session_id)
            if session is None:
                raise ValidationErrorCode(400, "UNKNOWN_SESSION")

        if ev_type in MONEY_TYPES:
            acc_id = parsed["account_id"]
            if acc_id not in session.accounts:
                raise ValidationErrorCode(400, "UNKNOWN_ACCOUNT")
            if ev_type == "TRANSFER" and parsed["rail"] == "INTERNAL":
                cp_acc = parsed["counterparty"]["account_id"]
                if cp_acc not in session.accounts:
                    raise ValidationErrorCode(400, "UNKNOWN_ACCOUNT")

        async with session.dispatcher_cond:
            if seq in session.stale_seqs:
                raise ValidationErrorCode(409, "STALE_SEQ")

            if seq in session.processed:
                rec = session.processed[seq]
                if rec.event == parsed:
                    return session, rec.status, copy.deepcopy(rec.body), True, parsed
                raise ValidationErrorCode(409, "PAYLOAD_MISMATCH")

            if seq in session.inflight_futures:
                if session.inflight_payloads.get(seq) == parsed:
                    fut = session.inflight_futures[seq]
                else:
                    raise ValidationErrorCode(409, "PAYLOAD_MISMATCH")
                status, body = await asyncio.shield(fut)
                return session, status, copy.deepcopy(body), True, parsed

            loop = asyncio.get_running_loop()
            fut = loop.create_future()
            session.inflight_futures[seq] = fut
            session.inflight_payloads[seq] = parsed
            session.dispatcher_cond.notify_all()
            return session, 0, {}, False, parsed

    async def handle_request(self, raw_bytes: bytes) -> tuple[int, dict[str, Any]]:
        try:
            session, status, body, already_done, parsed = await self.precheck_and_register(raw_bytes)
        except ValidationErrorCode as exc:
            return exc.status, {"error": exc.code}

        assert session is not None and parsed is not None
        if already_done:
            return status, body

        seq = parsed["seq"]

        compile_task: asyncio.Task[CompiledRuleset] | None = None
        if parsed["type"] == "SESSION_START":
            compile_task = asyncio.create_task(self.compiler.compile_ruleset(parsed["config"]["rules"]))
        elif parsed["type"] == "RULES_UPDATE":
            compile_task = asyncio.create_task(self.compiler.compile_ruleset(parsed["rules"]))

        try:
            await self._wait_for_turn(session, seq)
            res_status, res_body = await self._execute_in_order(session, parsed, compile_task)
        except Exception:
            res_status, res_body = 422, {"error": "COMPILATION_FAILED"}
            ts_dt = parse_ts(parsed.get("ts")) or datetime.now(DHAKA_TZ)
            async with session.dispatcher_cond:
                if seq not in session.processed:
                    session.processed[seq] = ProcessedRecord(
                        seq=seq,
                        event=parsed,
                        ts_dt=ts_dt,
                        status=res_status,
                        body=copy.deepcopy(res_body),
                        decision="ACK",
                    )
                session.next_expected_seq = max(session.next_expected_seq, seq + 1)
                session.dispatcher_cond.notify_all()

        async with session.dispatcher_cond:
            fut = session.inflight_futures.pop(seq, None)
            session.inflight_payloads.pop(seq, None)
            if fut is not None and not fut.done():
                fut.set_result((res_status, copy.deepcopy(res_body)))
            session.dispatcher_cond.notify_all()

        return res_status, res_body

    async def _wait_for_turn(self, session: SessionState, my_seq: int) -> None:
        while True:
            async with session.dispatcher_cond:
                if my_seq in session.stale_seqs or my_seq <= session.next_expected_seq:
                    return
                gap_timeout = session.gap_timeout_ms / 1000.0
                try:
                    await asyncio.wait_for(
                        session.dispatcher_cond.wait_for(
                            lambda: my_seq <= session.next_expected_seq or my_seq in session.stale_seqs
                        ),
                        timeout=gap_timeout,
                    )
                except asyncio.TimeoutError:
                    if my_seq <= session.next_expected_seq or my_seq in session.stale_seqs:
                        return
                    for missing_s in range(session.next_expected_seq, my_seq):
                        session.stale_seqs.add(missing_s)
                    session.next_expected_seq = my_seq
                    session.dispatcher_cond.notify_all()
                    return

    async def _execute_in_order(
        self,
        session: SessionState,
        ev: dict[str, Any],
        compile_task: asyncio.Task[CompiledRuleset] | None,
    ) -> tuple[int, dict[str, Any]]:
        seq = ev["seq"]
        ev_type = ev["type"]
        ts_dt = parse_ts(ev["ts"])
        assert ts_dt is not None

        status = 200
        body: dict[str, Any] = {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        }

        if ev_type == "SESSION_START":
            cfg = ev["config"]
            session.gap_timeout_ms = cfg["gap_timeout_ms"]
            session.hold_capacity_per_hour = cfg["hold_capacity_per_hour"]
            session.accounts = {
                a["account_id"]: AccountState(
                    account_id=a["account_id"],
                    customer_id=a["customer_id"],
                    available=a["balance"],
                )
                for a in cfg["accounts"]
            }
            assert compile_task is not None
            try:
                session.ruleset = await compile_task
                status = 200
                body = {
                    "decision": "ACK",
                    "reason_codes": ["NONE"],
                    "matched_rules": [],
                    "actions": [],
                }
            except RuleCompilationError:
                session.ruleset = CompiledRuleset(
                    version=cfg["rules"]["version"],
                    default_decision=cfg["rules"]["default"]["decision"],
                    default_reason=cfg["rules"]["default"]["reason"],
                    rules=[],
                )
                status = 422
                body = {"error": "COMPILATION_FAILED"}

        elif ev_type == "RULES_UPDATE":
            assert compile_task is not None
            try:
                new_rs = await compile_task
                session.ruleset = new_rs
                status = 200
                body = {
                    "decision": "ACK",
                    "reason_codes": ["NONE"],
                    "matched_rules": [],
                    "actions": [],
                }
            except RuleCompilationError:
                status = 422
                body = {"error": "COMPILATION_FAILED"}

        elif ev_type == "ANALYST_VERDICT":
            ref_seq = ev["ref_seq"]
            verdict = ev["verdict"]
            ref_rec = session.processed.get(ref_seq)
            if ref_rec is not None and ref_rec.is_transfer and verdict == "FRAUD":
                if ref_rec.payee_account_id:
                    session.confirmed_fraud_payees.add(ref_rec.payee_account_id)

            hold = session.holds.get(ref_seq)
            if hold is not None and hold.status == "OPEN":
                acc = session.accounts[hold.account_id]
                async with acc.lock:
                    if hold.status == "OPEN":
                        if verdict == "FRAUD":
                            hold.status = "FRAUD"
                            acc.reserved -= hold.amount
                            acc.available += hold.amount
                        elif verdict == "LEGIT":
                            hold.status = "LEGIT"
                            acc.reserved -= hold.amount
                            if hold.is_internal and hold.counterparty_account_id:
                                recv_acc = session.accounts.get(hold.counterparty_account_id)
                                if recv_acc is not None:
                                    async with recv_acc.lock:
                                        recv_acc.available += hold.amount

            status = 200
            body = {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        elif ev_type in MONEY_TYPES:
            status, body = await self._process_money_event(session, ev, ts_dt)

        else:
            status = 200
            body = {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        is_tr = ev_type == "TRANSFER"
        payee_id = ev["counterparty"]["account_id"] if is_tr else None

        async with session.dispatcher_cond:
            session.processed[seq] = ProcessedRecord(
                seq=seq,
                event=ev,
                ts_dt=ts_dt,
                status=status,
                body=copy.deepcopy(body),
                decision=body.get("decision", "ACK"),
                is_transfer=is_tr,
                payee_account_id=payee_id,
            )
            session.next_expected_seq = max(session.next_expected_seq, seq + 1)
            session.dispatcher_cond.notify_all()

        return status, body

    async def _process_money_event(
        self, session: SessionState, ev: dict[str, Any], ts_dt: datetime
    ) -> tuple[int, dict[str, Any]]:
        ev_type = ev["type"]
        acc_id = ev["account_id"]
        amount = ev["amount"]
        acc = session.accounts[acc_id]
        history = [session.processed[k] for k in sorted(session.processed.keys())]

        async with acc.lock:
            avail_before = acc.available

            if ev_type in MONEY_IN_TYPES:
                acc.available += amount
                return 200, {
                    "decision": "APPROVE",
                    "reason_codes": ["NONE"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": acc.available,
                    "explanation": f"{ev_type} of {amount} credited to {acc_id}.",
                }

            if acc.frozen:
                return 200, {
                    "decision": "DECLINE",
                    "reason_codes": ["ACCOUNT_FROZEN"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": acc.available,
                    "explanation": f"Account {acc_id} is frozen.",
                }

            if acc.available < amount:
                return 200, {
                    "decision": "DECLINE",
                    "reason_codes": ["INSUFFICIENT_FUNDS"],
                    "matched_rules": [],
                    "actions": [],
                    "balance_after": acc.available,
                    "explanation": f"Insufficient funds on {acc_id}: available {acc.available} < {amount}.",
                }

            rs = session.ruleset
            enabled_rules = [r for r in (rs.rules if rs else []) if r.enabled]
            enabled_rules.sort(key=lambda r: (r.priority, r.id))

            requested_fact_keys: list[str] = []
            for r in enabled_rules:
                collect_fact_keys_from_cond(r.when, requested_fact_keys)

            facts_dict: dict[str, Any] = {}
            for fk in requested_fact_keys:
                facts_dict[fk] = compute_fact_value(fk, ev, ts_dt, avail_before, history, session)

            matched_rules: list[CompiledRule] = []
            for r in enabled_rules:
                if eval_condition(r.when, facts_dict, ev):
                    matched_rules.append(r)
                    if r.stop:
                        break

            default_dec = rs.default_decision if rs else "APPROVE"
            default_reason = rs.default_reason if rs else "NONE"
            decision, reason_codes, matched_ids = combine_matched_rules(
                matched_rules, default_dec, default_reason
            )

            hour_key = ts_dt.astimezone(DHAKA_TZ).strftime("%Y-%m-%dT%H")
            if decision == "HOLD":
                used = session.holds_used_by_hour.get(hour_key, 0)
                if used >= session.hold_capacity_per_hour:
                    decision = "APPROVE"
                    reason_codes = ["HOLD_CAPACITY_EXCEEDED"]

            actions: list[dict[str, Any]] = []
            if decision == "DECLINE" and any(r.decision == "DECLINE" and r.freeze for r in matched_rules):
                acc.frozen = True
                actions.append({"type": "FREEZE", "account_id": acc_id})

            is_internal = ev_type == "TRANSFER" and ev.get("rail") == "INTERNAL"
            cp_acc_id = ev.get("counterparty", {}).get("account_id") if ev_type == "TRANSFER" else None

            if decision == "APPROVE":
                acc.available -= amount
                if is_internal and cp_acc_id:
                    recv_acc = session.accounts.get(cp_acc_id)
                    if recv_acc is not None:
                        async with recv_acc.lock:
                            recv_acc.available += amount
            elif decision == "HOLD":
                acc.available -= amount
                acc.reserved += amount
                session.holds_used_by_hour[hour_key] = session.holds_used_by_hour.get(hour_key, 0) + 1
                session.holds[ev["seq"]] = HoldRecord(
                    ref_seq=ev["seq"],
                    account_id=acc_id,
                    amount=amount,
                    is_internal=is_internal,
                    counterparty_account_id=cp_acc_id,
                    status="OPEN",
                )

            fact_summary = ", ".join(
                f"{k}={json.dumps(facts_dict[k], ensure_ascii=False)}"
                for k in requested_fact_keys
            )
            rule_part = f" by {', '.join(matched_ids)}" if matched_ids else ""
            reasons_part = f" ({', '.join(reason_codes)})"
            explanation = (
                f"{decision}{rule_part}{reasons_part}"
                + (f"; facts: {fact_summary}." if fact_summary else ".")
            )

            return 200, {
                "decision": decision,
                "reason_codes": reason_codes,
                "matched_rules": matched_ids,
                "actions": actions,
                "balance_after": acc.available,
                "facts": facts_dict,
                "explanation": explanation,
            }


engine = NightWatchEngine()
app = FastAPI(title="Night Watch Rule Engine")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request) -> Response:
    raw = await request.body()
    status, body = await engine.handle_request(raw)
    return JSONResponse(status_code=status, content=body)
