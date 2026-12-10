from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field


class RuleCompilationError(Exception):
    pass


@dataclass
class CompiledRule:
    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool


@dataclass
class CompiledRuleset:
    version: str
    default_decision: str
    default_reason: str
    rules: list[CompiledRule]


class CompiledRuleSchema(BaseModel):
    id: str
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool = False
    stop: bool


ALLOWED_OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
ALLOWED_DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
ALLOWED_REASONS = {
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
}

KEYWORD_TABLE_TEXT = """
Event types: LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY, SALARY_CREDIT, REMITTANCE_IN, ANALYST_VERDICT.
Event fields: event.type, event.amount, event.account_id, event.customer.id, event.customer.segment, event.customer.age_band, event.customer.account_age_days, event.customer.last_active_days, event.customer.avg_monthly_out, event.customer.home_geo, event.geo, event.device_id, event.rail, event.memo, event.counterparty.account_id, event.counterparty.bank, event.counterparty.name, event.counterparty.first_seen, event.agent_id, event.card_id, event.merchant.id, event.merchant.category, event.merchant.country, event.entry_mode, event.biller_category, event.source, event.source_country, event.success, event.old_device_id, event.new_device_id, event.method, event.beneficiary.account_id, event.beneficiary.bank, event.beneficiary.name, event.ref_seq, event.verdict.
Built-ins: account.balance, txn.hour, txn.geo_is_home, txn.amount_pct_of_monthly_avg, counterparty.is_new, counterparty.first_seen_days, counterparty.confirmed_fraud, counterparty.mins_since_beneficiary_add.
Features: f.agents_90m, f.bills_20m, f.card_30m, f.card_cnt_5m, f.card_count_10m, f.card_max_120m, f.card_max_30m, f.card_txn_15m, f.cash_count_60m, f.cash_max_45m, f.cashouts_10m, f.cp_senders_30m, f.cust_amt_60m, f.dev_big_60m, f.dev_fail_30m, f.dev_people_60m, f.devices_60m, f.failed_25m, f.failed_logins_{20,30,45,60}m, f.last_memo, f.last_out_memo, f.last_reset_method, f.mins_since_device_change, f.mins_since_fail, f.mins_since_login, f.mins_since_out, f.mins_since_reset, f.mins_since_sim_swap, f.new_device, f.out_cnt_60m, f.out_count_{10,15,20,25,30}m, f.out_new_sum_90m, f.out_sum_30m_inc, f.out_sum_{15,30,60,90}m, f.payers_60m, f.senders_15m, f.senders_to_cp_60m, f.small_card_10m, f.tr_max_60m.
How the desk speaks:
- Decision: "approve it", "hold it (for the analysts)", "decline it".
- Reason: "as an account takeover" (ACCOUNT_TAKEOVER), "as mule activity" (MULE_ACTIVITY), "as a social engineering scam" (SOCIAL_ENGINEERING_SCAM), "as card testing" (CARD_TESTING), "as a dormant reactivation" (DORMANT_REACTIVATION), "with no fraud reason" (NONE).
- Freeze: "and freeze the account" -> true (only on DECLINE), else false.
- Stop: "and don't check any further rules" -> true; "and keep checking the rest" -> false.
- Unknown facts/features/windows -> must compile to an unknown fact keyword (e.g. "unknown.<name>") that evaluates to missing/false; never swap in a similar feature.
"""


def validate_condition_tree(cond: Any, depth: int = 0) -> bool:
    if depth > 6 or type(cond) is not dict:
        return False
    if "all" in cond:
        return type(cond["all"]) is list and all(validate_condition_tree(c, depth + 1) for c in cond["all"])
    if "any" in cond:
        return type(cond["any"]) is list and all(validate_condition_tree(c, depth + 1) for c in cond["any"])
    if "not" in cond:
        return type(cond["not"]) is dict and validate_condition_tree(cond["not"], depth + 1)
    if "fact" in cond and "op" in cond:
        if type(cond["fact"]) is not str or cond["op"] not in ALLOWED_OPS:
            return False
        if cond["op"] != "is_missing" and "value" not in cond:
            return False
        return True
    return False


def cross_check_text_and_compiled(text: str, compiled: CompiledRuleSchema) -> bool:
    t_low = text.lower()

    if compiled.decision == "DECLINE" and "decline" not in t_low:
        return False
    if compiled.decision == "HOLD" and "hold" not in t_low:
        return False
    if compiled.decision == "APPROVE" and "approve" not in t_low:
        return False

    has_freeze_phrase = "freeze the account" in t_low
    if compiled.freeze and (compiled.decision != "DECLINE" or not has_freeze_phrase):
        return False

    if "don't check any further rules" in t_low and not compiled.stop:
        return False
    if "keep checking the rest" in t_low and compiled.stop:
        return False

    quoted = re.findall(r'"([^"]*)"', text)
    serialized_when = json.dumps(compiled.when, ensure_ascii=False)
    for q in quoted:
        if q not in serialized_when:
            return False

    nums = re.findall(r"(?<![A-Za-z0-9_\"])-?\d+(?![A-Za-z0-9_\"])", text)
    for n in nums:
        n_int = int(n)
        if str(n_int) not in serialized_when:
            return False

    return validate_condition_tree(compiled.when)


class RuleCompiler:
    def __init__(self) -> None:
        self._cache: dict[str, CompiledRule] = {}
        self._primary_model = os.getenv("NIGHT_WATCH_LLM_MODEL", "gemini-2.5-flash")
        self._fallback_model = os.getenv("NIGHT_WATCH_FALLBACK_MODEL", "gemini-2.5-flash-lite")

    async def compile_ruleset(self, ruleset_obj: dict[str, Any]) -> CompiledRuleset:
        raw_rules = ruleset_obj["rules"]
        if not raw_rules:
            return CompiledRuleset(
                version=ruleset_obj["version"],
                default_decision=ruleset_obj["default"]["decision"],
                default_reason=ruleset_obj["default"]["reason"],
                rules=[],
            )

        compiled_results = await asyncio.gather(
            *(self._compile_single_rule(r) for r in raw_rules),
            return_exceptions=False,
        )

        valid_rules: list[CompiledRule] = [item for item in compiled_results if item is not None]
        if not valid_rules:
            raise RuleCompilationError("No rules in ruleset could be compiled.")

        return CompiledRuleset(
            version=ruleset_obj["version"],
            default_decision=ruleset_obj["default"]["decision"],
            default_reason=ruleset_obj["default"]["reason"],
            rules=valid_rules,
        )

    async def _compile_single_rule(self, rule_obj: dict[str, Any]) -> CompiledRule | None:
        rid = rule_obj["id"]
        prio = rule_obj["priority"]
        enabled = rule_obj["enabled"]
        text = rule_obj["text"]

        cache_key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return CompiledRule(
                id=rid,
                priority=prio,
                enabled=enabled,
                when=copy.deepcopy(cached.when),
                decision=cached.decision,
                reason=cached.reason,
                freeze=cached.freeze,
                stop=cached.stop,
            )

        schema = self._try_deterministic_compile(rid, text)
        if schema is None:
            for model_name in (self._primary_model, self._fallback_model):
                for _attempt in range(2):
                    candidate = await self._call_llm_compiler(rid, text, model_name)
                    if candidate is not None and cross_check_text_and_compiled(text, candidate):
                        schema = candidate
                        break
                if schema is not None:
                    break

        if schema is None:
            return None

        compiled = CompiledRule(
            id=rid,
            priority=prio,
            enabled=enabled,
            when=schema.when,
            decision=schema.decision,
            reason=schema.reason,
            freeze=schema.freeze,
            stop=schema.stop,
        )
        self._cache[cache_key] = compiled
        return compiled

    async def _call_llm_compiler(
        self, rule_id: str, text: str, model_name: str
    ) -> CompiledRuleSchema | None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return None
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            prompt = (
                f"{KEYWORD_TABLE_TEXT}\n"
                f"Compile rule_id={rule_id!r} from English text into JSON matching the schema.\n"
                f"Text: {text}"
            )
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0,
                        response_mime_type="application/json",
                        response_schema=CompiledRuleSchema,
                    ),
                ),
                timeout=3.0,
            )
            if not resp.text:
                return None
            data = json.loads(resp.text)
            parsed = CompiledRuleSchema.model_validate(data)
            if parsed.decision not in ALLOWED_DECISIONS or parsed.reason not in ALLOWED_REASONS:
                return None
            return parsed
        except Exception:
            return None

    def _try_deterministic_compile(self, rule_id: str, text: str) -> CompiledRuleSchema | None:
        low = text.lower()
        stop = "don't check any further rules" in low
        freeze = "freeze the account" in low

        decision: str | None = None
        if "decline it" in low:
            decision = "DECLINE"
        elif "hold it" in low:
            decision = "HOLD"
        elif "approve it" in low:
            decision = "APPROVE"

        reason: str | None = None
        if "as an account takeover" in low:
            reason = "ACCOUNT_TAKEOVER"
        elif "as mule activity" in low:
            reason = "MULE_ACTIVITY"
        elif "as a social engineering scam" in low:
            reason = "SOCIAL_ENGINEERING_SCAM"
        elif "as card testing" in low:
            reason = "CARD_TESTING"
        elif "as a dormant reactivation" in low:
            reason = "DORMANT_REACTIVATION"
        elif "with no fraud reason" in low:
            reason = "NONE"

        if decision is None or reason is None:
            return None

        sim_m = re.search(
            r"sim (?:was swapped|card was replaced|latest sim swap was).*?(\d+) minutes? ago or less",
            low,
        )
        out_cnt_m = re.search(
            r"(?:already sent|already made)\s+(\d+)\s+or more outgoing payments.*?in the\s+(\d+)\s+minutes before",
            low,
        )
        amt_m = re.search(r"(?:amount is|amount is at least)\s+(\d+)\s+taka or more", low)
        fail_m = re.search(r"failed to log in\s+(\d+)\s+or more times in the\s+(\d+)\s+minutes before", low)
        new_payee = "payee they have never paid before" in low or "payee this customer has never paid before" in low

        if sim_m and new_payee and (amt_m or out_cnt_m) and not fail_m:
            sim_w = int(sim_m.group(1))
            branch_clauses: list[dict[str, Any]] = []
            if amt_m:
                branch_clauses.append({"fact": "event.amount", "op": "gte", "value": int(amt_m.group(1))})
            if out_cnt_m:
                cnt_v = int(out_cnt_m.group(1))
                win_v = int(out_cnt_m.group(2))
                fk = f"f.out_count_{win_v}m" if win_v in (10, 15, 20, 25, 30) else f"f.unknown_out_count_{win_v}m"
                branch_clauses.append({"fact": fk, "op": "gte", "value": cnt_v})
            when_tree: dict[str, Any] = {
                "all": [
                    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": sim_w},
                    {"fact": "counterparty.is_new", "op": "eq", "value": True},
                    {"any": branch_clauses} if len(branch_clauses) > 1 else branch_clauses[0],
                ]
            }
            return CompiledRuleSchema(
                id=rule_id,
                when=when_tree,
                decision=decision,
                reason=reason,
                freeze=freeze and decision == "DECLINE",
                stop=stop,
            )

        if fail_m and sim_m and not new_payee and not amt_m and not out_cnt_m:
            f_cnt = int(fail_m.group(1))
            f_win = int(fail_m.group(2))
            sim_w = int(sim_m.group(1))
            fk = f"f.failed_logins_{f_win}m" if f_win in (20, 30, 45, 60) else f"f.unknown_failed_logins_{f_win}m"
            return CompiledRuleSchema(
                id=rule_id,
                when={
                    "all": [
                        {
                            "fact": "f.failed_25m" if f_win == 25 else fk,
                            "op": "gte",
                            "value": f_cnt,
                        },
                        {"fact": "f.mins_since_sim_swap", "op": "lte", "value": sim_w},
                    ]
                },
                decision=decision,
                reason=reason,
                freeze=freeze and decision == "DECLINE",
                stop=stop,
            )

        standalone_amt = re.search(
            r"when the amount is\s+(\d+)\s+taka or more",
            low,
        )
        if standalone_amt and not sim_m and not fail_m and not new_payee and not out_cnt_m:
            return CompiledRuleSchema(
                id=rule_id,
                when={"fact": "event.amount", "op": "gte", "value": int(standalone_amt.group(1))},
                decision=decision,
                reason=reason,
                freeze=freeze and decision == "DECLINE",
                stop=stop,
            )

        return None
