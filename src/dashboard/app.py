"""
Module D: HITL Contestability Dashboard — Generic Decision Support.
Run:  streamlit run src/dashboard/app.py
"""
from __future__ import annotations

from copy import deepcopy
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st

st.set_page_config(
    page_title="ADSS – Decision Support",
    page_icon="⚖️",
    layout="wide",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_DEFAULT_DECISION = ""


DECISION_PRESETS = {
    "Auto / Custom": "",
    "Contract breach": "Did the defendant breach the contract?",
    "Compensation": "Is the plaintiff entitled to compensation?",
    "Hearsay (FRE 801c)": "Is the statement described in this narrative hearsay under FRE 801(c)?",
    "Criminal guilt": "Is the defendant guilty of the charged offence?",
    "Medical — surgery needed": "Should the patient undergo surgery?",
}


@st.cache_resource
def _base_cfg():
    from src.utils.helpers import load_config
    return load_config()


def _render_graph(graph) -> str:
    try:
        from pyvis.network import Network  # type: ignore
        net = Network(cdn_resources="in_line", height="420px", width="100%", directed=True,
                      bgcolor="#0e1117", font_color="#ffffff")
        for nid, node in graph.nodes.items():
            color = "#FFD700" if node.is_claim else (
                "#28a745" if node.sigma >= 0.5 else "#dc3545"
            )
            net.add_node(nid,
                         label=f"{nid}\nτ={node.tau:.2f} σ={node.sigma:.2f}",
                         title=node.text, color=color,
                         shape="star" if node.is_claim else "dot", size=20)
        for e in graph.edges:
            net.add_edge(e.source, e.target,
                         color="#00ff88" if e.type.value == "support" else "#ff4444",
                         title=e.type.value, arrows="to", width=2)
        return net.generate_html()
    except ImportError:
        lines = ['digraph G {', 'rankdir=LR;', 'node [shape=box, style=rounded];']
        for key, node in graph.nodes.items():
            label = f"{key}  τ={node.tau:.2f}  σ={node.sigma:.4f}"
            lines.append(f'{json.dumps(key)} [label={json.dumps(label, ensure_ascii=False)}];')
        for edge in graph.edges:
            color = "#12845e" if edge.type.value == "support" else "#bf3444"
            lines.append(
                f'{json.dumps(edge.source)} -> {json.dumps(edge.target)} '
                f'[label="{edge.type.value}", color="{color}"];'
            )
        return "\n".join(lines + ["}"])


def _show_graph(content: str) -> None:
    if content.startswith("digraph"):
        st.graphviz_chart(content)
    elif hasattr(st, "iframe"):
        st.iframe(content, height=450)
    else:
        st.components.v1.html(content, height=450)


def _decision_badge(val: str, sigma: float, claim_text: str = "") -> None:
    color = {"Yes": "#28a745", "No": "#dc3545", "UNCERTAIN": "#FFA500"}.get(val, "#888")
    claim_line = (
        f"<p style='text-align:center;font-size:0.85rem;opacity:0.8;margin-top:4px'>"
        f"φ: {claim_text[:80]}{'…' if len(claim_text)>80 else ''}</p>"
    ) if claim_text else ""
    st.markdown(
        f"<div style='background:{color};padding:14px 24px;border-radius:10px;"
        f"text-align:center;font-size:1.6rem;font-weight:bold;color:white;"
        f"letter-spacing:2px'>{val}</div>"
        f"<p style='text-align:center;margin-top:6px'>σ(φ) = {sigma:.4f}</p>"
        f"{claim_line}",
        unsafe_allow_html=True,
    )


def _auto_extract_phi(narrative: str, cfg: dict) -> str:
    """Ask the LLM to identify the central yes/no decision question from the narrative."""
    import src.utils.llm_client as _llm
    prompt = (
        "Read the following case summary and write one yes/no question that captures "
        "the central decision to be made. Examples: "
        "'Is the defendant liable for breach of contract?' or "
        "'Is the plaintiff entitled to compensation?' or "
        "'Is the statement hearsay under FRE 801(c)?'\n\n"
        "Return ONLY the question — no explanation, no preamble, nothing else.\n\n"
        f"Case summary:\n{narrative[:1500]}"
    )
    # Use the full configured token budget (Qwen3 needs room for reasoning + answer).
    backend = cfg.get("backend", "gemini")
    if backend == "lmstudio":
        max_tok = cfg.get("lmstudio", {}).get("max_tokens", 7000)
    else:
        max_tok = min(cfg.get("gemini", {}).get("max_tokens", 4096), 1024)

    try:
        result = _llm.call_llm(prompt, cfg, max_tokens=max_tok)
        logger.info(f"Auto-extract raw response (first 200 chars): {result[:200]!r}")

        if not result or not result.strip():
            logger.warning(
                "Auto-extract returned empty response. "
                "Gemini may have filtered it or the model returned no text. "
                "Falling back to default decision problem."
            )
            return _DEFAULT_DECISION

        # Take first non-empty line that contains a question mark
        for line in result.strip().splitlines():
            q = line.strip().strip('"').strip("'").strip()
            if q and "?" in q:
                return q
        # Fallback: first non-empty line even without ?
        for line in result.strip().splitlines():
            q = line.strip().strip('"').strip("'").strip()
            if len(q) > 10:   # ignore single-word noise
                return q if q.endswith("?") else q + "?"
        return _DEFAULT_DECISION
    except Exception as e:
        logger.error(f"Auto-extract phi failed: {e}")
        return _DEFAULT_DECISION


def main():
    import src.utils.gemini_client as _gc
    import src.utils.llm_client as _llm_mod

    if "cfg" not in st.session_state:
        st.session_state["cfg"] = deepcopy(_base_cfg())
    cfg = st.session_state["cfg"]

    st.title("⚖️ ADSS — Argumentative Decision Support System")
    st.caption("Inspect arguments, revise graph relations, and recompute the decision with ISBP.")

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")

        st.subheader("🔌 Backend")
        backend = st.radio(
            "LLM backend", ["gemini", "lmstudio"],
            index=0 if cfg.get("backend", "gemini") == "gemini" else 1,
            horizontal=True,
        )
        cfg["backend"] = backend

        if backend == "gemini":
            st.subheader("🔑 Gemini API Key")
            active_key = _gc.get_active_key()
            st.markdown(f"**Active key:** `{_gc.masked_key(active_key)}`")
            if active_key:
                st.success("Key is set ✅")
            else:
                st.error("No key ❌")
            with st.expander("Paste / change key", expanded=not bool(active_key)):
                pasted = st.text_input("API key", type="password",
                                       placeholder="AIzaSy…", key="key_input")
                if st.button("Apply key", key="apply_key_btn"):
                    if pasted.strip():
                        _gc.set_runtime_key(pasted.strip())
                        st.success(f"Key set: {_gc.masked_key(pasted.strip())}")
                        st.rerun()
                    else:
                        st.warning("Enter a key first.")

            st.subheader("🤖 Gemini model")
            model_opts = ["gemini-2.5-flash", "gemini-2.5-pro",
                          "gemini-2.0-flash", "gemini-1.5-flash"]
            cur    = cfg.get("gemini", {}).get("model", "gemini-2.5-flash")
            chosen = st.selectbox("Model", model_opts,
                                  index=model_opts.index(cur) if cur in model_opts else 0)
            cfg.setdefault("gemini", {})["model"] = chosen
            st.caption(
                "Free tier: 2.5-flash  |  Paid: 2.5-pro\n"
                "Tip: if 2.5-flash returns empty responses, switch to "
                "**gemini-2.0-flash** (not a thinking model → more reliable "
                "for short structured tasks like auto-extract)."
            )

        else:
            st.subheader("🖥️ LM Studio")
            st.info("Make sure LM Studio is running with a model loaded.")
            lscfg = cfg.setdefault("lmstudio", {})
            lscfg["base_url"] = st.text_input(
                "Base URL", value=lscfg.get("base_url", "http://127.0.0.1:1234/v1"))
            lscfg["model"] = st.text_input(
                "Model name", value=lscfg.get("model", "qwen/qwen3.6-35b-a3b"),
                help="Must match exactly the model loaded in LM Studio")

            st.markdown("**🧠 Thinking mode**")
            thinking_choice = st.radio(
                "Qwen3 reasoning",
                ["Off (faster, ~1-2 min)", "On (slower, ~4-6 min, needs 8192 ctx)"],
                index=0 if lscfg.get("disable_thinking", True) else 1,
            )
            lscfg["disable_thinking"] = thinking_choice.startswith("Off")
            st.caption("No API key needed for local models.")

            st.divider()
            st.markdown("**⚙️ Token Budget**")
            ctx_size = st.selectbox(
                "LM Studio context length",
                [4096, 8192, 16384, 32768, 65536, 131072, 262144], index=6)
            recommended = max(1000, ctx_size - 700 - 500)
            lscfg["max_tokens"] = st.slider(
                "max_tokens", 1000, ctx_size - 500,
                min(recommended, lscfg.get("max_tokens", 7000)), 256)
            answer_budget = lscfg["max_tokens"] - 3400
            if answer_budget < 600:
                st.error(f"⚠️ Only ~{answer_budget} tokens for answer. Increase context.")
            elif answer_budget < 1200:
                st.warning(f"~{answer_budget} tokens for answer. May truncate.")
            else:
                st.success(f"~{answer_budget} tokens for answer ✅")

            if st.button("🔗 Test connection"):
                try:
                    from src.utils.lmstudio_client import call_lmstudio
                    r = call_lmstudio(
                        "Reply with exactly one word: OK",
                        model=lscfg["model"], max_tokens=50,
                        base_url=lscfg["base_url"],
                        disable_thinking=lscfg.get("disable_thinking", True),
                    )
                    st.success(f"Connected ✅ — {r.strip()[:40]}")
                except Exception as e:
                    st.error(f"Connection failed: {e}")

        st.divider()
        st.subheader("🧮 Solver")
        st.write("Intrinsic-Strength Bipolar Propagation (ISBP)")
        qbaf = cfg.setdefault("qbaf", {})
        qbaf.update(solver="isbp", graph_policy="explicit_target")
        threshold = st.slider("Decision threshold", 0.0, 1.0, float(qbaf.get("decision_threshold", 0.5)), 0.01)
        ub_lo, ub_hi = st.slider("Uncertainty band", 0.0, 1.0, tuple(qbaf.get("uncertainty_band", [0.45, 0.55])), 0.01)
        qbaf.update(decision_threshold=threshold, uncertainty_band=[ub_lo, ub_hi])
        mining = cfg.setdefault("mining", {})
        limit = int(mining.get("max_arguments", 20))
        mining["max_arguments"] = st.number_input("Max arguments", min_value=1, value=limit)
        st.caption(f"Backend: **{_llm_mod.backend_label(cfg)}**")

    # ── Input — narrative FIRST, then phi ─────────────────────────────────────
    st.header("1 · Case Input")

    from src.dashboard.walkthrough import lumbar_walkthrough, replay_qwen
    load_run = st.button("Replay Qwen extraction (6 arguments)")
    load_fixed = st.button("Load lumbar walkthrough", help="Original fixed example with 16 arguments")
    if load_run or load_fixed:
        worked = replay_qwen() if load_run else lumbar_walkthrough()
        st.session_state["qwen_replay"] = load_run
        st.session_state.update(pred=worked, last_phi=worked.phi_text,
                                narrative_input=worked.input_text, phi_input=worked.phi_text,
                                case_input=worked.case_id, preset_sel="Auto / Custom",
                                last_preset="Auto / Custom")
        run_cfg = deepcopy(cfg)
        run_cfg["qbaf"].update(decision_threshold=0.5, uncertainty_band=[0.45, 0.55])
        st.session_state["result_cfg"] = run_cfg

    st.session_state.setdefault(
        "narrative_input",
        "At trial for fraud, Officer Reyes testified that the victim told him "
        "over the phone: 'I transferred the money as instructed by my advisor.' "
        "The statement is offered to prove the advisor gave the instruction.",
    )
    st.session_state.setdefault("case_input", "case_001")
    narrative = st.text_area("Case narrative:", height=160, key="narrative_input")
    case_id = st.text_input("Case ID", key="case_input")

    st.divider()
    st.markdown("**Decision problem (φ) — what yes/no question should the system answer?**")

    preset = st.selectbox(
        "Preset",
        list(DECISION_PRESETS.keys()),
        key="preset_sel",
    )

    # Streamlit rule: once a widget with a key is instantiated in a run,
    # that key cannot be modified later in the same run. Therefore the
    # Auto-extract button is processed BEFORE the decision-problem text_input
    # is instantiated.
    if "phi_input" not in st.session_state:
        st.session_state["phi_input"] = DECISION_PRESETS.get(preset, "")
    if "last_preset" not in st.session_state:
        st.session_state["last_preset"] = preset

    # Only update the input when the user changes to a concrete preset.
    # Never clear the value on ordinary reruns while Auto / Custom is selected.
    if preset != st.session_state["last_preset"]:
        st.session_state["last_preset"] = preset
        if preset != "Auto / Custom":
            st.session_state["phi_input"] = DECISION_PRESETS[preset]

    phi_col, btn_col = st.columns([4, 1])

    # Render/process the button first so it can safely update phi_input before
    # the text_input widget with key="phi_input" is created.
    with btn_col:
        st.markdown("<br>", unsafe_allow_html=True)  # vertical align
        auto_btn = st.button(
            "🤖 Auto-extract",
            help="Let the LLM read the narrative and suggest the decision question.",
            disabled=not narrative.strip(),
            key="auto_phi_btn",
        )

    if auto_btn and narrative.strip():
        with st.spinner("Extracting decision problem from narrative…"):
            suggested = _auto_extract_phi(narrative, cfg)
            st.session_state["phi_input"] = suggested
            st.session_state["last_preset"] = "Auto / Custom"
            st.info(f"Suggested φ: **{suggested}**")
            st.rerun()

    with phi_col:
        st.text_input(
            "Decision problem:",
            placeholder="e.g. Is the defendant liable for breach of contract?",
            key="phi_input",
        )

    decision_problem = st.session_state.get("phi_input", "").strip()

    ready = (backend == "lmstudio") or bool(_gc.get_active_key())
    can_run = ready and bool(decision_problem.strip()) and bool(narrative.strip())

    c1, c2 = st.columns([2, 1])
    with c1:
        run = st.button("🔍  Analyse Case  (1 API call)",
                        type="primary", disabled=not can_run)
    with c2:
        if st.button("🗑️  Clear"):
            st.session_state.pop("pred", None)
            st.rerun()

    if not ready:
        st.warning("⬅️ Set your API key or switch to LM Studio in the sidebar.")
    elif not decision_problem.strip():
        st.warning("Enter a decision problem above, or click **🤖 Auto-extract**.")

    if "pred" not in st.session_state:
        st.session_state["pred"] = None

    if run and can_run:
        st.session_state["qwen_replay"] = False
        from src.data.models import HearsayExample
        from src.pipeline.orchestrator import ADSSPipeline

        # Store phi alongside pred so display is always consistent
        st.session_state["last_phi"] = decision_problem.strip()

        ex = HearsayExample(
            case_id=case_id,
            text=narrative,
            split="demo",
            decision_question=decision_problem.strip(),
        )
        pipeline = ADSSPipeline(cfg)
        st.session_state["pred"] = None
        st.session_state["result_cfg"] = deepcopy(cfg)
        with st.spinner(f"Running via **{_llm_mod.backend_label(cfg)}**…"):
            try:
                st.session_state["pred"] = pipeline.run_case(ex, save_artifacts=False)
            except Exception as e:
                err = str(e)
                if "ContextTooSmallError" in type(e).__name__ or "Context window overflow" in err:
                    st.error(
                        "**Context window too small.**\n\n"
                        "LM Studio: load model → ⚙️ gear → Context Length → 8192 → Apply.\n\n"
                        f"Detail: {err[:200]}"
                    )
                elif "RESOURCE_EXHAUSTED" in err or "429" in err:
                    st.error("**Rate limit (429).** Try another model or wait.")
                elif "503" in err or "UNAVAILABLE" in err:
                    st.error("**Server busy (503).** Try again in a moment.")
                elif "Connection" in err or "refused" in err:
                    st.error("**LM Studio not reachable.** Check it is running.")
                else:
                    st.error(f"Error: {e}")

    pred = st.session_state.get("pred")
    if pred is None:
        return

    result_cfg = st.session_state["result_cfg"]
    qbaf = result_cfg["qbaf"]
    threshold = qbaf["decision_threshold"]
    ub_lo, ub_hi = qbaf["uncertainty_band"]
    if st.session_state.get("qwen_replay"):
        st.caption("Saved Qwen extraction · ISBP recomputed locally · review band [0.45, 0.55]")
    if pred.extraction.extraction_model == "Author-specified worked example":
        st.caption("Worked example with author-specified inputs. Graph and scores recomputed locally.")
    if pred.operational_failure:
        st.error(f"Analysis failed ({pred.failure_type.value}): {pred.failure_message or 'No valid score.'}")
        return
    # Use stored phi (from when analysis was run) — not current input state
    stored_phi = st.session_state.get("last_phi", decision_problem)
    # Use stored phi when claim text is empty or a generic default
    _generic = {"The central claim", "The statement is hearsay under FRE 801(c)"}
    claim_text = (
        pred.extraction.claim.text
        if pred.extraction.claim and pred.extraction.claim.text not in _generic
        else stored_phi
    )

    # ── About ────────────────────────────────────────────────────────────────
    with st.expander("ℹ️ About this analysis", expanded=False):
        st.markdown(
            f"**Decision problem (φ):**\n> *{claim_text}*\n\n"
             "**How it works:** each direct link to φ requires an explicit claim relation. "
            "ISBP propagates the intrinsic strengths through "
            "a QBAF graph, and the final dialectical strength σ(φ) determines:\n"
            f"- **Forced Yes** → σ(φ) ≥ {threshold:.2f}\n"
            f"- **Forced No** → σ(φ) < {threshold:.2f}\n"
            f"- **UNCERTAIN** → σ(φ) ∈ [{ub_lo:.2f}, {ub_hi:.2f}]\n\n"
            "An argument can affect φ indirectly through another argument."
        )

    # ── Decision ──────────────────────────────────────────────────────────────
    st.header("2 · Decision")
    d_col, w_col = st.columns([1, 2])
    with d_col:
        st.caption(f"Forced binary prediction: {pred.forced_binary_prediction.value}")
        _decision_badge(pred.policy_output.value, pred.sigma_phi, claim_text)
    with w_col:
        if pred.uncertainty.is_uncertain:
            st.warning(
                f"⚠️ **UNCERTAIN** — σ(φ) = {pred.sigma_phi:.4f} ∈ "
                f"[{ub_lo:.2f}, {ub_hi:.2f}]. Human review recommended."
            )
        if pred.pre_hitl_decision:
            st.info(f"Pre-HITL decision: **{pred.pre_hitl_decision.value}**")

    # ── Arguments ─────────────────────────────────────────────────────────────
    st.header("3 · Arguments")
    n_raw  = pred.extraction.n_raw_arguments
    n_kept = len(pred.extraction.arguments)
    n_neut = max(0, n_raw - n_kept)

    if n_neut > 0 and n_kept == 0:
        st.info(
            f"ℹ️ The model found **{n_raw} argument(s)** but classified all as "
            "**neutral** with respect to the decision problem.\n\n"
            f"Decision problem asked: *{claim_text}*\n\n"
            "This usually means the narrative does not directly address that question. "
            "Try rephrasing φ or clicking **🤖 Auto-extract** to let the LLM suggest "
            "a better question."
        )
    elif n_neut > 0:
        st.info(
            f"ℹ️ {n_neut} of {n_raw} argument(s) were neutral and excluded from the graph."
        )

    if not pred.extraction.arguments:
        if pred.extraction.parse_error:
            st.error(f"Parse error: {pred.extraction.parse_error[:400]}")
        with st.expander("🔍 Raw LLM response", expanded=True):
            raw = pred.extraction.raw_llm_response
            st.text_area("Raw output:", value=raw[:3000] if raw else "(empty)", height=200)
    else:
        sigma_map = pred.solver_output.sigma_all if pred.solver_output else {}
        tau_map = {nid: node.tau for nid, node in pred.solver_output.graph.nodes.items()}
        st.dataframe([{
            "ID": a.id, "Stance": a.stance_to_claim.value,
            "Direct claim relation": a.claim_relation.type.value if a.claim_relation else "Unspecified",
            "τ": round(tau_map.get(a.id, a.confidence), 3),
            "σ": round(sigma_map.get(a.id, 0.0), 3),
            "Rule": a.legal_rule,
            "Text": (a.text[:90] + "…") if len(a.text) > 90 else a.text,
        } for a in pred.extraction.arguments], width="stretch")

    # ── Graph ─────────────────────────────────────────────────────────────────
    st.header("4 · QBAF Graph")
    if pred.solver_output:
        output = pred.solver_output
        st.caption(f"ISBP · {output.solver_status.value} · {output.node_count} nodes · {output.edge_count} edges")
        _show_graph(_render_graph(pred.solver_output.graph))

    # ── HITL ──────────────────────────────────────────────────────────────────
    st.header("5 · Human-in-the-Loop Interventions")
    if not pred.solver_output:
        st.info("No solver output — no arguments were extracted.")
        return

    from src.pipeline.orchestrator import ADSSPipeline as _P
    pipeline_hitl = _P(result_cfg)
    graph   = pred.solver_output.graph
    non_phi = [nid for nid in graph.nodes if nid != "phi"]

    t1, t2, t3 = st.tabs(["Edit τ (strength)", "Edit Edges", "Add Edge"])

    with t1:
        if not non_phi:
            st.info("No argument nodes to edit.")
        else:
            sel  = st.selectbox("Argument node", non_phi, key="tau_sel")
            cur  = graph.nodes[sel].tau
            nval = st.slider(f"New τ for **{sel}**",
                             0.1, 1.0, float(round(cur, 2)), 0.01, key=f"tau_{pred.case_id}_{sel}_{cur}")
            if st.button("Apply τ change"):
                from src.data.models import HITLIntervention
                pred = pipeline_hitl.apply_hitl_intervention(pred, HITLIntervention(
                    intervention_type="edit_tau", target_id=sel,
                    old_value=cur, new_value=nval,
                ))
                st.session_state["pred"] = pred
                st.success(f"Updated strength for {sel}")
                st.rerun()

    with t2:
        edge_opts = [f"{e.source}→{e.target} [{e.type.value}]" for e in graph.edges]
        if not edge_opts:
            st.info("No edges in graph.")
        else:
            sel_e = st.selectbox("Edge", edge_opts, key="edge_sel")
            ekey  = sel_e.split(" ")[0]
            c1, c2 = st.columns(2)
            with c1:
                if st.button("🔀 Flip support↔attack"):
                    from src.data.models import HITLIntervention
                    pred = pipeline_hitl.apply_hitl_intervention(pred, HITLIntervention(
                        intervention_type="flip_edge", target_id=ekey,
                        old_value=None, new_value=None,
                    ))
                    st.session_state["pred"] = pred
                    st.success(f"Flipped → {pred.policy_output.value}")
                    st.rerun()
            with c2:
                if st.button("🗑️ Delete edge"):
                    from src.data.models import HITLIntervention
                    pred = pipeline_hitl.apply_hitl_intervention(pred, HITLIntervention(
                        intervention_type="delete_edge", target_id=ekey,
                        old_value=None, new_value=None,
                    ))
                    st.session_state["pred"] = pred
                    st.success(f"Deleted → {pred.policy_output.value}")
                    st.rerun()

    with t3:
        all_ids  = list(graph.nodes.keys())
        new_src  = st.selectbox("Source", all_ids, key="ns")
        new_tgt  = st.selectbox("Target", all_ids, key="nt")
        new_type = st.selectbox("Type", ["support", "attack"], key="ntype")
        duplicate = any(e.source == new_src and e.target == new_tgt and e.type.value == new_type for e in graph.edges)
        if st.button("➕ Add edge", disabled=new_src == new_tgt or duplicate):
            from src.data.models import HITLIntervention
            pred = pipeline_hitl.apply_hitl_intervention(pred, HITLIntervention(
                intervention_type="add_edge",
                target_id=f"{new_src}→{new_tgt}",
                old_value=None,
                new_value={"source": new_src, "target": new_tgt,
                           "type": new_type, "confidence": 1.0},
            ))
            st.session_state["pred"] = pred
            st.success(f"Added {new_src}→{new_tgt} [{new_type}] → {pred.policy_output.value}")
            st.rerun()

    # ── Intervention log ──────────────────────────────────────────────────────
    st.header("6 · Intervention Log")
    if pred.hitl_interventions:
        st.dataframe([{
            "Type":           i.intervention_type,
            "Target":         i.target_id,
            "Old":            str(i.old_value)[:30],
            "New":            str(i.new_value)[:30],
            "σ(φ) after":    f"{i.recomputed_sigma_phi:.4f}" if i.recomputed_sigma_phi is not None else "—",
            "Forced decision after": i.recomputed_decision.value if i.recomputed_decision else "—",
            "Time":           i.timestamp[:19],
        } for i in pred.hitl_interventions], width="stretch")
    else:
        st.info("No interventions yet.")

    st.divider()
    st.download_button(
        "💾 Export prediction JSON",
        data=pred.model_dump_json(indent=2),
        file_name=f"{pred.case_id}_prediction.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
