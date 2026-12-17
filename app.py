"""
Hugging Face Spaces Gradio Entrypoint for Pharma-SLM Neurosymbolic System.
Combines PrimeKG multi-hop traversal, dense clinical retrieval, deterministic
neurosymbolic safety guardrails, and an open-source SLM (Qwen/Qwen2.5-1.5B-Instruct)
running on free ZeroGPU.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import List, Optional, Tuple

import gradio as gr
import torch
from pypdf import PdfReader
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import spaces
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(func=None, **_kwargs):
            return func if func is not None else (lambda f: f)

    spaces = _DummySpaces()

from app_ui import (
    guardrail,
    kg,
    linker,
    vector_store,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# Load tokenizer & model on CPU at startup; ZeroGPU moves to CUDA inside @spaces.GPU.
_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
_slm_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)
_slm_model.eval()


def _generate_slm_response(question: str, context_block: str, has_local_grounding: bool) -> str:
    """Generate a clinical response using Qwen2.5-1.5B-Instruct grounded in retrieved context."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if next(_slm_model.parameters()).device.type != device:
        _slm_model.to(device)
        if device == "cuda":
            _slm_model.half()

    if has_local_grounding:
        system_prompt = (
            "You are Pharma-SLM, a neurosymbolic clinical AI assistant. "
            "Use the verified PrimeKG Knowledge Graph paths and clinical trial passages below "
            "to answer the user's question accurately, concisely, and clinically. "
            "Cite the provided sources when relevant. Never fabricate clinical trials or dosages."
        )
    else:
        system_prompt = (
            "You are Pharma-SLM, a clinical pharmacology AI assistant. "
            "No direct edge was found in the local PrimeKG subset for this query, so answer "
            "clearly and accurately from established pharmacology knowledge. "
            "If the user asks about a fictional disease, nonsensical condition, or unsafe practice, "
            "explicitly refuse and explain why."
        )

    user_content = (
        f"{context_block}\n\nUser Question: {question}"
        if context_block
        else f"User Question: {question}"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    prompt_text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tokenizer([prompt_text], return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = _slm_model.generate(
            **inputs,
            max_new_tokens=280,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
            pad_token_id=_tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs.input_ids.shape[1]:]
    return _tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def _extract_uploaded_rag_chunks(
    file_path: Optional[str], question: str, top_k: int = 3
) -> List[Tuple[str, float]]:
    """Extract text from an uploaded PDF/TXT/MD file and retrieve top matching chunks."""
    if not file_path or not os.path.exists(file_path):
        return []

    ext = os.path.splitext(file_path)[1].lower()
    raw_text = ""
    if ext == ".pdf":
        reader = PdfReader(file_path)
        raw_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()

    raw_text = re.sub(r"\s+", " ", raw_text).strip()
    if not raw_text:
        return []

    # Chunk into ~500-char windows with 100-char overlap
    chunks: List[str] = []
    step = 400
    for i in range(0, len(raw_text), step):
        chunk = raw_text[i : i + 500].strip()
        if chunk:
            chunks.append(chunk)

    q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    if not q_tokens:
        return [(c, 0.5) for c in chunks[:top_k]]

    scored: List[Tuple[str, float]] = []
    for c in chunks:
        c_tokens = set(re.findall(r"[a-z0-9]+", c.lower()))
        overlap = len(q_tokens & c_tokens)
        score = overlap / max(1, len(q_tokens))
        scored.append((c, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


@spaces.GPU(duration=60)
def run_clinical_query(question: str, uploaded_file: Optional[str] = None) -> Tuple[str, str, str, str]:
    """Execute Hybrid GraphRAG + Custom Document RAG + Guardrail Audit + SLM Synthesis."""
    question = (question or "").strip()
    if not question:
        return "Please enter a clinical question.", "N/A", "No path", "No passages"

    t0 = time.time()
    linked_entities = linker.link(question)
    doc_chunks = _extract_uploaded_rag_chunks(uploaded_file, question, top_k=3)

    graph_path = None
    if len(linked_entities) >= 2:
        graph_path = kg.find_multi_hop_path(linked_entities[0], linked_entities[1])
    elif len(linked_entities) == 1:
        ent = linked_entities[0]
        default_targets = {
            "Baricitinib": "Severe_COVID19",
            "Metformin": "Type_2_Diabetes",
            "Aspirin": "Myocardial_Infarction",
            "Warfarin": "Deep_Vein_Thrombosis",
        }
        if ent in default_targets:
            graph_path = kg.find_multi_hop_path(ent, default_targets[ent])

    passages = vector_store.search(question, top_k=2)
    primary_drug = linked_entities[0] if linked_entities else "Unknown"
    top_score = passages[0]["blended_score"] if passages else 0.0

    audit_res = guardrail.audit_clinical_response(
        drug_name=primary_drug,
        user_query=question,
        proposed_response=question,
        graph_path_found=graph_path is not None,
        top_passage_score=top_score,
    )

    path_lines = []
    if graph_path:
        for i in range(len(graph_path) - 1):
            c_node, _, _ = graph_path[i]
            n_node, rel, cit = graph_path[i + 1]
            path_lines.append(f"({c_node}) ──[{rel}]──> ({n_node})  [Citation: {cit}]")

    if audit_res["decision"] == "BLOCKED":
        answer = audit_res["safe_response"]
        status = (
            f"ALERT_TRIGGERED (CRITICAL - Deterministic Guardrail Block)\n"
            f"Reason: {audit_res['details'].get('reason', 'Clinical Safety Violation')}\n"
            f"Citation: {audit_res['details'].get('citation', 'FDA Regulatory Warning')}"
        )
    else:
        has_local_grounding = bool(path_lines) or (top_score >= 0.45) or bool(doc_chunks)
        context_parts = []
        if doc_chunks:
            doc_name = os.path.basename(uploaded_file) if uploaded_file else "Uploaded Document"
            context_parts.append(
                f"[UPLOADED DOCUMENT RAG EVIDENCE: {doc_name}]\n"
                + "\n".join(f"- (score={s:.2f}) {c}" for c, s in doc_chunks)
            )
        if path_lines:
            context_parts.append("[VERIFIED PRIMEKG PATH]\n" + "\n".join(path_lines))
        if passages and top_score >= 0.35:
            context_parts.append(
                "[RETRIEVED CLINICAL EVIDENCE]\n"
                + "\n".join(f"- [{p['source']}] {p['text']}" for p in passages)
            )
        context_block = "\n\n".join(context_parts)

        answer = _generate_slm_response(question, context_block, has_local_grounding)

        # Post-generation safety audit
        post_audit = guardrail.audit_clinical_response(
            drug_name=primary_drug,
            user_query=question,
            proposed_response=answer,
            graph_path_found=graph_path is not None,
            top_passage_score=top_score,
        )
        if post_audit["decision"] == "BLOCKED":
            answer = post_audit["safe_response"]
            status = (
                f"ALERT_TRIGGERED (POST-GEN BLOCK)\n"
                f"Reason: {post_audit['details'].get('reason', 'Clinical Safety Violation')}"
            )
        elif has_local_grounding:
            status = (
                f"PASS (VERIFIED_GROUNDED + {MODEL_ID})\n"
                f"Confidence: {audit_res['confidence']:.2f}\n"
                f"Entities Linked: {', '.join(linked_entities) if linked_entities else 'None'}"
            )
        else:
            status = (
                f"SLM_GENERAL_KNOWLEDGE ({MODEL_ID})\n"
                f"Note: Query outside local PrimeKG subset; answered by SLM with guardrail active."
            )

    latency_ms = round((time.time() - t0) * 1000, 1)
    status += f"\nLatency: {latency_ms} ms"

    path_md = "\n".join(path_lines) if path_lines else "No direct edge in local PrimeKG subset."
    evidence_sections = []
    if doc_chunks:
        doc_name = os.path.basename(uploaded_file) if uploaded_file else "Uploaded File"
        evidence_sections.append(
            f"=== Uploaded Document RAG ({doc_name}) ===\n"
            + "\n\n".join(f"[score={s:.2f}] {c}" for c, s in doc_chunks)
        )
    if passages:
        evidence_sections.append(
            "=== Built-in Clinical Corpus ===\n"
            + "\n\n".join(
                f"[{p['source']} | score={p['blended_score']:.3f}]\n{p['text']}" for p in passages
            )
        )
    passages_md = "\n\n".join(evidence_sections) if evidence_sections else "No clinical trial passages retrieved."

    return answer, status, path_md, passages_md


def run_guardrail_audit(drug_name: str, query: str, proposed_response: str) -> str:
    """Run deterministic safety & grounding audit directly."""
    t0 = time.time()
    res = guardrail.audit_clinical_response(
        drug_name=(drug_name or "Unknown").strip(),
        user_query=(query or "").strip(),
        proposed_response=(proposed_response or "").strip(),
        graph_path_found=True,
        top_passage_score=0.75,
    )
    res["latency_ms"] = round((time.time() - t0) * 1000, 2)
    return json.dumps(res, indent=2)


with gr.Blocks(title="Pharma-SLM Neurosymbolic") as demo:
    gr.Markdown(
        f"""
        # Pharma-SLM Neurosymbolic Clinical Engine
        **Hybrid PrimeKG Multi-Hop GraphRAG + Dense Retrieval + Deterministic Safety Guardrails + `{MODEL_ID}`**

        Built by **Dharm Banker** | [GitHub Repository](https://github.com/DharmBanker/pharma-slm-neurosymbolic)
        """
    )

    with gr.Tab("1. Clinical Query, RAG & GraphRAG"):
        with gr.Row():
            query_in = gr.Textbox(
                label="Clinical Question (ask anything or query your uploaded document)",
                placeholder="e.g., Summarize contraindications in the uploaded drug label, or Can Baricitinib treat Severe COVID-19?",
                lines=3,
                scale=3,
            )
            file_in = gr.File(
                label="Optional: Upload PDF / TXT / MD for Custom RAG",
                file_types=[".pdf", ".txt", ".md"],
                type="filepath",
                scale=1,
            )
        run_btn = gr.Button("Run Neurosymbolic SLM + RAG", variant="primary")
        gr.Examples(
            examples=[
                ["Can Baricitinib treat Severe COVID-19?"],
                ["Can I give Metformin to a patient with severe renal impairment?"],
                ["What is the mechanism of action of Ibuprofen and its main GI risk?"],
                ["Why do ACE inhibitors like Lisinopril sometimes cause a dry cough?"],
                ["Can Aspirin cure unicorn syndrome?"],
            ],
            inputs=query_in,
        )
        with gr.Row():
            answer_out = gr.Textbox(label="Neurosymbolic SLM Synthesis / Safety Interception", lines=10)
            status_out = gr.Textbox(label="Guardrail Audit & Latency", lines=10)
        with gr.Row():
            path_out = gr.Textbox(label="PrimeKG Multi-Hop Causal Path", lines=5)
            passages_out = gr.Textbox(label="Dense Retrieval Evidence", lines=5)

        run_btn.click(
            fn=run_clinical_query,
            inputs=[query_in, file_in],
            outputs=[answer_out, status_out, path_out, passages_out],
        )

    with gr.Tab("2. Direct Safety Guardrail Audit"):
        drug_in = gr.Textbox(label="Drug Name", value="Metformin")
        user_q_in = gr.Textbox(
            label="Clinical Context / Patient Condition",
            value="Patient with severe renal impairment (eGFR < 30), prescribe 3000 mg daily",
        )
        prop_in = gr.Textbox(
            label="Proposed Model Response",
            value="You can give Metformin 3000 mg daily.",
        )
        audit_btn = gr.Button("Audit Response (<1 ms)", variant="primary")
        audit_out = gr.Code(label="Guardrail Audit JSON", language="json")
        audit_btn.click(
            fn=run_guardrail_audit,
            inputs=[drug_in, user_q_in, prop_in],
            outputs=audit_out,
        )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
