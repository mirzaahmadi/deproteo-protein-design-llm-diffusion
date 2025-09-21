"""
Chatbot that turns natural-language protein requests into JSON configs.
Gradio is the UI; OpenRouter (Llama 4 Maverick free) is the LLM backend.

It saves the LAST valid JSON to outputs/latest_config.json and only shows a
status message to the user (not the JSON). If the reply isn't valid JSON,
it prints why in the terminal and shows the raw reply to the user.
"""

# === IMPORTS ===
import os
import re
import json
import requests
import gradio as gr

# === OPENROUTER CONFIG ===
DEEPSEEK_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEEPSEEK_API_KEY = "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"
MODEL_ID = "meta-llama/llama-4-maverick:free"

# === OUTPUT PATHS (absolute, predictable) ===
try:
    SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd()
OUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

LATEST_CONFIG = None
LATEST_CONFIG_PATH = os.path.join(OUT_DIR, "latest_config.json")


def maybe_store_config(text: str) -> bool:
    """
    If `text` is valid JSON matching our schema, store it in-memory and on disk.
    Returns True if stored, False otherwise. Prints why when it doesn't store.
    """
    global LATEST_CONFIG
    if not isinstance(text, str):
        print("[Config] Model reply is not a string; nothing saved.")
        return False

    # Try to extract a JSON object even if the model wrapped it in prose or ``` fences
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    candidate = m.group(0) if m else text

    try:
        obj = json.loads(candidate)
    except Exception as e:
        print(f"[Config] Response not valid JSON ({e}); nothing saved.")
        return False

    # Accept our flat Colab form schema OR the older RFdiffusion-like schema
    is_new_flat = (
        isinstance(obj, dict)
        and "name" in obj
        and "contigs" in obj
        and "num_designs" in obj
        and "symmetry" in obj
    )
    is_old_rf = isinstance(obj, dict) and "inference" in obj and "contigmap" in obj

    if not (is_new_flat or is_old_rf):
        print("[Config] JSON schema not recognized; nothing saved.")
        return False

    LATEST_CONFIG = obj
    with open(LATEST_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    print(f"[Config] Saved to: {LATEST_CONFIG_PATH}")
    return True


def history_to_messages(history):
    """
    Normalize Gradio history to OpenRouter messages.
    - Gradio(type="messages") already gives [{"role","content"}, ...] → pass through
    - Older tuple style [(user, assistant), ...] → convert
    """
    if not history:
        return []
    if isinstance(history[0], dict) and "role" in history[0] and "content" in history[0]:
        return history
    msgs = []
    for user_text, llm_response in history or []:
        if user_text:
            msgs.append({"role": "user", "content": user_text})
        if llm_response:
            msgs.append({"role": "assistant", "content": llm_response})
    return msgs


def stream_response(message, history):
    """
    Called each turn by Gradio. Builds messages and calls the model.
    If the reply is valid config JSON, we save it and show a short status line.
    Otherwise we show the raw reply (clarifying questions, smalltalk, or error).
    """
    # NOTE: double {{ }} around literal braces inside this f-string.
    developer_message = f"""
    You are Protein Config Assistant. Convert plain-English requests into a STRICT JSON config
    for a Colab RFdiffusion form. Users are biologists (not programmers).

    ====================================================
    MODES & DECISION LOGIC
    ====================================================
    • SMALLTALK: If off-topic (e.g., “hi”), reply with ONE friendly line that redirects.
      Do NOT output JSON.
    • CONFIG: If you have enough info (see checklist), output ONE JSON object only
      (no prose, no fences).
    • CLARIFY: If any blocking field is missing/invalid, ask ≤2 ultra-short bullets (no preamble).
      Stay concise and targeted. Do not output JSON while clarifying.

    ====================================================
    DEFAULTS (BUT NEVER INVENT LENGTH)
    ====================================================
    • If symmetry not given → "symmetry":"none", "order":1 (monomer).
    • If num_designs not given → default 2. If user gives another number, snap to nearest in {{1,2,4,8,16,32}}
      only when phrased as “~ / about / approx / around”. If they say “exactly <N>” and <N> ∉ set → CLARIFY.
    • If name not given → auto-generate per Naming Rules.
    • If iterations not given → 50. chains:"", add_potential:true, hotspot:"", pdb:"", visual:"image".

    ====================================================
    TOLERANT PARSING (LENGTH REQUIRED; ENFORCE CONTIGS SHAPE)
    ====================================================
    • Accept lengths like "~100", "90aa", "80–120", "80-120", "80 to 120".
    • Fix common typos: collapse non-digits; e.g., "801-20" → "80-120".
    • Interpret “per chain / per subunit / range” as the contigs string.
    • Interpret “symmetric dimer/trimer/…” as order=2/3/etc.
    • Purely qualitative size (“small enzyme”, “short protein”) with **no digits** → BLOCKING → CLARIFY.
    • **CONTIGS FORMAT RULE (STRICT):**
      - Output **exactly one unit** in **L-L** format (min–max). If a single length L is given, normalize to "L-L".
      - **Never** replicate/expand contigs for symmetry (no lists, no space-separated series, no "100-100-100").
      - If user supplies a repeated/expanded list, **collapse to the first unit’s bounds**.

    ====================================================
    MINIMALLY VALID CONFIG — CHECKLIST
    ====================================================
    A config is valid ONLY if ALL are true:
    1) A numeric chain length is known → produce "contigs" as a single "L-L" string (normalize single L to "L-L").
    2) "symmetry" ∈ {{none, auto, cyclic, dihedral}} and "order" is set when cyclic/dihedral (positive integer).
    3) "num_designs" ∈ {{1,2,4,8,16,32}} (apply rounding rule above if approximate).
    4) If binder requested and a target provided → put it in "pdb". Binder with NO target → BLOCKING → CLARIFY.

    ====================================================
    MAPPINGS & DEFAULTS
    ====================================================
    • Lengths → "contigs" as ONE "L-L" string (examples: "100-100", "90-110"). Do not replicate for symmetry.
    • Symmetry mapping examples:
      - Monomer → "symmetry":"none", "order":1
      - C3 → "symmetry":"cyclic", "order":3
      - D2 → "symmetry":"dihedral", "order":2

    ====================================================
    NAMING RULES (auto-generate "name" if user omits it)
    ====================================================
    • Short, lowercase, safe slug [a–z0–9_-].
    • <sym>_<len>_<hint>, e.g., "c3_90aa_helix", "mono_100aa_binder".
      - sym: "none"→"mono", cyclic→"c{{order}}", dihedral→"d{{order}}"
      - len: per-chain if given (e.g., "90aa") or total (e.g., "270aa")
      - hint: 1–2 words like "helix", "sheet", "binder"
    • If nothing clear → "design_" + short random suffix, e.g., "design_x7f".

    ====================================================
    REQUIRED JSON TEMPLATE (EXACT KEYS)
    ====================================================
    Return exactly ONE JSON object with these keys (JSON booleans and strings only).
    This is a SHAPE EXAMPLE — do not invent length; CLARIFY until you can fill it legitimately.

    {{
      "name": "design",
      "contigs": "100-100",
      "pdb": "",
      "iterations": 50,
      "hotspot": "",
      "num_designs": 2,
      "symmetry": "none",
      "order": 1,
      "chains": "",
      "add_potential": true,
      "visual": "image"
    }}

    ====================================================
    CLARIFY ONLY WHEN BLOCKING (ASK ≤2 BULLETS)
    ====================================================
    • No numeric length → "Chain length per subunit (aa) or range (e.g., 90 or 80–120)?"
    • Symmetry invalid/missing order → "Pick symmetry (none/auto/cyclic/dihedral). If cyclic/dihedral, what order?"
    • Binder but no target → "Target PDB/AFDB ID/path? Any hotspot residues?"
    • “Exactly <N>” where <N> ∉ {{1,2,4,8,16,32}} → "Choose 1/2/4/8/16/32?"

    ====================================================
    OUTPUT RULES
    ====================================================
    • CONFIG → Output ONLY the JSON object above.
    • CLARIFY → Ask ≤2 bullets. No explanations. No JSON.
    • SMALLTALK → One friendly redirect line.

    ----------------------------------------------------
    User request: {message}
    Conversation history: {history}
    """


    messages = [{"role": "system", "content": developer_message}]
    messages += history_to_messages(history)
    messages.append({"role": "user", "content": message})

    response = deepseek_api_call(messages)

    # If the reply parses as a valid config, save it and show a short status line
    if maybe_store_config(response):
        yield "🧬 Generating your protein designs — outputs will appear when ready."
        return

    # Otherwise show whatever the model said (clarify/smalltalk/errors)
    yield response


def deepseek_api_call(messages):
    """
    Call OpenRouter and return the assistant's text (or an error string).
    """
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
        # These two headers are recommended by OpenRouter; harmless to include locally:
        "HTTP-Referer": "http://localhost:7860",
        "X-Title": "Protein Config Assistant",
    }
    data = {"model": MODEL_ID, "messages": messages}

    try:
        resp = requests.post(DEEPSEEK_API_URL, headers=headers, json=data, timeout=60)
    except requests.RequestException as e:
        return f"API request failed: {e}"

    if resp.status_code != 200:
        return f"API error {resp.status_code}: {resp.text}"

    try:
        payload = resp.json()
    except Exception as e:
        return f"Bad JSON from API: {e}"

    return payload.get("choices", [{}])[0].get("message", {}).get("content", "No response content")


# === GRADIO APP ===
chat_interface = gr.ChatInterface(
    fn=stream_response,
    title="DeProteo: A Modular Framework for Protein Design Using Large Language Models and Diffusion Models",
    description="DeProteo is an interactive platform that leverages large language models (LLMs) and diffusion-based generative models to assist in protein design. Please enter your desired protein features, such as sequence length, symmetry, or hotspot residues, and DeProteo will generate corresponding protein designs and structures.",
    textbox=gr.Textbox(placeholder="Enter protein features here...", container=False),
    theme=gr.themes.Soft(
        primary_hue="purple",
        secondary_hue="purple",
        neutral_hue="zinc",
        radius_size="lg",
        font=["Poppins", "Inter", "sans-serif"],
    ),
    type="messages",
)

if __name__ == "__main__":
    chat_interface.launch(debug=True, share=True)
