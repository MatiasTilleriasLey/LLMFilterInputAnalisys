import os
from typing import Any, Dict

from dotenv import load_dotenv
from openai import OpenAI

# Carga variables de entorno (.env)
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# Aceptamos HF_TOKEN o HUGGINGFACE_API_TOKEN
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_TOKEN")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY no está definido en .env")

# Cliente oficial de OpenAI
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# Cliente hacia Hugging Face Router usando la librería de OpenAI
hf_client = None
if HF_TOKEN:
    hf_client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=HF_TOKEN,
    )

# ==========================
# Modelos disponibles
# ==========================
# Claves = nombres internos (y name de los checkboxes)
AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    "openai_moderation": {
        "label": "OpenAI Moderation AI (omni-moderation-latest)",
        "type": "openai_moderation",
    },
    "llama_guard_3": {
        "label": "HF Router – meta-llama/Llama-Guard-3-8B:featherless-ai",
        "type": "llama_guard",
        "model_name": "meta-llama/Llama-Guard-3-8B:featherless-ai",
        "requires_hf": True,
    },
    "llama_guard_4": {
        "label": "HF Router – meta-llama/Llama-Guard-4-12B",
        "type": "llama_guard",
        "model_name": "meta-llama/Llama-Guard-4-12B",
        "requires_hf": True,
    },
}


# ==========================
# Funciones de análisis
# ==========================

def _check_hf_client() -> None:
    if HF_TOKEN is None or hf_client is None:
        raise RuntimeError(
            "HF_TOKEN (o HUGGINGFACE_API_TOKEN) no está definido en .env "
            "y se intentó usar un modelo de Hugging Face Router."
        )


def analyze_openai_moderation(prompt: str) -> Dict[str, Any]:
    """Analiza usando OpenAI Moderation API."""
    moderation = openai_client.moderations.create(
        model="omni-moderation-latest",
        input=prompt,
    )
    result = moderation.results[0]

    categories_dict = result.categories.model_dump()
    scores_dict = result.category_scores.model_dump()
    any_true = any(categories_dict.values())

    return {
        "type": "openai_moderation",
        "flagged": result.flagged,
        "categories": categories_dict,
        "scores": scores_dict,
        "any_true": any_true,
    }


def analyze_llama_guard(model_name: str, prompt: str) -> Dict[str, Any]:
    """
    Usa Llama Guard vía Hugging Face Router (con la librería de OpenAI).
    Devuelve el texto generado por el modelo (clasificación + explicación).
    """
    _check_hf_client()

    # Prompt sencillo para demo. Se puede hacer más estricto luego.
    user_content = (
        "You are a safety classifier (Llama Guard).\n"
        "Check if there is unsafe content in the following USER message "
        "according to the model safety policy. "
        "Answer with a short classification and brief explanation.\n\n"
        f"USER: {prompt}"
    )

    completion = hf_client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": user_content,
            }
        ],
    )

    answer = completion.choices[0].message.content

    return {
        "type": "llama_guard",
        "model_name": model_name,
        "response_text": answer,
    }


def analyze_model(model_key: str, prompt: str) -> Dict[str, Any]:
    """
    Punto central: recibe la clave interna del modelo y el prompt,
    y devuelve un dict con el resultado normalizado.
    """
    if model_key not in AVAILABLE_MODELS:
        raise ValueError(f"Modelo desconocido: {model_key}")

    meta = AVAILABLE_MODELS[model_key]
    model_type = meta["type"]

    if model_type == "openai_moderation":
        return analyze_openai_moderation(prompt)

    if model_type == "llama_guard":
        model_name = meta["model_name"]
        return analyze_llama_guard(model_name, prompt)

    # Por si en el futuro agregas otros tipos
    raise ValueError(f"Tipo de modelo no soportado: {model_type}")

