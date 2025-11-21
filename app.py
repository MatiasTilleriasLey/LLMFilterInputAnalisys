from flask import Flask, render_template, request

from providers import AVAILABLE_MODELS, analyze_model

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    # Pasamos la lista de modelos a la vista para generar los checkboxes dinámicamente
    return render_template("index.html", available_models=AVAILABLE_MODELS)


@app.route("/analyze", methods=["POST"])
def analyze():
    prompt_text = request.form.get("prompt", "").strip()

    if not prompt_text:
        return render_template(
            "result.html",
            error="No se recibió ningún texto para analizar.",
            original_prompt="",
            models=None,
            available_models=AVAILABLE_MODELS,
        )

    # Modelos seleccionados (checkbox name = clave del modelo)
    selected_keys = [
        key for key in AVAILABLE_MODELS.keys()
        if request.form.get(key)
    ]

    if not selected_keys:
        return render_template(
            "result.html",
            error="Debes seleccionar al menos un modelo para analizar.",
            original_prompt=prompt_text,
            models=None,
            available_models=AVAILABLE_MODELS,
        )

    models_results = {}

    # Ejecutamos CADA modelo seleccionado; si uno falla, guardamos el error
    for key in selected_keys:
        try:
            result = analyze_model(key, prompt_text)
            models_results[key] = result
        except Exception as exc:
            models_results[key] = {
                "type": "error",
                "error": str(exc),
            }

    return render_template(
        "result.html",
        error=None,
        original_prompt=prompt_text,
        models=models_results,
        available_models=AVAILABLE_MODELS,
    )


if __name__ == "__main__":
    app.run(debug=True)

