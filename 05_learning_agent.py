"""
05_learning_agent.py
-----------------------
LEARNING AGENT (IBM: https://www.ibm.com/think/topics/ai-agent-types)

"Mejora su desempeño con el tiempo adaptándose a nueva experiencia y
feedback, en vez de depender de reglas o modelos fijos." Se compone de:
  - elemento de desempeño (decide acciones con el conocimiento actual)
  - elemento de aprendizaje  (ajusta el conocimiento con feedback)
  - crítico                  (evalúa si la acción fue buena o mala)
  - generador de problemas   (sugiere probar cosas nuevas para explorar)

Ejemplo: un agente de reposición de inventario que, con el tiempo, va
aprendiendo (vía un archivo JSON local que persiste ENTRE ejecuciones)
qué estantes tienden a acertar o fallar sus recomendaciones, y ajusta su
confianza en consecuencia (refuerzo simple).

Este archivo es completamente autocontenido: no depende de ningún otro
archivo del repositorio (solo de librerías externas). Puedes ejecutarlo
de forma independiente.

Ejecutar:
    ollama pull llama3.2
    python 05_learning_agent.py
"""

import json
from pathlib import Path

from langchain.agents import create_agent
from langchain.tools import tool

# --- "Entorno" simulado + memoria de aprendizaje persistente --------------

SHELVES = {
    "E-12": {"producto": "auriculares bluetooth", "stock": 40},
    "E-27": {"producto": "cargador USB-C", "stock": 12},
    "E-33": {"producto": "mouse inalámbrico", "stock": 3},
    "E-41": {"producto": "teclado mecánico", "stock": 0},
}

LEARNING_STORE_PATH = Path(__file__).parent / "05_learning_store.json"


def _cargar_aprendizaje() -> dict:
    if LEARNING_STORE_PATH.exists():
        return json.loads(LEARNING_STORE_PATH.read_text())
    return {}


def _guardar_aprendizaje(data: dict) -> None:
    LEARNING_STORE_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def _consultar_confianza(estante: str) -> dict:
    data = _cargar_aprendizaje()
    return data.get(estante, {"aciertos": 0, "fallos": 0, "confianza": 0.5,
                               "nota": "sin historial previo, usando confianza neutra"})


def _registrar_resultado(estante: str, acierto: bool) -> dict:
    """El 'crítico' del agente: registra si una decisión fue correcta o no,
    y ajusta un score de confianza por estante (refuerzo simple)."""
    data = _cargar_aprendizaje()
    registro = data.setdefault(estante, {"aciertos": 0, "fallos": 0, "confianza": 0.5})
    if acierto:
        registro["aciertos"] += 1
    else:
        registro["fallos"] += 1
    total = registro["aciertos"] + registro["fallos"]
    registro["confianza"] = round(registro["aciertos"] / total, 2) if total else 0.5
    data[estante] = registro
    _guardar_aprendizaje(data)
    return registro


# --- Tools que percibe/acciona/aprende el agente ----------------------------

@tool
def consultar_estado_estante(codigo_estante: str) -> str:
    """Consulta stock actual y CONFIANZA APRENDIDA (histórico de aciertos/
    fallos) para las recomendaciones de reposición de un estante."""
    info = SHELVES.get(codigo_estante)
    if info is None:
        return f"Estante {codigo_estante} no existe."
    conf = _consultar_confianza(codigo_estante)
    return (
        f"{codigo_estante} ({info['producto']}): stock={info['stock']}. "
        f"Historial aprendido -> aciertos={conf.get('aciertos', 0)}, "
        f"fallos={conf.get('fallos', 0)}, confianza={conf.get('confianza', 0.5)}"
    )


@tool
def recomendar_cantidad_reposicion(codigo_estante: str, cantidad_sugerida: int) -> str:
    """Elemento de desempeño: dada una cantidad sugerida, la ajusta según
    la confianza aprendida (si la confianza es baja, sugiere ser más
    conservador y probar una cantidad menor -- esto es el 'generador de
    problemas' explorando una alternativa)."""
    conf = _consultar_confianza(codigo_estante).get("confianza", 0.5)
    if conf < 0.4:
        ajustada = max(1, cantidad_sugerida // 2)
        return (f"Confianza baja ({conf}) para {codigo_estante}: en vez de "
                f"{cantidad_sugerida}, se recomienda EXPLORAR con {ajustada} "
                "unidades para reducir riesgo de sobre-stock.")
    return f"Confianza aceptable ({conf}) para {codigo_estante}: se mantiene la cantidad sugerida ({cantidad_sugerida})."


@tool
def registrar_feedback_reposicion(codigo_estante: str, fue_correcta: bool) -> str:
    """Crítico + elemento de aprendizaje: registra si una reposición pasada
    fue correcta o no, y actualiza la confianza aprendida para ese estante
    de forma PERSISTENTE (sobrevive a futuras ejecuciones del script)."""
    if codigo_estante not in SHELVES:
        return f"Estante {codigo_estante} no existe."
    registro = _registrar_resultado(codigo_estante, fue_correcta)
    return f"Feedback registrado para {codigo_estante}. Nueva confianza aprendida: {registro['confianza']}"


# --- Definición del agente ---------------------------------------------------

SYSTEM_PROMPT = """
Eres un agente de reposición de inventario que APRENDE con el tiempo.
Antes de recomendar, consulta siempre el historial aprendido con
`consultar_estado_estante`. Usa `recomendar_cantidad_reposicion` para
ajustar tu sugerencia según la confianza histórica (no según reglas
fijas). Si el usuario te da feedback sobre una reposición pasada (si fue
correcta o no), regístralo con `registrar_feedback_reposicion` para que
el agente sea mejor la próxima vez que se le consulte por ese estante.
"""

agent = create_agent(
    model="ollama:llama3.2",
    tools=[consultar_estado_estante, recomendar_cantidad_reposicion, registrar_feedback_reposicion],
    system_prompt=SYSTEM_PROMPT,
)


def consultar(instruccion: str) -> str:
    resultado = agent.invoke({"messages": [{"role": "user", "content": instruccion}]})
    return resultado["messages"][-1].content


if __name__ == "__main__":
    # Primera consulta: sin historial, confianza neutra (0.5)
    print(consultar("¿Cuánto debería reponer del estante E-33? Sugiero 20 unidades."))

    # El usuario informa que una reposición anterior de E-33 fue un error
    # (se generó sobre-stock) -> el agente aprende de ese feedback.
    print("\n" + consultar(
        "La última reposición de 20 unidades en E-33 fue un ERROR, generó "
        "sobre-stock. Registra ese feedback."
    ))

    # Segunda consulta sobre el mismo estante: la recomendación ya debería
    # reflejar la confianza aprendida (más conservadora).
    print("\n" + consultar("¿Cuánto debería reponer ahora del estante E-33? Sugiero 20 unidades."))
