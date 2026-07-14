"""
01_simple_reflex_agent.py
--------------------------
SIMPLE REFLEX AGENT (IBM: https://www.ibm.com/think/topics/simple-reflex-agent)

"Sigue reglas condición-acción fijas, actuando solo sobre la percepción
ACTUAL, sin memoria de estados pasados ni planificación futura."

Ejemplo: un termostato de almacén. El agente lee la temperatura de una
zona y decide, con una regla simple, si debe encender o apagar la
climatización. Cada llamada es un evento aislado: el agente no recuerda
lo que decidió antes.

Este archivo es completamente autocontenido: no depende de ningún otro
archivo del repositorio (solo de librerías externas). Puedes ejecutarlo
de forma independiente.

Ejecutar:
    ollama pull llama3.2
    python 01_simple_reflex_agent.py
"""

import random

from langchain.agents import create_agent
from langchain.tools import tool

random.seed(42)

# --- "Entorno" simulado (mínimo, solo lo que este agente necesita) --------

ZONAS = {
    "zona_A_congelados": {"temp_objetivo": -18.0},
    "zona_B_refrigerados": {"temp_objetivo": 4.0},
    "zona_C_ambiente": {"temp_objetivo": 21.0},
}


def _leer_sensor(zona: str) -> float:
    """Simula la lectura instantánea y ruidosa de un sensor de temperatura."""
    objetivo = ZONAS[zona]["temp_objetivo"]
    deriva = random.uniform(-3.5, 3.5)  # el clima real se desvía del objetivo
    return round(objetivo + deriva, 1)


# --- Tools que percibe/acciona el agente -----------------------------------

@tool
def sensor_temperatura(zona: str) -> str:
    """Lee la temperatura ACTUAL de una zona del almacén.
    Zonas válidas: zona_A_congelados, zona_B_refrigerados, zona_C_ambiente."""
    if zona not in ZONAS:
        return f"Zona desconocida: {zona}. Opciones: {list(ZONAS)}"
    temp = _leer_sensor(zona)
    return f"Temperatura actual en {zona}: {temp}°C (objetivo: {ZONAS[zona]['temp_objetivo']}°C)"


@tool
def actuador_climatizacion(zona: str, accion: str) -> str:
    """Ejecuta una acción sobre el sistema de climatización de una zona.
    accion debe ser 'encender_frio', 'encender_calor' o 'apagar'."""
    return f"[ACTUADOR] Zona {zona}: se ejecutó '{accion}'."


# --- Definición del agente ---------------------------------------------------

REGLAS = """
Eres el controlador reflejo del sistema de climatización de un almacén.
No tienes memoria de decisiones anteriores: cada mensaje es un evento
aislado. Aplica EXACTAMENTE estas reglas condición-acción sobre la
percepción actual (no planifiques, no razones sobre el futuro):

1. Lee la temperatura de la zona con la tool `sensor_temperatura`.
2. Si temperatura > objetivo + 2°C  -> actuador_climatizacion(zona, "encender_frio")
3. Si temperatura < objetivo - 2°C  -> actuador_climatizacion(zona, "encender_calor")
4. En cualquier otro caso          -> actuador_climatizacion(zona, "apagar")
5. Responde en una sola línea confirmando la acción tomada.
"""

# Sin checkpointer, sin estado persistido entre invocaciones: cada
# .invoke() es un episodio 100% independiente, tal como exige la
# definición de IBM ("sin memoria de estados pasados").
agent = create_agent(
    model="ollama:llama3.2",
    tools=[sensor_temperatura, actuador_climatizacion],
    system_prompt=REGLAS,
)


def revisar_zona(zona: str) -> str:
    """Cada llamada es un episodio nuevo: no se reutiliza historial previo."""
    resultado = agent.invoke(
        {"messages": [{"role": "user", "content": f"Revisa la zona {zona}."}]}
    )
    return resultado["messages"][-1].content


if __name__ == "__main__":
    for zona in ZONAS:
        print(f"\n=== {zona} ===")
        print(revisar_zona(zona))
