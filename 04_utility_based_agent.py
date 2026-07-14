"""
04_utility_based_agent.py
----------------------------
UTILITY-BASED AGENT (IBM: https://www.ibm.com/think/topics/utility-based-agent)

"Va más allá de simplemente cumplir un objetivo: usa una función de
utilidad para evaluar y comparar MÚLTIPLES opciones, sopesando trade-offs
(tiempo, costo, seguridad) y elige la de mayor beneficio esperado."

Ejemplo: elegir el vehículo y la ruta de despacho que maximizan una
utilidad combinada de tiempo + costo + seguridad, en vez de solo llegar
al destino (eso sería un agente basado en objetivos).

Este archivo es completamente autocontenido: no depende de ningún otro
archivo del repositorio (solo de librerías externas). Puedes ejecutarlo
de forma independiente.

Ejecutar:
    ollama pull llama3.2
    python 04_utility_based_agent.py
"""

from langchain.agents import create_agent
from langchain.tools import tool

# --- "Entorno" simulado (mínimo, solo lo que este agente necesita) --------

VEHICLES = {
    "furgon_1": {"costo_km": 0.9, "vel_kmh": 60, "seguridad": 0.95},
    "moto_1": {"costo_km": 0.4, "vel_kmh": 45, "seguridad": 0.80},
    "van_electrica_1": {"costo_km": 0.6, "vel_kmh": 50, "seguridad": 0.97},
}

ROUTES = {
    "ruta_norte": {"km": 18, "trafico": 0.7},
    "ruta_centro": {"km": 9, "trafico": 0.9},
    "ruta_perimetral": {"km": 26, "trafico": 0.2},
}


def _calcular_utilidad(vehiculo: str, ruta: str,
                        peso_tiempo: float, peso_costo: float, peso_seguridad: float) -> dict:
    """Combina tiempo, costo y seguridad en un único score de utilidad
    (0 a 1, mayor es mejor). Los pesos son configurables, lo que ilustra
    el trade-off explícito de un agente basado en utilidad."""
    v, r = VEHICLES[vehiculo], ROUTES[ruta]
    tiempo_h = r["km"] / v["vel_kmh"] * (1 + r["trafico"])
    costo = r["km"] * v["costo_km"]

    score_tiempo = max(0.0, 1 - tiempo_h / 2.0)
    score_costo = max(0.0, 1 - costo / 30.0)
    score_seguridad = v["seguridad"]

    utilidad = (peso_tiempo * score_tiempo
                + peso_costo * score_costo
                + peso_seguridad * score_seguridad)

    return {
        "tiempo_horas": round(tiempo_h, 2),
        "costo_estimado": round(costo, 2),
        "seguridad": v["seguridad"],
        "utilidad": round(utilidad, 3),
    }


# --- Tools que percibe/acciona el agente -----------------------------------

@tool
def listar_opciones_envio() -> str:
    """Lista los vehículos y rutas disponibles para un despacho."""
    vehiculos = ", ".join(VEHICLES.keys())
    rutas = ", ".join(ROUTES.keys())
    return f"Vehículos disponibles: {vehiculos}\nRutas disponibles: {rutas}"


@tool
def evaluar_opcion_envio(vehiculo: str, ruta: str,
                          peso_tiempo: float = 0.4,
                          peso_costo: float = 0.35,
                          peso_seguridad: float = 0.25) -> str:
    """Calcula la utilidad (0-1, mayor es mejor) de una combinación
    vehículo+ruta, combinando tiempo, costo y seguridad según los pesos
    dados (deben sumar aprox. 1.0)."""
    if vehiculo not in VEHICLES:
        return f"Vehículo desconocido: {vehiculo}. Opciones: {list(VEHICLES)}"
    if ruta not in ROUTES:
        return f"Ruta desconocida: {ruta}. Opciones: {list(ROUTES)}"
    r = _calcular_utilidad(vehiculo, ruta, peso_tiempo, peso_costo, peso_seguridad)
    return (
        f"{vehiculo} + {ruta} -> tiempo={r['tiempo_horas']}h, "
        f"costo=${r['costo_estimado']}, seguridad={r['seguridad']}, "
        f"UTILIDAD={r['utilidad']}"
    )


# --- Definición del agente ---------------------------------------------------

SYSTEM_PROMPT = """
Eres el planificador de despachos de un almacén. NO te conformas con
encontrar "una" forma de llegar al destino: debes EVALUAR varias
combinaciones de vehículo+ruta usando `evaluar_opcion_envio` y elegir la
de mayor utilidad. Sigue estos pasos:
1. Llama a `listar_opciones_envio` para ver las opciones disponibles.
2. Evalúa AL MENOS 3 combinaciones distintas de vehículo+ruta.
3. Compara las utilidades obtenidas.
4. Recomienda la combinación con mayor utilidad, explicando el trade-off
   (por qué no elegiste la más barata o la más rápida si no maximizaba
   la utilidad total).
Si el usuario da preferencias (por ejemplo "prioriza seguridad"), ajusta
los pesos peso_tiempo/peso_costo/peso_seguridad en consecuencia antes de
evaluar.
"""

agent = create_agent(
    model="ollama:llama3.2",
    tools=[listar_opciones_envio, evaluar_opcion_envio],
    system_prompt=SYSTEM_PROMPT,
)


def elegir_mejor_despacho(instruccion: str) -> str:
    resultado = agent.invoke({"messages": [{"role": "user", "content": instruccion}]})
    return resultado["messages"][-1].content


if __name__ == "__main__":
    while True:
        # "Necesito despachar un pedido urgente pero sin descuidar la seguridad. "
        # "¿Qué vehículo y ruta me recomiendas?"
        instruccion = input("\nIngrese la instrucción de despacho (o 'salir' para terminar): ")
        if instruccion.lower() == "salir":
            break
        print(elegir_mejor_despacho(instruccion))
    
