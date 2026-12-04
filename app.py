import os
from threading import Lock

from flask import Flask, request, jsonify
from dotenv import load_dotenv

from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient

from local_agents import get_local_reply

from database import (
    init_db,
    save_message,
    get_history,
    get_all_sessions,
    search_products,
    find_shipping_zone,
    list_all_products,
)

# =====================================================
# CONFIGURACIÓN
# =====================================================

load_dotenv()

app = Flask(__name__, static_folder="static")

# Inicializar SQLite
try:
    init_db()
except Exception:
    app.logger.exception("No fue posible inicializar SQLite")

# Conexión Azure AI Foundry (opcional: permite funcionamiento local sin credenciales)
project = None
foundry_endpoint = os.environ.get("FOUNDRY_PROJECT_ENDPOINT")

if foundry_endpoint:
    try:
        project = AIProjectClient(
            endpoint=foundry_endpoint,
            credential=DefaultAzureCredential()
        )
    except Exception:
        app.logger.exception("No fue posible inicializar Azure AI Foundry")

AGENTS = {
    "agente1": os.environ.get("AGENT_1_NAME", "AsistentedeVentas01"),
    "agente2": os.environ.get("AGENT_2_NAME", "AgentedeInventario01")
}

LOCAL_FALLBACK = (
    os.environ.get("LOCAL_FALLBACK", "true").lower() == "true"
)
USE_AZURE = (
    os.environ.get("USE_AZURE", "false").lower() == "true"
)

# Estado independiente por sesión y agente
_conversations = {}

_conversations_lock = Lock()


def _get_conversation_state(session_id, agent_key):

    with _conversations_lock:

        return _conversations.setdefault(
            (session_id, agent_key),
            {
                "previous_response_id": None,
                "user_questions": [],
                "last_product": None,
                "last_qty": None,
                "last_zone": None,
            }
        )


# =====================================================
# CONSULTAR BASE DE DATOS SQLITE
# =====================================================

def get_sqlite_context(message, state):

    partes = []

    mensaje = message.lower()

    # Buscar productos
    productos = search_products(message)

    # Consulta general de catálogo
    palabras_catalogo = [
        "todos los productos",
        "que productos",
        "qué productos",
        "catalogo",
        "catálogo",
        "inventario completo",
        "lista de productos",
    ]

    if any(p in mensaje for p in palabras_catalogo):
        productos = list_all_products()

    if productos:

        partes.append("PRODUCTOS ENCONTRADOS EN SQLITE:")

        for p in productos[:20]:

            partes.append(f"""
SKU: {p['sku']}
Nombre: {p['nombre']}
Marca: {p['marca']}
Modelo: {p['modelo']}
Categoría: {p['categoria']}
Precio: {p['moneda']} {p['precio_unitario']:.2f}
Stock físico: {p['stock_fisico']}
Stock reservado: {p['stock_reservado']}
Stock disponible: {p['stock_disponible']}
Stock mínimo: {p['stock_minimo']}
Estado: {p['estado']}
Ubicación: {p['ubicacion']}
""")

        # Guardar último producto consultado
        if len(productos) == 1:
            state["last_product"] = productos[0]

    else:

        partes.append(
            "No se encontraron productos coincidentes en SQLite."
        )

    # Buscar zona de envío
    zona = find_shipping_zone(message)

    if zona:

        state["last_zone"] = zona

        partes.append(f"""
INFORMACIÓN DE ENVÍO:

Zona: {zona['zona']}
Tarifa: S/ {zona['tarifa']:.2f}
Envío gratis desde: {zona['gratis_desde']}
Tiempo de entrega: {zona['tiempo_entrega']}
Detalle: {zona['detalle']}
""")

    # Contexto de seguimiento
    elif state.get("last_product") and any(
        palabra in mensaje
        for palabra in [
            "cuanto cuesta",
            "cuánto cuesta",
            "y el precio",
            "y cuanto",
            "y cuánto",
            "ese producto",
            "ese",
            "su stock",
        ]
    ):

        p = state["last_product"]

        partes.append(f"""
PRODUCTO DE LA CONSULTA ANTERIOR:

Nombre: {p['nombre']}
SKU: {p['sku']}
Precio: S/ {p['precio_unitario']:.2f}
Stock disponible: {p['stock_disponible']}
Estado: {p['estado']}
""")

    return "\n".join(partes)


# =====================================================
# INICIO
# =====================================================

@app.get("/")
def inicio():

    return app.send_static_file("index.html")


# =====================================================
# REINICIAR CONVERSACIÓN
# =====================================================

@app.post("/api/reset")
def reset_conversation():

    data = request.get_json(silent=True) or {}

    agent_key = data.get("agent")

    session_id = str(
        data.get("session_id") or "default"
    ).strip() or "default"

    if agent_key not in AGENTS:

        return jsonify({
            "error": "Agente no válido"
        }), 400

    with _conversations_lock:

        _conversations.pop(
            (session_id, agent_key),
            None
        )

    return jsonify({
        "status": "ok"
    })


# =====================================================
# CHAT PRINCIPAL
# =====================================================

@app.post("/api/chat")
def chat():

    data = request.get_json(silent=True) or {}

    agent_key = data.get("agent")

    message = data.get("message")

    session_id = str(
        data.get("session_id") or "default"
    ).strip() or "default"

    if agent_key not in AGENTS:

        return jsonify({
            "error": "Agente no válido"
        }), 400

    if not isinstance(message, str) or not message.strip():

        return jsonify({
            "error": "Mensaje no válido"
        }), 400

    clean_message = message.strip()

    state = _get_conversation_state(
        session_id,
        agent_key
    )

    # Guardar mensaje del usuario
    save_message(
        session_id,
        agent_key,
        "user",
        clean_message
    )

    # Consultar SQLite
    try:

        database_context = get_sqlite_context(
            clean_message,
            state
        )

    except Exception:

        app.logger.exception(
            "Error consultando SQLite"
        )

        database_context = (
            "No fue posible consultar la base de datos. "
            "No inventes información sobre productos o inventario."
        )

    # Preparar mensaje para Azure
    full_message = f"""
Eres el asistente virtual oficial de Yumar Importaciones.

INSTRUCCIONES:

1. Responde siempre en español.
2. Utiliza los datos de SQLite como fuente de información comercial.
3. No inventes productos.
4. No inventes precios.
5. No inventes cantidades de stock.
6. No inventes marcas ni modelos.
7. El stock disponible corresponde al stock físico menos el reservado.
8. Si no encuentras un producto, informa que no aparece en el catálogo.
9. Si preguntan por envíos, utiliza las tarifas proporcionadas.
10. Responde de forma amable, profesional y comercial.
11. No confundas información de otros productos.
12. Si no hay datos suficientes, solicita una aclaración.

INFORMACIÓN RECUPERADA DE SQLITE:

{database_context}

MENSAJE DEL CLIENTE:

{clean_message}

Proporciona una respuesta clara y precisa.
"""

    prior_questions = state.get("user_questions", [])
    history_context = ""
    if prior_questions:
        history_lines = [
            f"{index}. {question}"
            for index, question in enumerate(prior_questions, start=1)
        ]
        history_context = "\nPREGUNTAS ANTERIORES DEL USUARIO:\n" + "\n".join(history_lines)

    full_message = f"""
Eres el asistente virtual oficial de Yumar Importaciones.

INSTRUCCIONES:

1. Responde siempre en español.
2. Utiliza los datos de SQLite como fuente de información comercial.
3. No inventes productos.
4. No inventes precios.
5. No inventes cantidades de stock.
6. No inventes marcas ni modelos.
7. El stock disponible corresponde al stock físico menos el reservado.
8. Si no encuentras un producto, informa que no aparece en el catálogo.
9. Si preguntan por envíos, utiliza las tarifas proporcionadas.
10. Responde de forma amable, profesional y comercial.
11. No confundas información de otros productos.
12. Si no hay datos suficientes, solicita una aclaración.

INFORMACIÓN RECUPERADA DE SQLITE:

{database_context}

MENSAJE DEL CLIENTE:

{clean_message}

{history_context}

Proporciona una respuesta clara y precisa.
"""

    # Consultar Azure AI Foundry
    try:

        if not USE_AZURE:
            reply = get_local_reply(agent_key, clean_message, state)
            save_message(session_id, agent_key, "bot", reply)
            return jsonify({
                "reply": reply,
                "mode": "local_sqlite"
            })

        if project is None:
            raise RuntimeError("Azure AI Foundry no está configurado")

        client = project.get_openai_client(
            agent_name=AGENTS[agent_key]
        )

        kwargs = {
            "input": full_message
        }

        if state.get("previous_response_id"):

            kwargs["previous_response_id"] = (
                state["previous_response_id"]
            )

        response = client.responses.create(
            **kwargs
        )

        state["previous_response_id"] = getattr(
            response,
            "id",
            None
        )

        state.setdefault("user_questions", []).append(clean_message)

        reply = response.output_text or "Sin respuesta"

        # Guardar respuesta
        save_message(
            session_id,
            agent_key,
            "bot",
            reply
        )

        return jsonify({
            "reply": reply,
            "mode": "azure_sqlite"
        })

    except Exception:

        app.logger.exception(
            "Error al consultar Azure AI Foundry"
        )

        # Respuesta local
        if LOCAL_FALLBACK:

            try:

                reply = get_local_reply(
                    agent_key,
                    clean_message,
                    state
                )

                # No repetir el contexto técnico de SQLite en respuestas locales.
                # El motor local ya incluye únicamente los datos necesarios.

                save_message(
                    session_id,
                    agent_key,
                    "bot",
                    reply
                )

                return jsonify({
                    "reply": reply,
                    "mode": "local_sqlite"
                })

            except Exception:

                app.logger.exception(
                    "Error en respuesta local"
                )

        return jsonify({
            "error": "No se pudo consultar el agente"
        }, 502)


# =====================================================
# LISTAR SESIONES
# =====================================================

@app.get("/api/sessions")
def api_sessions():

    agent_key = request.args.get("agent")

    if agent_key not in AGENTS:

        return jsonify({
            "error": "Agente no válido"
        }), 400

    sessions = get_all_sessions(agent_key)

    return jsonify({
        "sessions": sessions
    })


# =====================================================
# HISTORIAL DE CONVERSACIONES
# =====================================================

@app.get("/api/history")
def api_history():

    agent_key = request.args.get("agent")

    session_id = request.args.get(
        "session_id",
        ""
    )

    if agent_key not in AGENTS:

        return jsonify({
            "error": "Agente no válido"
        }), 400

    if not session_id:

        return jsonify({
            "error": "session_id requerido"
        }), 400

    messages = get_history(
        session_id,
        agent_key
    )

    return jsonify({
        "messages": messages
    })


# =====================================================
# EJECUTAR SERVIDOR
# =====================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )