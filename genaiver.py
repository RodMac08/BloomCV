import argparse
import time
from datetime import datetime
import cv2
import json
from ultralytics import YOLO 
from google import genai
from google.genai import types
from PIL import Image
import numpy as np

import gspread
from oauth2client.service_account import ServiceAccountCredentials
import random
import string



GEMINI_API_KEY = "AIzaSyBylAOevWG-5S4gtyxfQxDyMbJOYc4Xj7M"

try:
    GEMINI_CLIENT = genai.Client(api_key=GEMINI_API_KEY)
    print("Cliente Gemini inicializado correctamente.")
except Exception as e:
    print(f"[ERROR GEMINI] No se pudo inicializar el cliente de Gemini. Error: {e}")
    GEMINI_CLIENT = None

INVENTORY_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "expiration_date": types.Schema(
            type=types.Type.STRING,
            description="La fecha de caducidad del producto principal en 'DD-MM-AAAA', o 'NO DATE'."
        ),
        "items_count": types.Schema(
            type=types.Type.ARRAY,
            description="Lista de categorías de objetos distintos y su conteo.",
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "category": types.Schema(type=types.Type.STRING, description="ej. 'snack', 'lata', 'botella'"),
                    "count": types.Schema(type=types.Type.INTEGER, description="El número de items en esta categoría.")
                },
                required=["category", "count"]
            )
        )
    },
    required=["expiration_date", "items_count"]
)




def generate_container_id(origin="TRC", destination="MTY"):
    """
    Genera un ID de contenedor con el formato ORIGEN(3)-DESTINO(3)-DIGITOS(4).
    Ejemplo: TRCMTY1234. Usa TRC y MTY como códigos por defecto.
    """
    random_digits = ''.join(random.choices(string.digits, k=4))
    
    origin_code = origin.upper()
    destination_code = destination.upper()
    
    return f"{origin_code}{destination_code}{random_digits}"



def analyze_inventory_gemini(frame, current_date_str, debug=False):
    """
    Analiza la imagen completa usando Gemini con el contexto de catering de aviación 
    para contar objetos y extraer la fecha.
    """
    if GEMINI_CLIENT is None:
        return None, "ERROR DE API", False
        
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    
    prompt = (
        "Eres un experto en auditoría de inventario de catering de aviación. Analiza la imagen de un carrito o bandeja. "
        "1. Cuenta e identifica los siguientes artículos de inventario: snacks (galleta, dulce), refresco en lata, bebida en botella, cubrebocas, guantes, bolsa de basura, taza, servilleta, cubiertos. "
        "Identifica también cualquier objeto de inventario que no esté en esta lista. "
        "2. Identifica la fecha de caducidad o consumo preferente en el producto principal y formatéala. "
        "Si solo encuentras MES y AÑO (ej. AGO 2026), asume el día '01'. "
        "Devuelve la respuesta estrictamente en el formato JSON proporcionado."
    )
    
    try:
        response = GEMINI_CLIENT.models.generate_content(
            model='gemini-2.5-flash',
            contents=[prompt, pil_image],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=INVENTORY_SCHEMA
            )
        )
        
        data = json.loads(response.text)
        
        date_text = data.get('expiration_date', 'NO DATE')
        is_expired = False
        display_date = date_text
        
        if date_text not in ["NO DATE", "NO DATE."]:
            try:
                parsed_date = datetime.strptime(date_text, "%d-%m-%Y")
                current_date = datetime.strptime(current_date_str, "%d-%m-%Y")
                is_expired = parsed_date.date() <= current_date.date()
                display_date = parsed_date.strftime("%d-%b-%Y").upper()
            except ValueError:
                display_date = f"GMN formato inesperado: {date_text}"

        return data, display_date, is_expired
        
    except Exception as e:
        if debug:
            print(f"   [Gemini API/JSON Error] {e}")
        return None, f"Error de GMN: {e}", False


def export_to_google_sheet(data):
    """
    Conecta a Google Sheets y exporta los datos respetando las columnas:
    Hora de Registro | ID del Contenedor | Producto
    Los datos se agregan automáticamente a partir de la primera fila vacía (A2, B2, C2...).
    """
    
    SHEET_NAME = "Prueba HackMTY"
    
    try:
        scope = [
            "https://spreadsheets.google.com/feeds",
            "https://www.googleapis.com/auth/drive"
        ]
        creds = ServiceAccountCredentials.from_json_keyfile_name('credentials.json', scope)
        client = gspread.authorize(creds)

        sheet = client.open(SHEET_NAME).sheet1 
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        container_id = generate_container_id()
        expiration_date = data.get('expiration_date', 'N/A')
        
        item_summary = ", ".join([f"{item['count']}x {item['category']}" for item in data.get('items_count', [])])
        
        product_description = f"[CAD: {expiration_date}] - {item_summary}"
        
        inventory_row = [
            timestamp,              
            container_id,          
            product_description    
        ]

        sheet.append_row(inventory_row)
        
        print("\n--- EXPORTACIÓN A GOOGLE SHEETS COMPLETADA ---")
        print(f"ID generado: {container_id}")
        print(f"Datos exportados a '{SHEET_NAME}': {inventory_row}")
        print("----------------------------------------------------------")

    except gspread.exceptions.SpreadsheetNotFound:
        print(f"\n[ERROR GSPREAD] Hoja de cálculo '{SHEET_NAME}' no encontrada. Verifica el nombre.")
    except Exception as e:
        print(f"\n[ERROR GSPREAD] No se pudo exportar a Google Sheets. Error: {e}")
        print("Asegúrate de que 'credentials.json' existe y tiene permisos de Editor.")



def parse_arguments():
    p = argparse.ArgumentParser(description="Auditoría de Inventario con Gemini y ESP32-CAM (Modo Captura)")
    p.add_argument("--url", required=True, help="URL del stream MJPEG (ej: http://192.168.1.10/mjpeg/1)")
    p.add_argument("--model", default="yolov8n.pt", help="Ruta al modelo YOLOv8 (no se usa, solo por estructura)")
    p.add_argument("--conf", type=float, default=0.35, help="Umbral de confianza")
    p.add_argument("--save", action="store_true", help="Guardar resultados en disco")
    p.add_argument("--show", action="store_true", help="Mostrar resultados en pantalla")
    p.add_argument("--max-w",type=int, default=640, help="Ancho máximo del frame")
    p.add_argument("--reconnect", type=int, default=3, help="Intentos de reconexión")
    return p.parse_args()

def open_capture(url: str):
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap

def draw_info(frame, inventory_data, display_date, is_expired, fps):
    """Dibuja los resultados del análisis en el frame."""
    
    status = "VIGENTE"
    color = (0, 255, 0)
    if is_expired:
        status = "EXPIRADO"
        color = (0, 0, 255)
    elif display_date.startswith("Error") or display_date.startswith("NO DATE"):
        status = "FALLO/NO DETECTADO"
        color = (0, 165, 255)

    cv2.putText(frame, f"CADUCIDAD: {display_date}", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"ESTADO: {status}", (8, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    y_offset = 120
    if inventory_data and 'items_count' in inventory_data:
        cv2.putText(frame, "INVENTARIO CONTADO:", (8, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        y_offset += 30
        for item in inventory_data.get('items_count', []):
             text = f"{item['count']} x {item['category']}"
             cv2.putText(frame, text, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
             y_offset += 25
             
    cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 80, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "Presiona [ESPACIO] para capturar", (8, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def main():
    args = parse_arguments()
    
    try:
        model = YOLO(args.model)
    except Exception as e:
        print(f"[WARN] No se cargó YOLO. El análisis es 100% Gemini VLM.")
    
        
    current_date_ref = datetime.now().strftime("%d-%m-%Y")
    print(f"Fecha de Referencia (Hoy): {current_date_ref}")

    cap = open_capture(args.url)
    if not cap.isOpened():
        print(f"[ERROR] Error al abrir el stream en: {args.url}")
        return
    
    writer = None
    prev_time = time.time()
    fps = 0.0
    reconnect_left = args.reconnect
    
    processing_mode = False 
    last_processed_frame = None 
    last_analysis_data = None
    last_display_date = "Esperando captura"
    last_is_expired = False
    
    print(f"Iniciando procesamiento. Presiona [ESPACIO] para CAPTURAR, ANALIZAR y EXPORTAR. 'q' o ESC para salir.")

    while True:
        ok, frame = cap.read()
        
        if not ok or frame is None:
            print("[WARN] Frame nulo. Intentando reconectar...")
            cap.release()
            time.sleep(0.7)
            cap = open_capture(args.url)
            if not cap.isOpened():
                reconnect_left -= 1
                if reconnect_left < 0:
                    print("[ERROR] No se pudo reconectar al stream.")
                    break
                continue
            reconnect_left = args.reconnect
            continue 

        if args.max_w > 0 and frame.shape[1] > args.max_w:
            h = int(frame.shape[0] * (args.max_w / frame.shape[1]))
            frame = cv2.resize(frame, (args.max_w, h), interpolation=cv2.INTER_AREA)

        annotated = frame.copy()
        
        if processing_mode:
            if last_processed_frame is not None:
                print("\n--- INICIANDO ANÁLISIS VLM DE INVENTARIO (Vía Gemini) ---")
                
                inventory_data, date_text, is_expired = analyze_inventory_gemini(
                    last_processed_frame, current_date_ref, debug=True 
                )
                
                last_analysis_data = inventory_data
                last_display_date = date_text
                last_is_expired = is_expired

                if inventory_data:
                    export_to_google_sheet(inventory_data)

                processing_mode = False 
                last_processed_frame = None 
                print("--- ANÁLISIS Y EXPORTACIÓN FINALIZADA ---")

        draw_info(annotated, last_analysis_data, last_display_date, last_is_expired, fps)
        
        now = time.time()
        fps = fps * 0.9 + (1.0 / max(1e-6, now - prev_time)) * 0.1
        prev_time = now
        
        if args.show:
            cv2.imshow("Auditoria de Inventario (ESP32-CAM)", annotated)
            key = cv2.waitKey(1) & 0xFF
            
            if key == 32:
                if not processing_mode:
                    last_processed_frame = frame.copy()
                    processing_mode = True
            
            if key in (27, ord('q')):
                break
                
    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print("Aplicación finalizada.")

if __name__ == "__main__":
    main()