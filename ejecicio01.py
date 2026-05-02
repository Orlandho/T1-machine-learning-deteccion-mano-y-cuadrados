import cv2
import numpy as np

# 1. CARGA DINÁMICA DEL VIDEO
cap = cv2.VideoCapture('ejercicio01.mp4')

# Obtener dimensiones reales del video para que los cuadrados se ajusten proporcionalmente
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 2. DEFINICIÓN DE OBJETOS (Ajustados al tamaño del video)
# sq = [x, y, lado]
# Colocamos el rojo a la izquierda y el azul a la derecha proporcionalmente
sq_red = [int(width * 0.1), int(height * 0.4), int(width * 0.12)] 
sq_blue = [int(width * 0.7), int(height * 0.35), int(width * 0.18)]

grabbed = False  # Estado de "agarrado" para el arrastre

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Bucle para previsualizar
        continue

    # 3. PROCESAMIENTO DE IMAGEN (Visión Computacional)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Rango para detectar el color de la piel (puedes ajustarlo según la luz del video)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Limpieza de ruido en la máscara
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Detectar el contorno más grande (la mano del paciente)
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) > 2500:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"]) # Centro X de la mano
                cy = int(M["m01"] / M["m00"]) # Centro Y de la mano

                # LÓGICA DE AGARRE: Si la mano toca el cuadro, se activa el arrastre
                if (sq_red[0] < cx < sq_red[0] + sq_red[2] and 
                    sq_red[1] < cy < sq_red[1] + sq_red[2]):
                    grabbed = True
                
                # ARRASTRE: El cuadro sigue el movimiento del centro de la mano
                if grabbed:
                    sq_red[0] = cx - sq_red[2] // 2
                    sq_red[1] = cy - sq_red[2] // 2

    # 4. CONDICIÓN DE ÉXITO (Manejo de tipo pinza logrado)
    # Comprobamos si el centro del cuadro rojo está dentro del área azul
    center_rx = sq_red[0] + sq_red[2] // 2
    center_ry = sq_red[1] + sq_red[2] // 2
    
    is_inside = (sq_blue[0] < center_rx < sq_blue[0] + sq_blue[2] and
                 sq_blue[1] < center_ry < sq_blue[1] + sq_blue[2])

       # 5. DIBUJO DE INTERFAZ Y MENSAJE DE ÉXITO
    # Cuadrado Meta (Azul que cambia a verde al completar)
    color_meta = (0, 255, 0) if is_inside else (255, 0, 0)
    cv2.rectangle(frame, (sq_blue[0], sq_blue[1]), 
                  (sq_blue[0] + sq_blue[2], sq_blue[1] + sq_blue[2]), color_meta, 3)

    # Cuadrado Móvil (Rojo)
    cv2.rectangle(frame, (sq_red[0], sq_red[1]), 
                  (sq_red[0] + sq_red[2], sq_red[1] + sq_red[2]), (0, 0, 255), -1)

    if is_inside:
        # --- CUADRO NEGRO PARA EL TEXTO ---
        # cv2.rectangle(imagen, (x1, y1), (x2, y2), color, grosor)
        cv2.rectangle(frame, (40, 25), (570, 75), (0, 0, 0), -1)
        
        # TEXTO ENCIMA DEL CUADRO
        cv2.putText(frame, "EXITO: EJERCICIO COMPLETADO", (50, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
        
        grabbed = False # Soltar automáticamente al llegar a la meta

    cv2.imshow("UPN - Terapia de Mano (Ejercicio 01)", frame)
    
    # Presionar 'Esc' para cerrar
    if cv2.waitKey(33) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()