import cv2
import numpy as np

# 1. CARGA DINÁMICA DEL VIDEO
cap = cv2.VideoCapture('video para T1 machine learning.mp4')

# Obtener dimensiones reales del video para que los cuadrados se ajusten proporcionalmente
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 2. DEFINICIÓN DE OBJETOS (Ajustados al tamaño del video)
# sq = [x, y, lado]
# Colocamos el rojo a la izquierda y el azul a la derecha proporcionalmente
sq_red = [int(width * 0.1), int(height * 0.2), int(width * 0.12)]
sq_red2 = [int(width * 0.1), int(height * 0.6), int(width * 0.12)]
sq_blue = [int(width * 0.7), int(height * 0.35), int(width * 0.18)]

grabbed1 = False  # Estado de "agarrado" para el arrastre del cuadrado 1
grabbed2 = False  # Estado de "agarrado" para el arrastre del cuadrado 2
locked1 = False   # Estado "fijo" para el cuadrado 1
locked2 = False   # Estado "fijo" para el cuadrado 2
success_achieved = False # Estado de éxito alcanzado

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
                if not grabbed1 and not grabbed2:
                    dist1 = float('inf')
                    dist2 = float('inf')

                    center1_x = sq_red[0] + sq_red[2] // 2
                    center1_y = sq_red[1] + sq_red[2] // 2
                    if not locked1 and (sq_red[0] < cx < sq_red[0] + sq_red[2] and sq_red[1] < cy < sq_red[1] + sq_red[2]):
                        dist1 = (cx - center1_x)**2 + (cy - center1_y)**2

                    center2_x = sq_red2[0] + sq_red2[2] // 2
                    center2_y = sq_red2[1] + sq_red2[2] // 2
                    if not locked2 and (sq_red2[0] < cx < sq_red2[0] + sq_red2[2] and sq_red2[1] < cy < sq_red2[1] + sq_red2[2]):
                        dist2 = (cx - center2_x)**2 + (cy - center2_y)**2

                    if dist1 < float('inf') or dist2 < float('inf'):
                        if dist1 <= dist2:
                            grabbed1 = True
                        else:
                            grabbed2 = True

                # ARRASTRE: El cuadro sigue el movimiento del centro de la mano
                if grabbed1:
                    sq_red[0] = cx - sq_red[2] // 2
                    sq_red[1] = cy - sq_red[2] // 2
                elif grabbed2:
                    sq_red2[0] = cx - sq_red2[2] // 2
                    sq_red2[1] = cy - sq_red2[2] // 2

    # 4. CONDICIÓN DE ÉXITO (Manejo de tipo pinza logrado)
    # Comprobamos si el centro de los cuadros rojos está dentro del área azul
    # Verificamos si los cuadrados rojos intersectan con el cuadrado azul
    # con solo tocar el área (overlap)
    is_inside1 = (sq_red[0] <= sq_blue[0] + sq_blue[2] and
                  sq_red[0] + sq_red[2] >= sq_blue[0] and
                  sq_red[1] <= sq_blue[1] + sq_blue[2] and
                  sq_red[1] + sq_red[2] >= sq_blue[1])

    is_inside2 = (sq_red2[0] <= sq_blue[0] + sq_blue[2] and
                  sq_red2[0] + sq_red2[2] >= sq_blue[0] and
                  sq_red2[1] <= sq_blue[1] + sq_blue[2] and
                  sq_red2[1] + sq_red2[2] >= sq_blue[1])

    if is_inside1 and not locked1:
        grabbed1 = False
        locked1 = True
        # Acomodar al centro del cuadrado azul
        sq_red[0] = sq_blue[0] + (sq_blue[2] - sq_red[2]) // 2
        sq_red[1] = sq_blue[1] + (sq_blue[2] - sq_red[2]) // 2

    if is_inside2 and not locked2:
        grabbed2 = False
        locked2 = True
        # Acomodar al centro del cuadrado azul
        sq_red2[0] = sq_blue[0] + (sq_blue[2] - sq_red2[2]) // 2
        sq_red2[1] = sq_blue[1] + (sq_blue[2] - sq_red2[2]) // 2

    is_inside = locked1 and locked2

       # 5. DIBUJO DE INTERFAZ Y MENSAJE DE ÉXITO
    # Cuadrado Meta (Azul que cambia a verde al completar)
    color_meta = (0, 255, 0) if is_inside else (255, 0, 0)
    cv2.rectangle(frame, (sq_blue[0], sq_blue[1]), 
                  (sq_blue[0] + sq_blue[2], sq_blue[1] + sq_blue[2]), color_meta, 3)

    # Cuadrado Móvil 1 (Rojo)
    cv2.rectangle(frame, (sq_red[0], sq_red[1]), 
                  (sq_red[0] + sq_red[2], sq_red[1] + sq_red[2]), (0, 0, 255), -1)

    # Cuadrado Móvil 2 (Rojo)
    cv2.rectangle(frame, (sq_red2[0], sq_red2[1]),
                  (sq_red2[0] + sq_red2[2], sq_red2[1] + sq_red2[2]), (0, 0, 255), -1)

    if is_inside and not success_achieved:
        success_achieved = True

    if success_achieved:
        # --- CUADRO NEGRO PARA EL TEXTO AL CENTRO ---
        # cv2.rectangle(imagen, (x1, y1), (x2, y2), color, grosor)
        cv2.rectangle(frame, (width//2 - 300, height//2 - 50), (width//2 + 300, height//2 + 50), (0, 0, 0), -1)
        
        # TEXTO ENCIMA DEL CUADRO
        cv2.putText(frame, "EXITO: EJERCICIO COMPLETADO", (width//2 - 280, height//2 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        cv2.imshow("UPN - Terapia de Mano (Ejercicio 01)", frame)

        # Congelar el video esperando que el usuario presione 'Esc'
        while True:
            if cv2.waitKey(33) & 0xFF == 27:
                break
        break # Salir del bucle principal del video
    else:
        cv2.imshow("UPN - Terapia de Mano (Ejercicio 01)", frame)

        # Presionar 'Esc' para cerrar
        if cv2.waitKey(33) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()