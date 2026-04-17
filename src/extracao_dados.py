import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# --- FUNÇÃO MÁGICA DE EXTRAÇÃO ---
def extract_keypoints(results):
    # Pega os pontos da mão direita. Se não houver mão na tela, preenche com 63 zeros.
    if results.right_hand_landmarks:
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
    else:
        rh = np.zeros(21 * 3) # 21 pontos * 3 coordenadas (X,Y,Z)
        
    # Pega os pontos da mão esquerda
    if results.left_hand_landmarks:
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
    else:
        lh = np.zeros(21 * 3)

    # Junta as duas mãos em uma lista única (Array de 126 números)
    return np.concatenate([lh, rh])
# ---------------------------------

def main():
    cap = cv2.VideoCapture(0)

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Desenha os pontos nas mãos para você ver
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            # --- EXTRAINDO OS NÚMEROS EM TEMPO REAL ---
            keypoints = extract_keypoints(results)
            
            # Imprime no terminal o tamanho e os primeiros valores
            print(f"Total de números: {len(keypoints)} | Coordenadas Iniciais: {keypoints[:3]}")

            cv2.imshow('Tradutor de Libras - Extracao de Dados', image)

            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()