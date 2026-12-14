from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent.parent

caminho_video = BASE_DIR / "data" / "rua.mp4"

if not caminho_video.exists():
    raise FileNotFoundError(f"Arquivo não encontrado em: {caminho_video}")

rastreador = cv2.TrackerCSRT_create()
video = cv2.VideoCapture(str(caminho_video))

if not video.isOpened():
    raise RuntimeError("Erro ao abrir o vídeo.")

ok, frame = video.read()
if not ok or frame is None:
    raise RuntimeError("Não foi possível ler o primeiro frame do vídeo.")
bbox = cv2.selectROI(frame)

ok = rastreador.init(frame, bbox)

while True:
    ok, frame = video.read()
    if not ok:
        break

    ok, bbox = rastreador.update(frame)

    if ok:
        (x, y, w, h) = [int(v) for v in bbox]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2, 1)
    else:
        cv2.putText(
            frame,
            "Falha no rastreamento",
            (100, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            2,
        )
    cv2.imshow("Rastreando", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
