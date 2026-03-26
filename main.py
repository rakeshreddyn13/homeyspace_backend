from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

    edges = cv2.Canny(img, 50, 150)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi/180, 100,
        minLineLength=50, maxLineGap=10
    )

    result = []

    if lines is not None:
        for line in lines[:50]:
            x1, y1, x2, y2 = line[0]
            result.append([int(x1), int(y1), int(x2), int(y2)])

    return {"walls": result}