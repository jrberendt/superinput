import cv2
import os
import mediapipe as mp

import time
import threading
from PIL import Image, ImageTk
from tkinter import Label, Button, Tk, PhotoImage

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import hand_landmarker
import mouse
import pyautogui
window = Tk()
window.title("SuperInput Demo")
window.geometry("500x400")
window.configure(bg="#ff2fff")
window.resizable(1, 1)
Label(window, width=400, height = 30,  bg="black").place(x=0, y =320)
ImageLabel = Label(window, width = 500, height= 320, bg = "#4682B4")
ImageLabel.place(x=0, y=0)
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task',
    #running_mode=vision.RunningMode.LIVE_STREAM,
    delegate='GPU')


options = vision.HandLandmarkerOptions(base_options)
detector = hand_landmarker.HandLandmarker.create_from_options(options)
pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=640, height=400, framerate=30/1 ! "
    "nvvidconv ! video/x-raw, format=BGRx ! "
    "videoconvert ! video/x-raw, format=BGR ! "
    "appsink drop=true max-buffers=1 sync=false"
)
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def render():
    def movecursor(x,y):
        mouse.move(x,y)
    def click(x, y):
        mouse.move(x,y)
        pyautogui.click()

    prev_frame = None

    def takephoto():
        print("Hello")
        img = Image.fromarray(prev_frame)
        img.save("music.png")
        os.system("cd audiveris && ./gradlew run --args='-batch ../../music.png -export -output ../' && musicxml2ly music.mxl && lilypond music.ly && evince music.pdf")
    
    TakePhoto_b = Button(window, width = 20, text = "Transpose Image", font = ("Times", 15),bg = "#2F4F4F", relief = 'flat', command=takephoto)
    TakePhoto_b.place(x = 150, y = 360)

    previous_position = [None, None]
    click_timeout = 0
    while True:
        ret, frame = cap.read()
        prev_frame = frame
        frame = cv2.flip(frame, 1)
        h,w,_ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = detector.detect(mp_image)
        if result.hand_landmarks:
            max_landmark = [-1]
            min_landmark = [-1]
            for hand_landmarks in result.hand_landmarks:
                for i in range(len(hand_landmarks)): #landmark in hand_landmarks:
                    landmark = hand_landmarks[i]
                    if max_landmark[0] == -1:
                        max_landmark = [landmark.x, landmark.y, i]
                    elif landmark.y <= max_landmark[1]: #landmark.x >= max_landmark[0] and landmark.y <= max_landmark[1]:
                        max_landmark = [landmark.x, landmark.y, i]
                    if min_landmark[0] == -1:
                        min_landmark = [landmark.x, landmark.y, i]
                    elif landmark.y >= min_landmark[1]: #landmark.x >= max_landmark[0] and landmark.y <= max_landmark[1]:
                        min_landmark = [landmark.x, landmark.y, i]
                    x,y = int(landmark.x * w), int(landmark.y * h)
                    if i == 8 or i == 4:
                        color = [255, 0, 255]
                    else:
                        color = [255, 255, 0]
                    cv2.circle(frame, (x, y), 10, (color[0], color[1], color[2]), -1)
                    #cv2.imshow('index finger tracking', frame)
                
            pos = None
            if max_landmark[2] == 8:
                pos = [int(384*4*max_landmark[0]), int(512*4*max_landmark[1])]
            elif min_landmark[2] == 8:
                pos = [int(384*4*min_landmark[0]), int(512*4*min_landmark[1])]
            if pos and pos[0] >= 0 and pos[1] >= 0:
                if click_timeout < 30:
                    movecursor(pos[0], pos[1])
                    if previous_position[0] and abs(pos[0] - previous_position[0]) <= 20 and abs(pos[1] - previous_position[1]) <= 20:  
                        click_timeout += 1
                    previous_position = [pos[0], pos[1]]
                else:
                    click(pos[0], pos[1])
                    click_timeout = 0
        picture = Image.fromarray(frame)
        picture = picture.resize((500, 400), resample=0)
        picture = ImageTk.PhotoImage(picture)
        ImageLabel.configure(image = picture)
        ImageLabel.photo = picture

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
render_thread = threading.Thread(target=render)
render_thread.daemon = True
render_thread.start()
window.mainloop()
