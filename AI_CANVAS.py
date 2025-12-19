import cv2
import mediapipe as mp
import numpy as np

#initialize webcam
cap=cv2.VideoCapture(0)

#Mediapipe hand model setup
mp_hands=mp.solutions.hands
mp_draws=mp.solutions.drawing_utils
hands=mp_hands.Hands(max_num_hands=1,
                     min_detection_confidence=0.6,
                     min_tracking_confidence=0.6)

#canvas setup
canvas=None
prev_x, prev_y=0,0

#color palette
colors=[ (255,0,255), #purple
         (255,0,0), #blue
         (0,255,0), #green
         (0,255,255), #yellow 
         (0,0,0) #eraser
        ] 
color_names=["PURPLE", "BLUE", "GREEN", "YELLOW", "ERASER"]
current_color=colors[0]

#Detecting fingers up
def fingers_up(hand):
    fingers=[]
    fingers.append(hand.landmark[8].y<hand.landmark[6].y)
    fingers.append(hand.landmark[12].y<hand.landmark[10].y)

# drawing palette on screen
def draw_palette(img):
    h,w,_=img.shape
    box_w=w//len(colors)
    for i,col in enumerate(colors):
        x1=i*box_w
        x2=(i+1)*box_w
        cv2.rectangle(img,(x1,0),(x2,60),col,-1)
        cv2.putText(img, colors_names[i], ...)

# Main program loop
# start webcam read
success, frame=cap.read()
frame=cv2.flip(frame,1)

#initialize canvas
if canvas is None:
    canvas=np.zeros((h,w,3), dtype=np.unit8)

#hand detection
rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
results=hands.process(rgb)
mode="NONE"

# if a hand is detected

for hand in results.multi_hand_landmarks:
    #draw hand skeleton
    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
    # get finger states
    index_up, middle_up= fingers_up(hand)
    # get fingertip coordinates
    x=int(hand.landmark[8].x*w)
    y=int(hand.landmark[8].y*h)
    #mode 1: color selection(index+middle up)
    if index_up and middle_up:
        mode="SELECT"
        prev_x,prev_y=0,0
    if(y<60):
        box_w=w //len(colors)
        idx=x //box_w
        current_color=colors[idx]
        cv2.circle(frame, (x,y), 15, current_color, cv2.FILLED)
    elif(index_up and not middle_up):
        mode="DRAW"
    cv2.circle(frame, (x,y), 10, current_color, cv2.FILLED)
    if(prev_x==0 and prev_y==0):
        prev_x, prev_y=x,y
    thickness=40 if(current_color==(0,0,0)) else 8
    cv2.line(canvas, (prev_x, prev_y), (x,y), current_color, thickness)
    prev_x, prev_y =x,y
    #merge canvas with live camera
    #step-1: convert canvas to grayscale
    gray_canvas=cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    #step-2: create inverse mask
    _, inv=cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)

    #step-3: and-mask on original frame
    inv=cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    frame=cv2.bitwise_and(frame, inv)

    #step-4: or-mark to overlay drawing
    frame=cv2.bitwise_or(frame, canvas)

    #HUD Instructions
    cv2.putText(frame, f"Mode: {mode}", ...)
    cv2.putText(frame, "Index: Draw | Index+Middle: Select Color | C:Clear | Q: Quit", ...)
    if(key==ord('c')):
        canvas=np.zeros(...)
    if(key==ord('q')):
        break

    #cleanup
    cap.release()
    cv2.destroyAllWindows()
