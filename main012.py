import cv2
import os
import mss
import numpy as np
import time
import pyautogui
import keyboard

orders = []
confirmed_orders = []
orders_seen = 0 
last_order = None
miss_count = 0

def load_template_from_file(file_path):
    if not os.path.exists(file_path):
        print(f"[Error] File not found: {file_path}")
        return None

    img = cv2.imread(file_path)
    if img is None:
        print(f"[Warning] Could not load: {file_path}")
    return img

def load_templates_from_folder(folder_path):
    templates = []
    if not os.path.exists(folder_path):
        print(f"[Error] Folder not found: {folder_path}")
        return templates

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            template = load_template_from_file(file_path)
            if template is not None:
                templates.append((filename, template))
    return templates

def detect_templates(
    templates, 
    threshold=0.012, 
    mode="color", 
    match_method=cv2.TM_SQDIFF_NORMED, 
    debug=False,
    update_orders=True
):
    global orders_seen, orders, last_order, miss_count
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        screenshot = np.array(sct.grab(monitor))
        screen_bgr = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

    if mode == "gray":
        screen_proc = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
    elif mode == "color":
        screen_proc = screen_bgr.copy()
    else:
        raise ValueError(f"[Error] Unsupported mode: {mode}")

    if debug:
        os.makedirs("debug", exist_ok=True)

    matches = []
    for filename, template in templates:
        if mode == "gray":
            template_proc = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        elif mode == "color":
            template_proc = template.copy()
        else:
            continue

        result = cv2.matchTemplate(screen_proc, template_proc, match_method)
        h, w = template_proc.shape[:2]

        min_val, _, min_loc, _ = cv2.minMaxLoc(result)
        match_val = min_val
        match_loc = min_loc
        is_match = match_val <= threshold

        if debug:
            cv2.imwrite("debug/screenshot.png", screen_bgr)
            cv2.imwrite(f"debug/template_{filename}.png", template_proc)
            heatmap_display = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            cv2.imwrite("debug/heatmap.png", heatmap_display)

        if is_match:
            print(f"[MATCH] Template '{filename}' - Score: {match_val:.4f} at {match_loc}")
            if update_orders:
                orders.append(match_loc)
                top_left = match_loc
                bottom_right = (top_left[0] + w, top_left[1] + h)
                cv2.rectangle(screen_bgr, top_left, bottom_right, (0, 255, 0), 2)
            matches.append(match_loc)
            miss_count = 0
        else:
            print(f"[NO MATCH] Template '{filename}' - Score: {match_val:.4f}")
            miss_count += 1

    return matches

def detect_pizza_oven():
    pizza_oven_folder = 'Images/Oven'
    templates = load_templates_from_folder(pizza_oven_folder)
    if not templates:
        print("[Error] No templates loaded from folder.")
        return None
    matches = detect_templates(templates, threshold=0.012, debug=False, update_orders=False, match_method=cv2.TM_SQDIFF_NORMED, mode="color")
    if matches:
        return matches[0]
    return None

pizza_folder = 'Images/Orders'
templates = load_templates_from_folder(pizza_folder)

def detect_order():
    global templates
    detect_templates(templates, threshold=0.012, debug=False, update_orders=True, match_method=cv2.TM_SQDIFF_NORMED, mode="color")

def serve_order():
    global pizza_loc
    pyautogui.click(pizza_loc[0] + 50, pizza_loc[1] + 50)
    for order in confirmed_orders:
        if keyboard.is_pressed('q'):
            print("[INFO] Quit signal received. Shutting down...")
            break
        x, y = order
        pyautogui.click(x + 100, y + 200)
        time.sleep(0.1)

pizza_loc = None

def main():
    global orders_seen, orders, last_order, pizza_loc, miss_count, confirmed_orders

    while pizza_loc is None:
        print("[INFO] Waiting for pizza oven to be detected...")
        pizza_loc = detect_pizza_oven()
    print(f"[INFO] Pizza oven detected at {pizza_loc}")

    while True:
        while miss_count < 20:
            if keyboard.is_pressed('q'):
                print("[INFO] Quit signal received. Shutting down...")
                return
            detect_order()
        print("No more orders detected")
        confirmed_orders.append(orders[-1])
        print(f"[INFO] Serving {len(confirmed_orders)} orders. {confirmed_orders}")
        serve_order()
        time.sleep(0.5)
        miss_count = 0

if __name__ == "__main__":
    main()
