import cv2


def open_camera(camera_index=2):
    # 建立相機物件，camera_index 預設為 0，通常對應到電腦的內建攝影機
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("無法開啟相機")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("無法讀取影像")
            break

        # 顯示攝影機影像
        cv2.imshow("Camera", frame)

        # 按下 q 鍵退出
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # 釋放資源
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    open_camera()
