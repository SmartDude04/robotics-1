from part_5.dofbot_cam import take_photo
import time 

def main() -> None:
    for _ in range(10):
        time.sleep(0.5)
        photo_path = take_photo()

if __name__ == "__main__":
    main()
