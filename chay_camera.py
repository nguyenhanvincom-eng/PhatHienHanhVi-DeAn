# chay_camera.py - Chay phat hien hanh vi truc tiep tu camera tren may cau hinh yeu
#
#   pip install ultralytics onnxruntime
#   V1 (1 model):  python chay_camera.py --model best.onnx --source 0 --ban ban.json --nguong 600
#   V2 (2 tang):   python chay_camera.py --model nguoi.onnx --model-phone phone.onnx --source 0 --ban ban.json --nguong 600 --phone-moi-n 3
#
# --source: 0 = webcam, hoac link RTSP camera IP (rtsp://user:pass@ip:554/...), hoac file video
# Phim Q de thoat. Canh bao ghi vao canh_bao_log.csv.

import argparse
import csv
import json
import os
import time

import cv2
from ultralytics import YOLO

import hanhvi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="best.onnx", help="V1: model person+phone | V2: model tim nguoi (tang 1)")
    ap.add_argument("--model-phone", default=None, help="V2: model dien thoai chay tren anh cat tung nguoi (tang 2)")
    ap.add_argument("--model-vat", default="yolo11s.pt", help="V2: YOLO goc cung quyet dinh voi model dien thoai (tu tai lan dau)")
    ap.add_argument("--phone-imgsz", type=int, default=320)
    ap.add_argument("--phone-conf", type=float, default=0.5)
    ap.add_argument("--phone-moi-n", type=int, default=3, help="V2: chay tang 2 moi N frame xu ly")
    ap.add_argument("--source", default="0")
    ap.add_argument("--ban", default="ban.json", help="file JSON: ten_ban -> [x1, y1, x2, y2]")
    ap.add_argument("--nguong", type=float, default=600, help="giay keo dai truoc khi canh bao (thu: 3)")
    ap.add_argument("--nguoi-tu-tap", type=int, default=3)
    ap.add_argument("--he-so-gan", type=float, default=1.0)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--bo-frame", type=int, default=1, help="xu ly 1 tren N frame cho may yeu")
    ap.add_argument("--khong-hien", action="store_true", help="khong mo cua so hinh (chay nen)")
    ap.add_argument("--khong-reid", action="store_true", help="dung ByteTrack thay BoT-SORT ReID (nhe hon, de doi ID hon)")
    a = ap.parse_args()

    ds_ban = {}
    if os.path.exists(a.ban):
        ds_ban = {k: tuple(v) for k, v in json.load(open(a.ban, encoding="utf-8")).items()}
    print("So ban khai bao:", len(ds_ban))

    tracker = "bytetrack.yaml" if a.khong_reid else hanhvi.tao_tracker_reid("botsort_reid.yaml")
    model = YOLO(a.model, task="detect")
    model_phone = YOLO(a.model_phone, task="detect") if a.model_phone else None
    model_vat = YOLO(a.model_vat, task="detect") if a.model_phone else None    # YOLO goc: cung quyet dinh voi model phone (chon_phone)
    gs = hanhvi.GiamSatHanhVi(ds_ban, nguong_giay=a.nguong, nguoi_tu_tap=a.nguoi_tu_tap, he_so_gan=a.he_so_gan)
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)

    log_moi = not os.path.exists("canh_bao_log.csv")
    f_log = open("canh_bao_log.csv", "a", newline="", encoding="utf-8")
    ghi = csv.writer(f_log)
    if log_moi:
        ghi.writerow(["thoi_gian", "canh_bao"])

    da_bao = set()      # moi canh bao chi ghi log 1 lan cho den khi hanh vi ket thuc
    i, t0, phones = 0, time.time(), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % a.bo_frame:
            continue
        t = time.time() - t0      # camera that: dung gio he thong
        if model_phone is None:
            r = model.track(frame, persist=True, tracker=tracker, conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
            persons, phones = hanhvi.tach_ket_qua(r)
        else:
            r = model.track(frame, persist=True, tracker=tracker, classes=[0], conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
            persons, _ = hanhvi.tach_ket_qua(r)
            if (i // a.bo_frame) % a.phone_moi_n == 0:
                phones = hanhvi.tim_phone_trong_nguoi(model_phone, frame, persons, imgsz=a.phone_imgsz, conf=a.phone_conf,
                                                      model_vat=model_vat)
        kq = gs.cap_nhat(t, persons, phones)

        # Khoa canh bao = noi dung bo phan so giay, de khong ghi lap moi frame
        khoa_hien_tai = {cb.rsplit(" ", 1)[0] for cb in kq["canh_bao"]}
        for cb in kq["canh_bao"]:
            if cb.rsplit(" ", 1)[0] not in da_bao:
                ghi.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), cb])
                f_log.flush()
                print("CANH BAO:", cb)
        da_bao = khoa_hien_tai

        if not a.khong_hien:
            cv2.imshow("Phat hien hanh vi", hanhvi.ve_len_khung(frame, persons, phones, kq, ds_ban))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    f_log.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
