# hanhvi.py - Logic phat hien 3 hanh vi tu ket qua YOLO (dung chung cho Colab va may chay camera)
# Khong phu thuoc ultralytics: chi nhan danh sach box, nen test duoc doc lap.
#
# 1. Dung dien thoai : box "phone" nam trong vung box "person"  -> tinh gio theo ban (hoac track_id neu dang di lai)
# 2. Roi vi tri       : vung ban (ROI) khong co nguoi nao        -> tinh gio theo tung ban
# 3. Tu tap           : nhom >= NGUOI_TU_TAP nguoi dung gan nhau -> tinh gio cho ca phong

import math
from collections import deque


class BoDem:
    """Dem thoi gian mot hanh vi keo dai, cho phep mat dau ngan (YOLO bo sot vai frame)."""

    def __init__(self, nguong_giay, an_han_giay=2.0):
        self.nguong = nguong_giay
        self.an_han = an_han_giay
        self.bat_dau = None
        self.lan_cuoi_thay = None

    def cap_nhat(self, dang_xay_ra, t):
        if dang_xay_ra:
            if self.bat_dau is None:
                self.bat_dau = t
            self.lan_cuoi_thay = t
        elif self.lan_cuoi_thay is not None and t - self.lan_cuoi_thay > self.an_han:
            self.bat_dau = None
            self.lan_cuoi_thay = None
        return self.thoi_gian(t)

    def thoi_gian(self, t):
        return 0.0 if self.bat_dau is None else t - self.bat_dau

    def canh_bao(self, t):
        return self.bat_dau is not None and self.thoi_gian(t) >= self.nguong


def tam(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def phone_thuoc_nguoi(phone_box, person_box, mo_rong=0.15):
    """Tam dien thoai nam trong box nguoi (noi rong 15% vi tay cam dien thoai hay chia ra ngoai)."""
    x1, y1, x2, y2 = person_box
    dx, dy = (x2 - x1) * mo_rong, (y2 - y1) * mo_rong
    cx, cy = tam(phone_box)
    return x1 - dx <= cx <= x2 + dx and y1 - dy <= cy <= y2 + dy


def ty_le_trong_ban(person_box, ban_box):
    """Ty le dien tich box nguoi nam trong vung ban (0-1). >= 0.3 thi tinh la nguoi ngoi o ban."""
    ax1, ay1, ax2, ay2 = person_box
    bx1, by1, bx2, by2 = ban_box
    w = max(0, min(ax2, bx2) - max(ax1, bx1))
    h = max(0, min(ay2, by2) - max(ay1, by1))
    return w * h / max(1e-6, (ax2 - ax1) * (ay2 - ay1))


def ghep_ban_nguoi(ds_ban, boxes):
    """Ghep moi ban voi 1 nguoi va moi nguoi voi 1 ban (vung ban chong nhau thi 1 nguoi khong bi tinh 2 ban).
    Uu tien cap trung khop nhat (IoU); chi xet nguoi co >= 30% box nam trong vung ban. Tra ve {ten_ban: so thu tu nguoi}."""
    cap = []
    for ten, ban in ds_ban.items():
        s_ban = (ban[2] - ban[0]) * (ban[3] - ban[1])
        for i, b in enumerate(boxes):
            tl = ty_le_trong_ban(b, ban)
            if tl >= 0.3:
                s = (b[2] - b[0]) * (b[3] - b[1])
                cap.append((tl * s / max(1e-6, s + s_ban - tl * s), ten, i))
    ghep, da_dung = {}, set()
    for _, ten, i in sorted(cap, key=lambda c: -c[0]):
        if ten not in ghep and i not in da_dung:
            ghep[ten] = i
            da_dung.add(i)
    return ghep


def tim_nhom(person_boxes, he_so_gan=1.0):
    """Gom nguoi thanh nhom: 2 nguoi 'gan' khi khoang cach tam < he_so_gan * chieu cao box trung binh.
    Dung chieu cao box lam thuoc do de khong phu thuoc do phan giai/khoang cach camera.
    2 nguoi co chieu cao box chenh tren 2 lan (nguoi dung gan, nguoi o xa camera) -> khong tinh la gan."""
    n = len(person_boxes)
    cha = list(range(n))

    def goc(i):
        while cha[i] != i:
            cha[i] = cha[cha[i]]
            i = cha[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            (xi, yi), (xj, yj) = tam(person_boxes[i]), tam(person_boxes[j])
            hi = person_boxes[i][3] - person_boxes[i][1]
            hj = person_boxes[j][3] - person_boxes[j][1]
            if min(hi, hj) >= 0.5 * max(hi, hj) and math.hypot(xi - xj, yi - yj) < he_so_gan * (hi + hj) / 2:
                cha[goc(i)] = goc(j)

    nhom = {}
    for i in range(n):
        nhom.setdefault(goc(i), []).append(i)
    return list(nhom.values())


class GiamSatHanhVi:
    def __init__(self, ds_ban, nguong_giay=3.0, nguoi_tu_tap=3, he_so_gan=1.0, an_han_giay=2.0, giay_nhan_chu=3.0,
                 he_so_qua_gan=0.7, ty_le_phone=0.5):
        # ds_ban: dict ten_ban -> (x1, y1, x2, y2) theo pixel cua khung hinh camera (moi ban = 1 ID co dinh)
        # nguong_giay = 0: bao do ngay khi phat hien (chi phat hien); 600: canh bao sau 10 phut
        # giay_nhan_chu: ngoi lien tuc bao lau thi duoc nhan la "chu ghe"
        self.ds_ban = ds_ban
        self.nguong = nguong_giay
        self.nguoi_tu_tap = nguoi_tu_tap
        self.he_so_gan = he_so_gan
        self.he_so_qua_gan = he_so_qua_gan                    # < 0,7 lan chieu cao nguoi: qua gan nhau
        self.an_han = an_han_giay
        self.giay_nhan_chu = giay_nhan_chu
        self.chu_ghe = {ten: None for ten in ds_ban}          # ten_ban -> track_id cua chu ghe
        self.dang_ngoi = {ten: (None, 0.0) for ten in ds_ban}  # ten_ban -> (track_id dang ngoi, ngoi tu luc nao)
        # Chi tinh la dung dien thoai khi thay dien thoai o >= 50% so khung trong 2 giay gan nhat (bo lan nhan nham chop tat)
        self.ty_le_phone = ty_le_phone
        self.ls_phone = {}                                    # track_id -> deque (t, co thay dien thoai)
        self.dem_phone = {}                                   # track_id -> BoDem (nguoi KHONG ngoi ban)
        self.dem_ban = {ten: BoDem(nguong_giay, an_han_giay) for ten in ds_ban}       # chu ghe vang mat
        self.dem_phone_ban = {ten: BoDem(nguong_giay, an_han_giay) for ten in ds_ban}
        self.dem_tu_tap = BoDem(nguong_giay, an_han_giay)

    def loc_chop_tat(self, t, thay, dang_thay):
        """Giu lai nguoi thay dien thoai lien tuc: da theo doi >= 1 giay va >= ty_le_phone so khung trong 2 giay co dien thoai."""
        giu = set()
        for tid in dang_thay:
            q = self.ls_phone.setdefault(tid, deque())
            q.append((t, tid in thay))
            while len(q) > 2 and t - q[0][0] > 2.0:
                q.popleft()
            if t - q[0][0] >= 1.0 and sum(co for _, co in q) >= self.ty_le_phone * len(q):
                giu.add(tid)
        self.ls_phone = {k: q for k, q in self.ls_phone.items() if t - q[-1][0] <= 2.0}
        return giu

    def cap_nhat(self, t, persons, phones):
        """t: giay; persons: list (track_id, box); phones: list box.
        Tra ve dict ket qua de ve len hinh va ghi log."""
        kq = {"t": t, "ban": {}, "phone": {}, "phone_canh_bao": set(), "ban_trong": {},
              "nhom_tu_tap": [], "tu_tap_giay": 0.0, "tu_tap_canh_bao": False, "canh_bao": []}
        dang_dung = {tid for tid, pbox in persons if any(phone_thuoc_nguoi(ph, pbox) for ph in phones)}
        dang_thay = {tid for tid, _ in persons}
        dang_dung = self.loc_chop_tat(t, dang_dung, dang_thay)

        # Tu tap: tinh truoc de biet chu ghe vang mat co dang o trong nhom nao khong
        boxes = [pbox for _, pbox in persons]
        # Nguoi dang ngoi dung ban (moi ban 1 nguoi, moi nguoi 1 ban)
        ban_nguoi = ghep_ban_nguoi(self.ds_ban, boxes)
        ngoi_ban = set(ban_nguoi.values())
        # (a) Dung quanh ban: nhom >= 3 nguoi gan nhau, trong do >= 2 nguoi KHONG ngoi ban minh
        nhom_lon = [g for g in tim_nhom(boxes, self.he_so_gan)
                    if len(g) >= self.nguoi_tu_tap and sum(i not in ngoi_ban for i in g) >= 2]
        # (b) Qua gan nhau: nhom >= 3 nguoi sat nhau, ke ca dang ngoi
        da_co = {i for g in nhom_lon for i in g}
        nhom_lon += [g for g in tim_nhom(boxes, self.he_so_qua_gan)
                     if len(g) >= self.nguoi_tu_tap and not da_co & set(g)]
        kq["nhom_tu_tap"] = [[persons[i][0] for i in g] for g in nhom_lon]
        trong_nhom = {tid for g in kq["nhom_tu_tap"] for tid in g}

        # 1 + 2. Trang thai tung ban (ID co dinh): WORKING / PHONE USAGE / ABSENT / GATHERING
        o_ban = set()
        for ten in self.ds_ban:
            tid, pbox = persons[ban_nguoi[ten]] if ten in ban_nguoi else (None, None)
            if tid is not None:
                o_ban.add(tid)

            # Nhan "chu ghe": ai ngoi lien tuc >= giay_nhan_chu. Neu chu cu khong con thay o dau ca
            # (ByteTrack/BoT-SORT doi ID khi bi che) thi nguoi moi ngoi vao duoc coi la chu cu quay lai.
            tid_cu, tu_luc = self.dang_ngoi[ten]
            if tid != tid_cu:
                self.dang_ngoi[ten] = (tid, t)
                tu_luc = t
            chu = self.chu_ghe[ten]
            if tid is not None and tid != chu and t - tu_luc >= self.giay_nhan_chu and chu not in dang_thay:
                self.chu_ghe[ten] = chu = tid

            co_nguoi = tid is not None and (chu is None or tid == chu or chu not in dang_thay)
            g_vang = self.dem_ban[ten].cap_nhat(not co_nguoi, t)
            g_dt = self.dem_phone_ban[ten].cap_nhat(co_nguoi and tid in dang_dung, t)
            if not co_nguoi:
                if chu is not None and chu in trong_nhom:
                    tt, viec = "GATHERING", "roi vi tri (tu tap)"
                else:
                    tt, viec = "ABSENT", "roi vi tri"
                giay, dem = g_vang, self.dem_ban[ten]
                kq["ban_trong"][ten] = g_vang
            elif self.dem_phone_ban[ten].bat_dau is not None:
                tt, giay, dem, viec = "PHONE USAGE", g_dt, self.dem_phone_ban[ten], "dung dien thoai"
            else:
                tt, giay, dem, viec = "WORKING", 0.0, None, ""
            canh = dem is not None and dem.canh_bao(t)
            kq["ban"][ten] = {"trang_thai": tt, "giay": giay, "canh_bao": canh, "tid": tid if co_nguoi else None,
                              "box": pbox if co_nguoi else None, "chu": chu}
            if canh:
                kq["canh_bao"].append(f"{ten} {viec} {giay:.0f}s")

        # Nguoi khong ngoi ban nao (dang di lai) ma dung dien thoai -> dem theo track_id
        for tid in (set(self.dem_phone) | dang_dung) - o_ban:
            dem = self.dem_phone.setdefault(tid, BoDem(self.nguong, self.an_han))
            giay = dem.cap_nhat(tid in dang_dung, t)
            if dem.bat_dau is not None:
                kq["phone"][tid] = giay
                if dem.canh_bao(t):
                    kq["phone_canh_bao"].add(tid)
                    kq["canh_bao"].append(f"ID {tid} dung dien thoai {giay:.0f}s")
        self.dem_phone = {k: v for k, v in self.dem_phone.items()
                          if k not in o_ban and (v.bat_dau is not None or k in dang_dung)}

        # 3. Tu tap (canh bao chung cho ca phong)
        kq["tu_tap_giay"] = self.dem_tu_tap.cap_nhat(len(nhom_lon) > 0, t)
        if self.dem_tu_tap.canh_bao(t):
            kq["tu_tap_canh_bao"] = True
            so = max(len(g) for g in nhom_lon) if nhom_lon else 0
            kq["canh_bao"].append(f"Tu tap {so} nguoi {kq['tu_tap_giay']:.0f}s")

        return kq


def tao_tracker_reid(duong_dan="botsort_reid.yaml", giu_khung=90):
    """Tao file cau hinh BoT-SORT bat nhan dang ngoai hinh (ReID): nho nguoi theo quan ao/dang nguoi
    -> it doi ID khi bi che hoac di ngang nhau. giu_khung: so frame con nho nguoi da mat dau."""
    import os
    import yaml
    import ultralytics
    goc = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", "botsort.yaml")
    cfg = yaml.safe_load(open(goc, encoding="utf-8"))
    # gmc_method none: camera van phong dung yen -> khong can bu chuyen dong camera, nhe hon cho may yeu
    cfg.update({"with_reid": True, "model": "auto", "track_buffer": giu_khung, "gmc_method": "none"})
    yaml.safe_dump(cfg, open(duong_dan, "w", encoding="utf-8"))
    return duong_dan


# ---------------- Doc ket qua YOLO va ve len khung hinh ----------------

TEN_PHONE = ("phone", "cell phone", "mobile phone")   # model tu train: "phone"; model COCO goc: "cell phone"


def tach_ket_qua(r):
    """Tach 1 ket qua ultralytics (model.track) thanh persons [(track_id, box)] va phones [box]."""
    persons, phones = [], []
    if r.boxes is None or len(r.boxes) == 0:
        return persons, phones
    xyxy = r.boxes.xyxy.cpu().numpy().astype(int).tolist()
    cls = r.boxes.cls.cpu().numpy().astype(int).tolist()
    ids = r.boxes.id.cpu().numpy().astype(int).tolist() if r.boxes.id is not None else [None] * len(cls)
    for i, (box, c, tid) in enumerate(zip(xyxy, cls, ids)):
        ten = r.names[c].lower()
        if ten == "person":
            persons.append((tid if tid is not None else -(i + 1), tuple(box)))
        elif ten in TEN_PHONE:
            phones.append(tuple(box))
    return persons, phones

VAT_DE_NHAM = ("laptop", "keyboard", "book")


def bo_vat_de_nham(model_vat, frame, phones):
    """Hoi lai YOLO goc (COCO): 'dien thoai' nam > 60% trong laptop / ban phim / sach vo -> nhan nham, bo.
    phones: [(box, do tin cay)]. Dien thoai cam truoc laptop van giu neu model rat chac (>= 0.7)."""
    r = model_vat.predict(frame, conf=0.25, verbose=False)[0]
    vat = [(r.names[int(c)].lower(), b) for b, c in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.cls.cpu().numpy().tolist())]
    return [(p, cf) for p, cf in phones
            if not any(ten in VAT_DE_NHAM and (ten == "book" or cf < 0.7) and ty_le_trong_ban(p, b) > 0.6 for ten, b in vat)]


def tim_phone_trong_nguoi(model_phone, frame, persons, imgsz=320, conf=0.5, mo_rong=0.1, model_vat=None):
    """Tang 2 (V2): cat rieng tung nguoi, tim dien thoai trong anh cat, tra ve box theo toa do khung hinh goc.
    Dien thoai nho tren camera xa duoc phong to len theo anh cat -> de phat hien hon.
    model_vat: YOLO goc de loai vat de nham (chi chay khi co nghi ngo dien thoai nen nhe)."""""
    H, W = frame.shape[:2]
    crops, goc = [], []
    for _, (x1, y1, x2, y2) in persons:
        dx, dy = int((x2 - x1) * mo_rong), int((y2 - y1) * mo_rong)
        a, b, c, d = max(0, x1 - dx), max(0, y1 - dy), min(W, x2 + dx), min(H, y2 + dy)
        if c - a >= 8 and d - b >= 8:
            crops.append(frame[b:d, a:c])
            goc.append((a, b))
    phones = []
    if not crops:
        return phones
    for r, (a, b) in zip(model_phone.predict(crops, imgsz=imgsz, conf=conf, verbose=False), goc):
        for box, c, cf in zip(r.boxes.xyxy.cpu().numpy().astype(int).tolist(), r.boxes.cls.cpu().numpy().astype(int).tolist(),
                              r.boxes.conf.cpu().numpy().tolist()):
            if r.names[c].lower() in TEN_PHONE:
                phones.append(((box[0] + a, box[1] + b, box[2] + a, box[3] + b), cf))
    if phones and model_vat is not None:
        phones = bo_vat_de_nham(model_vat, frame, phones)
    return [box for box, _ in phones]


def ve_len_khung(frame, persons, phones, kq, ds_ban, nguoi_tu_tap=3):
    """Ve giong man hinh giam sat: khung theo ban (xanh WORKING, cam = vua phat hien, do = qua nguong),
    khung vang 'phone', nhom tu tap, bang trang thai goc trai."""
    import cv2
    XANH, CAM, DO, VANG, XAM, TRANG = (0, 190, 0), (0, 140, 255), (0, 0, 255), (0, 215, 255), (170, 170, 170), (255, 255, 255)
    FONT = cv2.FONT_HERSHEY_SIMPLEX

    def nhan(text, x, y, mau, co=0.5):
        (w, h), _ = cv2.getTextSize(text, FONT, co, 1)
        y = max(h + 6, y)
        cv2.rectangle(frame, (x, y - h - 6), (x + w + 6, y), mau, -1)
        cv2.putText(frame, text, (x + 3, y - 4), FONT, co, TRANG, 1, cv2.LINE_AA)

    def mau_muc(dang_co, canh):
        return XANH if not dang_co else (DO if canh else CAM)

    # Ban: khung ban + khung nguoi ngoi o ban
    o_ban = set()
    for ten, tt in kq["ban"].items():
        m = mau_muc(tt["trang_thai"] != "WORKING", tt["canh_bao"])
        x1, y1, x2, y2 = ds_ban[ten]
        cv2.rectangle(frame, (x1, y1), (x2, y2), m, 1 if tt["trang_thai"] == "WORKING" else 2)
        if tt["box"] is not None:
            o_ban.add(tt["tid"])
            bx1, by1, bx2, by2 = tt["box"]
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), m, 2)
        chu = f"{ten} - {tt['trang_thai']}" + (f" {tt['giay']:.0f}s" if tt["trang_thai"] != "WORKING" else "")
        nhan(chu, x1, y1, m)

    # Nguoi khong ngoi ban: dang di lai / tu tap / dung dien thoai
    trong_nhom = {tid for g in kq["nhom_tu_tap"] for tid in g}
    ghe_cua = {tt["chu"]: ten for ten, tt in kq["ban"].items() if tt["chu"] is not None}   # chu ghe -> ten ghe
    for tid, (x1, y1, x2, y2) in persons:
        if tid in o_ban:
            continue
        ten_nguoi = f"{ghe_cua[tid]} (roi ghe)" if tid in ghe_cua else f"ID {tid}"
        if tid in kq["phone"]:
            m, chu = mau_muc(True, tid in kq["phone_canh_bao"]), f"{ten_nguoi} - PHONE USAGE {kq['phone'][tid]:.0f}s"
        elif tid in trong_nhom:
            m, chu = mau_muc(True, kq["tu_tap_canh_bao"]), ten_nguoi
        else:
            m, chu = XAM, ten_nguoi
        cv2.rectangle(frame, (x1, y1), (x2, y2), m, 2)
        nhan(chu, x1, y1, m, 0.45)

    # Khung bao quanh moi nhom tu tap
    box_theo_id = dict(persons)
    for g in kq["nhom_tu_tap"]:
        bs = [box_theo_id[tid] for tid in g if tid in box_theo_id]
        if not bs:
            continue
        x1, y1 = min(b[0] for b in bs) - 8, min(b[1] for b in bs) - 8
        x2, y2 = max(b[2] for b in bs) + 8, max(b[3] for b in bs) + 8
        m = mau_muc(True, kq["tu_tap_canh_bao"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), m, 2)
        nhan(f"GATHERING - {len(g)} people {kq['tu_tap_giay']:.0f}s", x1, y2 + 22, m)

    for (x1, y1, x2, y2) in phones:
        cv2.rectangle(frame, (x1, y1), (x2, y2), VANG, 2)
        cv2.putText(frame, "phone", (x1, y2 + 14), FONT, 0.45, VANG, 1, cv2.LINE_AA)

    # Bang trang thai goc trai (nen den mo)
    dong = [(TRANG, "AI OFFICE MONITORING", False), (TRANG, f"t = {kq['t']:05.1f}s", False)]
    for ten, tt in kq["ban"].items():
        dong.append((mau_muc(tt["trang_thai"] != "WORKING", tt["canh_bao"]), f"{ten} - {tt['trang_thai']}", True))
    if kq["nhom_tu_tap"]:
        dong.append((mau_muc(True, kq["tu_tap_canh_bao"]),
                     f"GATHERING - {max(len(g) for g in kq['nhom_tu_tap'])} people", True))
    so_lam = sum(tt["trang_thai"] == "WORKING" for tt in kq["ban"].values())
    dong.append((TRANG, f"Working: {so_lam}  Alerts: {len(kq['canh_bao'])}", False))
    cao = min(frame.shape[0], 12 + 20 * len(dong))
    rong = min(frame.shape[1], 250)
    frame[0:cao, 0:rong] = (frame[0:cao, 0:rong] * 0.4).astype(frame.dtype)
    for k, (m, chu, cham) in enumerate(dong):
        y = 22 + 20 * k
        if cham:
            cv2.circle(frame, (16, y - 5), 5, m, -1)
        cv2.putText(frame, chu, (28 if cham else 10, y), FONT, 0.48, m, 1, cv2.LINE_AA)
    return frame
