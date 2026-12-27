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


def nguoi_giu_phone(phone_box, persons):
    """Moi dien thoai chi thuoc 1 nguoi: trong cac nguoi co box chua dien thoai, chon nguoi co tam gan nhat
    (tinh theo kich thuoc nguoi) -> nguoi ngoi sat ben khong bi tinh lay. Tra ve track_id hoac None."""
    cx, cy = tam(phone_box)
    chon = None
    for tid, b in persons:
        if phone_thuoc_nguoi(phone_box, b):
            mx, my = tam(b)
            d = math.hypot((cx - mx) / max(1, b[2] - b[0]), (cy - my) / max(1, b[3] - b[1]))
            if chon is None or d < chon[0]:
                chon = (d, tid)
    return None if chon is None else chon[1]


def ty_le_trong_ban(person_box, ban_box):
    """Ty le dien tich box nguoi nam trong vung ban (0-1). >= 0.3 thi tinh la nguoi ngoi o ban."""
    ax1, ay1, ax2, ay2 = person_box
    bx1, by1, bx2, by2 = ban_box
    w = max(0, min(ax2, bx2) - max(ax1, bx1))
    h = max(0, min(ay2, by2) - max(ay1, by1))
    return w * h / max(1e-6, (ax2 - ax1) * (ay2 - ay1))


def ghep_ban_nguoi(ds_ban, boxes, uu_tien=None, nguong_chu=0.1):
    """Ghep moi ban voi 1 nguoi va moi nguoi voi 1 ban (vung ban chong nhau thi 1 nguoi khong bi tinh 2 ban).
    Uu tien cap trung khop nhat (IoU); chi xet nguoi co >= 30% box nam trong vung ban. Tra ve {ten_ban: so thu tu nguoi}.
    uu_tien: {ten_ban: so thu tu chu ghe}. Chu ghe chi can >= nguong_chu (10%) con trong vung ban va duoc ghep truoc,
    nen xoay ghe, nga nguoi, voi tay sang ben khong bi coi la roi ban."""
    cap = []
    uu_tien = uu_tien or {}
    for ten, ban in ds_ban.items():
        s_ban = (ban[2] - ban[0]) * (ban[3] - ban[1])
        for i, b in enumerate(boxes):
            tl = ty_le_trong_ban(b, ban)
            la_chu = uu_tien.get(ten) == i
            if tl >= 0.3 or (la_chu and tl >= nguong_chu):
                s = (b[2] - b[0]) * (b[3] - b[1])
                cap.append((tl * s / max(1e-6, s + s_ban - tl * s) + (1.0 if la_chu else 0.0), ten, i))
    ghep, da_dung = {}, set()
    for _, ten, i in sorted(cap, key=lambda c: -c[0]):
        if ten not in ghep and i not in da_dung:
            ghep[ten] = i
            da_dung.add(i)
    return ghep


def phan_trong(a, b):
    """Phan dien tich cua khung NHO hon nam trong khung kia (0..1)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def tim_nhom(person_boxes, he_so_gan=1.0, bo_che_khuat=False):
    """Gom nguoi thanh nhom: 2 nguoi 'gan' khi khoang cach tam < he_so_gan * chieu cao box trung binh.
    Dung chieu cao box lam thuoc do de khong phu thuoc do phan giai/khoang cach camera.
    2 nguoi co chieu cao box chenh tren 2 lan (nguoi dung gan, nguoi o xa camera) -> khong tinh la gan.
    bo_che_khuat: khung nho nam >= 40% trong khung kia = nguoi ngoi KHUAT SAU nguoi kia (khac chieu sau, vd ban phia sau,
    ma-no-canh sau lung) -> khong tinh la gan (26/12, video test6). Dien tich khung chenh tren 2 lan cung bo: thu tren 10 video
    da xem bang mat: 4 video tu tap that van bat, 5 video bao nham giam tu 248 xuong 29 khung."""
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
            if bo_che_khuat and phan_trong(person_boxes[i], person_boxes[j]) >= 0.4:
                continue
            si, sj = dien_tich(person_boxes[i]), dien_tich(person_boxes[j])
            if bo_che_khuat and min(si, sj) < 0.5 * max(si, sj):      # khac chieu sau: 1 nguoi gan camera, 1 nguoi phia xa
                continue
            if min(hi, hj) >= 0.5 * max(hi, hj) and math.hypot(xi - xj, yi - yj) < he_so_gan * (hi + hj) / 2:
                cha[goc(i)] = goc(j)

    nhom = {}
    for i in range(n):
        nhom.setdefault(goc(i), []).append(i)
    return list(nhom.values())


class GiamSatHanhVi:
    def __init__(self, ds_ban, nguong_giay=3.0, nguoi_tu_tap=3, he_so_gan=1.0, an_han_giay=2.0, giay_nhan_chu=3.0,
                 he_so_qua_gan=0.7, ty_le_phone=0.5, ty_le_phone_yeu=0.6,
                 chu_ban_dau=None, giay_xac_nhan=1.5, giay_giu_phone=2.0, giay_giu_mo=5.0):
        # ds_ban: dict ten_ban -> (x1, y1, x2, y2) theo pixel cua khung hinh camera (moi ban = 1 ID co dinh)
        # nguong_giay = 0: bao do ngay khi phat hien (chi phat hien); 600: canh bao sau 10 phut
        # giay_nhan_chu: ngoi lien tuc bao lau thi duoc nhan la "chu ghe"
        # chu_ban_dau: ten_ban -> box nguoi la chu ban nhung DA ngoi xa ban tu dau video (xem tao_ban_tu_dong)
        self.ds_ban = ds_ban
        self.camera_dong = False                              # camera di chuyen nhieu -> khong danh gia roi vi tri
        self.ngoai_khung = set()                              # ten cac ban camera khong con thay (BamBan cap nhat)
        self.cho_thay_lai = set()                             # ban chua thay lai nguoi ke tu luc camera quay (BamBan cap nhat)
        self.thay_ban = {}                                    # ten_ban -> lan cuoi thay nguoi ngoi
        self.chu_ban_dau = dict(chu_ban_dau or {})
        self.nhom_truoc = (-1e9, set())                       # (t, track_id) cua nhom tu tap thay gan nhat
        self.phone_truoc = []                                 # [(t, box dien thoai, track_id nguoi giu)]
        self.nguong = nguong_giay
        self.nguoi_tu_tap = nguoi_tu_tap
        self.he_so_gan = he_so_gan
        self.he_so_qua_gan = he_so_qua_gan                    # < 0,7 lan chieu cao nguoi: qua gan nhau
        self.an_han = an_han_giay
        self.giay_nhan_chu = giay_nhan_chu
        self.giay_xac_nhan = giay_xac_nhan                    # vang mat / tu tap phai keo dai >= 1,5 giay moi hien (bo nhap nhay)
        self.dem_nhom = BoDem(0, an_han_giay)
        self.chu_ghe = {ten: None for ten in ds_ban}          # ten_ban -> track_id cua chu ghe
        self.dang_ngoi = {ten: (None, 0.0) for ten in ds_ban}  # ten_ban -> (track_id dang ngoi, ngoi tu luc nao)
        # Chi tinh la dung dien thoai khi thay dien thoai o >= 50% so khung trong 2 giay gan nhat (bo lan nhan nham chop tat)
        # Dien thoai diem thap (model khong chac) van tinh neu o >= 60% so khung va nam yen 1 cho so voi nguoi
        self.ty_le_phone = ty_le_phone
        self.ty_le_phone_yeu = ty_le_phone_yeu
        self.ls_phone = {}                                    # track_id -> deque (t, co dien thoai chac chan, [box dien thoai])
        self.giay_giu_phone = giay_giu_phone
        self.giay_giu_mo = giay_giu_mo
        self.giay_xac_nhan_phone = 3.0
        self.cho_xac_nhan = {}             # track_id -> deque (t, danh sach box cua khung do trong ls_phone, box cho xac nhan)
        self.ls_mo = {}                    # track_id -> deque (t, [box dien thoai thay duoc, ke ca thay mo])
        self.xac_nhan = []                 # (giay, track_id, box) nhung lan CA 2 model cung thay dien thoai
        self.phone_giu = {}                                   # track_id -> lan cuoi con thay dien thoai (ke ca mo mo)
        self.dem_phone = {}                                   # track_id -> BoDem (nguoi KHONG ngoi ban)
        self.dem_ban = {ten: BoDem(nguong_giay, an_han_giay) for ten in ds_ban}       # chu ghe vang mat
        self.dang_vang = {ten: False for ten in ds_ban}      # trang thai vang dang hien (co vung dem de khong nhap nhay)
        self.ls_vang = {ten: deque() for ten in ds_ban}       # (t, vang?) trong 2 giay gan nhat: YOLO mat dau tung nhip ngan != roi ban
        self.dem_phone_ban = {ten: BoDem(nguong_giay, an_han_giay) for ten in ds_ban}
        self.dem_tu_tap = BoDem(nguong_giay, an_han_giay)

    def ai_giu_phone(self, t, ph, persons):
        """Dien thoai van o cho cu (so voi < 1 giay truoc) va nguoi giu cu con o do -> van la nguoi cu.
        Nho vay khi khung nguoi co giat hoac bi che, dien thoai khong nhay sang nguoi ngoi canh."""
        c, co = tam(ph), math.hypot(ph[2] - ph[0], ph[3] - ph[1])
        hop = dict(persons)
        gan = [(math.dist(c, tam(b)), -t0, tid) for t0, b, tid in self.phone_truoc
               if tid in hop and math.dist(c, tam(b)) < co and phone_thuoc_nguoi(ph, hop[tid], 0.6)]
        return min(gan)[2] if gan else nguoi_giu_phone(ph, persons)

    def duoc_xac_nhan(self, t, tid, ph, nguoi):
        """Dien thoai nho (~15-25 px): YOLO goc luc thay luc khong. Trong 3 giay vua qua ca 2 model da cung thay o gan cho nay it nhat 1 lan
        thi khung chi co model tu train thay van tinh (26/12, video test6). Tach ca phe trong test5: YOLO goc khong thay lan nao -> khong tinh."""
        gan = 0.15 * math.hypot(nguoi[2] - nguoi[0], nguoi[3] - nguoi[1])
        return any(k == tid and math.dist(tam(b), tam(ph)) < gan for _, k, b in self.xac_nhan)

    def loc_chop_tat(self, t, cua_nguoi, dang_thay):
        """Giu lai nguoi thay dien thoai lien tuc trong 2 giay gan nhat:
        - chac chan: da theo doi >= 1 giay, >= ty_le_phone so khung co dien thoai diem cao; HOAC
        - diem thap: da theo doi >= 1,4 giay, >= ty_le_phone_yeu so khung co dien thoai o CUNG MOT CHO.
        cua_nguoi: track_id -> [(box, co chac chan khong)]"""
        giu = set()
        for tid in dang_thay:
            ds = cua_nguoi.get(tid, [])
            q = self.ls_phone.setdefault(tid, deque())
            q.append((t, any(chac for _, chac in ds), [b for b, _ in ds]))
            while len(q) > 2 and t - q[0][0] > 2.0:
                q.popleft()
            dai = t - q[0][0]
            if dai >= 1.0 and sum(co for _, co, _ in q) >= self.ty_le_phone * len(q):
                giu.add(tid)
            elif dai >= 1.4 and self.o_cung_cho(q):
                giu.add(tid)
        self.ls_phone = {k: q for k, q in self.ls_phone.items() if t - q[-1][0] <= 2.0}
        return giu

    def tinh_nguoc(self, t, cua_nguoi, mo, dang_thay):
        """Ca 2 model vua cung thay ro (>= 20% so khung trong 2 giay) -> tinh nguoc ca nhung khung truoc do chi thay mo o DUNG CHO DO:
        thay >= 80% so khung, da theo doi >= 1 giay thi bao luon, khong cho dem lai tu dau (27/12, video 13536405 Desk 1 bao tre 2,7 giay)."""
        giu = set()
        for tid in dang_thay:
            ro = [b for b, chac in cua_nguoi.get(tid, []) if chac]
            q = self.ls_mo.setdefault(tid, deque())
            q.append((t, [b for b, _ in cua_nguoi.get(tid, [])] + mo.get(tid, []), ro))
            while len(q) > 2 and t - q[0][0] > 2.0:
                q.popleft()
            if t - q[0][0] < 1.0:
                continue
            for goc in ro:
                c, gan = tam(goc), 0.5 * math.hypot(goc[2] - goc[0], goc[3] - goc[1])
                co = lambda bs: any(math.dist(tam(b), c) < gan for b in bs)
                if sum(co(bs) for _, bs, _ in q) >= 0.8 * len(q) and sum(co(rs) for _, _, rs in q) >= 0.2 * len(q):
                    giu.add(tid)
        self.ls_mo = {k: q for k, q in self.ls_mo.items() if t - q[-1][0] <= 2.0}
        return giu

    def bat_dau_tu(self, t, tid):
        """Vua xac nhan dang dung dien thoai -> tinh gio tu lan dau thay dien thoai o cho do (lui toi da 2 giay), khong phai tu luc xac nhan
        (27/12, test6: thay tu giay 8,7, giay 10,7 moi xac nhan duoc)."""
        q = self.ls_mo.get(tid, ())
        cuoi = next((bs for _, bs, _ in reversed(q) if bs), [])
        for t0, bs, _ in q:
            if any(math.dist(tam(a), tam(b)) < 0.5 * math.hypot(b[2] - b[0], b[3] - b[1]) for a in bs for b in cuoi):
                return t0
        return t

    def giu_trang_thai(self, t, dang_dung, thay_mo, dang_thay):
        """Da xac nhan dang dung dien thoai: con thay mo mo (hoac moi mat < giay_giu_phone giay) thi van la dang dung.
        Nho vay tay che dien thoai vai giay khong lam trang thai nhay ve WORKING roi dem lai tu dau (26/12, video test6).
        Chi giu toi da giay_giu_mo giay ke tu lan cuoi thay ro -> cat dien thoai xuong ban thi canh bao phai tat (26/12, test5)."""
        for tid in dang_thay:
            if tid in dang_dung:
                self.phone_giu[tid] = (t, t)                    # (lan cuoi thay, lan cuoi thay RO)
            elif tid in self.phone_giu:
                thay, ro = self.phone_giu[tid]
                if t - thay > self.giay_giu_phone or t - ro > self.giay_giu_mo:
                    del self.phone_giu[tid]
                    continue
                if tid in thay_mo:
                    self.phone_giu[tid] = (t, ro)
                dang_dung.add(tid)
        return dang_dung

    def o_cung_cho(self, q):
        can = self.ty_le_phone_yeu * len(q)
        if sum(bool(bs) for _, _, bs in q) < can:
            return False
        for goc in (b for _, _, bs in q for b in bs):
            c, gan = tam(goc), 0.5 * math.hypot(goc[2] - goc[0], goc[3] - goc[1])
            if sum(any(math.dist(tam(b), c) < gan for b in bs) for _, _, bs in q) >= can:
                return True
        return False

    def cap_nhat(self, t, persons, phones):
        """t: giay; persons: list (track_id, box); phones: list box (x1, y1, x2, y2)
        hoac (x1, y1, x2, y2, 1/0) voi so cuoi: 1 = chac chan, 0 = diem thap (tim_phone_trong_nguoi tra ve kieu nay).
        Tra ve dict ket qua de ve len hinh va ghi log."""
        kq = {"t": t, "ban": {}, "phone": {}, "phone_canh_bao": set(), "ban_trong": {},
              "nhom_tu_tap": [], "tu_tap_giay": 0.0, "tu_tap_canh_bao": False, "canh_bao": [], "phone_box": []}
        cua_nguoi = {}
        for ten, hop in list(self.chu_ban_dau.items()):       # nhan chu ban dang ngoi xa ban
            gan = max(persons, key=lambda p: iou(p[1], hop), default=None)
            if gan is not None and iou(gan[1], hop) > 0.5:
                self.chu_ghe[ten] = gan[0]
                del self.chu_ban_dau[ten]
        self.phone_truoc = [x for x in self.phone_truoc if t - x[0] <= 1.0]
        self.xac_nhan = [x for x in self.xac_nhan if t - x[0] <= self.giay_xac_nhan_phone]
        moi, thay_mo, mo = [], set(), {}
        cho = {}                                              # track_id -> [box] chi model tu train thay, chua duoc xac nhan
        hop = dict(persons)
        for ph in phones:
            # so thu 6 (neu co): track_id nguoi co tay / tai sat dien thoai (xem cam_tren_tay) -> chinh nguoi do dang dung
            tid = ph[5] if len(ph) > 5 and ph[5] in hop else self.ai_giu_phone(t, ph[:4], persons)
            if tid is not None and len(ph) > 4 and ph[4] == -0.5 and self.duoc_xac_nhan(t, tid, ph[:4], hop[tid]):
                cua_nguoi.setdefault(tid, []).append((tuple(ph[:4]), False))
            elif tid is not None and len(ph) > 4 and ph[4] < 0:
                thay_mo.add(tid)
                mo.setdefault(tid, []).append(tuple(ph[:4]))
                if ph[4] == -0.5:
                    cho.setdefault(tid, []).append(tuple(ph[:4]))
            elif tid is not None:
                moi.append((t, tuple(ph[:4]), tid))
                if len(ph) < 5 or ph[4] > 0:
                    self.xac_nhan.append((t, tid, tuple(ph[:4])))
                    for x in self.cho_xac_nhan.get(tid, ()):  # vua xac nhan -> tinh ca nhung khung ngay truoc do model tu train da thay o cho nay
                        if self.duoc_xac_nhan(t, tid, x[2], hop[tid]):
                            x[1].append(x[2])
                cua_nguoi.setdefault(tid, []).append((tuple(ph[:4]), len(ph) < 5 or bool(ph[4])))
        self.phone_truoc += moi
        dang_thay = {tid for tid, _ in persons}
        xac_nhan = self.loc_chop_tat(t, cua_nguoi, dang_thay)
        for tid, bs in cho.items():
            q = self.cho_xac_nhan.setdefault(tid, deque())
            if tid in self.ls_phone:
                q.extend((t, self.ls_phone[tid][-1][2], b) for b in bs)
        self.cho_xac_nhan = {k: deque(x for x in q if t - x[0] <= 2.0) for k, q in self.cho_xac_nhan.items()}
        dang_dung = xac_nhan | self.tinh_nguoc(t, cua_nguoi, mo, dang_thay)
        dang_dung = self.giu_trang_thai(t, dang_dung, thay_mo | set(cua_nguoi), dang_thay)
        kq["phone_box"] = [b for tid in dang_dung for b, _ in cua_nguoi.get(tid, [])]     # chi ve dien thoai da xac nhan

        # Tu tap: tinh truoc de biet chu ghe vang mat co dang o trong nhom nao khong
        boxes = [pbox for _, pbox in persons]
        # Nguoi dang ngoi dung ban (moi ban 1 nguoi, moi nguoi 1 ban)
        vi_tri = {tid: i for i, (tid, _) in enumerate(persons)}
        uu_tien = {ten: vi_tri[c] for ten, c in self.chu_ghe.items() if c in vi_tri}
        ban_nguoi = ghep_ban_nguoi({t: b for t, b in self.ds_ban.items() if t not in self.ngoai_khung}, boxes, uu_tien)
        ngoi_ban = set(ban_nguoi.values())
        # (a) Dung quanh ban: nhom >= 3 nguoi gan nhau, trong do >= 2 nguoi KHONG ngoi ban minh
        nhom_lon = [g for g in tim_nhom(boxes, self.he_so_gan, bo_che_khuat=True)
                    if len(g) >= self.nguoi_tu_tap and sum(i not in ngoi_ban for i in g) >= 2]
        # (b) Qua gan nhau: nhom >= 3 nguoi sat nhau, ke ca dang ngoi
        da_co = {i for g in nhom_lon for i in g}
        nhom_lon += [g for g in tim_nhom(boxes, self.he_so_qua_gan, bo_che_khuat=True)
                     if len(g) >= self.nguoi_tu_tap and not da_co & set(g)]
        # Nhom vua thay bi dut quang (co nguoi bi che khuat nua than): ca nhom con trong hinh thi giu them toi da an_han giay
        if nhom_lon:
            self.nhom_truoc = (t, {persons[i][0] for i in max(nhom_lon, key=len)})
        elif t - self.nhom_truoc[0] <= self.an_han:
            con = [i for i, (tid, _) in enumerate(persons) if tid in self.nhom_truoc[1]]
            if len(con) >= self.nguoi_tu_tap:
                nhom_lon = [con]
        # Nhom phai ton tai >= giay_xac_nhan moi tinh (nguoi di ngang qua nhau thoang qua khong phai tu tap)
        if self.dem_nhom.cap_nhat(bool(nhom_lon), t) < self.giay_xac_nhan:
            nhom_lon = []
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

            if ten in self.ngoai_khung:                       # camera quay di, khong con thay ban -> khong ket luan vang mat
                self.dem_ban[ten].cap_nhat(False, t)
                self.dem_phone_ban[ten].cap_nhat(False, t)
                kq["ban"][ten] = {"trang_thai": "OUT OF VIEW", "giay": 0.0, "canh_bao": False, "tid": None, "box": None,
                                  "chu": chu, "phone": False}
                continue
            co_nguoi = tid is not None and (chu is None or tid == chu or chu not in dang_thay)
            if co_nguoi:
                self.thay_ban[ten] = t
                self.cho_thay_lai.discard(ten)
            elif ten in self.cho_thay_lai:
                # 27/12 (video 27091): camera quay -> goc nhin doi, nguoi khac / do vat che mat nguoi ngoi: khong thay KHONG co nghia la roi ban
                self.dem_ban[ten].cap_nhat(False, t)
                self.dem_phone_ban[ten].cap_nhat(False, t)
                self.ls_vang[ten].clear()
                self.dang_vang[ten] = False
                khuat = t - self.thay_ban.get(ten, -1e9) >= self.giay_xac_nhan
                kq["ban"][ten] = {"trang_thai": "OUT OF VIEW" if khuat else "WORKING", "giay": 0.0, "canh_bao": False, "tid": None,
                                  "box": None, "chu": chu, "phone": False}
                continue
            g_vang = self.dem_ban[ten].cap_nhat(not co_nguoi, t)
            # 26/12: nguoi ngoi nho/bi che, YOLO mat dau tung nhip ~0,5 s xen ke luc thay -> bo dem cu cong don thanh ABSENT sai.
            # Chi coi la vang khi >= 70% thoi gian 2 giay gan nhat khong thay; con thay phan lon thoi gian thi xoa bo dem.
            lv = self.ls_vang[ten]
            lv.append((t, not co_nguoi))
            while lv and t - lv[0][0] > 2.0:
                lv.popleft()
            ty_le_vang = sum(v for _, v in lv) / len(lv)
            # Vung dem: vang >= 70% -> hien vang; thay lai >= nua thoi gian (vang <= 50%) -> het vang; o giua giu nguyen trang thai cu
            if ty_le_vang <= 0.5:
                self.dang_vang[ten] = False
                if co_nguoi:
                    self.dem_ban[ten].bat_dau = self.dem_ban[ten].lan_cuoi_thay = None
            elif ty_le_vang >= 0.7 and g_vang >= self.giay_xac_nhan:
                self.dang_vang[ten] = True
            if self.dang_vang[ten] and co_nguoi:          # vua thay lai thoang qua: van tinh vang, giu box cu de ve
                co_nguoi, g_vang = False, self.dem_ban[ten].thoi_gian(t)
            elif not self.dang_vang[ten] and not co_nguoi:
                g_vang = 0.0
            if co_nguoi and tid in dang_dung and self.dem_phone_ban[ten].bat_dau is None:
                self.dem_phone_ban[ten].cap_nhat(True, self.bat_dau_tu(t, tid))
            g_dt = self.dem_phone_ban[ten].cap_nhat(co_nguoi and tid in dang_dung, t)
            if not co_nguoi and g_vang < self.giay_xac_nhan:  # moi vang < 1,5 giay (cu dong, bi che thoang qua): van tinh dang lam viec
                tt, giay, dem, viec = "WORKING", 0.0, None, ""
            elif not co_nguoi:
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
            kq["ban"][ten]["phone"] = False
            if canh:
                kq["canh_bao"].append(f"{ten} {viec} {giay:.0f}s")

        # Nguoi khong ngoi ban nao (dang di lai) ma dung dien thoai -> dem theo track_id
        ghe_cua = {chu: ten for ten, chu in self.chu_ghe.items() if chu is not None}
        for tid in (set(self.dem_phone) | dang_dung) - o_ban:
            dem = self.dem_phone.setdefault(tid, BoDem(self.nguong, self.an_han))
            if tid in dang_dung and dem.bat_dau is None:
                dem.cap_nhat(True, self.bat_dau_tu(t, tid))
            giay = dem.cap_nhat(tid in dang_dung, t)
            if dem.bat_dau is not None:
                kq["phone"][tid] = giay
                if tid in ghe_cua:                            # chu ban vua roi vi tri vua dung dien thoai
                    kq["ban"][ghe_cua[tid]]["phone"] = True
                if dem.canh_bao(t):
                    kq["phone_canh_bao"].add(tid)
                    kq["canh_bao"].append(f"{ghe_cua.get(tid, f'ID {tid}')} dung dien thoai {giay:.0f}s")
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


def dang_dung(kp, box, c=0.5):
    """Nguoi dang DUNG: dui (hong -> dau goi) thang dung, dai >= 20% chieu cao nguoi, it nghieng (ngoi thi dui nam ngang/ngan lai).
    kp: 17 diem COCO (x, y, do tin cay). Khong thay hong + goi -> khong ket luan (coi nhu dang ngoi, tao ban nhu truoc)."""
    h = max(1, box[3] - box[1])
    if h < 1.5 * max(1, box[2] - box[0]):     # 26/12: khung khong cao (camera nhin tu tren xuong, nguoi ngoi) -> khong phai dang dung
        return False
    ben = [(kp[a], kp[b]) for a, b in ((11, 13), (12, 14)) if kp[a][2] >= c and kp[b][2] >= c]
    return bool(ben) and all((g[1] - hg[1]) >= 0.2 * h and abs(g[0] - hg[0]) < 0.5 * (g[1] - hg[1]) for hg, g in ben)


def tao_ban_tu_dong(cac_khung, model_nguoi, model_vat, conf=0.25, model_tu_the=None, imgsz=640):
    """Tu khai bao ban khi chua co ban.json, tu vai khung hinh dau. Tra ve (ds_ban, chu_ban_dau).
    - Binh thuong: cho moi nguoi dang ngoi = 1 ban.
    - Thay ro mot cai ban (>= nua so khung) ma nguoi ngoi TACH ra khoi ban, khong dung laptop/ban phim nao
      -> ban la cai ban do, nguoi nay da roi vi tri ngay tu dau."""
    f0 = cac_khung[0]
    H, W = f0.shape[:2]
    # 26/12: gop nguoi thay trong TAT CA cac khung dau (truoc day chi khung dau -> ai bi sot o khung do khong bao gio co ban).
    # imgsz: co anh tim nguoi (notebook tu chon 640/1280). Giu nguoi thay o >= 40% so khung; dang DUNG o phan lon so khung thi bo.
    # 2 khung trung nhau (>= 70% khung nho nam trong khung to: ca nguoi + nua tren) -> 1 ban, giu khung thay nhieu khung hon.
    cum = []                                                  # [cac box, so khung dung, cac do tin]
    luc, troi = [], [(0.0, 0.0)]                              # luc: moi cum -> khung nao; troi: camera da quay bao nhieu so voi khung dau
    for i_khung, f in enumerate(cac_khung):
        r = model_nguoi.predict(f, classes=[0], conf=conf, imgsz=imgsz, verbose=False)[0]
        hop = [tuple(b) for b in r.boxes.xyxy.cpu().numpy().astype(int).tolist()]
        tin = r.boxes.conf.cpu().numpy().tolist()
        dung = []
        if model_tu_the is not None:      # nguoi dang dung (di ngang qua, dung ben cua so) khong co ban
            rp = model_tu_the.predict(f, conf=conf, imgsz=imgsz, verbose=False)[0]
            dung = [b for b, k in zip(rp.boxes.xyxy.cpu().numpy().tolist(), rp.keypoints.data.cpu().numpy().tolist()) if dang_dung(k, b)]
        da, doi = set(), []
        for b, cf in zip(hop, tin):
            k = max(((iou(c[0][-1], b), k) for k, c in enumerate(cum) if k not in da), default=(0, None))
            k = k[1] if k[0] > 0.3 else None
            if k is None:
                cum.append([[b], 0, [cf]]); k = len(cum) - 1
                luc.append([i_khung])
            else:
                if luc[k][-1] == i_khung - 1:
                    doi.append([u - v for u, v in zip(tam(b), tam(cum[k][0][-1]))])
                luc[k].append(i_khung)
                cum[k][0].append(b); cum[k][2].append(cf)
            da.add(k)
            cum[k][1] += any(iou(b, d) > 0.5 for d in dung)
        if i_khung:
            giua = [sorted(v)[len(v) // 2] for v in zip(*doi)] if len(doi) >= 4 else (0, 0)
            troi.append((troi[-1][0] + giua[0], troi[-1][1] + giua[1]))
    # 27/12 (video 27091): camera quay ngang -> ca phong cung troi, truoc day tuong moi nguoi dang DI nen khong tao ban.
    # Da so (>= 4 nguoi) cung troi > 3% be ngang -> dua khung nguoi ve dung cho cua khung dau (BamBan bam tiep tu khung dau)
    if max(math.hypot(*z) for z in troi) > 0.03 * W:
        for c, ks in zip(cum, luc):
            c[0] = [(b[0] - troi[i][0], b[1] - troi[i][1], b[2] - troi[i][0], b[3] - troi[i][1]) for b, i in zip(c[0], ks)]
    def trong(a, b):      # phan dien tich khung nho hon nam trong khung kia
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        return 0 if w <= 0 or h <= 0 else w * h / max(1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))
    def trung(a, q, n_khung, tin_a):
        # Khung a nam trong khung q: cung 1 nguoi bi ve 2 khung (be ngang gan nhu nhau) hay 2 nguoi ngoi che nhau?
        # Nguoi ngoi khuat thi be ngang khac han, thay ro (diem >= 0,75) va lien tuc -> van co ban rieng (26/12, video 13536405)
        if trong(a, q) < 0.7:
            return False
        ngang = (min(a[2], q[2]) - max(a[0], q[0])) / max(1, max(a[2], q[2]) - min(a[0], q[0]))
        return ngang >= 0.6 or sorted(tin_a)[len(tin_a) // 2] < 0.75 or n_khung < 0.8 * len(cac_khung)
    nguoi = []
    for boxes, n_dung, tin_c in sorted(cum, key=lambda c: -len(c[0])):
        # nguoi dang DI (tam khung doi > nua be ngang trong 3 giay dau) khong phai nguoi ngoi ban (26/12, video test.2: ban ma "ABSENT")
        di = math.dist(tam(boxes[0]), tam(boxes[-1])) > 0.5 * min(boxes[0][2] - boxes[0][0], boxes[-1][2] - boxes[-1][0])
        if len(boxes) >= 0.4 * len(cac_khung) and n_dung <= len(boxes) / 2 and not di:
            b = tuple(int(sorted(v)[len(v) // 2]) for v in zip(*boxes))      # box trung vi
            # nguoi be xiu o tit phia sau (cao < 7% khung hinh, vd chi lo cai dau): khong du ro de theo doi -> khong tao ban
            if b[3] - b[1] >= 0.07 * H and not any(trung(b, q, len(boxes), tin_c) for q in nguoi):
                nguoi.append(b)
    nguoi.sort(key=lambda p: (p[0], p[1]))
    ban_that, may = [], []                                    # ban_that: [box, so khung thay]
    for f in cac_khung:
        r = model_vat.predict(f, conf=0.2, verbose=False)[0]
        da = set()
        for b, c, cf in zip(r.boxes.xyxy.cpu().numpy().astype(int).tolist(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            ten = r.names[int(c)].lower()
            if ten in ("laptop", "keyboard"):
                may.append(tuple(b))
            elif ten == "dining table" and cf >= 0.3:
                k = next((k for k, (q, _) in enumerate(ban_that) if iou(q, b) > 0.5), None)
                if k is None:
                    ban_that.append([tuple(b), 1]); da.add(len(ban_that) - 1)
                elif k not in da:
                    ban_that[k][1] += 1; da.add(k)
    ban_that = [b for b, n in ban_that if n >= len(cac_khung) / 2]

    def trum(a, b):      # phan be ngang cua nguoi a bi vat b trum len; am = khoang cach (tinh theo be ngang nguoi)
        doc = min(a[3], b[3]) - max(a[1], b[1])
        return (min(a[2], b[2]) - max(a[0], b[0])) / max(1, a[2] - a[0]) if doc > 0 else -9

    ds_ban, chu_ban_dau, da_nhan = {}, {}, set()
    cua_ai = [k for k, b in enumerate(ban_that) if any(trum(p, b) >= 0.15 for p in nguoi)]      # ban da co nguoi ngoi
    for i, p in enumerate(nguoi):
        ten = f"Ban {i + 1}"
        xa = [(-trum(p, b), k) for k, b in enumerate(ban_that) if k not in cua_ai and k not in da_nhan and trum(p, b) > -1]
        if xa and all(trum(p, b) < 0.15 for b in ban_that) and all(trum(p, b) <= 0 for b in may):
            k = min(xa)[1]
            da_nhan.add(k)
            ds_ban[ten], chu_ban_dau[ten] = ban_that[k], p
        else:
            dx, dy = int((p[2] - p[0]) * 0.2), int((p[3] - p[1]) * 0.1)      # rong hon 2 ben de xoay ghe / voi tay van trong vung
            ds_ban[ten] = (max(0, p[0] - dx), max(0, p[1] - dy), min(W, p[2] + dx), min(H, p[3] + int(1.5 * dy)))
    return ds_ban, chu_ban_dau


class BamBan:
    """Camera bi xe dich / quay: cho vung ban chay theo nen (bo qua vung co nguoi). Camera dung yen thi vung ban giu nguyen.
    Camera di vong quanh / tien vao (dich > 15% be ngang VA vat gan, vat xa troi khac nhau > 5% trong 5 giay): khong the biet ban o dau nua
    -> gs.camera_dong = True, dung ket luan roi vi tri (dien thoai va tu tap van chay)."""

    def __init__(self, gs, rong=480):
        self.gs, self.rong, self.truoc, self.nguoi_truoc, self.luc = gs, rong, None, [], None
        self.quay = []                                        # [(t, camera da dich bao nhieu, phan be ngang)] trong 3 giay gan nhat
        self.tong, self.lech = None, 0.0                      # chuyen dong cong don; do troi khac nhau trong 5 giay gan nhat (phan be ngang)
        self.cac_lech = []                                    # [(t, do troi khac nhau)]; khong cong don ca video: video dai se vuot nguong vi nhieu
        self.ban = {t: [float(v) for v in b] for t, b in gs.ds_ban.items()}

    def cap_nhat(self, t, frame, persons):
        import cv2
        import numpy as np
        if self.gs.camera_dong or (self.luc is not None and t - self.luc < 0.15):      # ~6 lan / giay la du
            return
        self.luc = t
        H, W = frame.shape[:2]
        k = self.rong / max(H, W)
        xam = cv2.cvtColor(cv2.resize(frame, None, fx=k, fy=k), cv2.COLOR_BGR2GRAY)
        truoc, nguoi, self.truoc, self.nguoi_truoc = self.truoc, self.nguoi_truoc, xam, [b for _, b in persons]
        if truoc is None:
            return
        mat_na = np.full_like(truoc, 255)
        for x1, y1, x2, y2 in nguoi + self.nguoi_truoc:
            mat_na[max(0, int(y1 * k) - 4):int(y2 * k) + 4, max(0, int(x1 * k) - 4):int(x2 * k) + 4] = 0
        a = cv2.goodFeaturesToTrack(truoc, 300, 0.01, 6, mask=mat_na)
        if a is None or len(a) < 12:
            return
        b, ok, _ = cv2.calcOpticalFlowPyrLK(truoc, xam, a, None)
        ok = ok.ravel() == 1
        a, b = a[ok].reshape(-1, 2), b[ok].reshape(-1, 2)
        if len(a) < 12:
            return
        M, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if M is None or np.median(np.linalg.norm(b - a, axis=1)) < 0.08:      # gan nhu dung yen -> khong dong vao
            return
        du = b - (a @ M[:, :2].T + M[:, 2])
        h, w = xam.shape
        self.cac_lech = [x for x in self.cac_lech if t - x[0] < 5] + [(t, np.percentile(np.linalg.norm(du - np.median(du, axis=0), axis=1), 75) / w)]
        self.lech = sum(x[1] for x in self.cac_lech)
        M3 = np.vstack([M, [0, 0, 1]])
        self.tong = M3 if self.tong is None else M3 @ self.tong
        giua = np.array([w / 2, h / 2, 1])
        self.quay = [x for x in self.quay if t - x[0] < 3] + [(t, (self.tong @ giua - giua)[:2] / w)]
        if any(np.linalg.norm(self.quay[-1][1] - z) > 0.03 for _, z in self.quay):
            self.gs.cho_thay_lai = set(self.ban)
        if np.linalg.norm((self.tong @ giua - giua)[:2]) / w > 0.15 and self.lech > 0.05:
            self.gs.camera_dong = True
            self.gs.ngoai_khung = set(self.ban)
            return
        for ten, q in self.ban.items():
            x1, y1, x2, y2 = [v * k for v in q]
            g = np.array([[x1, y1], [x2, y2]]) @ M[:, :2].T + M[:, 2]
            # Vat gan camera troi nhanh hon vat o xa -> chinh them theo cac diem nen quanh chinh ban do
            rx, ry = 0.5 * (x2 - x1), 0.5 * (y2 - y1)
            gan = (a[:, 0] > x1 - rx) & (a[:, 0] < x2 + rx) & (a[:, 1] > y1 - ry) & (a[:, 1] < y2 + ry)
            if gan.sum() >= 8:
                g = g + np.median(du[gan], axis=0)
            self.ban[ten] = (g.ravel() / k).tolist()
            x1, y1, x2, y2 = self.ban[ten]
            thay = max(0, min(W, x2) - max(0, x1)) * max(0, min(H, y2) - max(0, y1))
            (self.gs.ngoai_khung.discard if thay >= 0.4 * max(1, (x2 - x1) * (y2 - y1)) else self.gs.ngoai_khung.add)(ten)
        self.gs.ds_ban = {t: tuple(int(round(v)) for v in q) for t, q in self.ban.items()}


def camera_di_chuyen(video, model):
    """Xem truoc ca video; model (YOLO) tim nguoi de che di, khoi nham nguoi di lai thanh camera di chuyen. True neu camera di vong quanh / di chuyen nhieu -> khong xac dinh duoc vi tri ban."""
    import cv2
    gs = GiamSatHanhVi({})
    bam = BamBan(gs)
    cap = cv2.VideoCapture(video)
    fps, i = cap.get(cv2.CAP_PROP_FPS) or 15, 0
    buoc = max(1, round(fps / 6))
    while not gs.camera_dong and cap.grab():
        if i % buoc == 0:
            f = cap.retrieve()[1]
            k = min(1, 640 / max(f.shape[:2]))
            f = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            r = model(f, classes=[0], conf=0.25, imgsz=480, verbose=False)[0]
            bam.cap_nhat(i / fps, f, [(None, b) for b in r.boxes.xyxy.cpu().numpy().astype(int).tolist()])
        i += 1
    cap.release()
    return gs.camera_dong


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


def dien_tich(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def iou(a, b):
    giao = dien_tich((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return giao / max(1e-6, dien_tich(a) + dien_tich(b) - giao)


def la_vat_de_nham(p, cf, vat, persons):
    """'Dien thoai' nam > 60% trong laptop / ban phim / sach vo (YOLO goc nhan ra) -> nhan nham.
    Dien thoai cam truoc laptop van giu neu rat chac (>= 0.7), tru khi no to gan bang chinh vat do (xap giay, bia ho so).
    Vat to hon nua nguoi la YOLO goc nhan nham ca nguoi + ban thanh laptop -> khong dung de loai."""
    tid = nguoi_giu_phone(p, persons)
    nguoi = dict(persons).get(tid)
    for ten, b in vat:
        if ten not in VAT_DE_NHAM or ty_le_trong_ban(p, b) <= 0.6:
            continue
        if nguoi is not None and dien_tich(b) >= 0.5 * dien_tich(nguoi):
            continue
        if ten == "book" or cf < 0.7 or dien_tich(p) > 0.6 * dien_tich(b):
            return True
    return False


def chon_phone(cua_minh, cua_goc, vat, persons, conf=0.5):
    """2 model cung quyet dinh. cua_minh: model tu train; cua_goc: YOLO goc (da hoc 80 loai vat) -> deu la [(box, diem)].
    Muon BAT DAU bao thi CA HAI model phai cung thay vat do o cung cho, trong do it nhat 1 model kha chac:
    YOLO goc >= 0.2 hoac model tu train >= 0.2; model con lai chi can hoi thay (tu train >= 0.05, YOLO goc >= 0.03).
    Do 26/12 tren anh co dap an (3 bo van phong + bo vat giong dien thoai): bat dung 140 -> 135 / 156, bao nham 22 -> 5 / 300 anh.
    Truoc do 1 model rat chac la du -> tach ca phe (test5), lung ghe, so tay bi bao nham.
    cua_minh = None (khong co model tu train): YOLO goc >= 0.2 la nhan. Tra ve [(x1, y1, x2, y2, chac)]: chac = 0 thi phai thay lau va dung yen moi tinh."""
    # To hon 25% khung nguoi thi khong the la dien thoai (754 dien thoai da gan nhan: to nhat 22%)
    to_nhat = 0.25 * max((dien_tich(b) for _, b in persons), default=float("inf"))
    cua_goc = [(p, c) for p, c in cua_goc if dien_tich(p) <= to_nhat]
    cua_minh = None if cua_minh is None else [(p, c) for p, c in cua_minh if dien_tich(p) <= to_nhat]
    ung_vien = []
    for p, cf in cua_goc:
        ho_tro = 1.0 if cua_minh is None else max([c for q, c in cua_minh if iou(p, q) > 0.3], default=0)
        if cf >= 0.2 and ho_tro >= 0.05:
            ung_vien.append((p, cf, int(cf >= 0.5)))
    for p, cf in cua_minh or []:
        ho_tro = max([c for q, c in cua_goc if iou(p, q) > 0.3], default=0)
        # YOLO goc hay goi dien thoai la 'remote' (dieu khien TV) -> cung tinh la co thay (do: anh mo bat them 3/59, bao nham them 1/300)
        if cf >= 0.2 and (ho_tro >= 0.03 or any(ten == "remote" and iou(p, b) > 0.3 for ten, b in vat)):
            # YOLO goc chi thay rat mo (< 0.1): tinh la diem thap, khong du de "xac nhan" cho cac khung khac (27/12, test5 Desk 4: 0,04 tren ban tay go laptop)
            ung_vien.append((p, cf, int(cf >= conf and ho_tro >= 0.1)))
    giu = []
    for p, cf, chac in sorted(ung_vien, key=lambda z: (-z[2], -z[1])):
        if all(iou(p, q[:4]) <= 0.4 for q in giu) and not la_vat_de_nham(p, cf, vat, persons):
            # Rat det (ngang >= 2,8 lan cao) = thuong la dien thoai NAM TREN BAN duoi ban tay, chua cam len (26/12, test6 giay 0-4,5)
            # -> khong bat dau bao, chi giu trang thai da co. Dien thoai dang dung chi 5,6% det nhu vay (754 mau van phong)
            giu.append(tuple(p) + (-1 if p[2] - p[0] >= 2.8 * (p[3] - p[1]) else chac,))
    # chac = -1: chi thay mo mo (tay che bot dien thoai) -> KHONG dung de bao moi, chi de giu trang thai da xac nhan
    for p, cf in sorted([(p, c) for p, c in cua_minh or [] if c >= 0.2] + [(p, c) for p, c in cua_goc if c >= 0.1], key=lambda z: -z[1]):
        if all(iou(p, q[:4]) <= 0.4 for q in giu) and not la_vat_de_nham(p, cf, vat, persons):
            # -0.5: model tu train thay ro (>= 0.4) nhung YOLO goc khong thay o khung nay -> chi tinh khi YOLO goc vua xac nhan o cung cho (xem duoc_xac_nhan)
            mot_minh = p[2] - p[0] < 2.8 * (p[3] - p[1]) and any(c >= 0.4 and iou(p, q) > 0.6 for q, c in cua_minh or [])
            giu.append(tuple(p) + (-0.5 if mot_minh else -1,))
    return giu


def nam_tren_ban(ph, kp, s, c=0.3, xa=0.45):
    """Dien thoai nam CANH tay chu khong cam: khoang cach tu ban tay (keo dai cang tay them 40%) den mep dien thoai > xa * be ngang vai, o ca 2 tay.
    Chi ket luan khi thay du 2 vai, 2 khuyu, 2 co tay (quay can tay thi thuoc do sai -> khong ket luan).
    Do 26/12: 120 anh dang cam that deu < 0,25 (bo nham 0); dien thoai nam canh laptop trong video Test3: 0,61-0,72."""
    if any(kp[i][2] < c for i in range(5, 11)):
        return False
    for tay, khuyu in ((9, 7), (10, 8)):
        x, y = (kp[tay][k] + 0.4 * (kp[tay][k] - kp[khuyu][k]) for k in (0, 1))
        if math.hypot(max(ph[0] - x, 0, x - ph[2]), max(ph[1] - y, 0, y - ph[3])) <= xa * s:
            return False
    return True


def cam_tren_tay(ph, kp, person_box, k_tay=1.0, k_dau=0.8, c=0.3):
    """Dien thoai co dang duoc dung khong: tam dien thoai sat co tay (cam tren tay) hoac sat mui / tai (dang nghe goi).
    kp: 17 diem COCO [(x, y, do tin)] cua nguoi. Thuoc do = be ngang vai (it nhat 12% chieu cao nguoi), neu khong thay vai: 1/4 chieu cao.
    Tra ve muc gan: <= 1 la dang cam / dang nghe (cang nho cang sat), > 1 la khong; None khi khong thay tay va dau.
    Do tren anh COCO (nguong 0,2): bat dung 68% -> 61%, bao nham 3,3% -> 2,4%; phan 'mat' gom ca dien thoai nam tren ban."""
    h = person_box[3] - person_box[1]
    if kp[5][2] >= c and kp[6][2] >= c:
        s = max(math.dist(kp[5][:2], kp[6][:2]), 0.12 * h)
    else:
        s = 0.25 * h
    cx, cy = tam(ph)
    co = 0.5 * math.hypot(ph[2] - ph[0], ph[3] - ph[1])
    tay = [math.hypot(cx - kp[i][0], cy - kp[i][1]) for i in (9, 10) if kp[i][2] >= c]
    dau = [math.hypot(cx - kp[i][0], cy - kp[i][1]) for i in (0, 3, 4) if kp[i][2] >= c]
    if not tay and not dau:
        return None
    if not any(d <= k_dau * s for d in dau):                # khong phai dang ap tai
        s2 = max([s] + [math.dist(kp[a][:2], kp[b][:2]) for a, b in ((9, 7), (10, 8)) if kp[a][2] >= c and kp[b][2] >= c])
        if nam_tren_ban(ph, kp, s2, c):
            return 9.0
    return min([d / (k_tay * s + co) for d in tay] + [d / (k_dau * s + co) for d in dau])


def sat_dau(ph, kp, person_box, c=0.3):
    """Dien thoai ap sat dau (dang nghe goi): tam dien thoai gan mui / tai."""
    h = person_box[3] - person_box[1]
    s = max(math.dist(kp[5][:2], kp[6][:2]), 0.12 * h) if kp[5][2] >= c and kp[6][2] >= c else 0.25 * h
    cx, cy = tam(ph)
    gan = 0.64 * s + 0.25 * math.hypot(ph[2] - ph[0], ph[3] - ph[1])
    return any(kp[i][2] >= c and math.hypot(cx - kp[i][0], cy - kp[i][1]) <= gan for i in (0, 3, 4))


def loc_theo_tay(phones, model_tay, net, q, persons, mo_rong=0.1, imgsz=320, chu_cua=None, diem_minh=None, dau_chac=0.5):
    """Bo dien thoai nam tren ban / khong ai cam (vd hop den, so, chuot): chay YOLO pose tren anh cat nhung nguoi
    co dien thoai trong vung minh. Giu dien thoai sat tay hoac dau cua mot nguoi (them track_id nguoi do vao cuoi);
    khong thay tay va dau cua ai -> giu nguyen (khong ket luan duoc).
    chu_cua: moi dien thoai -> tap track_id nhung nguoi co the la chu (thay no trong anh cat cua chinh ho).
    diem_minh: diem model tu train cua moi dien thoai (None = khong xet). Ap sat dau ma model tu train < dau_chac -> chi la thay mo (-1):
    YOLO goc goi ca ong nghe DIEN THOAI BAN la 'cell phone' 0,5-0,8, con model tu train phan lon < 0,3; nghe di dong that 0,73-0,92 (27/12)."""
    chu_cua = chu_cua or [{tid for tid, _ in persons} for _ in phones]
    H, W = net.shape[0] / q, net.shape[1] / q
    can = [(tid, b) for tid, b in persons if any(tid in c and phone_thuoc_nguoi(p[:4], b, 0.25) for p, c in zip(phones, chu_cua))]
    if not can:
        return phones
    crops, meta = [], []
    for tid, (x1, y1, x2, y2) in can:
        dx, dy = (x2 - x1) * mo_rong, (y2 - y1) * mo_rong
        a, b, c, d = max(0, x1 - dx), max(0, y1 - dy), min(W, x2 + dx), min(H, y2 + dy)
        if c - a >= 8 and d - b >= 8:
            crops.append(net[int(b * q):int(d * q), int(a * q):int(c * q)])
            meta.append((tid, (x1, y1, x2, y2), a, b))
    kps = []
    for r, (tid, box, a, b) in zip(model_tay.predict(crops, imgsz=imgsz, conf=0.25, verbose=False) if crops else [], meta):
        if len(r.boxes) == 0 or r.keypoints is None:
            continue
        bx = [[v / q + o for v, o in zip(z, (a, b, a, b))] for z in r.boxes.xyxy.tolist()]
        j = max(range(len(bx)), key=lambda j: iou(bx[j], box))
        if iou(bx[j], box) > 0.3:
            kps.append((tid, box, [(x / q + a, y / q + b, cf) for (x, y), cf in
                                   zip(r.keypoints.xy[j].tolist(), r.keypoints.conf[j].tolist())]))
    giu = []
    for i, (p, c) in enumerate(zip(phones, chu_cua)):
        if diem_minh is not None and diem_minh[i] is not None and diem_minh[i] < dau_chac and p[4] != -1 and any(
                tid in c and sat_dau(p[:4], kp, box) for tid, box, kp in kps):
            p = tuple(p[:4]) + (-1,)
        xet = [(cam_tren_tay(p[:4], kp, box), tid) for tid, box, kp in kps if tid in c and phone_thuoc_nguoi(p[:4], box, 0.25)]
        cam = [(m, tid) for m, tid in xet if m is not None and m <= 1]
        if cam:
            giu.append(tuple(p[:5]) + (min(cam)[1],))        # nhieu nguoi cung gan: chu la nguoi co tay sat nhat
        elif all(m is None for m, _ in xet):
            giu.append(tuple(p[:5]) + ((min(c),) if len(c) == 1 else ()))
    return giu


def tim_phone_trong_nguoi(model_phone, frame, persons, imgsz=320, conf=0.5, mo_rong=0.1, model_vat=None, khung_net=None, imgsz_vat=None,
                          model_tay=None):
    """Tang 2: cat rieng tung nguoi, tim dien thoai trong anh cat, tra ve box theo toa do khung hinh goc.
    Dien thoai nho tren camera xa duoc phong to len theo anh cat -> de phat hien hon.
    model_vat: YOLO goc (yolo11s) chay tren cung anh cat de 2 model cung quyet dinh (xem chon_phone).
    khung_net: cung khung hinh nhung do phan giai cao hon -> cat nguoi tu day, nguoi ngoi xa van ro dien thoai.
    imgsz_vat: co anh cho YOLO goc (mac dinh = imgsz; 640 nhin ro hon nhung cham hon).
    model_tay: YOLO pose (yolo11n-pose) -> chi giu dien thoai dang cam tren tay / sat tai (xem loc_theo_tay).
    Nguoi NHO trong hinh (canh dai < 250 px tren khung net): cat rong 25% va phong len 640 px, dien thoai ~15 px moi thay duoc (26/12, test6).
    Nguoi co binh thuong giu 320 px: phong 640 cho tat ca lam bao nham tang gap doi.
    model_phone = None: chi dung YOLO goc. Khong co model_vat: chi dung model tu train, nguong conf."""
    H, W = frame.shape[:2]
    net = frame if khung_net is None else khung_net
    q = net.shape[1] / W
    crops, goc, nho, chu = [], [], [], []
    for tid, (x1, y1, x2, y2) in persons:
        la_nho = max(x2 - x1, y2 - y1) * q < 250
        le = max(mo_rong, 0.25) if la_nho else mo_rong
        dx, dy = int((x2 - x1) * le), int((y2 - y1) * le)
        a, b, c, d = max(0, x1 - dx), max(0, y1 - dy), min(W, x2 + dx), min(H, y2 + dy)
        if c - a >= 8 and d - b >= 8:
            crops.append(net[int(b * q):int(d * q), int(a * q):int(c * q)])
            goc.append((a, b))
            nho.append(la_nho)
            chu.append((tid, (x1, y1, x2, y2)))
    if not crops:
        return []

    def chay(model, nguong, imgsz):
        """Tra ve [danh sach (ten, box, diem)] theo tung anh cat."""
        ds = [[] for _ in crops]
        for co, loai in ((imgsz, False), (max(640, imgsz), True)):
            i = [k for k in range(len(crops)) if nho[k] == loai]
            for k, r in zip(i, model.predict([crops[k] for k in i], imgsz=co, conf=nguong, verbose=False) if i else []):
                a, b = goc[k]
                for box, c, cf in zip((r.boxes.xyxy.cpu().numpy() / q).round().astype(int).tolist(), r.boxes.cls.cpu().numpy().astype(int).tolist(),
                                      r.boxes.conf.cpu().numpy().tolist()):
                    ds[k].append((r.names[c].lower(), (box[0] + a, box[1] + b, box[2] + a, box[3] + b), cf))
        return ds

    rong = [[] for _ in crops]
    cua_minh = [[(p, cf) for ten, p, cf in ds if ten in TEN_PHONE]
                for ds in (chay(model_phone, 0.05 if model_vat is not None else conf, imgsz) if model_phone is not None else rong)]
    # 26/12 (video 13536405): xet RIENG anh cat cua tung nguoi. Vat chi hien ro trong anh cat cua nguoi ngoi canh thi khong tinh cho nguoi nay.
    nhan = []                                                 # [(x1, y1, x2, y2, chac), track_id]
    if model_vat is None:
        nhan = [(tuple(p) + (1,), chu[k][0], None) for k, ds in enumerate(cua_minh) for p, _ in ds]
    else:
        thay = chay(model_vat, 0.03, imgsz_vat or imgsz)
        cua_goc = [[(p, cf) for ten, p, cf in ds if ten in TEN_PHONE] for ds in thay]
        # Camera nhin tu tren xuong: nguoi ngoi "lon nguoc" so voi anh YOLO da hoc -> voi nguoi nho, xoay anh 180 do tim them 1 lan.
        # Nguong 0,4: tren 210 anh khong co dien thoai khong bao nham lan nao (26/12, video test.2)
        i = [k for k in range(len(crops)) if nho[k]]
        for k, r in zip(i, model_vat.predict([crops[k][::-1, ::-1].copy() for k in i], imgsz=640, conf=0.4, verbose=False) if i else []):
            h, w = crops[k].shape[:2]
            for (x1, y1, x2, y2), c, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if r.names[int(c)].lower() in TEN_PHONE:
                    cua_goc[k].append((tuple(int(round(z / q)) + o for z, o in zip((w - x2, h - y2, w - x1, h - y1), goc[k] * 2)), max(cf, 0.5)))
                    if model_phone is not None and not any(iou(cua_goc[k][-1][0], p) > 0.3 for p, _ in cua_minh[k]):
                        cua_minh[k].append((cua_goc[k][-1][0], 0.05))      # huong lon nguoc: model tu train khong duoc hoc, YOLO goc xoay lai la du
        for k, ds in enumerate(thay):
            minh = cua_minh[k]
            if nho[k]:        # goc man hinh may tinh lo ra sau dau hay bi model tu train tuong la dien thoai ap tai (26/12, test.mp4)
                man = [p for ten, p, cf in ds if ten in ("tv", "laptop") and cf >= 0.1]
                minh = [(p, cf) for p, cf in minh if not any(ty_le_trong_ban(p, m) >= 0.8 and dien_tich(m) >= 1.3 * dien_tich(p) for m in man)]
            nhan += [(p, chu[k][0], None if nho[k] or model_phone is None else max([c for z, c in minh if iou(z, p[:4]) > 0.3], default=0))
                     for p in chon_phone(minh if model_phone is not None else None, cua_goc[k],
                                                        [(ten, p) for ten, p, cf in ds if cf >= (0.1 if ten == "remote" else 0.25)], [chu[k]], conf)]
    # Cung 1 dien thoai thay trong anh cat cua nhieu nguoi -> gop lai, nho nhung nguoi co the la chu
    ra, chu_cua, diem = [], [], []                            # diem: diem model tu train; None = nguoi nho, khong xet luat ap sat dau
    for p, tid, dm in sorted(nhan, key=lambda z: -z[0][4]):
        # lan thay mo mo (chac = -1) cua nguoi nay khong duoc gop vao lan thay ro cua nguoi khac -> khong bi gan nham chu
        k = next((k for k, x in enumerate(ra) if iou(x[:4], p[:4]) > 0.4 and (x[4] < 0) == (p[4] < 0)), None)
        if k is None:
            ra.append(p); chu_cua.append({tid}); diem.append(dm)
        else:
            chu_cua[k].add(tid)
            diem[k] = None if dm is None or diem[k] is None else max(diem[k], dm)
    if model_tay is not None and ra:
        return loc_theo_tay(ra, model_tay, net, q, persons, mo_rong, chu_cua=chu_cua, diem_minh=diem)
    return [p + (min(c),) if len(c) == 1 else p for p, c in zip(ra, chu_cua)]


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

    def hien(ten):
        # chu tren hinh de tieng Anh cho dong bo: "Ban 1" -> "Desk 1" (ten ban ben trong van la "Ban 1")
        return ten.replace("Ban ", "Desk ", 1) if ten.startswith("Ban ") else ten

    def ten_tt(tt):
        return tt["trang_thai"] + (" + PHONE USAGE" if tt["phone"] else "")

    def mau_muc(dang_co, canh):
        return XANH if not dang_co else (DO if canh else CAM)

    # Ban: khung ban + khung nguoi ngoi o ban
    o_ban = set()
    for ten, tt in kq["ban"].items():
        if tt["trang_thai"] == "OUT OF VIEW":
            continue
        m = mau_muc(tt["trang_thai"] != "WORKING", tt["canh_bao"])
        x1, y1, x2, y2 = ds_ban[ten]
        cv2.rectangle(frame, (x1, y1), (x2, y2), m, 1 if tt["trang_thai"] == "WORKING" else 2)
        if tt["box"] is not None:
            o_ban.add(tt["tid"])
            bx1, by1, bx2, by2 = tt["box"]
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), m, 2)
        chu = f"{hien(ten)} - {ten_tt(tt)}" + (f" {tt['giay']:.0f}s" if tt["trang_thai"] != "WORKING" else "")
        nhan(chu, x1, y1, m)

    # Nguoi khong ngoi ban: dang di lai / tu tap / dung dien thoai
    trong_nhom = {tid for g in kq["nhom_tu_tap"] for tid in g}
    ghe_cua = {tt["chu"]: ten for ten, tt in kq["ban"].items() if tt["chu"] is not None}   # chu ghe -> ten ghe
    for tid, (x1, y1, x2, y2) in persons:
        if tid in o_ban:
            continue
        ten_nguoi = f"{hien(ghe_cua[tid])} (left desk)" if tid in ghe_cua else f"ID {tid}"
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

    for (x1, y1, x2, y2) in kq["phone_box"]:
        cv2.rectangle(frame, (x1, y1), (x2, y2), VANG, 2)
        cv2.putText(frame, "phone", (x1, y2 + 14), FONT, 0.45, VANG, 1, cv2.LINE_AA)

    # Bang trang thai goc trai (nen den mo)
    dong = [(TRANG, "AI OFFICE MONITORING", False), (TRANG, f"t = {kq['t']:05.1f}s", False)]
    for ten, tt in kq["ban"].items():
        m = XAM if tt["trang_thai"] == "OUT OF VIEW" else mau_muc(tt["trang_thai"] != "WORKING", tt["canh_bao"])
        dong.append((m, f"{hien(ten)} - {ten_tt(tt)}", True))
    if kq["nhom_tu_tap"]:
        dong.append((mau_muc(True, kq["tu_tap_canh_bao"]),
                     f"GATHERING - {max(len(g) for g in kq['nhom_tu_tap'])} people", True))
    so_lam = sum(tt["trang_thai"] == "WORKING" for tt in kq["ban"].values())
    dong.append((TRANG, f"Working: {so_lam}  Alerts: {len(kq['canh_bao'])}", False))
    cao = min(frame.shape[0], 12 + 20 * len(dong))
    rong = min(frame.shape[1], 290)
    frame[0:cao, 0:rong] = (frame[0:cao, 0:rong] * 0.4).astype(frame.dtype)
    for k, (m, chu, cham) in enumerate(dong):
        y = 22 + 20 * k
        if cham:
            cv2.circle(frame, (16, y - 5), 5, m, -1)
        cv2.putText(frame, chu, (28 if cham else 10, y), FONT, 0.48, m, 1, cv2.LINE_AA)
    return frame
