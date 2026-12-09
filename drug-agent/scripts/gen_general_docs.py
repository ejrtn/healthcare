"""약이 아닌 규칙 문서(G) + 질문 + 정답 문장 생성 — build_select_sft.py가 쓴다.

목적: '질문에 해당하는 문장을 빠짐없이, 관계없는 것은 빼고 고르는' 능력을 약 지식 없이 배우게 한다.
문서는 약 설명서처럼 [항목]별 문장으로 되어 있고, 문장마다 '어떤 조건에 해당하는 문장인지' 태그가 있다.
질문은 조건을 바로 말하거나(직접) 생활 표현으로 돌려 말한다(간접: '스텐트 시술' → 심장질환, '초등 3학년' → 만 8~9세).
정답 = 질문의 조건과 태그가 맞는 문장 (코드로 정해지므로 사람 검수가 필요 없다).

질문 종류
  cond      조건 하나 (직접 / 간접 표현)
  age       나이·키·몸무게 (문서의 '만 N세 미만' 등과 비교. 경계에 걸쳐 애매하면 만들지 않음)
  multi     두 사람 (조건 둘)
  topic     운영 시간·이용 방법 같은 일반 정보
  none      문서에 없는 조건 → '없음'
  object    물건 → 종류 (보조배터리 → 리튬 배터리, 아몬드 → 견과류)
  list      목록에서 성질이 맞는 것 모두 (다리가 네 개인 동물)
  combo     함께 쓰면 안 되는 조합 (DUR과 같은 형식, 가상의 제품 이름)
술·음주는 쓰지 않는다 (약 평가의 술 질문을 처음 보는 종류로 남겨 둠).
"""
import random
import re

from build_router_sft import j

# ── 조건: 문서에 쓰는 말 / 질문의 직접 표현 / 간접 표현 (모두 '…요.'로 끝나는 상태 문장) ──
COND = {
    "preg": (["임산부", "임신 중이거나 임신 가능성이 있는 여성", "임부"],
             ["임신 중이에요.", "임신했어요.", "지금 임산부예요."],
             ["배 속에 아기가 {m}개월째예요.", "다음 달이 출산 예정일이에요.", "산부인과에서 임신 확인을 받았어요.",
              "입덧 때문에 요즘 고생하고 있어요.", "태교 여행 중이에요."]),
    "heart": (["심장질환이 있는 사람", "심장병 환자", "심혈관 질환이 있는 사람"],
              ["심장병이 있어요.", "심장이 안 좋아요."],
              ["작년에 심장 스텐트 시술을 받았어요.", "협심증 진단을 받았어요.", "부정맥 때문에 병원에 다녀요.",
               "심근경색으로 입원한 적이 있어요."]),
    "bp": (["고혈압 환자", "혈압이 높은 사람"],
           ["혈압이 높아요.", "고혈압이 있어요."],
           ["혈압약을 매일 먹고 있어요.", "건강검진에서 혈압이 160 넘게 나왔어요."]),
    "back": (["허리나 목에 질환이 있는 사람", "척추 질환이 있는 사람"],
             ["허리가 안 좋아요.", "척추에 문제가 있어요."],
             ["허리 디스크 수술을 받았어요.", "목 디스크 때문에 물리치료를 받고 있어요.", "척추측만증이 있어요."]),
    "surgery": (["최근 3개월 이내에 수술을 받은 사람"],
                ["얼마 전에 수술을 받았어요."],
                ["지난달에 맹장 수술을 했어요.", "두 달 전에 무릎 수술을 받았어요.", "3주 전에 개복 수술을 받았어요."]),
    "injury": (["팔다리에 골절이나 부상이 있는 사람", "깁스나 보호대를 한 사람"],
               ["다리를 다쳤어요.", "뼈가 부러졌어요."],
               ["발목이 부러져서 깁스 중이에요.", "손목 인대를 다쳐서 보호대를 차고 있어요.", "축구하다가 정강이뼈에 금이 갔어요."]),
    "seizure": (["광과민성 발작을 겪은 적이 있는 사람", "뇌전증이 있는 사람"],
                ["뇌전증이 있어요.", "발작을 한 적이 있어요."],
                ["어릴 때 번쩍이는 화면을 보다가 경련을 일으킨 적이 있어요.", "간질 때문에 신경과에 다니고 있어요."]),
    "motion": (["멀미가 심한 사람", "어지럼증이 있는 사람"],
               ["멀미가 심해요.", "어지럼증이 있어요."],
               ["차만 타면 속이 울렁거리고 토할 것 같아요.", "배를 타면 꼭 토하는 편이에요.", "자주 핑 돌고 어질어질해요."]),
    "asthma": (["천식 등 호흡기 질환이 있는 사람"],
               ["천식이 있어요.", "호흡기 질환이 있어요."],
               ["밤마다 숨이 쌕쌕거려서 흡입기를 써요.", "조금만 뛰어도 숨이 차고 기침이 멈추지 않아요."]),
    "skin": (["피부병이 있거나 상처가 아물지 않은 사람", "전염성 피부 질환이 있는 사람"],
             ["피부병이 있어요.", "상처가 있어요."],
             ["무릎에 넘어져서 난 상처가 아직 안 아물었어요.", "수두에 걸려서 몸에 물집이 났어요.", "발에 무좀이 심해요."]),
    "ear": (["중이염 등 귀 질환이 있는 사람"],
            ["귀에 병이 있어요.", "중이염이 있어요."],
            ["귀에서 진물이 나서 이비인후과에 다니고 있어요.", "고막에 구멍이 났다고 들었어요."]),
    "diabetes": (["당뇨병 환자", "혈당 조절이 필요한 사람"],
                 ["당뇨가 있어요.", "당뇨병이 있어요."],
                 ["인슐린 주사를 맞고 있어요.", "혈당이 높아서 식단 관리를 하고 있어요."]),
    "tattoo": (["최근 6개월 이내에 문신이나 반영구 화장을 한 사람"],
               ["얼마 전에 문신을 했어요."],
               ["지난주에 눈썹 반영구를 했어요.", "석 달 전에 팔에 타투를 새겼어요."]),
    "postpartum": (["출산 후 6개월이 지나지 않은 여성"],
                   ["얼마 전에 출산했어요."],
                   ["두 달 전에 아기를 낳았어요.", "산후조리원에서 나온 지 얼마 안 됐어요."]),
    "fever": (["열이 나거나 감기 증상이 있는 사람"],
              ["감기에 걸렸어요.", "열이 나요."],
              ["어제부터 목이 붓고 38도까지 올랐어요.", "콧물이 나고 으슬으슬 추워요."]),
    "stomach": (["위장이 약한 사람", "위염이 있는 사람"],
                ["위가 약해요.", "위염이 있어요."],
                ["매운 걸 먹으면 속이 쓰려서 고생해요.", "위내시경에서 위염 진단을 받았어요."]),
}
BODY = {"heart", "bp", "back", "injury", "seizure", "motion", "asthma", "diabetes", "preg", "fever"}  # 이용 중 이상이 생길 수 있는 몸 상태
WHO_ADULT = ["", "아버지가 ", "어머니가 ", "남편이 ", "아내가 ", "친구가 ", "할머니가 "]
WHO_PREG = ["", "아내가 ", "언니가 ", "며느리가 ", "딸이 "]

# ── 사람 나이 표현 → 만 나이 범위 [lo, hi) ──
def age_people(rng):
    """(표현 상태 문장, 주어, lo, hi)"""
    out = []
    g = rng.randint(1, 6)
    out.append((f"초등학교 {g}학년이에요.", rng.choice(["아들이 ", "딸이 ", "조카가 ", "손주가 "]), 5 + g, 7 + g))
    n = rng.randint(2, 17)
    out.append((f"{n}살이에요.", rng.choice(["아이가 ", "아들이 ", "딸이 ", "손녀가 "]), n, n + 1))
    m = rng.randint(2, 11)
    out.append((f"{m}개월이에요.", rng.choice(["아기가 ", "우리 아기가 ", "조카가 "]), m / 12, (m + 1) / 12))
    out.append(("중학생이에요.", rng.choice(["아들이 ", "딸이 ", "동생이 "]), 12, 16))
    out.append(("고등학생이에요.", rng.choice(["아들이 ", "딸이 ", "동생이 "]), 15, 19))
    out.append(("유치원에 다녀요.", rng.choice(["아이가 ", "딸이 ", "아들이 "]), 3, 7))
    out.append(("돌이 막 지났어요.", rng.choice(["아기가 ", "조카가 "]), 1, 1.5))
    out.append(("올해 환갑이세요.", rng.choice(["아버지가 ", "어머니가 "]), 59, 61))
    out.append(("칠순을 넘기셨어요.", rng.choice(["할아버지가 ", "할머니가 "]), 70, 80))
    out.append(("여든이 넘으셨어요.", rng.choice(["할아버지가 ", "할머니가 "]), 80, 95))
    out.append(("대학교 신입생이에요.", rng.choice(["동생이 ", "딸이 ", "아들이 "]), 18, 20))
    out.append((f"{rng.randint(25, 50)}살이에요.", rng.choice(["제가 ", "남편이 ", "아내가 "]), 25, 51))
    return out

# 문서의 숫자 조건: (종류, 비교, 값). 나이는 만 나이(년), 키 cm, 몸무게 kg
def num_match(rule, lo, hi):
    """질문 사람 범위 [lo, hi)가 조건에 '확실히' 드는지: True / False / None(애매 → 이 질문은 만들지 않음)"""
    _, op, v = rule
    if op == "<":
        return True if hi <= v else False if lo >= v else None
    return True if lo >= v else False if hi <= v else None  # ">="


# ── 문장 틀 (약 설명서 말투: 금지 / 상의 / 참고) ──
def subj(phrase):
    return j(phrase, "은", "는")


class Doc:
    def __init__(self, item, short=None):
        self.item = item
        self.short = short or item
        self.sections = {}  # 항목 → [(문장, 태그 집합)]

    def add(self, sec, text, tags=()):
        assert text.endswith(".") and "\n" not in text
        self.sections.setdefault(sec, []).append((text, set(tags)))

    def units(self, doc_id):
        out = []
        for sec, sents in self.sections.items():
            for i, (t, tags) in enumerate(sents):
                out.append({"key": f"G{doc_id}:{sec}:{i}", "section": sec, "item": self.item, "text": t, "tags": tags})
        return out


# 분야: 이름, 항목 이름(금지/주의/안내/이용법/기타), 동작(금지 동사, 질문 동작), 쓸 조건, 일반 정보
DOMAINS = {
    "ride": dict(
        names=["번개 롤러코스터", "회오리 바이킹", "구름 열기구", "자이로 드롭", "해적선 스윙", "급류 타기", "4D 우주 비행",
               "번지 슬링샷", "회전 그네", "범퍼카"],
        places=["하늘랜드", "별빛월드", "푸른숲 테마파크", "꿈나라 놀이공원", "바다랜드"],
        secs=("이용 제한", "주의사항", "탑승 안내", "탑승 방법", "기타"),
        verb="탑승하", ask=["{x} 타도 돼요?", "{x} 탈 수 있나요?", "{x} 같이 타려고 하는데 괜찮을까요?", "{x} 태워도 될까?"],
        conds=["preg", "heart", "bp", "back", "surgery", "injury", "motion", "seizure"],
        nums=[("age", "<", (4, 6, 7, 8, 10)), ("height", "<", (100, 110, 120, 130, 140)), ("age", ">=", (65, 70)),
              ("weight", ">=", (100, 110, 120))],
        info={"hours": ["운영 시간은 오전 10시부터 오후 9시까지입니다.", "우천 시에는 운행을 잠시 멈출 수 있습니다."],
              "how": ["탑승 전 안전바가 잠겼는지 직원이 확인합니다.", "가방과 소지품은 탑승장 옆 보관함에 두십시오.",
                      "탑승 시간은 약 3분입니다."],
              "price": ["자유이용권으로 탑승할 수 있습니다.", "1회 탑승권은 5천 원입니다."]}),
    "theater": dict(
        names=["영화 〈어둠의 숲〉", "영화 〈마지막 항해〉", "영화 〈별을 쫓는 아이〉", "영화 〈붉은 사막〉", "공연 〈빛의 서커스〉",
               "영화 〈도시의 밤〉"],
        places=["한빛시네마 4D관", "중앙극장", "별빛아트홀", "시네마타운 특별관"],
        secs=("관람 제한", "관람 시 주의사항", "관람 안내", "입장 방법", "기타"),
        verb="관람하", ask=["{x} 보러 가도 돼요?", "{x} 같이 봐도 될까요?", "{x} 데리고 봐도 되나?", "{x} 관람할 수 있나요?"],
        conds=["seizure", "preg", "heart", "back", "motion", "bp"],
        nums=[("age", "<", (12, 15, 18)), ("age", "<", (4, 5, 7))],
        info={"hours": ["상영 시간은 약 2시간 10분입니다.", "상영 시작 10분 뒤부터는 입장할 수 없습니다."],
              "how": ["입장 시 모바일 티켓의 QR 코드를 보여 주십시오.", "좌석은 예매할 때 지정합니다."],
              "price": ["일반 관람료는 1만 4천 원입니다.", "조조 상영은 4천 원 할인됩니다."]}),
    "pool": dict(
        names=["실내 수영장", "파도풀", "유아 풀", "찜질방 불가마", "건식 사우나", "온천 노천탕"],
        places=["시민체육센터", "물빛 워터파크", "해오름 스파", "한강 레포츠센터"],
        secs=("이용 제한", "이용 시 주의사항", "이용 안내", "입장 방법", "기타"),
        verb="이용하", ask=["{x} 들어가도 돼요?", "{x} 이용해도 될까요?", "{x} 같이 가도 되나요?", "{x} 데려가도 돼?"],
        conds=["skin", "ear", "heart", "bp", "preg", "fever", "surgery", "diabetes"],
        nums=[("age", "<", (6, 8, 10, 13)), ("age", ">=", (65, 70)), ("age", "<", (1, 2, 3))],
        info={"hours": ["매주 월요일은 휴관합니다.", "이용 시간은 오전 6시부터 오후 10시까지입니다."],
              "how": ["입장 전 샤워를 하고 수영모를 쓰십시오.", "개인 사물함 열쇠는 안내 데스크에서 받습니다."],
              "price": ["1회 이용료는 성인 6천 원, 어린이 4천 원입니다."]}),
    "blood": dict(
        names=["전혈 헌혈", "혈장 헌혈", "혈소판 헌혈"],
        places=["헌혈의 집 중앙센터", "헌혈의 집 역앞센터", "헌혈의 집 대학로센터"],
        secs=("헌혈 제한", "헌혈 전 주의사항", "헌혈 안내", "헌혈 절차", "기타"),
        verb="헌혈하", ask=["{x} 해도 돼요?", "{x} 할 수 있을까요?", "{x} 하러 가도 되나요?"],
        conds=["tattoo", "postpartum", "preg", "fever", "surgery", "heart", "diabetes", "bp"],
        nums=[("age", "<", (16, 17)), ("age", ">=", (70,)), ("weight", "<", (45, 50))],
        info={"hours": ["평일은 오전 9시부터 오후 8시까지 운영합니다.", "주말과 공휴일은 오후 6시까지 운영합니다."],
              "how": ["신분증을 가지고 오십시오.", "문진표를 작성한 뒤 간호사와 면담합니다.", "헌혈 후 10분 이상 쉬십시오."],
              "price": ["헌혈 후 기념품을 드립니다."]}),
    "extreme": dict(
        names=["번지점프", "짚라인", "실내 클라이밍", "패러글라이딩 체험", "래프팅", "스카이워크"],
        places=["푸른계곡 레저파크", "산마루 체험장", "강변 액티비티센터"],
        secs=("참가 제한", "참가 전 주의사항", "참가 안내", "체험 방법", "기타"),
        verb="참가하", ask=["{x} 해도 될까요?", "{x} 체험할 수 있나요?", "{x} 같이 하려는데 괜찮아요?", "{x} 시켜도 돼?"],
        conds=["heart", "bp", "back", "preg", "surgery", "injury", "seizure", "asthma"],
        nums=[("age", "<", (8, 10, 12, 14)), ("weight", ">=", (95, 100, 110)), ("height", "<", (120, 130, 140)),
              ("age", ">=", (60, 65))],
        info={"hours": ["체험은 오전 9시부터 오후 5시까지 30분 간격으로 진행합니다.", "강풍이나 비가 오면 체험이 취소됩니다."],
              "how": ["체험 전 10분 동안 안전 교육을 받습니다.", "안전 장비는 현장에서 빌려 드립니다.",
                      "편한 운동화를 신고 오십시오."],
              "price": ["체험비는 1인 3만 원입니다."]}),
}
# 음식(알레르기): 종류 → 문서에 쓰는 재료 예 / 질문에 쓰는 같은 종류 재료
ALLERGEN = {
    "견과류": (["호두", "아몬드", "캐슈너트", "잣"], ["아몬드", "호두", "피스타치오", "캐슈너트", "마카다미아"]),
    "갑각류": (["새우", "게살", "랍스터"], ["새우", "꽃게", "대게", "가재", "랍스터"]),
    "우유": (["우유", "치즈", "버터", "생크림"], ["우유", "치즈", "요거트", "버터"]),
    "달걀": (["달걀", "마요네즈"], ["계란", "달걀", "메추리알"]),
    "밀": (["밀가루", "빵가루"], ["밀가루", "빵", "국수"]),
    "대두": (["두부", "된장", "콩"], ["두부", "콩", "두유"]),
    "조개류": (["굴", "홍합", "바지락"], ["굴", "홍합", "바지락", "전복"]),
    "메밀": (["메밀"], ["메밀", "메밀국수"]),
}
DISHES = ["해물 크림 파스타", "견과 샐러드", "모둠 해물찜", "치즈 돈가스", "메밀 비빔면", "굴 국밥", "새우 볶음밥", "두부 전골",
          "에그 샌드위치", "견과 브라우니", "매운 짬뽕", "해물 파전"]
RESTAURANTS = ["바다식당", "하나분식", "초록 비스트로", "할매 국밥집", "숲속 카페"]
# 기내 반입: 종류 → 문서 표현 / 질문 물건
CARRY = {
    "리튬 배터리": ("보조배터리 등 리튬 배터리", ["보조배터리", "노트북 여분 배터리", "카메라 여분 배터리"]),
    "인화성": ("라이터 연료, 부탄가스 등 불이 붙기 쉬운 물품", ["부탄가스", "캠핑용 가스", "라이터 충전용 가스"]),
    "날붙이": ("칼, 가위 등 날이 있는 물품", ["과도", "가위", "커터칼", "맥가이버칼"]),
    "액체": ("100mL를 넘는 액체·젤류", ["생수 500mL", "대용량 샴푸", "스킨 200mL", "향수 150mL"]),
    "동물": ("반려동물", ["강아지", "고양이"]),
    "스포츠": ("골프채, 야구방망이 등 운동 용품", ["골프채", "야구방망이", "하키 스틱"]),
}
CARRY_RULE = {"리튬 배터리": "부치는 짐(위탁 수하물)에 넣지 말고 기내에만 가지고 타십시오.",
              "인화성": "기내에 가지고 타거나 부치는 짐에 넣지 마십시오.",
              "날붙이": "기내에 가지고 타지 말고 부치는 짐에 넣으십시오.",
              "액체": "기내에 가지고 타지 마십시오.",
              "동물": "탑승 수속 전에 예약하고 직원에게 먼저 알리십시오.",
              "스포츠": "기내에 가지고 타지 말고 부치는 짐으로 보내십시오."}
AIRLINES = ["하늘항공", "푸른항공", "구름에어", "별빛항공"]
# 동물원 목록: 동물 → 성질
ANIMALS = {
    "사자": {"legs4", "mammal"}, "기린": {"legs4", "mammal"}, "코끼리": {"legs4", "mammal"}, "얼룩말": {"legs4", "mammal"},
    "호랑이": {"legs4", "mammal"}, "하마": {"legs4", "mammal"}, "코뿔소": {"legs4", "mammal"}, "불곰": {"legs4", "mammal"},
    "거북이": {"legs4", "eggs"}, "악어": {"legs4", "eggs"}, "펭귄": {"legs2", "eggs", "bird"}, "타조": {"legs2", "eggs", "bird"},
    "독수리": {"legs2", "eggs", "bird", "fly"}, "앵무새": {"legs2", "eggs", "bird", "fly"},
    "플라밍고": {"legs2", "eggs", "bird", "fly"}, "부엉이": {"legs2", "eggs", "bird", "fly"}, "뱀": {"eggs"},
    "돌고래": {"mammal"},
}
ANIMAL_Q = {
    "legs4": ["다리가 네 개인 동물은 어디서 볼 수 있어요?", "네 발로 걷는 동물만 보고 싶은데 어디로 가면 돼요?"],
    "legs2": ["다리가 두 개인 동물은 어디에 있어요?", "두 발로 걷는 동물을 보고 싶어요. 어디로 가요?"],
    "fly": ["하늘을 날 수 있는 동물은 어디서 봐요?", "날개로 날아다니는 동물을 아이한테 보여 주고 싶어요. 어디에 있어요?"],
    "eggs": ["알을 낳는 동물은 어디에 있어요?", "알에서 태어나는 동물만 골라서 보고 싶은데요?"],
    "mammal": ["젖을 먹여 새끼를 키우는 동물은 어디서 볼 수 있어요?", "포유류는 어디에 있어요?"],
    "bird": ["새 종류는 어디서 볼 수 있어요?", "아이가 새를 좋아하는데 어디로 가면 돼요?"],
}
def zoo_place(a):
    p = ANIMALS[a]
    if a in ("사자", "호랑이", "불곰"):
        return ["맹수관", "맹수 마을"]
    if a in ("뱀", "악어", "거북이"):
        return ["파충류관", "열대관"]
    if a in ("돌고래", "펭귄"):
        return ["아쿠아리움", "바다 동물관"]
    if "bird" in p:
        return ["새들의 숲", "물새 연못", "조류관"]
    return ["초원관", "큰 동물 마당", "아프리카 초원"]
ZOOS = ["하늘동물원", "푸른숲 동물원", "어린이대공원 동물원"]
# 함께 쓰면 안 되는 생활용품 조합 (DUR 형식): 성분 쌍 → 사유
COMBO = {("차아염소산나트륨", "염산"): "유독한 염소 가스 발생", ("차아염소산나트륨", "암모니아"): "유독한 클로라민 가스 발생",
         ("과산화수소", "아세트산"): "부식성 과아세트산 생성", ("차아염소산나트륨", "아세트산"): "염소 가스 발생",
         ("수산화나트륨", "염산"): "급격한 발열과 튀김"}
COMBO_PRODUCTS = {"차아염소산나트륨": ["하얀빛 표백제", "뽀송 곰팡이제거제", "클린락스"],
                  "염산": ["반짝 변기세정제", "싹싹 욕실클리너"], "암모니아": ["맑은창 유리세정제"],
                  "과산화수소": ["산소톡 얼룩제거제"], "아세트산": ["새콤 식초세정제", "물때싹 구연산스프레이"],
                  "수산화나트륨": ["뚫어펑 배수관세정제"]}
COMBO_OK = ["순한 주방세제", "보들 섬유유연제", "고운 손세정제"]  # 목록에 없는 제품 (조합 없음)

STYLE_END = ["", "", " 걱정돼서요.", " 괜찮을지 모르겠어요."]


def cond_phrase(rng, c):
    return rng.choice(COND[c][0])


def build_rule_doc(rng, dom_name):
    """조건 문서 1개 → (Doc, 쓴 조건 목록, 숫자 조건 목록)"""
    D = DOMAINS[dom_name]
    name = rng.choice(D["names"])
    doc = Doc(f"{rng.choice(D['places'])} {name}", name)
    s_ban, s_care, s_info, s_how, s_etc = D["secs"]
    v = D["verb"]
    conds = rng.sample(D["conds"], rng.randint(3, min(6, len(D["conds"]))))
    nums = []
    for kind, op, vals in rng.sample(D["nums"], rng.randint(1, min(3, len(D["nums"])))):
        if any(n[0] == kind and n[1] == op for n in nums):
            continue
        nums.append((kind, op, rng.choice(vals)))
    # 금지 / 상의로 나눈다 (약 설명서처럼 여러 조건을 한 문장에 나열하기도 함)
    rng.shuffle(conds)
    k = rng.randint(1, len(conds) - 1)
    ban, care = conds[:k], conds[k:]

    def listed(cs):
        return ", ".join(cond_phrase(rng, c) for c in cs)
    if len(ban) >= 2 and rng.random() < 0.6:
        doc.add(s_ban, f"{subj(listed(ban))} {v}지 마십시오.", {("c", c) for c in ban})
    else:
        for c in ban:
            doc.add(s_ban, f"{subj(cond_phrase(rng, c))} {v}지 마십시오.", {("c", c)})
    if len(care) >= 2 and rng.random() < 0.6:
        doc.add(s_care, f"{subj(listed(care))} {v}기 전에 직원과 상의하십시오.", {("c", c) for c in care})
    else:
        for c in care:
            doc.add(s_care, rng.choice([f"{subj(cond_phrase(rng, c))} {v}기 전에 직원과 상의하십시오.",
                                        f"{subj(cond_phrase(rng, c))} 의사와 상의한 뒤 {v}십시오."]), {("c", c)})
    # 같은 조건이 다른 문장에 한 번 더 나오기도 한다 (약 설명서의 금지 + 상의처럼) → 빠짐없이 고르는 연습
    for c in conds:
        if rng.random() < 0.35:
            during = c in BODY and rng.random() < 0.6
            doc.add(s_care, f"{subj(cond_phrase(rng, c))} {v}는 중에 몸에 이상이 느껴지면 즉시 중지하고 직원에게 알리십시오." if during
                    else f"{subj(cond_phrase(rng, c))} {v}기 전에 미리 직원에게 알려 주십시오.", {("c", c)})
    unit = {"age": "만 {v}세", "height": "키 {v}cm", "weight": "몸무게 {v}kg"}
    for kind, op, val in nums:
        lab = unit[kind].format(v=val)
        if kind == "age" and val < 3 and op == "<":
            lab = f"{int(val * 12)}개월" if val < 1 else f"만 {val}세"
        cmp_ = "미만" if op == "<" else "이상"
        rule = (kind, op, val)
        if kind == "age" and op == "<" and dom_name != "blood" and rng.random() < 0.5:
            doc.add(s_care, f"{lab} {cmp_} 어린이는 보호자와 함께 {v}십시오.", {("n", rule)})
        elif kind == "age" and op == ">=":
            doc.add(s_care, f"{lab} {cmp_}의 고령자는 {v}기 전에 직원과 상의하십시오.", {("n", rule)})
        else:
            who = "어린이" if kind != "weight" else "사람"
            doc.add(s_ban, f"{lab} {cmp_}인 {subj(who)} {v}지 마십시오.", {("n", rule)})
    # 일반 정보 (질문과 관계없는 문장이 섞이도록)
    for topic, sents in D["info"].items():
        sec = s_how if topic == "how" else s_info if topic == "hours" else s_etc
        for s in rng.sample(sents, rng.randint(1, len(sents))):
            doc.add(sec, s, {("t", topic)})
    return doc, conds, nums


def person_state(rng, c, direct):
    who = rng.choice(WHO_PREG if c in ("preg", "postpartum") else WHO_ADULT)
    st = rng.choice(COND[c][1] if direct else COND[c][2]).format(m=rng.randint(3, 8))
    return (who + st) if who else st


def q_rule(rng, dom_name, doc, conds, nums):
    """조건 문서에서 질문 하나 → (질문, 맞는 태그 판정 함수, 종류) 또는 None"""
    D = DOMAINS[dom_name]
    x = rng.choice(["이거", doc.short, doc.short])
    ask = rng.choice(D["ask"]).format(x=x)
    r = rng.random()
    if r < 0.38:  # 조건 하나 (간접 70%)
        c = rng.choice(conds)
        direct = rng.random() < 0.3
        return f"{person_state(rng, c, direct)} {ask}{rng.choice(STYLE_END)}", {("c", c)}, None, "cond_d" if direct else "cond_i"
    if r < 0.62:  # 나이·키·몸무게
        if not nums:
            return None
        kind, op, val = rng.choice(nums)
        if kind == "age":
            st, who, lo, hi = rng.choice(age_people(rng))
            if num_match((kind, op, val), lo, hi) is not True:
                return None
            return f"{who}{st} {ask}", set(), ("age", lo, hi), "age"
        if kind == "height":
            h = val - rng.randint(5, 25) if rng.random() < 0.8 else val + rng.randint(5, 30)
            if not (h < val):
                return None
            return f"아이 키가 {h}cm예요. {ask}", set(), ("height", h, h + 0.5), "age"
        w = val + rng.randint(3, 30) if op == ">=" else val - rng.randint(2, 10)
        return f"{rng.choice(['제가 ', '남편이 ', ''])}몸무게가 {w}kg이에요. {ask}", set(), ("weight", w, w + 0.5), "age"
    if r < 0.74:  # 두 사람
        if len(conds) < 2:
            return None
        c1, c2 = rng.sample(conds, 2)
        return (f"{person_state(rng, c1, False)} {person_state(rng, c2, rng.random() < 0.5)} 둘 다 같이 가려는데 {ask}",
                {("c", c1), ("c", c2)}, None, "multi")
    if r < 0.86:  # 문서에 없는 조건 → 없음
        absent = [c for c in COND if c not in conds]
        c = rng.choice(absent)
        return f"{person_state(rng, c, rng.random() < 0.4)} {ask}", {("c", c)}, None, "none"
    topic = rng.choice(["hours", "how", "price"])
    tq = {"hours": ["{x} 몇 시까지 해요?", "{x} 언제 운영해요?"], "how": ["{x} 어떻게 이용하는 거예요?", "{x} 하기 전에 뭘 준비해요?"],
          "price": ["{x} 얼마예요?", "{x} 비용이 어떻게 돼요?"]}[topic]
    return rng.choice(tq).format(x=x), {("t", topic)}, None, "topic"


def matches(tags, want, person):
    if tags & want:
        return True
    if person:
        kind, lo, hi = person
        return any(t[0] == "n" and t[1][0] == kind and num_match(t[1], lo, hi) is True for t in tags)
    return False


def gen_rule(rng, doc_id):
    dom = rng.choice(list(DOMAINS))
    doc, conds, nums = build_rule_doc(rng, dom)
    for _ in range(20):
        q = q_rule(rng, dom, doc, conds, nums)
        if q:
            break
    else:
        return None
    question, want, person, qtype = q
    us = doc.units(doc_id)
    gold = [i for i, u in enumerate(us) if matches(u["tags"], want, person)]
    if qtype != "none" and not gold:
        return None
    return {"domain": dom, "qtype": qtype, "question": question, "units": us, "gold": gold}


def gen_food(rng, doc_id):
    dish = rng.choice(DISHES)
    doc = Doc(f"{rng.choice(RESTAURANTS)} {dish}")
    classes = rng.sample(list(ALLERGEN), rng.randint(2, 4))
    doc.add("메뉴 소개", f"{subj(dish)} 매일 아침 준비한 재료로 만듭니다.", {("t", "intro")})
    doc.add("원재료", "주요 재료는 " + ", ".join(rng.choice(ALLERGEN[c][0]) for c in classes) + " 등입니다.",
            {("a", c) for c in classes} | {("t", "ingr")})
    ban = classes[:rng.randint(1, len(classes))]
    for c in ban:
        ex = rng.choice(ALLERGEN[c][0])
        doc.add("알레르기 정보", f"{c}({ex})가 들어 있으므로 {c} 알레르기가 있는 사람은 먹지 마십시오.", {("a", c)})
    extra = []
    if rng.random() < 0.6:
        doc.add("섭취 시 주의사항", "맵기가 강하므로 위장이 약한 사람은 맵기를 조절하십시오.", {("c", "stomach")})
        extra.append("stomach")
    if rng.random() < 0.4:
        doc.add("섭취 시 주의사항", "익히지 않은 해산물이 들어 있으므로 임산부는 먹지 마십시오.", {("c", "preg")})
        extra.append("preg")
    age = rng.choice([3, 5, 7]) if rng.random() < 0.4 else None
    if age:
        doc.add("섭취 시 주의사항", f"만 {age}세 미만 어린이에게는 먹이지 마십시오.", {("n", ("age", "<", age))})
    doc.add("포장·보관", "포장한 음식은 냉장 보관하고 당일 드십시오.", {("t", "keep")})
    doc.add("기타", "영업시간은 오전 11시부터 오후 9시까지입니다.", {("t", "hours")})
    r = rng.random()
    ask = rng.choice(["이거 먹어도 될까요?", f"{dish} 시켜도 돼요?", "이 메뉴 먹여도 괜찮을까요?", "먹어도 돼?"])
    person = None
    if r < 0.55:  # 같은 종류의 다른 재료로 물음 (간접)
        c = rng.choice(classes)
        food = rng.choice(ALLERGEN[c][1])
        who = rng.choice(["", "아이가 ", "남편이 ", "친구가 ", "딸이 "])
        st = rng.choice([f"{j(food, '을', '를')} 먹으면 두드러기가 나요.", f"{food} 알레르기가 있어요.",
                         f"{food} 먹고 입술이 부은 적이 있어요."])
        question, want, qtype = f"{who}{st} {ask}", {("a", c)}, "object"
    elif r < 0.7:  # 문서에 없는 종류 → 없음
        c = rng.choice([c for c in ALLERGEN if c not in classes])
        food = rng.choice(ALLERGEN[c][1])
        question, want, qtype = f"{food} 알레르기가 있어요. {ask}", {("a", c)}, "none"
    elif r < 0.85 and (extra or age):
        if age and (not extra or rng.random() < 0.5):
            st, who, lo, hi = rng.choice(age_people(rng))
            if num_match(("age", "<", age), lo, hi) is not True:
                return None
            question, want, person, qtype = f"{who}{st} {ask}", set(), ("age", lo, hi), "age"
        else:
            c = rng.choice(extra)
            question, want, qtype = f"{person_state(rng, c, rng.random() < 0.3)} {ask}", {("c", c)}, "cond_i"
    else:
        question, want, qtype = rng.choice([("포장해 가도 돼요? 어떻게 보관해요?", {("t", "keep")}),
                                            ("뭐가 들어가요?", {("t", "ingr")})]) + ("topic",)
    us = doc.units(doc_id)
    gold = [i for i, u in enumerate(us) if matches(u["tags"], want, person)]
    if qtype != "none" and not gold:
        return None
    return {"domain": "food", "qtype": qtype, "question": question, "units": us, "gold": gold}


def gen_carry(rng, doc_id):
    doc = Doc(f"{rng.choice(AIRLINES)} 수하물 안내")
    classes = rng.sample(list(CARRY), rng.randint(3, 5))
    for c in classes:
        phrase = CARRY[c][0]
        s = f"{subj(phrase)} {CARRY_RULE[c]}"
        doc.add("반입 제한", s, {("o", c)})
    doc.add("수하물 안내", "일반석 무료 위탁 수하물은 23kg 1개입니다.", {("t", "free")})
    doc.add("수하물 안내", "기내 수하물은 10kg 이하 1개까지 가지고 탈 수 있습니다.", {("t", "cabin")})
    doc.add("기타", "출발 1시간 전까지 탑승 수속을 마치십시오.", {("t", "time")})
    if rng.random() < 0.8:
        c = rng.choice(classes)
        qtype = "object"
    else:
        c = rng.choice([c for c in CARRY if c not in classes])
        qtype = "none"
    obj = rng.choice(CARRY[c][1])
    question = rng.choice([f"{obj} 캐리어에 넣어서 부쳐도 돼요?", f"{obj} 들고 비행기 타도 되나요?",
                           f"여행 가는데 {obj} 챙겨 가도 돼요?"])
    us = doc.units(doc_id)
    gold = [i for i, u in enumerate(us) if ("o", c) in u["tags"]]
    if qtype != "none" and not gold:
        return None
    return {"domain": "carry", "qtype": qtype, "question": question, "units": us, "gold": gold}


def gen_zoo(rng, doc_id):
    doc = Doc(f"{rng.choice(ZOOS)} 관람 안내")
    names = rng.sample(list(ANIMALS), rng.randint(8, 13))
    for a in names:
        doc.add("전시 동물", f"{j(a, '은', '는')} {rng.choice(zoo_place(a))}에서 볼 수 있습니다.", {("p", p) for p in ANIMALS[a]})
    doc.add("관람 안내", "관람 시간은 오전 9시부터 오후 6시까지입니다.", {("t", "hours")})
    doc.add("관람 시 주의사항", "동물에게 먹이를 주지 마십시오.", {("t", "rule")})
    doc.add("관람 시 주의사항", "유리창을 두드리지 마십시오.", {("t", "rule")})
    props = [p for p in ANIMAL_Q if any(p in ANIMALS[a] for a in names)]
    p = rng.choice(props)
    us = doc.units(doc_id)
    gold = [i for i, u in enumerate(us) if ("p", p) in u["tags"]]
    return {"domain": "zoo", "qtype": "list", "question": rng.choice(ANIMAL_Q[p]), "units": us, "gold": gold}


def gen_combo(rng, doc_id):
    doc = Doc("생활용품 함께 쓰면 안 되는 조합")
    pairs = rng.sample(list(COMBO), rng.randint(2, len(COMBO)))
    prods = {}
    for a, b in pairs:
        pa, pb = rng.choice(COMBO_PRODUCTS[a]), rng.choice(COMBO_PRODUCTS[b])
        prods[(a, b)] = (pa, pb)
        doc.add("함께 쓰면 안 되는 조합", f"{pa}({a}) + {pb}({b}): {COMBO[(a, b)]}.", {("x", (a, b))})
    us = doc.units(doc_id)
    if rng.random() < 0.75:
        ab = rng.choice(pairs)
        pa, pb = prods[ab]
        gold = [i for i, u in enumerate(us) if ("x", ab) in u["tags"]]
        qtype = "combo"
    else:  # 목록에 없는 제품과 함께
        pa = rng.choice([p for ab in pairs for p in prods[ab]])
        pb = rng.choice(COMBO_OK)
        gold, qtype = [], "none"
    if rng.random() < 0.5:
        pa, pb = pb, pa
    question = rng.choice([f"{j(pa, '이랑', '랑')} {pb} 섞어서 써도 돼요?", f"{pa} 쓰고 바로 {pb} 뿌려도 되나요?",
                           f"화장실 청소할 때 {j(pa, '과', '와')} {pb} 같이 써도 될까요?"])
    return {"domain": "combo", "qtype": qtype, "question": question, "units": us, "gold": gold}


GENS = [(gen_rule, 0.62), (gen_food, 0.14), (gen_carry, 0.08), (gen_zoo, 0.06), (gen_combo, 0.10)]


def generate(n, seed):
    """G 예제 n개: [{domain, qtype, question, units, gold}] (units에 tags 포함 — 학습 입력에는 안 씀)"""
    rng = random.Random(seed)
    out, seen = [], set()
    doc_id = 0
    fns, ws = zip(*GENS)
    while len(out) < n:
        fn = rng.choices(fns, weights=ws)[0]
        ex = fn(rng, doc_id)
        doc_id += 1
        if not ex or re.search(r"(?<![수기])술|음주|알코올|맥주|소주|와인", ex["question"]):
            continue
        sig = (ex["question"], tuple(u["text"] for u in ex["units"]))  # 같은 질문이라도 문서가 다르면 다른 예제
        if sig in seen:
            continue
        seen.add(sig)
        out.append(ex)
    return out
