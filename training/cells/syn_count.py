# [SYN count] マルチホップ（2段）の問題を機械的に合成できる数を数える（作るのではなく数えるだけ。問題文・答えの中身は表示しない）
#   (1) JEMHopQA の事実をつなげる: (X, 関係1, Y) と (Y, 関係2, Z) →「Xの関係1の関係2は？」→ Z
#   (2) auto-wiki-qa の問題を2つつなげる: 問題1（記事 T1、答え = 別の記事の名前 E）＋ 問題2（記事 E、質問文に E が出てくる、答え C）
#       → 問題2の E を「問題1を名詞の形に直したもの」に置き換える（例:「七人の侍の音楽を担当したのは誰？」→「七人の侍の音楽を担当した人物」）
#   抜け道を防ぐ条件: 1段目の根拠に最終の答え C が書かれていない・2段目の根拠に起点の記事名 T1 が書かれていない
# 実行: 単独で（GPU 不要）。/content/rag_data（配布データ）が必要。auto-wiki-qa の読み込みを含めて 10〜20分の見込み
import os, re, json, time, random, pickle, collections, unicodedata, subprocess, functools
import numpy as np

LOCAL_DATA = "/content/rag_data"
SUB4_CACHE = "/content/rag_dev_cache/d4_stage1.pkl"   # あれば dev 評価用の200問（とその事実）を除く
SYN_ART_MAX = 120      # 根拠のチャンクを探す、記事の先頭からのチャンク数
SYN_PER_E = 3          # (2) 同じ橋渡しの記事 E から作る問題の上限（「日本」などに偏らないように）
SYN_SAMPLE = 300       # (2) コーパスで根拠のチャンクを確認する標本の数
SEED = 0
_DATE_LIKE = re.compile(r"^[0-9年月日代世紀]+$")


def norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower()


def clean(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s))).strip()


def nospace(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s)))


def strip_paren(t):
    return re.sub(r"\s*[（(][^（）()]*[）)]\s*$", "", str(t))


# ---- チャンクと記事名の表（提出用と同じ形式。title_index.pkl があれば読み込む）----
CHUNKS_DIR = LOCAL_DATA + "/data/chunks"
CHUNK_FILES = sorted(f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl"))
CHUNK_OFFSETS = np.load(LOCAL_DATA + "/index/chunk_offsets.npy")
N_CHUNKS = len(CHUNK_OFFSETS)
_handles = {}


def get_chunks(ids):
    out = []
    for cid in ids:
        file_no, offset, length = CHUNK_OFFSETS[int(cid)]
        name = CHUNK_FILES[int(file_no)]
        if name not in _handles:
            _handles[name] = open(os.path.join(CHUNKS_DIR, name), "rb")
        _handles[name].seek(int(offset))
        out.append(json.loads(_handles[name].read(int(length))))
    return out


t0 = time.time()
_tip = next((p for p in (LOCAL_DATA + "/title_index.pkl", "/content/rag_dev_cache/title_index.pkl") if os.path.isfile(p)), None)
if _tip:
    with open(_tip, "rb") as f:
        ART_TITLES, ART_CHUNKS, CHUNK_ART = pickle.load(f)
else:
    _art_id, ART_TITLES, ART_CHUNKS = {}, [], []
    CHUNK_ART = np.full(N_CHUNKS, -1, dtype=np.int32)
    for _name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, _name), encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                a = _art_id.get(c["title"])
                if a is None:
                    a = _art_id[c["title"]] = len(ART_TITLES)
                    ART_TITLES.append(c["title"])
                    ART_CHUNKS.append([])
                ART_CHUNKS[a].append(int(c["chunk_id"]))
                CHUNK_ART[int(c["chunk_id"])] = a
    for lst in ART_CHUNKS:
        lst.sort()
    with open(LOCAL_DATA + "/title_index.pkl", "wb") as f:
        pickle.dump((ART_TITLES, ART_CHUNKS, CHUNK_ART), f)
NT2ART, KEY2ARTS, TKEY = {}, collections.defaultdict(list), []
for a, t in enumerate(ART_TITLES):
    NT2ART.setdefault(norm(t), a)
    k = norm(strip_paren(t))
    TKEY.append(k)
    if len(k) >= 3 and not _DATE_LIKE.match(k):
        KEY2ARTS[k].append(a)
print("[SYN] 記事 %d（%.0f s）" % (len(ART_TITLES), time.time() - t0))


def art_of(name):
    # 名前 → 記事（記事名の完全一致。無ければ末尾の括弧を除いた照合で1つに決まるときだけ。日付・数字だけの名前は除く）
    k = norm(name)
    if not k or _DATE_LIKE.match(k):
        return None
    if k in NT2ART:
        return NT2ART[k]
    arts = KEY2ARTS.get(norm(strip_paren(name)), [])
    return arts[0] if len(arts) == 1 else None


@functools.lru_cache(maxsize=3000)
def art_texts(a):
    return tuple(norm(c["text"]) for c in get_chunks(ART_CHUNKS[a][:SYN_ART_MAX]))


def find_chunk(a, g):
    # 記事 a の本文で、g（正規化済み）を含む最初のチャンクの本文（正規化済み）。無ければ None
    return next((t for t in art_texts(a) if g and g in t), None)


EXCLUDE = set()
if os.path.isfile(SUB4_CACHE):
    with open(SUB4_CACHE, "rb") as f:
        EXCLUDE = {q["q_id"] for q in pickle.load(f)["SUB4"]}
print("[SYN] dev 評価用の問題を除く: %d 問%s" % (len(EXCLUDE), "" if EXCLUDE else "（記録が無いので除かない）"))

# ======================= (1) JEMHopQA の事実をつなげる =======================
JEM_DIR = "/content/JEMHopQA"
if not os.path.isdir(JEM_DIR):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/aiishii/JEMHopQA", JEM_DIR], check=True)
jem = []
for sp in ("train", "dev"):
    with open("%s/corpus_ver1.2/%s_ver1.2.json" % (JEM_DIR, sp), encoding="utf-8") as f:
        jem += json.load(f)
EX_FACTS = {(norm(d[0]), norm(d[1])) for e in jem if e["qid"] in EXCLUDE for d in e["derivations"] if len(d) >= 2}
facts, _seen = [], set()
for e in jem:
    if e["qid"] in EXCLUDE:
        continue
    for d in e["derivations"]:
        if len(d) < 3 or not norm(d[0]) or not norm(d[1]):
            continue
        key = (norm(d[0]), norm(d[1]))
        if key in EX_FACTS or key in _seen:
            continue
        objs = [clean(x) for x in (d[2] if isinstance(d[2], list) else [d[2]]) if norm(x) and norm(x) not in ("yes", "no")]
        if objs:
            _seen.add(key)
            facts.append({"qid": e["qid"], "type": e.get("type"), "subj": clean(d[0]), "rel": clean(d[1]), "objs": objs})
by_subj = collections.defaultdict(list)
for f_ in facts:
    by_subj[norm(f_["subj"])].append(f_)
CHAINS = {}
for f1 in facts:
    for o in f1["objs"]:
        for f2 in by_subj.get(norm(o), []):
            if norm(f2["subj"]) != norm(f1["subj"]):
                CHAINS.setdefault((norm(f1["subj"]), norm(f1["rel"]), norm(f2["rel"])), (f1, o, f2))
cnt1 = collections.Counter()
JEM_SYN = []
for f1, o, f2 in CHAINS.values():
    same = f1["qid"] == f2["qid"]
    tag = "同じ問題の中のつながり（元の組み合わせ型と同じ）" if same else "問題をまたぐつながり（新しい問題）"
    cnt1[tag + ": つながり"] += 1
    a1, a2 = art_of(f1["subj"]), art_of(f2["subj"])
    if a1 is None or a2 is None:
        continue
    cnt1[tag + ": 2記事ともコーパスにある"] += 1
    d1 = find_chunk(a1, norm(o))
    cs = [c for c in f2["objs"] if find_chunk(a2, norm(c))]
    if d1 is None or not cs:
        continue
    cnt1[tag + ": 両方の根拠のチャンクがある"] += 1
    c = cs[0]
    d2 = find_chunk(a2, norm(c))
    if norm(c) in d1 or (len(TKEY[a1]) >= 2 and TKEY[a1] in d2):
        continue
    cnt1[tag + ": 抜け道なし（採用候補）"] += 1
    JEM_SYN.append({"question": f1["subj"] + "の" + f1["rel"] + "の" + f2["rel"] + "は？", "answer": c,
                    "t1": ART_TITLES[a1], "e": ART_TITLES[a2], "same": same})
print("[SYN (1)] JEMHopQA の事実 %d（重複・dev 評価用を除く）" % len(facts))
for k in sorted(cnt1):
    print("  %-50s %d" % (k, cnt1[k]))

# ======================= (2) auto-wiki-qa の問題を2つつなげる =======================
from datasets import load_dataset

t0 = time.time()
awq = load_dataset("cl-nagoya/auto-wiki-qa", split="train")
TT, QQ, AA = awq["title"], awq["query"], awq["answer"]
ART_ROW = [NT2ART.get(norm(t)) for t in TT]
print("[SYN (2)] auto-wiki-qa %d 問 / 記事がコーパスにある %d 問（%.0f s）" % (len(TT), sum(a is not None for a in ART_ROW), time.time() - t0))

# 問題2の候補: 記事 E についての問題で、質問文に E の記事名（括弧を除く）が出てくるもの
t0 = time.time()
Q2_BY_ART = collections.defaultdict(list)
for i, a in enumerate(ART_ROW):
    if a is None:
        continue
    k = TKEY[a]
    g = norm(AA[i])
    if len(k) >= 2 and k in norm(QQ[i]) and 2 <= len(g) <= 30 and g not in k:
        Q2_BY_ART[a].append(i)
print("[SYN (2)] 問題2の候補（質問文に自分の記事名が出てくる）%d 問・%d 記事（%.0f s）"
      % (sum(len(v) for v in Q2_BY_ART.values()), len(Q2_BY_ART), time.time() - t0))

# 問題1: 答えが別の記事の名前で、質問文が「〜は誰／どこ／何？」「〜のは誰／どこ／何？」の形のもの → 名詞の形に直す
_Q1 = re.compile(r"^(?P<stem>.+?)(?P<p>のは|は)(?P<w>誰|だれ|どこ|何|なに)(?:ですか|でしょうか|か)?[?？。]?$")
_NOUN = {"誰": "人物", "だれ": "人物", "どこ": "場所", "何": "もの", "なに": "もの"}
t0 = time.time()
cnt2 = collections.Counter()
order = list(range(len(TT)))
random.Random(SEED).shuffle(order)
per_e = collections.Counter()
AWQ_SYN = []
for i in order:
    t1 = ART_ROW[i]
    if t1 is None:
        continue
    e = art_of(AA[i])
    if e is None or e == t1:
        continue
    cnt2["a 問題1: 答えが別の記事の名前"] += 1
    m = _Q1.match(nospace(QQ[i]))
    if not m:
        continue
    np_ = m.group("stem") + (_NOUN[m.group("w")] if m.group("p") == "のは" else "")
    if len(np_) < 4 or norm(AA[i]) in norm(np_):
        continue
    cnt2["b 問題1: 名詞の形に直せる"] += 1
    if not Q2_BY_ART.get(e):
        continue
    cnt2["c 橋渡しの記事 E に問題2がある"] += 1
    if per_e[e] >= SYN_PER_E:
        continue
    for j in Q2_BY_ART[e]:
        s2 = nospace(QQ[j])
        pos = s2.lower().find(TKEY[e])
        c = clean(AA[j])
        gc_ = norm(c)
        if pos < 0 or gc_ in norm(np_) or gc_ == norm(AA[i]):
            continue
        # 抜け道を防ぐ条件（auto-wiki-qa の元の文で判定）: 問題1の文に C が無い・問題2の文に T1 が無い
        if gc_ in norm(awq[i]["text"]) or (len(TKEY[t1]) >= 2 and TKEY[t1] in norm(awq[j]["text"])):
            cnt2["  （抜け道ありで除外した組）"] += 1
            continue
        AWQ_SYN.append({"question": s2[:pos] + np_ + s2[pos + len(TKEY[e]):], "answer": c, "bridge": clean(AA[i]),
                        "t1": t1, "e": e, "i": i, "j": j})
        per_e[e] += 1
        cnt2["d 抜け道なしの2段の問題（E ごとに %d 問まで）" % SYN_PER_E] += 1
        break
print("[SYN (2)] つなげる処理 %.0f s" % (time.time() - t0))
for k in sorted(cnt2):
    print("  %-50s %d" % (k, cnt2[k]))
print("  橋渡しの記事 E の種類 %d / 起点の記事 T1 の種類 %d / 質問文の平均文字数 %.1f" % (
    len({x["e"] for x in AWQ_SYN}), len({x["t1"] for x in AWQ_SYN}),
    np.mean([len(x["question"]) for x in AWQ_SYN]) if AWQ_SYN else 0))

# 標本で、配布コーパスのチャンクに根拠があるか（1段目: T1 の記事に E の名前、2段目: E の記事に C）と、抜け道なしか
smp = random.Random(SEED + 1).sample(AWQ_SYN, min(SYN_SAMPLE, len(AWQ_SYN)))
ok = collections.Counter()
for x in smp:
    d1 = find_chunk(x["t1"], norm(x["bridge"]))
    d2 = find_chunk(x["e"], norm(x["answer"]))
    ok["1段目の根拠のチャンクがある"] += d1 is not None
    ok["2段目の根拠のチャンクがある"] += d2 is not None
    ok["両方あり・抜け道なし"] += (d1 is not None and d2 is not None and norm(x["answer"]) not in d1
                              and not (len(TKEY[x["t1"]]) >= 2 and TKEY[x["t1"]] in d2))
print("[SYN (2)] 標本 %d 問の確認: %s" % (len(smp), {k: "%d（%.0f%%）" % (v, 100 * v / max(1, len(smp))) for k, v in ok.items()}))


def show_syn(src="awq", n=10, seed=0):
    # 手元で確かめる用（Claude には貼らない）: 合成した問題・答え・起点の記事・橋渡しの記事
    items = AWQ_SYN if src == "awq" else JEM_SYN
    for x in random.Random(seed).sample(items, min(n, len(items))):
        t1 = ART_TITLES[x["t1"]] if isinstance(x["t1"], int) else x["t1"]
        e = ART_TITLES[x["e"]] if isinstance(x["e"], int) else x["e"]
        print("-" * 80)
        print("問題:", x["question"], "／ 答え:", x["answer"])
        print("  起点の記事:", t1, "／ 橋渡しの記事:", e, ("／ 元の問題1: " + clean(QQ[x["i"]]) + " ／ 元の問題2: " + clean(QQ[x["j"]])) if src == "awq" else "")
# show_syn("awq")
# show_syn("jem")
