# [JEM loose] JEMHopQA の事実の根拠を、ゆるい判定で探し直す（件数だけ。中身は表示しない）。根拠がそろった問題を Drive に保存する
#   段階（A が最も厳しい。各事実は最初に見つかった段階で数える）
#     A コーパス・記事名一致（今）: 主語の記事のチャンクに目的語
#     B コーパス・同じチャンク: どの記事のチャンクでも、主語と目的語の両方が入っている（チャンクの記事名も文字列に含める）
#     C ほかのデータ・記事名一致: 使用可能データの段落で、記事名が主語と一致し目的語を含む（前回の JEM+ext と同じ）
#     D ほかのデータ・同じ段落: 使用可能データのどの段落でも、主語と目的語の両方が入っている
#   照合（全段階共通）: 正規化（NFKC・空白除去・小文字化・数字の区切りのカンマを除く）した文字列で、
#     主語 = そのまま / 末尾の括弧を除いた形 / かぎ括弧を除いた形（2文字以上）、
#     目的語 = そのまま / 括弧・かぎ括弧を除いた形 / 末尾の括弧書きを除いた形。日付（YYYY年M月D日）は「YYYY年」と「M月D日」が両方あれば一致
#   使用可能データ: auto-wiki-qa（全件）/ TyDi QA 日本語（全記事の段落）/ JSQuAD train / JaQuAD train・dev
#   単独で動く（CPU だけ。コーパス約100万チャンクと auto-wiki-qa 約238万件を1回ずつ走査するので 15〜40分）
import os, re, sys, json, glob, pickle, collections, subprocess, unicodedata, time
import numpy as np
import pandas as pd
from datasets import load_dataset
try:
    import ahocorasick
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyahocorasick"], check=True)
    import ahocorasick

if not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive
    drive.mount("/content/drive")
LOCAL_DATA = "/content/rag_data"
WORK = "/content/drive/MyDrive/LLM講座最終コンペ_work"
R6_PATH = WORK + "/syn/r6_data.jsonl"
JEM_LOOSE_OUT = WORK + "/syn/jem_loose.jsonl"  # 根拠がそろった問題（dev の200問を除く。事実ごとに段階を記録）
CAP_IDS, CAP_EXT, PARA_MAX = 5, 2, 800
for name, url in {"JEMHopQA": "https://github.com/aiishii/JEMHopQA", "JGLUE": "https://github.com/yahoojapan/JGLUE",
                  "JaQuAD": "https://github.com/SkelterLabsInc/JaQuAD"}.items():
    if not os.path.isdir("/content/" + name):
        subprocess.run(["git", "clone", "--depth", "1", url, "/content/" + name], check=True)

_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d{3})")
_BRACKETS = re.compile(r"[「」『』\"'“”()（）\[\]［］]")
_DATE = re.compile(r"^(\d{1,4})年(\d{1,2})月(\d{1,2})日$")


def norm2(s):
    return _DIGIT_COMMA.sub("", re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s))).lower())


def strip_paren(t):
    return re.sub(r"\s*[（(][^（）()]*[）)]\s*$", "", str(t))


def cut(text, objs):
    if len(text) <= PARA_MAX:
        return text
    low = unicodedata.normalize("NFKC", text).lower()
    pos = min([p for p in (low.find(unicodedata.normalize("NFKC", str(o)).lower()) for o in objs) if p >= 0] or [0])
    s = max(0, min(pos - PARA_MAX // 3, len(text) - PARA_MAX))
    return text[s:s + PARA_MAX]


# ---- 事実の一覧と、照合する文字列 ----
jem = []
for split in ("train", "dev"):
    with open("/content/JEMHopQA/corpus_ver1.2/%s_ver1.2.json" % split, encoding="utf-8") as f:
        jem += [dict(e, _split=split) for e in json.load(f)]
SUB4 = set()
with open(R6_PATH, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            if r["src"] == "jem" and r.get("sub4"):
                SUB4.add(r["q_id"])
assert len(SUB4) == 200, "dev の200問の印が R6 から読めない（%d）" % len(SUB4)
FACTS, Q_FACTS = [], []           # FACTS[fid] = dict、Q_FACTS[qi] = [fid, ...]
SKEY2FIDS = collections.defaultdict(set)   # 主語の文字列 → 事実
ALL_KEYS = set()                          # 照合する文字列（主語・目的語・日付の部分）
for e in jem:
    fids = []
    for d in (e.get("derivations") or []):
        if not d or not norm2(d[0]):
            continue
        objs = d[2] if len(d) > 2 else []
        objs = [x for x in (objs if isinstance(objs, list) else [objs]) if norm2(x)]
        fid = len(FACTS)
        sv = {v for v in (norm2(d[0]), norm2(strip_paren(d[0])), _BRACKETS.sub("", norm2(d[0]))) if len(v) >= 2}
        ov, dates = set(), []
        for o in objs:
            for v in (norm2(o), _BRACKETS.sub("", norm2(o)), norm2(strip_paren(o))):
                if v:
                    ov.add(v)
                    m = _DATE.match(v)
                    if m:
                        dates.append(("%s年" % m.group(1), "%s月%s日" % (m.group(2), m.group(3))))
        FACTS.append({"subject": d[0], "relation": d[1] if len(d) > 1 else "", "objects": objs,
                      "skeys": sv, "okeys": ov, "dates": dates, "ev": {"A": [], "B": [], "C": [], "D": []}})
        for v in sv:
            SKEY2FIDS[v].add(fid)
        ALL_KEYS.update(sv, ov, *[set(x) for x in dates])
        fids.append(fid)
    Q_FACTS.append(fids)
AC = ahocorasick.Automaton()
for k in ALL_KEYS:
    AC.add_word(k, k)
AC.make_automaton()
print("[JEM loose] JEMHopQA %d 問 / 事実 %d / 照合する文字列 %d" % (len(jem), len(FACTS), len(ALL_KEYS)))


def scan(text_norm, title_key, on_match):
    # text_norm に主語と目的語が両方ある事実ごとに on_match(fid, 記事名が主語と一致するか) を呼ぶ
    hits = {k for _, k in AC.iter(text_norm)}
    sfids = set()
    for k in hits:
        if k in SKEY2FIDS:
            sfids |= SKEY2FIDS[k]
    for fid in sfids:
        fa = FACTS[fid]
        if (fa["okeys"] & hits) or any(d0 in hits and d1 in hits for d0, d1 in fa["dates"]):
            on_match(fid, title_key in fa["skeys"])


# ---- コーパス（A・B）----
t0 = time.time()
CHUNKS_DIR = LOCAL_DATA + "/data/chunks"
n_chunks = 0
for name in sorted(f for f in os.listdir(CHUNKS_DIR) if f.startswith("chunks-") and f.endswith(".jsonl")):
    with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            n_chunks += 1
            cid = int(c["chunk_id"])

            def _m(fid, same, cid=cid):
                lst = FACTS[fid]["ev"]["A" if same else "B"]
                if len(lst) < CAP_IDS:
                    lst.append(cid)
            scan(norm2(c["title"] + c["text"]), norm2(strip_paren(c["title"])), _m)
print("[JEM loose] コーパス %d チャンク（%.0f s）" % (n_chunks, time.time() - t0))


def add_ext(src, title, text):
    def _m(fid, same):
        lst = FACTS[fid]["ev"]["C" if same else "D"]
        if len(lst) < CAP_EXT:
            lst.append({"src": src, "title": title, "text": cut(text, FACTS[fid]["objects"])})
    scan(norm2(title + text), norm2(strip_paren(title)), _m)


# ---- 使用可能データ（C・D）----
t0 = time.time()
awq = load_dataset("cl-nagoya/auto-wiki-qa", split="train")
_seen = set()
for b in awq.iter(batch_size=20000):
    for pid, t, x in zip(b["passage_id"], b["title"], b["text"]):
        if pid not in _seen:
            _seen.add(pid)
            add_ext("auto-wiki-qa", t, x)
del awq
print("[JEM loose] auto-wiki-qa 段落 %d（%.0f s）" % (len(_seen), time.time() - t0))
t0 = time.time()
n_doc = 0
for split in ("train", "validation"):
    ds = load_dataset("google-research-datasets/tydiqa", "primary_task", split=split)
    ds = ds.filter(lambda lang: lang == "japanese", input_columns=["language"])
    _tseen = set()
    for b in ds.iter(batch_size=1000):
        for t, doc in zip(b["document_title"], b["document_plaintext"]):
            if t in _tseen:
                continue
            _tseen.add(t)
            n_doc += 1
            for para in doc.split("\n"):
                if len(para.strip()) >= 20:
                    add_ext("TyDi QA", t, para.strip())
    del ds
print("[JEM loose] TyDi QA 記事 %d（%.0f s）" % (n_doc, time.time() - t0))
t0 = time.time()
with open("/content/JGLUE/datasets/jsquad-v1.3/train-v1.3.json", encoding="utf-8") as f:
    for art in json.load(f)["data"]:
        for p in art["paragraphs"]:
            ctx = p["context"]
            add_ext("JSQuAD", art["title"], ctx.split("[SEP]", 1)[1].strip() if "[SEP]" in ctx else ctx)
for fn in sorted(glob.glob("/content/JaQuAD/data/train/jaquad_train_*.json") + glob.glob("/content/JaQuAD/data/dev/*.json")):
    with open(fn, encoding="utf-8") as f:
        obj = json.load(f)
    for art in (obj.get("data", []) if isinstance(obj, dict) else obj):
        for p in art.get("paragraphs", [{"context": art.get("context", "")}]):
            add_ext("JaQuAD", art.get("title", ""), p.get("context", ""))
print("[JEM loose] JSQuAD・JaQuAD（%.0f s）" % (time.time() - t0))

# ---- 集計と保存 ----
LV = ["A", "B", "C", "D"]
for fa in FACTS:
    fa["level"] = next((l for l in LV if fa["ev"][l]), None)
fact_cnt = collections.Counter(fa["level"] or "なし" for fa in FACTS)
rows, saved = [], []
for e, fids in zip(jem, Q_FACTS):
    if not fids:
        continue
    lvs = [FACTS[i]["level"] for i in fids]
    qlv = None if None in lvs else max(lvs, key=LV.index)
    qid = "jem_" + str(e["qid"])
    rows.append({"split": e["_split"], "type": e.get("type"), "段階": qlv or "なし", "dev": qid in SUB4})
    if qlv and qid not in SUB4:
        facts = []
        for i in fids:
            fa = FACTS[i]
            cids = fa["ev"]["A"] or fa["ev"]["B"]
            facts.append({"subject": fa["subject"], "relation": fa["relation"], "objects": fa["objects"], "level": fa["level"],
                          "corpus_ids": cids, "ext": [] if cids else (fa["ev"]["C"] or fa["ev"]["D"])})
        saved.append({"q_id": qid, "split": e["_split"], "type": e.get("type"), "question": e["question"], "answer": e["answer"],
                      "level": qlv, "facts": facts})
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("[JEM loose] 事実ごと（最初に見つかった段階）: %s" % dict(fact_cnt))
tab = pd.crosstab([df["split"], df["type"]], df["段階"])
for i, l in enumerate(LV):
    tab["そろう（%s まで）" % l] = sum(tab[x] for x in LV[: i + 1] if x in tab.columns)
print("[JEM loose] 問題ごと（すべての事実が見つかった段階のうち最もゆるいもの）と、段階ごとの累計")
display(tab)
print("[JEM loose] dev の200問: %s" % dict(collections.Counter(df[df["dev"]]["段階"])))
with open(JEM_LOOSE_OUT, "w", encoding="utf-8") as f:
    for x in saved:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
print("[JEM loose] 保存: %s / %d 問（dev の200問を除く）段階ごと %s" % (JEM_LOOSE_OUT, len(saved), dict(collections.Counter(x["level"] for x in saved))))
